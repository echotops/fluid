"""
fluid

This Julia script simulates fluid flow in a box given a grid of cells,
with the settings in sim.jl.

The result is a set of .jld2 files in a cache folder that can be plotted
using plot.jl: the run's parameters, the cell grid, the forces, the frame
times, and the smoke, pressure, vorticity, and velocity frames that are
switched on.

The cell grid is generated from an image, which can be drawn by hand
or made with naca.jl

echotops
12/9/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using JLD2

include("pressure_solver.jl")

# ------------------------------ Setup ------------------------------ #

"""
Internal. Returns everything a run needs that follows from its cell grid, cell size (m).
"""
function setup_run(cells, cell_size)
    # The fastest generator sets the time step
    fastest = maximum(g -> hypot(g.velocity...), velocity_generators)
    dt = T(courant_number * cell_size / fastest)
    runtime = duration

    # Explicit viscosity is only stable for diffusion_number <= 0.25
    diffusion_number = T(kinematic_viscosity * dt / cell_size^2)
    @assert diffusion_number <= 0.25 "Viscosity step is unstable (diffusion_number = $diffusion_number > 0.25): raise the generator speed or the cell size, or lower courant_number"

    return (;
        dt, runtime, diffusion_number,
        steps = round(Int, runtime / Float64(dt)),
        save_every = max(1, round(Int, playback_speed / framerate / dt)),
        # Converts the solver's pressure (cells/s) to gauge pressure (Pa), with a sign flip
        pressure_per_correction = T(air_density * cell_size^2 / dt),
        flags = find_flags(cells),
        faces = find_surface_faces(cells))
end

# Outside the domain the top and bottom are solid walls and the left and right are open, which counts as fluid
function find_flags(cells)
    nx, ny = size(cells)
    is_fluid(i, j) = (1 <= j <= ny) && ((1 <= i <= nx) ? cells[i,j] != 0 : true)
    return [UInt8(is_fluid(i,j)) * IS_FLUID |
            UInt8(is_fluid(i-1,j)) * LEFT_FLUID | UInt8(is_fluid(i+1,j)) * RIGHT_FLUID |
            UInt8(is_fluid(i,j-1)) * TOP_FLUID | UInt8(is_fluid(i,j+1)) * BOTTOM_FLUID
            for i in 1:nx, j in 1:ny]
end

# ------------------------------ Forces ------------------------------ #

# Every fluid cell face that borders a solid cell inside the domain, as (i, j, di, dj),
# where (di, dj) points from the fluid cell into the solid cell
function find_surface_faces(cells)
    nx, ny = size(cells)
    return [(i, j, di, dj) for i in 1:nx, j in 1:ny, (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if cells[i,j] != 0 && 1 <= i + di <= nx && 1 <= j + dj <= ny && cells[i+di,j+dj] == 0]
end

# The longest distance across the solid cells. Only cells touching fluid can be its ends,
# and the extra cell covers the two half cells
function measure_length(cells)
    nx, ny = size(cells)
    edge = [(i, j) for i in 1:nx, j in 1:ny
            if cells[i,j] == 0 && any(cells[clamp(i+di, 1, nx), clamp(j+dj, 1, ny)] != 0 for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1)))]
    isempty(edge) && return 0.0
    return sqrt(maximum((a[1] - b[1])^2 + (a[2] - b[2])^2 for a in edge, b in edge)) + 1
end

# ------------------------------ Generator ------------------------------ #

# The cells a generator covers along one axis, from its (start, end) fractions
generator_cells(span, cells) = clamp(round(Int, span[1] * cells), 1, cells):clamp(round(Int, span[2] * cells), 1, cells)

"""
Pushes air and smoke into the domain, as set by velocity_generators and smoke_generators.
"""
function generator(vel_x, vel_y, smoke, cell_size)
    nx, ny = size(smoke)
    for g in velocity_generators
        u, v = g.velocity ./ cell_size # Velocities are stored in cells/s
        for i in generator_cells(g.x, nx), j in generator_cells(g.y, ny)
            vel_x[i, j] = u
            vel_y[i, j] = v
        end
    end
    for g in smoke_generators
        smoke[generator_cells(g.x, nx), generator_cells(g.y, ny)] .= g.smoke
    end
end

# ------------------------------ Simulation ------------------------------ #

# vel_x[i,j] is the x velocity on the left face of cell (i,j), and vel_y[i,j] is the y velocity on its top face

"""
Internal. Returns the lower indices (x0, y0) of the four samples around the fractional index (x, y),
clamped to the array, and the weights (sx, sy) of the upper ones.
"""
@inline function interpolation_cell(array, x, y)
    nx, ny = size(array)
    x = clamp(x, one(T), nx - one(T))
    y = clamp(y, one(T), ny - one(T))

    # Clamping the indices keeps a NaN from reading out of bounds, since the pressure solve stops the run on one
    x0 = clamp(unsafe_trunc(Int, x), 1, nx - 1)
    y0 = clamp(unsafe_trunc(Int, y), 1, ny - 1)
    return x0, y0, x - x0, y - y0
end

"""
Internal. Interpolates array at the fractional index (x, y), clamped to the array.
"""
function bilinear_interpolate(array, x, y)
    x0, y0, sx, sy = interpolation_cell(array, x, y)
    @inbounds return (1-sx)*(1-sy)*array[x0,y0] + sx*(1-sy)*array[x0+1,y0] + (1-sx)*sy*array[x0,y0+1] + sx*sy*array[x0+1,y0+1]
end

"""
Internal. Returns the (x, y) velocity at the position (x, y), in cell units from the center of cell (1, 1).
"""
@inline function velocity_at(vel_x, vel_y, x, y)
    return bilinear_interpolate(vel_x, x + T(0.5), y), bilinear_interpolate(vel_y, x, y + T(0.5))
end

"""
Internal. Returns the smallest and largest of the four values bilinear_interpolate averages at (x, y).
"""
@inline function interpolation_bounds(array, x, y)
    x0, y0, _, _ = interpolation_cell(array, x, y)
    @inbounds begin
        a, b, c, d = array[x0,y0], array[x0+1,y0], array[x0,y0+1], array[x0+1,y0+1]
    end
    return min(a, b, c, d), max(a, b, c, d)
end

# Scratch arrays for advection, so the corrections can be applied after every cell has been traced
struct AdvectionBuffers{M}
    vel_x_hat::M
    vel_y_hat::M
    smoke_hat::M
    lowest::M
    highest::M
end

AdvectionBuffers(vel_x, vel_y, smoke) = AdvectionBuffers(similar(vel_x), similar(vel_y), similar(smoke),
    zeros(T, size(vel_x, 1), size(vel_y, 2)), zeros(T, size(vel_x, 1), size(vel_y, 2)))

# Copies the outermost rows and columns, which the loops over the interior don't reach
function copy_border!(dst, src)
    @views begin
        dst[1,:] .= src[1,:]
        dst[end,:] .= src[end,:]
        dst[:,1] .= src[:,1]
        dst[:,end] .= src[:,end]
    end
end

"""
Internal. Advects the field q by the velocity own(i, j) at each of its samples, using a midpoint (RK2) backtrace
and, if correct is true, a MacCormack correction limited to the range of the values it was traced from.

The sample (i, j) of q sits at (i - offset_x, j - offset_y) in cell units, and the cells in is and js are advected.
Samples where active(i, j) is false are set to zero.
"""
function advect!(out, hat, lowest, highest, q, own, active, offset_x, offset_y, vel_x, vel_y, dt, is, js, correct)
    traced = correct ? hat : out
    correct && copy_border!(hat, q)

    Threads.@threads for j in js
        for i in is
            if !active(i, j)
                @inbounds traced[i,j] = 0
                continue
            end
            u, v = own(i, j)
            u_mid, v_mid = velocity_at(vel_x, vel_y, i - offset_x - T(0.5) * dt * u, j - offset_y - T(0.5) * dt * v)
            x_source = i - dt * u_mid
            y_source = j - dt * v_mid
            @inbounds begin
                traced[i,j] = bilinear_interpolate(q, x_source, y_source)
                if correct
                    lowest[i,j], highest[i,j] = interpolation_bounds(q, x_source, y_source)
                end
            end
        end
    end

    correct || return

    Threads.@threads for j in js
        for i in is
            if !active(i, j)
                @inbounds out[i,j] = 0
                continue
            end
            u, v = own(i, j)
            @inbounds begin
                corrected = hat[i,j] + T(0.5) * (q[i,j] - bilinear_interpolate(hat, i + dt * u, j + dt * v))
                out[i,j] = clamp(corrected, lowest[i,j], highest[i,j])
            end
        end
    end
end

"""
Internal. Advects the velocity field by tracing each face back along the flow.
"""
function advect_velocity(vel_x_new, vel_y_new, vel_x, vel_y, buffers, dt)
    advect!(vel_x_new, buffers.vel_x_hat, buffers.lowest, buffers.highest, vel_x,
        (i, j) -> @inbounds((vel_x[i,j], T(0.25) * (vel_y[i-1,j] + vel_y[i,j] + vel_y[i-1,j+1] + vel_y[i,j+1]))),
        (i, j) -> true, T(0.5), zero(T), vel_x, vel_y, dt, 2:size(vel_x,1)-1, 2:size(vel_x,2)-1, true)

    advect!(vel_y_new, buffers.vel_y_hat, buffers.lowest, buffers.highest, vel_y,
        (i, j) -> @inbounds((T(0.25) * (vel_x[i,j-1] + vel_x[i+1,j-1] + vel_x[i,j] + vel_x[i+1,j]), vel_y[i,j])),
        (i, j) -> true, zero(T), T(0.5), vel_x, vel_y, dt, 2:size(vel_y,1)-1, 2:size(vel_y,2)-1, true)

    # Walls on the top and bottom have no flow through and free-slip along, the left and right are open
    @views begin
        vel_y_new[:,1] .= 0
        vel_y_new[:,end] .= 0
        vel_x_new[:,1] .= vel_x_new[:,2]
        vel_x_new[:,end] .= vel_x_new[:,end-1]
        for a in (vel_x_new, vel_y_new)
            a[1,:] .= a[2,:]
            a[end,:] .= a[end-1,:]
        end
    end
end

"""
Internal. Advects the smoke by the velocity at each cell center, clearing solid cells. The MacCormack
correction sharpens the smoke but doesn't change the flow, so it is optional.
"""
function advect_smoke(smoke_new, smoke, vel_x, vel_y, flags, buffers, dt; correct=false)
    advect!(smoke_new, buffers.smoke_hat, buffers.lowest, buffers.highest, smoke,
        (i, j) -> @inbounds((T(0.5) * (vel_x[i,j] + vel_x[i+1,j]), T(0.5) * (vel_y[i,j] + vel_y[i,j+1]))),
        (i, j) -> @inbounds(flags[i,j] & IS_FLUID != 0), zero(T), zero(T), vel_x, vel_y, dt, 1:size(smoke,1), 1:size(smoke,2), correct)
end

"""
Internal. Takes one explicit viscosity step, u += ν dt ∇²u, reading the in arrays and writing the out arrays.
"""
function diffuse_velocity(vel_x_out, vel_y_out, vel_x_in, vel_y_in, diffusion_number)
    for (dst, src) in ((vel_x_out, vel_x_in), (vel_y_out, vel_y_in))
        copy_border!(dst, src)
        Threads.@threads for j in 2:size(src,2)-1
            for i in 2:size(src,1)-1
                @inbounds dst[i,j] = src[i,j] + diffusion_number * (src[i-1,j] + src[i+1,j] + src[i,j-1] + src[i,j+1] - 4 * src[i,j])
            end
        end
    end
end

function smoke_to_frame(smoke)
    frame = Matrix{UInt8}(undef, size(smoke))
    Threads.@threads for j in axes(smoke, 2)
        for i in axes(smoke, 1)
            @inbounds frame[i,j] = UInt8(round(clamp(smoke[i,j], zero(T), one(T)) * T(255)))
        end
    end
    return frame
end

function pressure_to_frame(solver, pressure_per_correction)
    nx, ny = size(solver.pressure) .- 2
    frame = Matrix{Float32}(undef, nx, ny)
    Threads.@threads for j in 1:ny
        for i in 1:nx
            @inbounds frame[i,j] = Float32(-pressure_per_correction * solver.pressure[i+1,j+1])
        end
    end
    return frame
end

"""
Returns the force the pressure puts on the solid cells, as (drag, lift) in N per meter of span.

Drag points along +x, with the flow, and lift along +y. Each face is pushed along (di, dj) by
the gauge pressure of the fluid cell next to it. Friction is not included.
"""
function surface_force(solver, faces, pressure_per_correction, cell_size)
    drag = 0.0
    lift = 0.0
    for (i, j, di, dj) in faces
        pressure = -Float64(pressure_per_correction) * solver.pressure[i+1,j+1]
        drag += pressure * di
        lift += pressure * dj
    end
    return drag * cell_size, lift * cell_size
end

"""
Internal. Returns the vorticity ∂v/∂x - ∂u/∂y (1/s) at the center of each cell, averaged from its four corners.
"""
function vorticity_to_frame(vel_x, vel_y)
    nx, ny = size(vel_x, 1) - 1, size(vel_x, 2)
    frame = zeros(Float16, nx, ny)
    corner(i, j) = (vel_y[i,j] - vel_y[i-1,j]) - (vel_x[i,j] - vel_x[i,j-1])
    for_rows(ny - 2, true) do jj
        j = jj + 1
        @inbounds for i in 2:nx-1
            frame[i,j] = Float16(T(0.25) * (corner(i,j) + corner(i+1,j) + corner(i,j+1) + corner(i+1,j+1)))
        end
    end
    return frame
end

"""
Internal. Returns the velocity (m/s) at the center of each block of cells, as an array with x and y components along the third dimension.
"""
function velocity_to_frame(vel_x, vel_y, cell_size)
    nx, ny = (size(vel_x, 1) - 1) ÷ velocity_block, size(vel_x, 2) ÷ velocity_block
    frame = zeros(Float16, nx, ny, 2)
    for_rows(ny, true) do J
        @inbounds for I in 1:nx
            u = zero(T)
            v = zero(T)
            for j in (J-1)*velocity_block+1:J*velocity_block, i in (I-1)*velocity_block+1:I*velocity_block
                u += vel_x[i,j] + vel_x[i+1,j]
                v += vel_y[i,j] + vel_y[i,j+1]
            end
            frame[I,J,1] = Float16(u * cell_size / (2 * velocity_block^2))
            frame[I,J,2] = Float16(v * cell_size / (2 * velocity_block^2))
        end
    end
    return frame
end

"""
Saves a run to the cache folder for plot.jl. Empty frames aren't saved.
"""
function saveToBinary(cache, parameters, cells, frameTimes, frames, drag, lift)
    mkpath(cache)
    jldsave(joinpath(cache, "times.jld2"); times=frameTimes)
    jldsave(joinpath(cache, "cells.jld2"); cells=cells)
    jldsave(joinpath(cache, "forces.jld2"); drag=drag, lift=lift)
    for (field, values) in pairs(frames)
        path = joinpath(cache, "$field.jld2")
        rm(path, force=true) # Frames left by an earlier run would be plotted as part of this one
        extra = field == :velocity ? (; block=velocity_block) : (;)
        isempty(values) || jldsave(path; field => values, extra...)
    end
    # Written last, so it marks a run that was saved completely
    jldsave(joinpath(cache, "parameters.jld2"); parameters...)
end

"""
Simulates the flow around a cell grid and saves it to the cache folder. cell_size is in meters and chord
in cells.
"""
function simulate(cells; cell_size, chord, cache, name, folder, angle)
    x_num, y_num = size(cells)
    (; dt, runtime, steps, save_every, diffusion_number, flags, faces, pressure_per_correction) =
        setup_run(cells, cell_size)
    speed = hypot(velocity_generators[1].velocity...) # The main flow, which the coefficients are based on
    rm(joinpath(cache, "parameters.jld2"), force=true)

    println("Running with $(Threads.nthreads()) threads")
    println("Main flow $(speed) m/s, ν = $kinematic_viscosity m²/s, cell size = $cell_size m, dt = $dt s (diffusion number = $diffusion_number, $(round(speed * dt / cell_size, digits=2)) cells advected per step)")

    vel_x = rand(T, x_num+1, y_num)
    vel_y = rand(T, x_num, y_num+1)
    vel_x_new = similar(vel_x)
    vel_y_new = similar(vel_y)
    smoke = zeros(T, x_num, y_num)
    smoke_new = similar(smoke)
    buffers = AdvectionBuffers(vel_x, vel_y, smoke)
    solver = PressureSolver(flags)
    solver_iterations = 0
    total_solver_iterations = 0

    frames = (smoke=[], pressure=[], vorticity=[], velocity=[])
    frameTimes = Float64[]
    drag = Float64[]
    lift = Float64[]

    # Time in each phase, summed over every step after the first, which includes compilation
    phase_names = ["generator", "advect_velocity", "viscosity", "pressure solve", "surface force", "advect_smoke", "frame convert"]
    phase_totals = zeros(length(phase_names))
    first_step_time = 0.0

    println("Running simulation of $(round(1000 * runtime, digits=3)) ms with $steps steps and $dt timestep...")
    println("Caching a frame every $(round(1e6 * save_every * dt, digits=3)) µs of simulated time...")

    println()
    start_time = time()
    for t in 1:steps
        phase_times = zeros(length(phase_names))
        save_frame = t % save_every == 0

        phase_times[1] = @elapsed generator(vel_x, vel_y, smoke, cell_size)
        phase_times[2] = @elapsed advect_velocity(vel_x_new, vel_y_new, vel_x, vel_y, buffers, dt)
        # Diffuse into the old buffers, then swap so the *_new buffers hold the result
        phase_times[3] = @elapsed diffuse_velocity(vel_x, vel_y, vel_x_new, vel_y_new, diffusion_number)
        vel_x, vel_x_new = vel_x_new, vel_x
        vel_y, vel_y_new = vel_y_new, vel_y
        phase_times[4] = @elapsed solver_iterations = project_velocity!(solver, vel_x_new, vel_y_new, pressure_tolerance, max_solver_iterations, T(pressure_extrapolation))
        total_solver_iterations += solver_iterations
        phase_times[5] = @elapsed begin
            force = surface_force(solver, faces, pressure_per_correction, cell_size)
            push!(drag, force[1])
            push!(lift, force[2])
        end
        phase_times[6] = @elapsed advect_smoke(smoke_new, smoke, vel_x_new, vel_y_new, flags, buffers, dt, correct=smoke_maccormack)

        vel_x, vel_x_new = vel_x_new, vel_x
        vel_y, vel_y_new = vel_y_new, vel_y
        smoke, smoke_new = smoke_new, smoke

        phase_times[7] = @elapsed if save_frame
            push!(frameTimes, t * Float64(dt))
            isListed(:smoke, outputs) && push!(frames.smoke, smoke_to_frame(smoke))
            isListed(:pressure, outputs) && push!(frames.pressure, pressure_to_frame(solver, pressure_per_correction))
            isListed(:vorticity, outputs) && push!(frames.vorticity, vorticity_to_frame(vel_x, vel_y))
            (isListed(:streamlines, outputs) || isListed(:vectors, outputs)) && push!(frames.velocity, velocity_to_frame(vel_x, vel_y, cell_size))
        end

        if t == 1
            first_step_time = sum(phase_times)
        else
            phase_totals .+= phase_times
        end

        # Print only when the run passes another 0.5%
        if 200t ÷ steps > 200(t - 1) ÷ steps
            reprint("$((200t ÷ steps) / 2)%")
        end
    end

    total_runtime = round(time() - start_time, digits=3)
    runtime_per_step = round(total_runtime / steps, digits=3)
    println("Run completed in $total_runtime seconds, with $runtime_per_step seconds per step.")

    println("First step (includes compile): $(round(first_step_time, digits=3)) s. Average per step, excluding the first:")
    for (name, total) in zip(phase_names, phase_totals)
        per_step_ms = round(1000 * total / max(steps - 1, 1), digits=2)
        percent = round(100 * total / max(sum(phase_totals), eps()), digits=1)
        println("  ", rpad(name, 18), lpad(per_step_ms, 10), " ms  (", lpad(percent, 5), "%)")
    end

    println("Pressure solver iterations per step: $(round(total_solver_iterations / steps, digits=2))")

    println("Saving run to the cache...")
    parameters = (;
        name, folder, angle, speed, cell_size, chord=Float64(chord), ambient_pressure, dt=Float64(dt),
        reynolds=speed * chord * cell_size / kinematic_viscosity,
        dynamic_pressure=0.5 * Float64(air_density) * speed^2)
    saveToBinary(cache, parameters, cells, frameTimes, frames, drag, lift)
    println("Saved to \"$cache\"")
end
