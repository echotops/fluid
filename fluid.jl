"""
fluid

This Julia script simulates fluid flow in a box given
a grid of cells.

The result is four .jld2 files stored in ./cache that can be plotted
using plot.jl. There is one .jld2 file each for the frame times, the
smoke frames, the pressure frames, and the cell grid.

The cell grid is generated from an image, which can be drawn by hand
or made with naca.jl

echotops
12/9/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using JLD2
using REPL

include("generate_cells.jl")

# ------------------------------ Parameters ------------------------------ #

const T = Float32 # Floating point precision of the simulation (Float32 or Float64)
const geometry_image = "./imgs/2412_5.png" # Dark pixels are solid, and the aspect ratio must match x_num / y_num
const x_num = 1200 # x cell count (pixel width of image)
const y_num = 600 # y cell count (pixel height of image)
const runtime = 10 # Simulated time (s)
const frame_interval = 1/30 # Simulated time between cached frames (s). 1/30 gives a real-time video at 30 fps
const save_pressure = true # Also cache the pressure field
const pressure_tolerance = 1e-3 # How accurately each step's pressure is solved (smaller = more accurate, slower)
const max_solver_iterations = 100

# Physical parameters (SI, air at ~20 C). Velocities are stored in cells/s
const cell_size = 1e-3 # (m)
const inlet_speed = 0.5 # (m/s)
const dt = T(1e-3) # Time step (s)
const steps = round(Int, runtime / Float64(dt))
const save_every = max(1, round(Int, frame_interval / dt)) # Steps between cached frames
const kinematic_viscosity = 1.5e-5 # (m²/s)
const air_density = T(1.25) # (kg/m³)
const ambient_pressure = 101325.0 # (Pa) Added to the simulated gauge pressure when plotting

# Explicit viscosity is only stable for diffusion_number <= 0.25
const diffusion_number = T(kinematic_viscosity * dt / cell_size^2)
@assert diffusion_number <= 0.25 "Viscosity step is unstable (diffusion_number = $diffusion_number > 0.25): lower dt, raise cell_size, or lower kinematic_viscosity"

# Converts the solver's pressure (cells/s) to gauge pressure (Pa), with a sign flip
const pressure_per_correction = T(air_density * cell_size^2 / dt)

const cells = image_to_cells(geometry_image, x_num, y_num, T)

# ------------------------------ Cell Flags ------------------------------ #

# One byte per cell of which it and its four neighbors are fluid. Outside the domain the
# top and bottom are solid walls and the left and right are open, which counts as fluid.
const IS_FLUID = 0x01
const LEFT_FLUID = 0x02
const RIGHT_FLUID = 0x04
const TOP_FLUID = 0x08
const BOTTOM_FLUID = 0x10
const ANY_NEIGHBOR_FLUID = LEFT_FLUID | RIGHT_FLUID | TOP_FLUID | BOTTOM_FLUID

# 1 / (number of fluid neighbors), indexed by that number + 1
const RECIPROCAL = (zero(T), one(T), one(T) / 2, one(T) / 3, one(T) / 4)

is_fluid(i, j) = (1 <= j <= y_num) && ((1 <= i <= x_num) ? cells[i,j] != 0 : true)
const cell_flags = [UInt8(is_fluid(i,j)) * IS_FLUID |
                    UInt8(is_fluid(i-1,j)) * LEFT_FLUID | UInt8(is_fluid(i+1,j)) * RIGHT_FLUID |
                    UInt8(is_fluid(i,j-1)) * TOP_FLUID | UInt8(is_fluid(i,j+1)) * BOTTOM_FLUID
                    for i in 1:x_num, j in 1:y_num]

include("pressure_solver.jl")

# ------------------------------ Generator ------------------------------ #

"""
Pushes air and smoke into the domain, like a fan. Edit this to change what drives the flow.
"""
function generator(vel_x, vel_y, smoke)
    for i in 50:100, j in 1:y_num
        vel_x[i, j] = inlet_speed / cell_size
        vel_y[i, j] = 0
        smoke[i, j] = 0.5
    end
end

# ------------------------------ Simulation ------------------------------ #

# vel_x[i,j] is the x velocity on the left face of cell (i,j), and vel_y[i,j] is the y velocity on its top face

"""
Internal. Interpolates array at the fractional index (x, y), clamped to the array.
"""
function bilinear_interpolate(array, x, y)
    nx, ny = size(array)
    x = clamp(x, one(T), nx - one(T))
    y = clamp(y, one(T), ny - one(T))

    # Clamping the indices keeps a NaN from reading out of bounds, since the pressure solve stops the run on one
    x0 = clamp(unsafe_trunc(Int, x), 1, nx - 1)
    y0 = clamp(unsafe_trunc(Int, y), 1, ny - 1)
    sx = x - x0
    sy = y - y0
    @inbounds return (1-sx)*(1-sy)*array[x0,y0] + sx*(1-sy)*array[x0+1,y0] + (1-sx)*sy*array[x0,y0+1] + sx*sy*array[x0+1,y0+1]
end

"""
Internal. Advects the velocity field by tracing each face back along the flow.
"""
function advect_velocity(vel_x_new, vel_y_new, vel_x, vel_y, dt)
    Threads.@threads for j in 2:size(vel_x,2)-1
        for i in 2:size(vel_x,1)-1
            @inbounds begin
                u = vel_x[i,j]
                v = T(0.25) * (vel_y[i-1,j] + vel_y[i,j] + vel_y[i-1,j+1] + vel_y[i,j+1])
            end
            vel_x_new[i,j] = bilinear_interpolate(vel_x, i - dt * u, j - dt * v)
        end
    end

    Threads.@threads for j in 2:size(vel_y,2)-1
        for i in 2:size(vel_y,1)-1
            @inbounds begin
                u = T(0.25) * (vel_x[i,j-1] + vel_x[i+1,j-1] + vel_x[i,j] + vel_x[i+1,j])
                v = vel_y[i,j]
            end
            vel_y_new[i,j] = bilinear_interpolate(vel_y, i - dt * u, j - dt * v)
        end
    end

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
Internal. Advects the smoke by the velocity at each cell center, clearing solid cells.
"""
function advect_smoke(smoke_new, smoke, vel_x, vel_y, dt)
    nx, ny = size(smoke)

    Threads.@threads for j in 1:ny
        for i in 1:nx
            @inbounds if cell_flags[i,j] & IS_FLUID == 0
                smoke_new[i,j] = 0
                continue
            end
            @inbounds begin
                u = T(0.5) * (vel_x[i,j] + vel_x[i+1,j])
                v = T(0.5) * (vel_y[i,j] + vel_y[i,j+1])
            end
            smoke_new[i,j] = bilinear_interpolate(smoke, i - dt * u, j - dt * v)
        end
    end
end

"""
Internal. Takes one explicit viscosity step, u += ν dt ∇²u, reading the in arrays and writing the out arrays.
"""
function diffuse_velocity(vel_x_out, vel_y_out, vel_x_in, vel_y_in, diffusion_number)
    for (dst, src) in ((vel_x_out, vel_x_in), (vel_y_out, vel_y_in))
        @views begin
            dst[1,:] .= src[1,:]
            dst[end,:] .= src[end,:]
            dst[:,1] .= src[:,1]
            dst[:,end] .= src[:,end]
        end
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

function pressure_to_frame(solver)
    frame = Matrix{Float32}(undef, x_num, y_num)
    Threads.@threads for j in 1:y_num
        for i in 1:x_num
            @inbounds frame[i,j] = Float32(-pressure_per_correction * solver.pressure[i+1,j+1])
        end
    end
    return frame
end

"""
Saves the cell grid, frame times, smoke frames, and pressure frames to ./cache for plot.jl.
"""
function saveToBinary(frameTimes, smokeFrames, pressureFrames)
    mkpath("cache")
    jldsave("cache/times.jld2"; times=frameTimes)
    jldsave("cache/smoke.jld2"; smoke=smokeFrames)
    jldsave("cache/cells.jld2"; cells=cells)
    if !isempty(pressureFrames)
        jldsave("cache/pressure.jld2"; pressure=pressureFrames, ambient_pressure=ambient_pressure)
    end
end

function simulate()
    println("Running with $(Threads.nthreads()) threads")
    println("Inlet $(inlet_speed) m/s, ν = $kinematic_viscosity m²/s, cell size = $cell_size m, dt = $dt s (diffusion number = $diffusion_number, $(round(inlet_speed * dt / cell_size, digits=2)) cells advected per step)")

    vel_x = rand(T, x_num+1, y_num)
    vel_y = rand(T, x_num, y_num+1)
    vel_x_new = similar(vel_x)
    vel_y_new = similar(vel_y)
    smoke = zeros(T, x_num, y_num)
    smoke_new = similar(smoke)
    solver = PressureSolver(cell_flags)
    solver_iterations = 0
    total_solver_iterations = 0

    smokeFrames = []
    pressureFrames = []
    frameTimes = Float64[]

    # Time in each phase, summed over every step after the first, which includes compilation
    phase_names = ["generator", "advect_velocity", "viscosity", "pressure solve", "advect_smoke", "frame convert"]
    phase_totals = zeros(length(phase_names))
    first_step_time = 0.0

    println("Running simulation of $(round(1000 * runtime, digits=3)) ms with $steps steps and $dt timestep...")
    println("Caching a frame every $(round(1e6 * save_every * dt, digits=3)) µs of simulated time...")

    println()
    terminal = REPL.Terminals.TTYTerminal(string(), stdin, stdout, stderr)
    start_time = time()
    for t in 1:steps
        phase_times = zeros(length(phase_names))
        save_frame = t % save_every == 0

        phase_times[1] = @elapsed generator(vel_x, vel_y, smoke)
        phase_times[2] = @elapsed advect_velocity(vel_x_new, vel_y_new, vel_x, vel_y, dt)
        # Diffuse into the old buffers, then swap so the *_new buffers hold the result
        phase_times[3] = @elapsed diffuse_velocity(vel_x, vel_y, vel_x_new, vel_y_new, diffusion_number)
        vel_x, vel_x_new = vel_x_new, vel_x
        vel_y, vel_y_new = vel_y_new, vel_y
        phase_times[4] = @elapsed solver_iterations = project_velocity!(solver, vel_x_new, vel_y_new, pressure_tolerance, max_solver_iterations)
        total_solver_iterations += solver_iterations
        phase_times[5] = @elapsed advect_smoke(smoke_new, smoke, vel_x_new, vel_y_new, dt)

        vel_x, vel_x_new = vel_x_new, vel_x
        vel_y, vel_y_new = vel_y_new, vel_y
        smoke, smoke_new = smoke_new, smoke

        phase_times[6] = @elapsed if save_frame
            push!(smokeFrames, smoke_to_frame(smoke))
            push!(frameTimes, t * Float64(dt))
            save_pressure && push!(pressureFrames, pressure_to_frame(solver))
        end

        if t == 1
            first_step_time = sum(phase_times)
        else
            phase_totals .+= phase_times
        end

        text = "$(round(100 * t / steps, digits=3))%"
        REPL.Terminals.cmove_left(terminal, length(text))
        REPL.Terminals.cmove_line_up(terminal)
        println(text)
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
    saveToBinary(frameTimes, smokeFrames, pressureFrames)
    println("Saved to the cache!")
end

simulate()
