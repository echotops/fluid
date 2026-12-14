"""
plot

This Julia script draws cached runs, with the settings in sim.jl: .mp4 videos
of the smoke, pressure, vorticity, streamlines, and velocity vectors, a .png plot of the lift
and drag coefficients over time, and for a series, the coefficients against angle of attack.

The results are saved in ./runs/{airfoil}/ and named after the case, like
2412_5.mp4, 2412_5_p.mp4, 2412_5_v.mp4, 2412_5_s.mp4, 2412_5_a.mp4, and
2412_5_f.png.

contraflux
12/9/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using GLMakie
using JLD2
using Statistics

# ------------------------------ Plotting ------------------------------ #

# The cached frames a video is drawn from
frame_source(field) = field in (:streamlines, :vectors) ? :velocity : field

"""
Draws everything in plot_outputs for the run in a cache folder.
"""
function plotRun(cache)
    parameters = loadParameters(cache)
    directory = joinpath(runs_root, parameters["folder"])
    mkpath(directory)
    filename = joinpath(directory, parameters["name"])

    for (field, suffix) in ((:smoke, ""), (:pressure, "_p"), (:vorticity, "_v"), (:streamlines, "_s"), (:vectors, "_a"))
        isListed(field, plot_outputs) || continue
        source = frame_source(field)
        if isfile(joinpath(cache, "$source.jld2"))
            plotField(cache, filename * suffix, (1400, 700), field=field)
        else
            println("No $source frames in \"$cache\", so no $field video. Add :$field to outputs and simulate again.")
        end
    end

    isListed(:forces, plot_outputs) && plotForces(cache, filename * "_f", (1000, 500))
end

# Draws one field's cached frames to {filename}.mp4. limit fixes the color scale of the vorticity and speeds
function plotField(cache, filename, figure_size; field=:smoke, limit=nothing, streamlines=streamline_settings, vectors=vector_settings)
    println("Loading run from the cache...")
    times, frames, cells, ambient_pressure = loadFromBinary(cache, field)
    x_num, y_num = size(cells)
    println("Loaded from the cache!")

    simulated_per_video_second = framerate * (times[end] - times[begin]) / max(length(times) - 1, 1)
    println("The video plays at $(round(100 * simulated_per_video_second, sigdigits=3))% of real time.")

    fig = Figure(size=figure_size)
    ax = GLMakie.Axis(fig[1, 1], limits=(0.5, x_num+0.5, 0.5, y_num+0.5), aspect=x_num/y_num)
    hidedecorations!(ax)

    println("Plotting simulation...")

    to_psi(frame) = (ambient_pressure .+ Float32.(frame)) ./ pascals_per_psi
    convert_frame = field == :smoke ? identity : field == :pressure ? to_psi : frame -> Float32.(frame)
    uses_velocity = frame_source(field) == :velocity
    frame_obs = Observable(uses_velocity ? nothing : convert_frame(frames[1]))
    obstacle_color = :black
    block, speed_scale = 1, 0.0
    stream_plots = []
    arrow_points = Point2f[]
    arrow_directions = Observable(Vec2f[])
    arrow_speeds = Observable(Float32[])
    spacing = x_num / vectors.columns

    if field == :pressure
        # The median of each frame's extremes keeps brief spikes from stretching the scale
        lowest = to_psi(median(minimum.(frames)))
        highest = to_psi(median(maximum.(frames)))

        heatmap!(ax, frame_obs, colormap=colormaps.pressure, interpolate=true, colorrange=(lowest, highest))
        Colorbar(fig[1, 2], limits=(lowest, highest), colormap=colormaps.pressure, label="Pressure (psi)",
            tickformat=values -> [string(round(value, digits=3)) for value in values])
    elseif field == :vorticity
        scale = isnothing(limit) ? field_scale(frames, cells .!= 0, frame -> abs.(frame)) : limit

        heatmap!(ax, frame_obs, colormap=colormaps.vorticity, interpolate=true, colorrange=(-scale, scale))
        Colorbar(fig[1, 2], limits=(-scale, scale), colormap=colormaps.vorticity, label="Vorticity (1/s)")
    elseif uses_velocity
        block = load(joinpath(cache, "velocity.jld2"), "block")
        coarse_fluid = cells[block÷2+1:block:end, block÷2+1:block:end][1:size(frames[1], 1), 1:size(frames[1], 2)] .!= 0
        speed_scale = isnothing(limit) ? field_scale(frames, coarse_fluid, frame -> hypot.(frame[:,:,1], frame[:,:,2])) : limit

        Colorbar(fig[1, 2], limits=(0, speed_scale), colormap=colormaps[field], label="Speed (m/s)")

        if field == :vectors
            # One arrow every spacing cells, leaving out the ones inside the obstacle
            arrow_points = [Point2f(x, y) for x in spacing/2:spacing:x_num for y in spacing/2:spacing:y_num
                            if cells[clamp(round(Int, x), 1, x_num), clamp(round(Int, y), 1, y_num)] != 0]
            arrow_directions = Observable(zeros(Vec2f, length(arrow_points)))
            arrow_speeds = Observable(zeros(Float32, length(arrow_points)))
            arrows2d!(ax, arrow_points, arrow_directions; color=arrow_speeds, colormap=colormaps.vectors, colorrange=(0, speed_scale),
                shaftwidth=vectors.shaftwidth, tipwidth=vectors.tipwidth, tiplength=vectors.tiplength)
        end
    else
        heatmap!(ax, frame_obs, colormap=colormaps.smoke, interpolate=true, colorrange=(0, 255))
        obstacle_color = :blue
    end

    obstacles = [cells[i,j] == 0 ? 1.0 : NaN for i in 1:x_num, j in 1:y_num]
    obstacle_plot = heatmap!(ax, obstacles, colormap=[obstacle_color, obstacle_color], colorrange=(0, 1), nan_color=:transparent, interpolate=false)
    translate!(obstacle_plot, 0, 0, 1) # Keep the obstacle above the streamlines, which are redrawn every frame

    # Streamlines have to be traced again for each frame, so the old ones are swapped out
    function draw_frame!(i)
        if !uses_velocity
            frame_obs[] = convert_frame(frames[i])
            return
        end
        if field == :vectors
            velocities = [frame_velocity(frames[i], block, p[1], p[2]) for p in arrow_points]
            speeds = Float32[hypot(v[1], v[2]) for v in velocities]
            # The fastest arrows fill the space to the next one, or every arrow fills most of it when normalized
            arrow_length(s) = vectors.normalize ? 0.8 * spacing / max(s, eps(Float32)) : spacing * min(1, speed_scale / max(s, eps(Float32))) / speed_scale
            arrow_directions.val = [Vec2f(v) * Float32(arrow_length(s)) for (v, s) in zip(velocities, speeds)]
            arrow_speeds[] = speeds
            notify(arrow_directions)
            return
        end
        foreach(p -> delete!(ax, p), stream_plots)
        empty!(stream_plots)
        frame = frames[i]
        push!(stream_plots, streamplot!(ax, (x, y) -> frame_velocity(frame, block, x, y), 0.5..(x_num + 0.5), 0.5..(y_num + 0.5);
            colormap=colormaps.streamlines, colorrange=(0, speed_scale), streamlines...))
    end

    draw_frame!(1)
    time_text = Observable("t = 0.000 ms")
    Label(fig[2, 1], time_text, halign=:left, tellwidth=false, fontsize=20)

    println()
    start = time()
    record(fig, filename * ".mp4", 1:length(frames); framerate = framerate) do i
        draw_frame!(i)
        time_text[] = "t = $(round(1000 * times[i], digits=3)) ms"

        i % 10 == 0 && reprint("Frame $i of $(length(frames))")
    end

    println("Plot complete! Saved to \"$filename.mp4\"")
    println("Rendered and encoded in $(round(time() - start, digits=3)) seconds.")
end

# Plots the lift and drag coefficients over time, with their averages over the last part of the run.
# The force is the pressure force on the solid cells.
function plotForces(cache, filename, figure_size)
    lift_coefficient, drag_coefficient, parameters = forceCoefficients(cache)
    times = parameters["dt"] .* (1:length(lift_coefficient))
    mean_lift = settledMean(lift_coefficient)
    mean_drag = settledMean(drag_coefficient)
    println("Over the last $(round(100 * (1 - average_from), digits=1))% of the run:")
    println("  C_L = $(round(mean_lift, digits=3)), C_D = $(round(mean_drag, digits=4)), L/D = $(round(mean_lift / mean_drag, digits=2))")

    fig = Figure(size=figure_size)
    ax = GLMakie.Axis(fig[1, 1], xlabel="t (s)", ylabel="Force coefficient")
    lines!(ax, times, lift_coefficient, color=:royalblue, label="C_L")
    lines!(ax, times, drag_coefficient, color=:crimson, label="C_D")
    hlines!(ax, [mean_lift], color=:royalblue, linestyle=:dash)
    hlines!(ax, [mean_drag], color=:crimson, linestyle=:dash)
    axislegend(ax, position=:rt)
    save(filename * ".png", fig)
    println("Plot complete! Saved to \"$filename.png\"")
end

# Plots the lift coefficient, drag coefficient, and lift to drag ratio of the cached series against the
# angle of attack.
function plotSeries(figure_size=(1500, 450))
    isListed(:forces, plot_outputs) || return
    rows = map(seriesCaches()) do cache
        lift, drag, parameters = forceCoefficients(cache)
        (speed=parameters["speed"], angle=parameters["angle"], reynolds=parameters["reynolds"],
            lift=settledMean(lift), drag=settledMean(drag))
    end

    fig = Figure(size=figure_size)
    ax_lift = GLMakie.Axis(fig[1, 1], xlabel="Angle of attack (°)", ylabel="C_L", title="NACA $airfoil")
    ax_drag = GLMakie.Axis(fig[1, 2], xlabel="Angle of attack (°)", ylabel="C_D")
    ax_ratio = GLMakie.Axis(fig[1, 3], xlabel="Angle of attack (°)", ylabel="C_L / C_D")

    sort!(rows, by=row -> row.angle)
    angle_values = [row.angle for row in rows]
    label = "$(rows[1].speed) m/s (Re = $(round(Int, rows[1].reynolds)))"
    scatterlines!(ax_lift, angle_values, [row.lift for row in rows], label=label)
    scatterlines!(ax_drag, angle_values, [row.drag for row in rows], label=label)
    scatterlines!(ax_ratio, angle_values, [row.lift / row.drag for row in rows], label=label)

    axislegend(ax_lift, position=:lt)
    filename = joinpath(runs_root, airfoil, "series_$(airfoil).png")
    mkpath(dirname(filename))
    save(filename, fig)
    println("Plot complete! Saved to \"$filename\"")
end

# Returns the frame times, the frames of a field, the cell grid, and the ambient pressure of a cached run
function loadFromBinary(cache, field)
    source = frame_source(field)
    times = load(joinpath(cache, "times.jld2"), "times")
    cells = load(joinpath(cache, "cells.jld2"), "cells")
    frames = load(joinpath(cache, "$source.jld2"), "$source")
    ambient = loadParameters(cache)["ambient_pressure"]

    @assert length(frames) == length(times) "The $field frames in the cache are from a different run ($(length(frames)) frames, $(length(times)) times). Simulate again."
    return times, frames, cells, ambient
end

function loadParameters(cache)
    @assert isfile(joinpath(cache, "parameters.jld2")) "No finished run in \"$cache\". Run a simulation first."
    return load(joinpath(cache, "parameters.jld2"))
end

# Color scale: the median, over sampled frames, of the 99th percentile magnitude in the masked cells
function field_scale(frames, mask, magnitude)
    sample = round.(Int, range(1, length(frames), length=min(20, length(frames))))
    return median([quantile(Float32.(magnitude(frames[i])[mask]), 0.99) for i in sample])
end

# The velocity at (x, y), in cell units, interpolated between the block-averaged samples
function frame_velocity(frame, block, x, y)
    nx, ny = size(frame, 1), size(frame, 2)
    gx = clamp((x - 0.5) / block + 0.5, 1, nx)
    gy = clamp((y - 0.5) / block + 0.5, 1, ny)
    i = min(floor(Int, gx), nx - 1)
    j = min(floor(Int, gy), ny - 1)
    sx = gx - i
    sy = gy - j
    blend(k) = (1-sx)*(1-sy)*frame[i,j,k] + sx*(1-sy)*frame[i+1,j,k] + (1-sx)*sy*frame[i,j+1,k] + sx*sy*frame[i+1,j+1,k]
    return Point2f(blend(1), blend(2))
end
