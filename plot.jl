"""
plot

This Julia script generates a .mp4 video of the smoke field and a .mp4
video of the pressure field generated using the fluid script.

contraflux
12/9/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using GLMakie
using JLD2
using REPL
using Statistics

# ------------------------------ Parameters ------------------------------ #

const framerate = 30
const pascals_per_psi = 6894.757

# ------------------------------ Plotting ------------------------------ #

function plot(filename, figure_size; field=:smoke)
    println("Loading run from the cache...")
    times, frames, cells, ambient_pressure = loadFromBinary(field)
    x_num, y_num = size(cells)
    println("Loaded from the cache!")

    simulated_per_video_second = framerate * (times[end] - times[begin]) / max(length(times) - 1, 1)
    println("The video plays at $(round(100 * simulated_per_video_second, sigdigits=3))% of real time.")

    fig = Figure(size=figure_size)
    ax = GLMakie.Axis(fig[1, 1], limits=(0.5, x_num+0.5, 0.5, y_num+0.5), aspect=x_num/y_num)
    hidedecorations!(ax)

    println("Plotting simulation...")

    to_psi(frame) = (ambient_pressure .+ Float32.(frame)) ./ pascals_per_psi
    convert_frame = field == :pressure ? to_psi : identity
    frame_obs = Observable(convert_frame(frames[1]))

    if field == :pressure
        # The median of each frame's extremes keeps a brief spike, like the start-up transient, from stretching the scale
        lowest = to_psi(median(minimum.(frames)))
        highest = to_psi(median(maximum.(frames)))

        heatmap!(ax, frame_obs, colormap=:viridis, interpolate=true, colorrange=(lowest, highest))
        Colorbar(fig[1, 2], limits=(lowest, highest), colormap=:viridis, label="Pressure (psi)",
            tickformat=values -> [string(round(value, digits=3)) for value in values])
        obstacle_color = :black
    else
        heatmap!(ax, frame_obs, colormap=:grays, interpolate=true, colorrange=(0, 255))
        obstacle_color = :blue
    end

    obstacles = [cells[i,j] == 0 ? 1.0 : NaN for i in 1:x_num, j in 1:y_num]
    heatmap!(ax, obstacles, colormap=[obstacle_color, obstacle_color], colorrange=(0, 1), nan_color=:transparent, interpolate=false)

    time_text = Observable("t = 0.000 ms")
    Label(fig[2, 1], time_text, halign=:left, tellwidth=false, fontsize=20)

    println()
    terminal = REPL.Terminals.TTYTerminal(string(), stdin, stdout, stderr)
    start = time()
    record(fig, filename * ".mp4", 1:length(frames); framerate = framerate) do i
        frame_obs[] = convert_frame(frames[i])
        time_text[] = "t = $(round(1000 * times[i], digits=3)) ms"

        if (i % 10 == 0)
            text = "Frame $i of $(length(frames))"
            REPL.Terminals.cmove_left(terminal, length(text))
            REPL.Terminals.cmove_line_up(terminal)
            println(text)
        end
    end

    println("Plot complete! Saved to \" " * filename * ".mp4\" ")
    println("Rendered and encoded in $(round(time() - start, digits=3)) seconds.")
end

function loadFromBinary(field)
    times = load("cache/times.jld2", "times")
    cells = load("cache/cells.jld2", "cells")
    if field == :pressure
        frames = load("cache/pressure.jld2", "pressure")
        ambient_pressure = load("cache/pressure.jld2", "ambient_pressure")
    else
        frames = load("cache/smoke.jld2", "smoke")
        ambient_pressure = nothing
    end
    return times, frames, cells, ambient_pressure
end

plot(
    "fluidrun", (1400, 700),
    field=:smoke
)

plot(
    "fluidrun_pressure", (1400, 700),
    field=:pressure
)
