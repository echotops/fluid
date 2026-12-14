"""
sim

This Julia script holds every setting of the simulation, and runs it. The
settings are at the top, and the pipeline to run is chosen at the bottom.

    runSimulation(angle)                 one airfoil, cached in ./cache
    runSimulation(image)                 a custom image from ./imgs, cached in ./cache
    runSeries()                          the series, cached in ./cache/{airfoil}/{case}
    runPlot()                            plots what is in either cache
    runSimulationAndPlot(...)            either simulation, then its plots
    runSeriesAndPlot()                   the series, plotting each case as it finishes

The scripts in ./sim only define functions, and are run through this one.

echotops
12/9/2026
"""

# ------------------------------ Airfoil ------------------------------ #

# Sizing for airfoils, both single runs and series
const airfoil = "2412" # NACA 4-digit code
const chord_length = 1.5 # Chord length (m)
const resolution = 300 # Cells per chord. Cost grows with about its cube
const domain = (5, 2.5) # Domain width and height (chords)

# ------------------------------ Custom image ------------------------------ #

# Sizing for image runs, where dark pixels are solid
const image_width = 1.2 # Width the image covers (m)
const image_cells = 1200 # Cells across the image

# ------------------------------ Run ------------------------------ #

const duration = 1 # Simulated time (s)
const playback_speed = 0.125 # Video speed relative to real time. Applied when simulating
# What is cached. The forces always are
const outputs = (:smoke, :pressure, :vorticity, :streamlines)
const average_from = 0.5 # Fraction of each run skipped before averaging the forces

# ------------------------------ Generators ------------------------------ #

# Rectangles, with x and y as fractions of the domain from the lower left

# velocity is (x, y) in m/s. The first is the main flow, used for the force coefficients
const velocity_generators = [
    (x=(1/30, 1/15), y=(0, 1), velocity=(10.0, 0.0)),
]

# smoke is from 0 to 1
const smoke_generators = [
    (x=(1/30, 1/15), y=(0, 1), smoke=0.5),
]

# ------------------------------ Series ------------------------------ #

const series_angles = [0, 5, 10, 15] # Angles of attack (degrees)

# ------------------------------ Plot ------------------------------ #

const plot_source = :single # :single or :series
const plot_angles = nothing # Series angles to draw, like [5, 10], or nothing for all and the summary
# What is drawn: :smoke, :pressure, :vorticity, :streamlines, :vectors, :forces
const plot_outputs = (:smoke, :pressure, :vorticity, :streamlines, :vectors, :forces)
# Passed to streamplot!
const streamline_settings = (gridsize=(240, 120), stepsize=2.0, maxsteps=1500, arrow_size=0, linewidth=1.5)
# columns is arrows across the domain, sizes are in pixels, and normalize makes arrows equal length
const vector_settings = (columns=120, shaftwidth=1.5, tipwidth=7, tiplength=7, normalize=true)
# Any Makie colormap, or Reverse(...) of one
const colormaps = (smoke=:grays, pressure=:viridis, vorticity=:balance, streamlines=:deep, vectors=:deep)

# ------------------------------ Rarely changed ------------------------------ #

const T = Float32 # Floating point precision of the simulation (Float32 or Float64)

# Physical parameters (SI, air at ~20 C)
const kinematic_viscosity = 1.5e-5 # (m²/s)
const air_density = T(1.25) # (kg/m³)
const ambient_pressure = 101325.0 # (Pa)

# Numerics
const courant_number = 0.5 # Cells the inlet flow advances per step, which sets the time step
const pressure_tolerance = 1e-3 # Smaller is more accurate and slower
const max_solver_iterations = 100
const pressure_extrapolation = 0.5 # Fraction of the last pressure change added to the first guess
const smoke_maccormack = false # Sharper smoke, but slower
# Images
const airfoil_points = 200 # Points along each surface of the airfoil image

# Plotting
const framerate = 30
const velocity_block = 4 # Cells per side of the blocks the cached velocity is averaged over
const pascals_per_psi = 6894.757

# Folders
const image_root = joinpath(@__DIR__, "imgs")
const cache_root = joinpath(@__DIR__, "cache")
const runs_root = joinpath(@__DIR__, "runs")

# One byte per cell of which it and its four neighbors are fluid
const IS_FLUID = 0x01
const LEFT_FLUID = 0x02
const RIGHT_FLUID = 0x04
const TOP_FLUID = 0x08
const BOTTOM_FLUID = 0x10
const ANY_NEIGHBOR_FLUID = LEFT_FLUID | RIGHT_FLUID | TOP_FLUID | BOTTOM_FLUID

# 1 / (number of fluid neighbors), indexed by that number + 1
const RECIPROCAL = (zero(T), one(T), one(T) / 2, one(T) / 3, one(T) / 4)

# ------------------------------ Dependencies ------------------------------ #

using FileIO
using JLD2
using REPL
using Statistics

include("sim/generate_cells.jl")
include("sim/naca.jl")
include("sim/fluid.jl")
include("sim/series.jl")
include("sim/plot.jl")

# ------------------------------ Helpers ------------------------------ #

# Whether a name is in a setting, which may be a list or a lone symbol like (:smoke)
isListed(name, list) = list isa Symbol ? name == list : name in list

# Stops on a misspelled name
function check_names(setting, list, known)
    for name in (list isa Symbol ? (list,) : list)
        name in known || error("Unknown name :$name in $setting. The names are $(join(repr.(known), ", "))")
    end
end

for g in [velocity_generators; smoke_generators]
    all(span -> 0 <= span[1] <= span[2] <= 1, (g.x, g.y)) || error("Generator x and y must be (start, end) fractions from 0 to 1, got $g")
end
(!isempty(velocity_generators) && hypot(velocity_generators[1].velocity...) > 0) ||
    error("The first velocity generator is the main flow, so there must be one and it must be moving")
check_names("outputs", outputs, (:smoke, :pressure, :vorticity, :streamlines, :vectors))
check_names("plot_outputs", plot_outputs, (:smoke, :pressure, :vorticity, :streamlines, :vectors, :forces))

# A number without a trailing .0, for file names
shortNumber(x) = x == round(x) ? Int(round(x)) : x

# Replaces the last printed line, for progress counters
function reprint(text)
    terminal = REPL.Terminals.TTYTerminal(string(), stdin, stdout, stderr)
    REPL.Terminals.cmove_left(terminal, length(text))
    REPL.Terminals.cmove_line_up(terminal)
    println(text)
end

# Simulates an airfoil of the settings into a cache folder
function simulateAirfoil(angle, cache, name)
    x_num, y_num = round.(Int, domain .* resolution) # Whole cells, since domain can be fractional
    image = naca(airfoil, x_num, y_num, angle, resolution; directory=cache)
    cells = image_to_cells(image, x_num, y_num, T)
    simulate(cells; cell_size=chord_length / resolution, chord=resolution,
        cache=cache, name=name, folder=airfoil, angle=angle)
end

# The name of a case, like 2412_5
caseName(angle) = "$(airfoil)_$(shortNumber(angle))"

"""
Returns the lift and drag coefficients of the cached run in a folder, at every step, along with its parameters.
"""
function forceCoefficients(cache)
    parameters = loadParameters(cache)
    forces = load(joinpath(cache, "forces.jld2"))
    reference = parameters["dynamic_pressure"] * parameters["chord"] * parameters["cell_size"]
    return forces["lift"] ./ reference, forces["drag"] ./ reference, parameters
end

# The mean of a force history after the start-up
settledMean(values) = mean(values[max(1, round(Int, average_from * length(values))):end])

# ------------------------------ Pipelines ------------------------------ #

"""
Simulates an airfoil of the settings at an angle of attack (degrees), and saves it to ./cache.
"""
runSimulation(angle::Real) = simulateAirfoil(angle, cache_root, caseName(angle))

"""
Simulates a custom image, named as in ./imgs or given by path, and saves it to ./cache.
"""
function runSimulation(image::AbstractString)
    path = joinpath(image_root, image)
    height, width = size(FileIO.load(path))
    cells = image_to_cells(path, image_cells, round(Int, image_cells * height / width), T)
    chord = measure_length(cells)
    @assert chord > 0 "No solid cells in \"$path\""

    name = splitext(basename(path))[1]
    simulate(cells; cell_size=image_width / image_cells, chord=chord,
        cache=cache_root, name=name, folder=name, angle=nothing)
end

"""
Simulates every case of the series and saves each to its own folder in ./cache/{airfoil}.
"""
runSeries() = simulateSeries()

"""
Plots what is already cached, as chosen by plot_source and plot_angles.
"""
function runPlot()
    if plot_source == :single
        plotRun(cache_root)
    else
        @assert plot_source == :series "plot_source must be :single or :series"
        for cache in seriesCaches()
            (isnothing(plot_angles) || loadParameters(cache)["angle"] in plot_angles) && plotRun(cache)
        end
        isnothing(plot_angles) && plotSeries()
    end
end

"""
Simulates an airfoil angle or a custom image, as runSimulation does, then plots it.
"""
function runSimulationAndPlot(angle_or_image)
    runSimulation(angle_or_image)
    plotRun(cache_root)
end

"""
Runs the series, plotting each case as soon as it is simulated, then plots the summary.
"""
function runSeriesAndPlot()
    simulateSeries(after_case=plotRun)
    plotSeries()
end

# ------------------------------ Main ------------------------------ #

# Uncomment one
# runSimulationAndPlot(5) # Airfoil at 5º AoA
# runSimulationAndPlot("cow.png") # Custom image
# runSimulation("perppeep.png")
# runSeries()
runPlot()
# runSeriesAndPlot()
