"""
series

This Julia script simulates one NACA 4-digit airfoil at a list of angles of
attack, which are set in sim.jl. The flow comes from the generators.

Each case is saved to its own folder, ./cache/{airfoil}/{case}, and the lift
and drag coefficients are added to ./runs/{airfoil}/series_{airfoil}.csv as
each case finishes.

echotops
12/9/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using JLD2

# ------------------------------ Series ------------------------------ #

"""
Simulates every angle of the series. after_case is called with each case's cache folder once it is saved.
"""
function simulateSeries(; after_case=cache -> nothing)
    directory = joinpath(cache_root, airfoil)
    cases = [(angle, caseName(angle)) for angle in series_angles]

    # The list of cases, so that plotting ignores folders left by earlier series
    mkpath(directory)
    jldsave(joinpath(directory, "series.jld2"); names=[name for (_, name) in cases])

    table = joinpath(runs_root, airfoil, "series_$(airfoil).csv")
    mkpath(dirname(table))
    open(table, "w") do file
        println(file, "speed_m_s,angle_deg,reynolds,C_L,C_D")
    end

    for (number, (angle, name)) in enumerate(cases)
        println("\nAirfoil $airfoil at $angle degrees ($number of $(length(cases)))")
        cache = joinpath(directory, name)
        # Clear the old parameters first, so an interrupted case isn't mistaken for a finished one
        rm(joinpath(cache, "parameters.jld2"), force=true)
        simulateAirfoil(angle, cache, name)

        lift, drag, parameters = forceCoefficients(cache)
        row = (parameters["speed"], angle, parameters["reynolds"], settledMean(lift), settledMean(drag))
        println("  Re = $(round(row[3])), C_L = $(round(row[4], digits=3)), C_D = $(round(row[5], digits=4))")
        open(table, "a") do file
            println(file, join(row, ","))
        end

        after_case(cache)
    end

    println("\nSaved the table to \"$table\"")
end

# The cache folders of the last series of this airfoil that finished simulating
function seriesCaches()
    directory = joinpath(cache_root, airfoil)
    list = joinpath(directory, "series.jld2")
    @assert isfile(list) "No series of $airfoil in the cache. Run runSeries() to make one."
    caches = [joinpath(directory, name) for name in load(list, "names")]
    return filter(cache -> isfile(joinpath(cache, "parameters.jld2")), caches)
end
