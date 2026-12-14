"""
pressure_solver

This Julia script finds the pressure that makes the velocity field
divergence-free. It solves a sparse system with conjugate gradients,
preconditioned by a multigrid V-cycle, and starts from the previous step's
pressure, extrapolated by a fraction of its last change.

It is included by fluid.jl, with T and the cell flags defined in sim.jl.

For every active cell (fluid, with at least one fluid neighbor):
    (number of fluid neighbors) * pressure - (sum of neighbor pressures) = divergence
with zero pressure outside the open left and right edges and in solid cells.

echotops
12/9/2026
"""

# Arrays are padded by one cell on every side, so cell (i,j) is stored at [i+1, j+1]

struct FineLevel{M,F}
    nx::Int
    ny::Int
    flags::F
    solution::M
    rhs::M
end

# weight_x[i,j] couples cells (i-1,j) and (i,j), weight_y[i,j] couples (i,j-1) and (i,j)
struct CoarseLevel{M,W}
    nx::Int
    ny::Int
    weight_x::W
    weight_y::W
    diagonal::W
    inverse_diagonal::W
    solution::M
    rhs::M
end

struct PressureSolver{M}
    levels::Vector{Any}
    pressure::M
    divergence::M
    direction::M
    matrix_direction::M
    column_sums::Vector{Float64}
    previous::M
end

"""
Internal. Runs f(j) for each row, threaded when threaded is true.
"""
function for_rows(f, rows, threaded)
    if threaded
        Threads.@threads :static for j in 1:rows
            f(j)
        end
    else
        for j in 1:rows
            f(j)
        end
    end
end

# Coarse levels smaller than this are faster to sweep on one thread
is_large(level) = level.nx * level.ny > 40_000

"""
Internal. Returns the number of fluid neighbors of a cell and whether it is active, meaning
fluid with at least one fluid neighbor.
"""
@inline function active_cell(f)
    fluid_neighbors = count_ones(f & ANY_NEIGHBOR_FLUID)
    return fluid_neighbors, (f & IS_FLUID != 0) & (fluid_neighbors != 0)
end

function fine_weights(flags)
    nx, ny = size(flags)
    weight_x = zeros(T, nx + 1, ny)
    weight_y = zeros(T, nx, ny + 1)
    diagonal = zeros(T, nx, ny)
    for j in 1:ny, i in 1:nx
        f = flags[i,j]
        fluid_neighbors, active = active_cell(f)
        diagonal[i,j] = active ? T(fluid_neighbors) : zero(T)
        if active
            i > 1 && (flags[i-1,j] & IS_FLUID != 0) && (weight_x[i,j] = one(T))
            j > 1 && (flags[i,j-1] & IS_FLUID != 0) && (weight_y[i,j] = one(T))
        end
    end
    return weight_x, weight_y, diagonal
end

"""
Internal. Merges each 2x2 group of cells into one coarse cell.
"""
function coarsen(weight_x, weight_y, diagonal)
    nx, ny = size(diagonal)
    coarse_nx = cld(nx, 2)
    coarse_ny = cld(ny, 2)
    coarse_weight_x = zeros(T, coarse_nx + 1, coarse_ny)
    coarse_weight_y = zeros(T, coarse_nx, coarse_ny + 1)
    coarse_diagonal = zeros(T, coarse_nx, coarse_ny)
    for J in 1:coarse_ny, I in 1:coarse_nx
        i1 = 2I - 1
        i2 = min(2I, nx)
        j1 = 2J - 1
        j2 = min(2J, ny)

        total = zero(T)
        for j in j1:j2, i in i1:i2
            total += diagonal[i,j]
        end
        # Couplings inside the group appear twice in the diagonal and don't reach other groups
        internal = zero(T)
        if i2 > i1
            for j in j1:j2
                internal += weight_x[i2,j]
            end
        end
        if j2 > j1
            for i in i1:i2
                internal += weight_y[i,j2]
            end
        end
        coarse_diagonal[I,J] = total - 2 * internal

        if I > 1
            for j in j1:j2
                coarse_weight_x[I,J] += weight_x[i1,j]
            end
        end
        if J > 1
            for i in i1:i2
                coarse_weight_y[I,J] += weight_y[i,j1]
            end
        end
    end
    return coarse_weight_x, coarse_weight_y, coarse_diagonal
end

"""
Builds a multigrid pressure solver for the cell flags, coarsening until a level has at most smallest_level cells.
"""
function PressureSolver(flags; smallest_level=64)
    nx, ny = size(flags)
    padded(nx, ny) = zeros(T, nx + 2, ny + 2)

    levels = Any[FineLevel(nx, ny, flags, padded(nx, ny), padded(nx, ny))]

    weight_x, weight_y, diagonal = fine_weights(flags)
    while length(diagonal) > smallest_level && min(size(diagonal)...) >= 4
        weight_x, weight_y, diagonal = coarsen(weight_x, weight_y, diagonal)
        coarse_nx, coarse_ny = size(diagonal)
        inverse_diagonal = [d > 0 ? one(T) / d : zero(T) for d in diagonal]
        push!(levels, CoarseLevel(coarse_nx, coarse_ny, weight_x, weight_y, diagonal, inverse_diagonal,
            padded(coarse_nx, coarse_ny), padded(coarse_nx, coarse_ny)))
    end

    return PressureSolver(levels, padded(nx, ny), padded(nx, ny), padded(nx, ny), padded(nx, ny), zeros(Float64, ny), padded(nx, ny))
end

"""
Internal. One red-black Gauss-Seidel sweep over the cells of one color.
"""
function smooth!(level::FineLevel, color)
    solution = level.solution
    rhs = level.rhs
    flags = level.flags
    nx = level.nx
    for_rows(level.ny, true) do j
        start = (j % 2 == color) ? 2 : 1
        @inbounds for i in start:2:nx
            fluid_neighbors, active = active_cell(flags[i,j])
            neighbors = solution[i,j+1] + solution[i+2,j+1] + solution[i+1,j] + solution[i+1,j+2]
            solution[i+1,j+1] = ifelse(active, (rhs[i+1,j+1] + neighbors) * RECIPROCAL[fluid_neighbors + 1], zero(T))
        end
    end
end

function smooth!(level::CoarseLevel, color)
    solution = level.solution
    rhs = level.rhs
    weight_x = level.weight_x
    weight_y = level.weight_y
    inverse_diagonal = level.inverse_diagonal
    nx = level.nx
    for_rows(level.ny, is_large(level)) do j
        start = (j % 2 == color) ? 2 : 1
        @inbounds for i in start:2:nx
            neighbors = weight_x[i,j] * solution[i,j+1] + weight_x[i+1,j] * solution[i+2,j+1] +
                        weight_y[i,j] * solution[i+1,j] + weight_y[i,j+1] * solution[i+1,j+2]
            solution[i+1,j+1] = (rhs[i+1,j+1] + neighbors) * inverse_diagonal[i,j]
        end
    end
end

"""
Internal. Same as smooth! for the first sweep of a cycle, which starts from a zero guess and so skips reading the solution.
"""
function smooth_from_zero!(level::FineLevel, color)
    solution = level.solution
    rhs = level.rhs
    flags = level.flags
    nx = level.nx
    for_rows(level.ny, true) do j
        start = (j % 2 == color) ? 2 : 1
        @inbounds for i in start:2:nx
            fluid_neighbors, active = active_cell(flags[i,j])
            solution[i+1,j+1] = ifelse(active, rhs[i+1,j+1] * RECIPROCAL[fluid_neighbors + 1], zero(T))
        end
    end
end

function smooth_from_zero!(level::CoarseLevel, color)
    solution = level.solution
    rhs = level.rhs
    inverse_diagonal = level.inverse_diagonal
    nx = level.nx
    for_rows(level.ny, is_large(level)) do j
        start = (j % 2 == color) ? 2 : 1
        @inbounds for i in start:2:nx
            solution[i+1,j+1] = rhs[i+1,j+1] * inverse_diagonal[i,j]
        end
    end
end

"""
Internal. Same as smooth! but also adds the coarse correction to the neighbors it reads. The updated cells
don't depend on their own old values, so the correction never has to be written to them.
"""
function smooth_corrected!(level::FineLevel, coarse, scale, color)
    solution = level.solution
    rhs = level.rhs
    flags = level.flags
    coarse_solution = coarse.solution
    nx, ny = level.nx, level.ny
    for_rows(ny, true) do j
        start = (j % 2 == color) ? 2 : 1
        @inbounds for i in start:2:nx
            f = flags[i,j]
            fluid_neighbors, active = active_cell(f)
            left = ifelse((f & LEFT_FLUID != 0) & (i > 1), solution[i,j+1] + scale * coarse_solution[(i >> 1) + 1, ((j + 1) >> 1) + 1], zero(T))
            right = ifelse((f & RIGHT_FLUID != 0) & (i < nx), solution[i+2,j+1] + scale * coarse_solution[((i + 2) >> 1) + 1, ((j + 1) >> 1) + 1], zero(T))
            top = ifelse((f & TOP_FLUID != 0) & (j > 1), solution[i+1,j] + scale * coarse_solution[((i + 1) >> 1) + 1, (j >> 1) + 1], zero(T))
            bottom = ifelse((f & BOTTOM_FLUID != 0) & (j < ny), solution[i+1,j+2] + scale * coarse_solution[((i + 1) >> 1) + 1, ((j + 2) >> 1) + 1], zero(T))
            solution[i+1,j+1] = ifelse(active, (rhs[i+1,j+1] + (left + right + top + bottom)) * RECIPROCAL[fluid_neighbors + 1], zero(T))
        end
    end
end

function smooth_corrected!(level::CoarseLevel, coarse, scale, color)
    solution = level.solution
    rhs = level.rhs
    weight_x = level.weight_x
    weight_y = level.weight_y
    inverse_diagonal = level.inverse_diagonal
    coarse_solution = coarse.solution
    nx = level.nx
    for_rows(level.ny, is_large(level)) do j
        start = (j % 2 == color) ? 2 : 1
        @inbounds for i in start:2:nx
            left = solution[i,j+1] + scale * coarse_solution[(i >> 1) + 1, ((j + 1) >> 1) + 1]
            right = solution[i+2,j+1] + scale * coarse_solution[((i + 2) >> 1) + 1, ((j + 1) >> 1) + 1]
            top = solution[i+1,j] + scale * coarse_solution[((i + 1) >> 1) + 1, (j >> 1) + 1]
            bottom = solution[i+1,j+2] + scale * coarse_solution[((i + 1) >> 1) + 1, ((j + 2) >> 1) + 1]
            neighbors = weight_x[i,j] * left + weight_x[i+1,j] * right + weight_y[i,j] * top + weight_y[i,j+1] * bottom
            solution[i+1,j+1] = (rhs[i+1,j+1] + neighbors) * inverse_diagonal[i,j]
        end
    end
end

"""
Internal. Returns rhs - A * solution for one cell.
"""
@inline function cell_residual(level::FineLevel, i, j)
    fluid_neighbors, active = active_cell(level.flags[i,j])
    solution = level.solution
    neighbors = solution[i,j+1] + solution[i+2,j+1] + solution[i+1,j] + solution[i+1,j+2]
    return ifelse(active, level.rhs[i+1,j+1] - (T(fluid_neighbors) * solution[i+1,j+1] - neighbors), zero(T))
end

@inline function cell_residual(level::CoarseLevel, i, j)
    solution = level.solution
    neighbors = level.weight_x[i,j] * solution[i,j+1] + level.weight_x[i+1,j] * solution[i+2,j+1] +
                level.weight_y[i,j] * solution[i+1,j] + level.weight_y[i,j+1] * solution[i+1,j+2]
    return level.rhs[i+1,j+1] - (level.diagonal[i,j] * solution[i+1,j+1] - neighbors)
end

"""
Internal. Sets the coarse right-hand side to the residual summed over each 2x2 group of cells.
"""
function residual_restrict!(coarse::CoarseLevel, level)
    fine_nx, fine_ny = level.nx, level.ny
    coarse_rhs = coarse.rhs
    for_rows(coarse.ny, is_large(coarse)) do J
        j1 = 2J - 1
        j2 = min(2J, fine_ny)
        @inbounds for I in 1:coarse.nx
            i1 = 2I - 1
            i2 = min(2I, fine_nx)
            total = cell_residual(level, i1, j1)
            i2 > i1 && (total += cell_residual(level, i2, j1))
            if j2 > j1
                total += cell_residual(level, i1, j2)
                i2 > i1 && (total += cell_residual(level, i2, j2))
            end
            coarse_rhs[I+1,J+1] = total
        end
    end
end

"""
Internal. Approximately solves A * solution = rhs from a zero start, writing every cell of the solution.

The smoothing sweeps are mirrored before and after the coarse step, which keeps the cycle symmetric
as a conjugate gradient preconditioner needs. A coarse correction scaled by about 2 makes up for
2x2 grouping underestimating it.
"""
function v_cycle!(levels, k, pre_sweeps, post_sweeps, coarse_scale)
    level = levels[k]
    if k == length(levels)
        fill!(level.solution, zero(T))
        for _ in 1:20
            smooth!(level, 0)
            smooth!(level, 1)
            smooth!(level, 1)
            smooth!(level, 0)
        end
        return
    end

    smooth_from_zero!(level, 0)
    smooth!(level, 1)
    for _ in 2:pre_sweeps
        smooth!(level, 0)
        smooth!(level, 1)
    end

    coarse = levels[k+1]
    residual_restrict!(coarse, level)
    v_cycle!(levels, k + 1, pre_sweeps, post_sweeps, coarse_scale)

    smooth_corrected!(level, coarse, coarse_scale, 1)
    smooth!(level, 0)
    for _ in 2:post_sweeps
        smooth!(level, 1)
        smooth!(level, 0)
    end
end

function inner_product(solver::PressureSolver, a, b)
    nx, ny = solver.levels[1].nx, solver.levels[1].ny
    column_sums = solver.column_sums
    for_rows(ny, true) do j
        total = 0.0
        @inbounds for i in 1:nx
            total += Float64(a[i+1,j+1]) * Float64(b[i+1,j+1])
        end
        column_sums[j] = total
    end
    return sum(column_sums)
end

"""
Internal. Returns (A * x) for cell (i, j) of the finest level, which is zero for inactive cells.
"""
@inline function matrix_row(flags, x, i, j)
    fluid_neighbors, active = active_cell(flags[i,j])
    @inbounds neighbors = x[i,j+1] + x[i+2,j+1] + x[i+1,j] + x[i+1,j+2]
    @inbounds return ifelse(active, T(fluid_neighbors) * x[i+1,j+1] - neighbors, zero(T))
end

"""
Internal. Sets out = A * direction and returns direction . out.
"""
function apply_matrix_dot!(solver::PressureSolver, out, direction)
    level = solver.levels[1]
    flags = level.flags
    nx = level.nx
    column_sums = solver.column_sums
    for_rows(level.ny, true) do j
        total = 0.0
        @inbounds for i in 1:nx
            value = matrix_row(flags, direction, i, j)
            out[i+1,j+1] = value
            total += Float64(direction[i+1,j+1]) * Float64(value)
        end
        column_sums[j] = total
    end
    return sum(column_sums)
end

"""
Internal. Sets residual = divergence - A * pressure and returns residual . residual.
"""
function initial_residual!(solver::PressureSolver, residual)
    level = solver.levels[1]
    flags = level.flags
    pressure = solver.pressure
    divergence = solver.divergence
    nx = level.nx
    column_sums = solver.column_sums
    for_rows(level.ny, true) do j
        total = 0.0
        @inbounds for i in 1:nx
            r = divergence[i+1,j+1] - matrix_row(flags, pressure, i, j)
            residual[i+1,j+1] = r
            total += Float64(r) * Float64(r)
        end
        column_sums[j] = total
    end
    return sum(column_sums)
end

"""
Internal. Sets pressure += step * direction and residual -= step * A * direction, and returns residual . residual.
"""
function update_pressure!(solver::PressureSolver, residual, step)
    level = solver.levels[1]
    nx = level.nx
    pressure = solver.pressure
    direction = solver.direction
    matrix_direction = solver.matrix_direction
    column_sums = solver.column_sums
    for_rows(level.ny, true) do j
        total = 0.0
        @inbounds for i in 1:nx
            pressure[i+1,j+1] += step * direction[i+1,j+1]
            r = residual[i+1,j+1] - step * matrix_direction[i+1,j+1]
            residual[i+1,j+1] = r
            total += Float64(r) * Float64(r)
        end
        column_sums[j] = total
    end
    return sum(column_sums)
end

"""
Internal. Improves solver.pressure until the residual is below tolerance times the norm of the divergence,
and returns the number of iterations used.

Solves, for every active cell, (number of fluid neighbors) * pressure - (sum of neighbor pressures) = divergence,
with zero pressure in solid cells and outside the open left and right edges. Uses conjugate gradients
preconditioned by a multigrid V-cycle, starting from the previous pressure.
"""
function solve!(solver::PressureSolver, tolerance, max_iterations; pre_sweeps=2, post_sweeps=2, coarse_scale=T(2))
    level = solver.levels[1]
    nx, ny = level.nx, level.ny
    pressure = solver.pressure
    divergence = solver.divergence
    direction = solver.direction
    matrix_direction = solver.matrix_direction
    residual = level.rhs # The preconditioner reads the residual from here...
    preconditioned = level.solution # ...and leaves its result here

    divergence_norm = sqrt(inner_product(solver, divergence, divergence))
    divergence_norm == 0 && return 0

    sqrt(initial_residual!(solver, residual)) <= tolerance * divergence_norm && return 0

    v_cycle!(solver.levels, 1, pre_sweeps, post_sweeps, coarse_scale)
    copyto!(direction, preconditioned)
    residual_dot = inner_product(solver, residual, preconditioned)

    iterations = 0
    while iterations < max_iterations
        iterations += 1
        curvature = apply_matrix_dot!(solver, matrix_direction, direction)
        (curvature > 0 && isfinite(curvature)) || error("Pressure solve broke down (curvature = $curvature)")
        step = T(residual_dot / curvature)
        sqrt(update_pressure!(solver, residual, step)) <= tolerance * divergence_norm && break

        v_cycle!(solver.levels, 1, pre_sweeps, post_sweeps, coarse_scale)
        new_residual_dot = inner_product(solver, residual, preconditioned)
        mix = T(new_residual_dot / residual_dot)
        residual_dot = new_residual_dot
        for_rows(ny, true) do j
            @inbounds for i in 1:nx
                direction[i+1,j+1] = preconditioned[i+1,j+1] + mix * direction[i+1,j+1]
            end
        end
    end
    return iterations
end

"""
Internal. Sets the divergence of the velocity field, ignoring faces that border solid cells or walls.
"""
function compute_divergence!(solver::PressureSolver, vel_x, vel_y)
    level = solver.levels[1]
    flags = level.flags
    divergence = solver.divergence
    nx = level.nx
    for_rows(level.ny, true) do j
        @inbounds for i in 1:nx
            f = flags[i,j]
            _, active = active_cell(f)
            left = ifelse(f & LEFT_FLUID != 0, vel_x[i,j], zero(T))
            right = ifelse(f & RIGHT_FLUID != 0, vel_x[i+1,j], zero(T))
            top = ifelse(f & TOP_FLUID != 0, vel_y[i,j], zero(T))
            bottom = ifelse(f & BOTTOM_FLUID != 0, vel_y[i,j+1], zero(T))
            divergence[i+1,j+1] = ifelse(active, right - left + bottom - top, zero(T))
        end
    end
end

"""
Internal. Corrects the velocities with the pressure gradient and zeroes faces that border solids and walls.
"""
function apply_pressure_gradient!(solver::PressureSolver, vel_x, vel_y)
    level = solver.levels[1]
    flags = level.flags
    pressure = solver.pressure
    nx, ny = level.nx, level.ny
    for_rows(ny, true) do j
        @inbounds begin
            for i in 1:nx
                f = flags[i,j]
                face_open = (f & IS_FLUID != 0) & (f & LEFT_FLUID != 0)
                vel_x[i,j] = ifelse(face_open, vel_x[i,j] + pressure[i+1,j+1] - pressure[i,j+1], zero(T))
            end
            right_edge_open = flags[nx,j] & IS_FLUID != 0
            vel_x[nx+1,j] = ifelse(right_edge_open, vel_x[nx+1,j] + pressure[nx+2,j+1] - pressure[nx+1,j+1], zero(T))
        end
    end
    for_rows(ny, true) do j
        @inbounds for i in 1:nx
            f = flags[i,j]
            face_open = (f & IS_FLUID != 0) & (f & TOP_FLUID != 0)
            vel_y[i,j] = ifelse(face_open, vel_y[i,j] + pressure[i+1,j+1] - pressure[i+1,j], zero(T))
        end
    end
    for i in 1:nx
        vel_y[i,ny+1] = zero(T)
    end
end

"""
Internal. Sets the first guess for the next solve to the last pressure plus a fraction of its change since the one before.
"""
function extrapolate_pressure!(solver::PressureSolver, fraction)
    level = solver.levels[1]
    pressure = solver.pressure
    previous = solver.previous
    nx = level.nx
    for_rows(level.ny, true) do j
        @inbounds for i in 1:nx
            p = pressure[i+1,j+1]
            pressure[i+1,j+1] = p + fraction * (p - previous[i+1,j+1])
            previous[i+1,j+1] = p
        end
    end
end

"""
Makes the velocity field divergence-free and returns the number of solver iterations.
"""
function project_velocity!(solver::PressureSolver, vel_x, vel_y, tolerance, max_iterations, extrapolation)
    compute_divergence!(solver, vel_x, vel_y)
    extrapolate_pressure!(solver, extrapolation)
    iterations = solve!(solver, tolerance, max_iterations)
    apply_pressure_gradient!(solver, vel_x, vel_y)
    return iterations
end
