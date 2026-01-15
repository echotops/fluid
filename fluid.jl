"""
fluid

This Julia script simulates fluid flow in a box given
a grid of cells

The initiall cell configuration can be edited manually,
or generated using an image

contraflux
1/15/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using GLMakie
using REPL

include("generate_cells.jl")

# ------------------------------ Parameters ------------------------------ #

const x_num = 500 # x cell count (pixel width of image)
const y_num = 250 # y cell count (pixel height of image)
const dt = 0.01 # Time step
const steps = 500 # Number of steps
cells = image_to_cells("./imgs/f1.png", x_num, y_num)
smoke = zeros(x_num, y_num)
pressure = zeros(x_num, y_num)

h_vel = rand(x_num+1, y_num)
v_vel = rand(x_num, y_num+1)
h_new = similar(h_vel)
v_new = similar(v_vel)
smoke_new = similar(smoke)
ρ = 1

fig = Figure()
ax = GLMakie.Axis(fig[1, 1], limits=(0.5, x_num+0.5, 0.5, y_num+0.5), aspect=x_num/y_num)

# ------------------------------ Generator ------------------------------ #

function generator(h_vel, v_vel, smoke)
    for i in 1:50, j in 100:150
        h_vel[i, j] = 250
        v_vel[i, j] = 0
        smoke[i, j] = 0.5
    end
    return h_vel, v_vel, smoke
end

# ------------------------------ Simulation ------------------------------ #

function blerp(arr, x, y, nx, ny)
    x = clamp(x, 1.0, nx-1.0)
    y = clamp(y, 1.0, ny-1.0)

    x0 = floor(Int, x)
    y0 = floor(Int, y)
    sx = x - x0
    sy = y - y0
    return (1-sx)*(1-sy)*arr[x0,y0] + sx*(1-sy)*arr[x0+1,y0] + (1-sx)*sy*arr[x0,y0+1] + sx*sy*arr[x0+1,y0+1]
end

function advect_velocity(h_new, v_new, h_vel, v_vel, dt)
    # Advect horizontal velocities
    nx = size(h_vel,1)
    ny = size(h_vel,2)
    for j in 2:size(h_vel,2)-1
        for i in 2:size(h_vel,1)-1
            x = i - 0.5
            y = j
            @inbounds @fastmath begin
                u = h_vel[i,j]
                v = blerp(v_vel, x, y, nx, ny)
            end
            x_dep = x - dt * u
            y_dep = y - dt * v
            h_new[i,j] = blerp(h_vel, x_dep, y_dep, nx, ny)
        end
    end

    # Advect vertical velocities
    nx = size(v_vel,1)
    ny = size(v_vel,2)
    for j in 2:size(v_vel,2)-1
        for i in 2:size(v_vel,1)-1
            x = i
            y = j - 0.5
            @inbounds @fastmath begin
                u = blerp(h_vel, x, y, nx, ny)
                v = v_vel[i,j]
            end
            x_dep = x - dt * u
            y_dep = y - dt * v
            v_new[i,j] = blerp(v_vel, x_dep, y_dep, nx, ny)
        end
    end

    # Boundary conditions
    # Prohibit flow through walls
    for j in 1:size(h_vel,2)
        h_new[1,j] = 0
        h_new[end,j] = 0
    end
    for i in 1:size(v_vel,1)
        v_new[i,1] = 0
        v_new[i,end] = 0
    end
    # Free-slip
    for j in 1:size(v_vel,2)
        v_new[1,j] = v_new[2,j]
        v_new[end,j] = v_new[end-1,j]
    end
    for i in 1:size(h_vel,1)
        h_new[i,1] = h_new[i,2]
        h_new[i,end] = h_new[i,end-1]
    end
end

function advect_smoke(smoke_new, smoke, h_vel, v_vel, dt)
    nx, ny = size(smoke)

    hx = size(h_vel,1)
    hy = size(h_vel,2)
    vx = size(v_vel,1)
    vy = size(v_vel,2)
    for j in 1:ny
        for i in 1:nx
            x = i
            y = j
            @inbounds @fastmath begin
                u = blerp(h_vel, x, y, hx, hy)
                v = blerp(v_vel, x, y, vx, vy)
            end
            x_prev = x - dt * u
            y_prev = y - dt * v
            smoke_new[i,j] = blerp(smoke, x_prev, y_prev, nx, ny)
        end
    end
    # Prohibit smoke from being in solid cells
    for i in 1:nx, j in 1:ny
        if cells[i,j] == 0
            smoke_new[i,j] = 0
        end
    end
end

function relax(h_vel, v_vel, iters)
    for _ in 1:iters
        for j in 1:y_num
            for i in 1:x_num
                cell_l = i > 1 ? cells[i-1,j] : 0
                cell_r = i < x_num ? cells[i+1,j] : 0
                cell_t = j > 1 ? cells[i,j-1] : 0
                cell_b = j < y_num ? cells[i,j+1] : 0
                s = cell_t + cell_b + cell_l + cell_r
                d = h_vel[i+1, j] - h_vel[i, j] + v_vel[i, j+1] - v_vel[i, j]
                d *= 1.9
                if s != 0
                    pressure[i,j] += d * ρ/(s * dt)
                end
                # Correct velocities bordering solid cells
                if (cells[i, j] == 0 || cell_l == 0 || s == 0)
                    h_vel[i, j] = 0
                else
                    h_vel[i, j] += d * cell_l / s
                end
                if (cells[i, j] == 0 || cell_r == 0 || s == 0)
                    h_vel[i+1, j] = 0
                else
                    h_vel[i+1, j] -= d * cell_r / s
                end
                if (cells[i, j] == 0 || cell_t == 0 || s == 0)
                    v_vel[i, j] = 0
                else
                    v_vel[i, j] += d * cell_t / s
                end
                if (cells[i, j] == 0 || cell_b == 0 || s == 0)
                    v_vel[i, j+1] = 0
                else
                    v_vel[i, j+1] -= d * cell_b / s
                end
            end
        end
    end
end

function simulate()
    pts = [Point2f(i, j) for i in 1:x_num, j in 1:y_num]
    vecs = [Vec2f(0) for _ in 1:x_num, _ in 1:y_num]

    vecs_obs = Observable(vec(vecs))
    smoke_obs = Observable(smoke)
    pressure_obs = Observable(pressure)

    hm = heatmap!(ax, smoke_obs, colormap=:grays, interpolate=true, colorrange=[0,1])
    # hm2 = heatmap!(ax, pressure_obs, colormap=:blues, interpolate=true)
    # ar = arrows!(ax, vec(pts), vecs_obs, lengthscale=0.7, arrowsize=4, normalize=true, color=:black)

    for i in 1:x_num, j in 1:y_num
        if cells[i,j] == 0
            poly!(ax, Rect(i-0.5,j-0.5, 1, 1), color=:blue)
        end
    end

    display(fig)

    terminal = REPL.Terminals.TTYTerminal(string(), stdin, stdout, stderr)

    record(fig, "fluidrun.mp4", 1:steps; framerate = 30) do t
        if t % 10 == 0
            text = "Progress: $(round(100*t/steps, digits=3))%"
            REPL.Terminals.cmove_left(terminal, length(text))
            REPL.Terminals.cmove_line_up(terminal)
            println(text)
        end
        global h_vel, v_vel, smoke, h_new, v_new, smoke_new
        h_vel, v_vel, smoke = generator(h_vel, v_vel, smoke)

        advect_velocity(h_new, v_new, h_vel, v_vel, dt)
        advect_smoke(smoke_new, smoke, h_new, v_new, dt)
        relax(h_new, v_new, 10)

        h_vel, h_new = h_new, h_vel
        v_vel, v_new = v_new, v_vel
        smoke, smoke_new = smoke_new, smoke

        smoke_obs[] = smoke
        pressure_obs[] = pressure
        vecs_obs[] = vec([Vec2f(h_vel[i, j] + h_vel[i+1, j], v_vel[i, j] + v_vel[i, j+1]) for i in 1:x_num, j in 1:y_num])
    end
end

simulate()