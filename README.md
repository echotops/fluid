# fluid
Eulerian fluid simulation written in Julia.

## Method
The simulation solves incompressible flow on a staggered grid. Each step advects the
velocity semi-Lagrangianly, applies explicit viscosity, and projects the velocity to be
divergence-free by solving for pressure with multigrid-preconditioned conjugate gradients.
Smoke is advected along with the flow. The top and bottom of the domain are solid walls,
and the left and right are open.

### Running
Edit the parameters at the top of **fluid.jl**, then run it. It writes the cell grid, frame
times, smoke frames, and pressure frames to **/cache**. Then run **plot.jl** to render
**fluidrun.mp4** and **fluidrun_pressure.mp4** from the cache. Julia should be started with
multiple threads, for example `julia -t auto fluid.jl`.

The flow is driven by the generator function in **fluid.jl**, which sets velocities and smoke
content for a region, as if there was a pump or fan pushing air around. It can be rewritten freely.

### Geometry
Obstacles come from an image. Dark pixels are solid, and the image is scaled to the grid, so its
aspect ratio must match the cell counts. Set `geometry_image` at the top of **fluid.jl** to choose
one. Source images can be found in **/imgs**.

**naca.jl** generates airfoil images. Give it a 4-digit NACA code, the canvas size in pixels,
an angle of attack in degrees, and optionally the chord length in pixels, and it writes
`imgs/{code}_{alpha}.png`. For example, `naca("2412", 1600, 800, 5, 320)` writes
**imgs/2412_5.png** with a 320 pixel chord. Edit the call at the bottom of the file
and run it. The canvas size must match `x_num` and `y_num` in **fluid.jl**.

## Runs
A number of example simulations can be found in **/runs**

## Other
Two scripts are included by the main files. **pressure_solver.jl** is the pressure solve used by
**fluid.jl**, and **generate_cells.jl** turns an image into the cell grid.
