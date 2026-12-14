# fluid
Eulerian fluid simulation written in Julia.

## Method
The simulation solves incompressible flow on a staggered grid. Each step advects the
velocity semi-Lagrangianly, applies explicit viscosity, and projects the velocity to be
divergence-free by solving for pressure with multigrid-preconditioned conjugate gradients.
Smoke is advected along with the flow. Advection traces each sample back along the flow with
a midpoint (RK2) step, then applies a MacCormack correction limited to the range of the values
it was traced from, which keeps vortices much sharper than plain bilinear interpolation at
about 1.7 times the cost per step. The correction is optional for the smoke (`smoke_maccormack`
in **sim.jl**), since it only sharpens the picture and doesn't change the flow. The top
and bottom of the domain are solid walls, and the left and right are open.

### Running
Every setting is at the top of **sim.jl**, with the ones that rarely change gathered at the
end. The pipeline to run is chosen at the bottom of the same file, and each has a
function:

| Function | What it does |
| --- | --- |
| `runSimulation(angle)` | Simulates the airfoil at an angle (degrees) into **cache/** |
| `runSimulation(image)` | Simulates a custom image, like `"cow.png"`, into **cache/** |
| `runSeries()` | Simulates every case of the series into **cache/{airfoil}/{case}/** |
| `runPlot()` | Plots what is cached, chosen by `plot_source` and `plot_angles` |
| `runSimulationAndPlot(...)` | Either of the two simulations, then its plots |
| `runSeriesAndPlot()` | Simulates and plots one case at a time, then plots the summary |

`julia -t 4 sim.jl` runs the chosen pipeline, and the other scripts in **sim/** are only run
through it. In a Julia session, `include("sim.jl")` runs the chosen pipeline, after which any
of the functions can be called. Settings are read from the file, so include it again after
changing one.

On Apple Silicon use one thread per performance core, since the slower efficiency cores hold up
every parallel loop and made steps about 1.5 to 2 times slower in testing on an M1.

### Outputs
`outputs` chooses what is cached: `:smoke`, `:pressure`, `:vorticity`, `:streamlines`, and
`:vectors`, where the last two share the same velocity frames. The forces are always cached.
`plot_outputs` chooses what is drawn from the cache, which can also include `:forces`. Plots are saved in **runs/{airfoil}/**, named after the case: `2412_5.mp4`,
`2412_5_p.mp4`, `2412_5_v.mp4`, `2412_5_s.mp4`, `2412_5_a.mp4` (vectors), and `2412_5_f.png`.
The frames take a few GB per
case at large grid sizes. The look of the arrows and streamlines is set by `vector_settings` and
`streamline_settings`. With `normalize` on in `vector_settings`, every arrow is the same length
and only the color shows speed. `colormaps` sets the colormap of each video.

The flow is driven by `velocity_generators` and `smoke_generators` in **sim.jl**, lists of
rectangles that set velocity or smoke, as if there were fans and smoke jets pushing air around.
Each has `x` and `y` spans as fractions of the domain, and a `velocity`,
or a `smoke` content. Velocities are in m/s. The first velocity generator is the main flow, and
the force coefficients are based on its speed.

### Geometry and scale
**Airfoils**, in single runs and series, are drawn by **sim/naca.jl**. They are sized by
`chord_length` (m), `resolution` (cells per chord), and `domain` (width and height in chords), so
the grid is `domain .* resolution` cells. Changing `resolution` changes accuracy, and changing
`domain` changes how close the walls are. The cost grows with about the cube of `resolution`.

**Custom images** are only used by `runSimulation(image)`. Dark pixels are solid. They are
sized by `image_width` (m), the width the image covers, and `image_cells`, the cells across it.
The image keeps its aspect ratio, and its chord is the longest distance across the obstacle.
Source images can be found in **/imgs**.

The time step follows from `courant_number` (the cells the inlet flow advances per step). Very slow
flow on fine cells can break the explicit viscosity limit, and an assertion says so.

A run simulates `duration` seconds of flow. The videos play at `playback_speed` times real time, so
they last `duration / playback_speed` seconds.

### Forces
Each step, the simulation sums the pressure force on every face between a fluid cell and a solid
cell, giving drag (along the flow) and lift (across it) in N per meter of span. These become
coefficients using the inlet dynamic pressure and the chord, and are plotted against time with their averages after the first
`average_from` of the run. Friction on the surface is not included, so the drag is the pressure
drag only, and the surface is a staircase of cells.

A series also writes **runs/{airfoil}/series_{airfoil}.csv**, adding a row as each case is
simulated, and plotting it draws C_L, C_D, and C_L / C_D against angle of attack in
**series_{airfoil}.png**.

## Runs
A number of example simulations can be found in **/runs**

## Other
**sim.jl** also loads **sim/pressure_solver.jl**, the pressure solve used by **sim/fluid.jl**, and
**sim/generate_cells.jl**, which turns an image into the cell grid.
