# fluid
Eulerian fluid simulation written in Julia.

## Method
There are two scripts, **fluid.jl**, which contains the simulation,
and **generate_cells.jl**, which takes in an image and returns a
cell grid based on the black and white contrast.

### fluid
To run the simulation, edit the parameters at the top of the file.
You may also write your own generator, which specifies velocities
and smoke content for a region, as if there was a pump or fan pushing
air around.

## Runs
A number of example simulations can be found in **/runs**

## Images
Source images for generating grid cells can be found in **/imgs**