"""
generate_cells

This Julia script generates a grid of cells from an image, for the fluid script.

contraflux
12/9/2026
"""

using FileIO
using Images

"""
Converts an image to an (x_num, y_num) grid of cells, 0 for solid and 1 for fluid.

Dark pixels are solid. The image is scaled to the grid, so its aspect ratio must match x_num / y_num.
"""
function image_to_cells(filepath, x_num, y_num, T=Float32)
    img = float(channelview(FileIO.load(filepath)))
    dark = 1 .- dropdims(sum(img[1:3, :, :], dims=1), dims=1) ./ 3
    img_h, img_w = size(dark)

    @assert isapprox(img_w / img_h, x_num / y_num; rtol=0.01) "Image aspect ratio $(img_w)x$(img_h) ($(round(img_w / img_h, digits=3))) does not match x_num=$x_num, y_num=$y_num ($(round(x_num / y_num, digits=3)))"

    # Resizing before thresholding keeps the edges smooth
    if (img_w, img_h) != (x_num, y_num)
        dark = imresize(dark, (y_num, x_num))
    end

    # Flip so y increases upward, then index as [x, y]
    dark = permutedims(reverse(dark; dims=1))

    cells = ones(T, x_num, y_num)
    cells[dark .> 0.5] .= 0
    return cells
end
