"""
generate_cells

This Julia script generates a grid of cells
from an image

contraflux
1/15/2026
"""

using FileIO
using Images

function image_to_cells(filepath, x_num, y_num)
    cells = ones(x_num, y_num)

    img = FileIO.load(filepath)
    img = float(channelview(img))
    img = reverse(img; dims=2)

    for i in 1:x_num, j in 1:y_num
        v = img[:, j, i]
        grey = sum(v)/3
        grey = 1 - grey
        if grey > 0.5
            cells[i,j] = 0
        end
    end

    return cells
end