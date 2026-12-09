"""
naca

This Julia script generates an image of a NACA 4-digit airfoil on a
white canvas, which can be read by the fluid script as its cell grid.

The result is a .png stored in ./imgs named {code}_{alpha}.png

echotops
12/9/2026
"""

# ------------------------------ Dependencies ------------------------------ #

using FileIO
using Images

# ------------------------------ Parameters ------------------------------ #

const outline_points = 200 # Points along each surface of the airfoil
const directory = "imgs" # Where the image is saved

# ------------------------------ Airfoil ------------------------------ #

"""
Internal. Returns the (x, y) outline of a NACA 4-digit airfoil with unit chord, running from the
leading edge along the upper surface to the trailing edge and back along the lower surface.
"""
function naca_outline(code, points)
    m = parse(Int, code[1]) / 100
    p = parse(Int, code[2]) / 10
    t = parse(Int, code[3:4]) / 100

    x = [(1 - cos(π * s)) / 2 for s in range(0, 1, points)]
    thickness = @. 5t * (0.2969 * sqrt(x) - 0.126x - 0.3516x^2 + 0.2843x^3 - 0.1036x^4)

    camber = zeros(points)
    slope = zeros(points)
    if m > 0
        front = x .< p
        camber .= ifelse.(front, m / p^2 .* (2p .* x .- x .^ 2), m / (1 - p)^2 .* (1 - 2p .+ 2p .* x .- x .^ 2))
        slope .= ifelse.(front, 2m / p^2 .* (p .- x), 2m / (1 - p)^2 .* (p .- x))
    end
    θ = atan.(slope)

    upper = (x .- thickness .* sin.(θ), camber .+ thickness .* cos.(θ))
    lower = (x .+ thickness .* sin.(θ), camber .- thickness .* cos.(θ))
    return [upper[1]; reverse(lower[1])], [upper[2]; reverse(lower[2])]
end

"""
Internal. Returns true if the point (x, y) is inside the polygon with vertices (xs, ys).
"""
function in_polygon(xs, ys, x, y)
    inside = false
    j = length(xs)
    for i in eachindex(xs)
        if (ys[i] > y) != (ys[j] > y) && x < (xs[j] - xs[i]) * (y - ys[i]) / (ys[j] - ys[i]) + xs[i]
            inside = !inside
        end
        j = i
    end
    return inside
end

"""
Writes a black airfoil on a white canvas to {directory}/{code}_{alpha}.png and returns the path.

The NACA 4-digit code gives the airfoil, x_num and y_num are the canvas size in pixels, and alpha is the
angle of attack in degrees, positive pitching the nose up into a flow from the left. The chord
length in pixels sets the size of the airfoil, and defaults to a fifth of the canvas width. The airfoil
pivots about its quarter chord, which sits 30% across the canvas and halfway up. The image can be read
by fluid.jl when x_num and y_num match.

# Examples
```
julia> naca("2412", 1600, 800, 5, 400)
"imgs/2412_5.png"
```
"""
function naca(code, x_num, y_num, alpha, chord=x_num ÷ 5)
    code = lpad(string(code), 4, '0')
    @assert length(code) == 4 && all(isdigit, code) "NACA code must be 4 digits, got \"$code\""
    @assert code[1] == '0' || code[2] != '0' "NACA code \"$code\" has camber but no camber position"

    xs, ys = naca_outline(code, outline_points)

    # Quarter chord to the pivot, rotate the nose up, then scale to pixels
    a = deg2rad(alpha)
    xs, ys = chord .* (xs .- 0.25), chord .* ys
    xs, ys = xs .* cos(a) .+ ys .* sin(a), ys .* cos(a) .- xs .* sin(a)
    xs, ys = xs .+ 0.3x_num, ys .+ 0.5y_num

    @assert minimum(xs) >= 0 && maximum(xs) <= x_num && minimum(ys) >= 0 && maximum(ys) <= y_num "Airfoil does not fit in the canvas"

    # Pixel (i, j) has its center at (i - 0.5, y_num - j + 0.5), so the image reads top to bottom
    img = ones(Float32, y_num, x_num)
    for j in max(1, floor(Int, y_num - maximum(ys))):min(y_num, ceil(Int, y_num - minimum(ys)) + 1)
        for i in max(1, floor(Int, minimum(xs))):min(x_num, ceil(Int, maximum(xs)) + 1)
            in_polygon(xs, ys, i - 0.5, y_num - j + 0.5) && (img[j, i] = 0)
        end
    end

    mkpath(directory)
    shown_alpha = alpha == round(alpha) ? Int(round(alpha)) : alpha
    path = joinpath(directory, "$(code)_$(shown_alpha).png")
    save(path, RGB.(Gray.(img)))
    return path
end

naca(
    "2412", 1600, 800, 5, 500
)
