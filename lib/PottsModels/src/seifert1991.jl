# Seifert (1991), Phys. Rev. A 43, 6803: closed fluid membranes ("vesicles") in two
# dimensions. The model, its start, the measurements, and the solutions of the paper's
# shape equations that the lattice runs are compared with.
#
# Two conventions of the bending energy meet here. The paper writes (κ/2)∮C² ds (Eq. 2.1)
# and `Bending` is B∮C² ds, so κ = 2B. The paper's contact condition C = √(2W/κ) (Eq. 3.6)
# is therefore C = √(W/B) in the parameters of the model.

"""
    SeifertVesicle(; name, lattice = (100, 100), A₀ = 1000.0, L₀ = 126.9, λ_A = 0.2,
        λ_L = 1.0, B = 60.0, W = 0.0, T = 0.8)

Build the two-dimensional vesicle of Seifert (1991): one closed contour of fixed length and
enclosed area with a bending energy, free or adhering to a flat wall.

- **Lattice.** Square and periodic. Copies come from the 4 nearest neighbors. Contacts and
  the contour length reach `NeighborOrder(4)`.
- **Bending** (Eq 2.1). `B ∮ C² ds`, the experimental `Bending` of reach 6. The paper writes
  `(κ/2) ∮ C² ds`, so `κ = 2B`.
- **Area and contour length.** `λ_A (volume − A₀)²` and `λ_L (length − L₀)²`, soft forms of
  the paper's constraints. The shape depends on the reduced area `ν = 4π A₀ / L₀²` only,
  which is `1 − ε` in Eq 2.3.
- **Adhesion** (Eq 3.1). `−W` per unit length of contact with the kind `wall`, which is
  frozen. The unit is the mean over the directions of a wall. A wall along a lattice axis has
  `11 / 11.31` of the pairs, so its contact energy is `0.972 W` per site.
- **Topology.** The rule `Simple()` keeps the vesicle in one piece without holes.
- **Observables**, one value per site: `nx` and `ny`, the unit outward normal of the cell
  that owns the site (the experimental `boundary_normal`), zero off the boundary.

Choices of this model, not of the paper:
- the paper minimizes the energy. The model samples it at the temperature `T`, so its shapes
  are the paper's only when the persistence length `2B / T` is much larger than the vesicle;
- `B / T = 75` at the defaults is above the limit of 15 that the manual gives for `Bending`.
  Run a few thousand MCS at `T = 4.5` first and start from two shapes, as the examples do;
- the contact energy reaches 2 sites, so the contact curvature is that of a contact
  potential only for radii well above 2 sites.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (100, 100)`: the lattice size (structural), see [`seifert_dims`](@ref).
- `A₀ = 1000.0`: the target area, in sites.
- `L₀ = 126.9`: the target contour length, in site spacings (`ν = 0.78`). `L₀ = 0` with
  `λ_L = τ / (2 L)` is a line tension `τ` of a contour of length `L`.
- `λ_A = 0.2`, `λ_L = 1.0`: the strengths of the two constraints.
- `B = 60.0`: the bending modulus, an energy times a length.
- `W = 0.0`: the adhesion energy per unit length of contact.
- `T = 0.8`: the Metropolis temperature.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named vesicle = SeifertVesicle()
start = seifert_state(vesicle; ν = 0.52)
warm = solve(PottsProblem(vesicle, [start; :T => 4.5], (0, 5000); seed = 1), SequentialCPM())
```

# References
- Seifert, Phys. Rev. A 43, 6803 (1991).

See also [`seifert_state`](@ref), [`seifert_shape`](@ref), [`seifert_observables`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
@potts_model SeifertVesicle begin
    @structural_parameters lattice = (100, 100)
    @kinds medium vesicle wall[frozen]
    @parameters begin
        A₀ = 1000.0                                # area
        L₀ = 126.9                                 # contour length: ν = 0.78
        λ_A = 0.2
        λ_L = 1.0
        B = 60.0                                   # κ = 2B (Eq 2.1)
        W = 0.0                                    # adhesion per unit length (Eq 3.1)
        T = 0.8
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = NeighborOrder(4))
    @neighborhoods proposal = NeighborOrder(1)
    @energy begin
        Volume(vesicle; target = A₀, strength = λ_A)
        cells(vesicle) => λ_L * (surface(; per_length = true) - L₀)^2
        PottsDynamics.Bending(vesicle; modulus = B, reach = 6)              # Eq 2.1
        contacts(; per_length = true) => ifelse(                            # Eq 3.1
            ((kind == vesicle) & (neighbor_kind == wall)) |
                ((kind == wall) & (neighbor_kind == vesicle)), -W, 0.0
        )
    end
    @constraint connectivity(vesicle; rule = Simple())
    @observed begin
        nx(site) ~ boundary_normal(site)[1]
        ny(site) ~ boundary_normal(site)[2]
    end
    @sweep Metropolis(; temperature = T)
end

"""
    seifert_dims(area; ν = 0.78, wall = 0) -> (Lx, Ly)

Return a lattice size for a [`SeifertVesicle`](@ref) of `area` sites and reduced area `ν`.

The width has room for a vesicle stretched to half its contour length, and the height for one
of 0.4 contour lengths above a wall of `wall` rows, each with 12 free sites. Throws an
`ArgumentError` for `ν` outside `(0, 1]`.

# Examples
```jldoctest
julia> using PottsModels

julia> seifert_dims(1000)
(76, 63)
```

See also [`seifert_state`](@ref).
"""
function seifert_dims(area::Real; ν::Real = 0.78, wall::Integer = 0)
    L = _seifert_length(area, ν, "seifert_dims")
    return (ceil(Int, L / 2) + 12, ceil(Int, 0.4 * L) + 12 + wall)
end
function _seifert_length(area, ν, what)
    0 < ν <= 1 || throw(ArgumentError("$what: `ν` must lie in (0, 1], got $ν"))
    return sqrt(4 * pi * area / ν)
end

"""
    seifert_reduced_area(area, length) -> Float64

Return the reduced area `4π area / length²` of a contour: 1 for a circle, less for any other
shape. It is `1 − ε` in Eq 2.3 of Seifert (1991).

# Examples
```jldoctest
julia> using PottsModels

julia> seifert_reduced_area(π, 2π)
1.0
```

See also [`seifert_state`](@ref).
"""
seifert_reduced_area(area::Real, length::Real) = 4 * pi * area / length^2

"""
    seifert_state(sys; area = 1000, ν = 0.78, stretch = 1.35, wall = 0)
        -> [ownership => σ, kind => kinds, :A₀ => area, :L₀ => length]

Return an elliptical start of [`SeifertVesicle`](@ref) on the lattice of `sys`, with the
targets of the reduced area `ν`.

The ellipse has `area` sites and the axis ratio `stretch²`, with the long axis along the
first lattice axis. Its own contour is not `L₀` long: the run brings it there. Two values of
`stretch` that end in the same shape show that a run is equilibrated.

# Keywords
- `area = 1000`: the area, in sites.
- `ν = 0.78`: the reduced area, which sets `L₀`. Throws an `ArgumentError` outside `(0, 1]`.
- `stretch = 1.35`: the long half axis over the radius of the circle of the same area.
- `wall = 0`: the rows of the kind `wall` at the bottom. The vesicle then starts on them.

Throws an `ArgumentError` when the ellipse does not fit on the lattice.

# Examples
```julia
sys = SeifertVesicle(; name = :v, lattice = seifert_dims(1000; wall = 8), W = 1.0)
op = seifert_state(sys; wall = 8)
```

See also [`seifert_dims`](@ref).
"""
function seifert_state(
        sys; area::Real = 1000, ν::Real = 0.78, stretch::Real = 1.35, wall::Integer = 0
    )
    L = _seifert_length(area, ν, "seifert_state")
    n1, n2 = PottsDynamics.lattice(sys).dims
    r = sqrt(area / pi)
    a, b = r * stretch, r / stretch
    2 * a <= n1 - 4 && 2 * b <= n2 - wall - 4 || throw(
        ArgumentError(
            "seifert_state: an ellipse of half axes $(round(a; digits = 1)) and \
                $(round(b; digits = 1)) does not fit on a $(n1)×$(n2) lattice with $wall \
                wall rows; use a larger lattice (`seifert_dims`)"
        )
    )
    x0, y0 = (n1 + 1) / 2, wall > 0 ? wall + 0.5 + b : (n2 + 1) / 2
    σ = Int32[
        ((x - x0) / a)^2 + ((y - y0) / b)^2 <= 1 ? 1 : 0 for x in 1:n1, y in 1:n2
    ]
    σ[:, 1:wall] .= 2
    kinds = wall > 0 ? [:vesicle, :wall] : [:vesicle]
    return [ownership => σ, kind => kinds, :A₀ => float(area), :L₀ => L]
end

# ---------------------------------------------------------------------------------------
# The paper's shapes: k'' + k³/2 − σ k − p = 0 along the arc length, in units of the radius
# R = L / 2π and of κ = 1. The state is (k, k', ψ, x, z, a): the curvature and its slope,
# the angle of the tangent, the position, and a = ∫ x sin ψ ds, half the area.

function _seifert_rhs(u, σ, p)
    s = sin(u[3])
    return (u[2], σ * u[1] + p - u[1]^3 / 2, u[1], cos(u[3]), s, u[4] * s)
end
function _seifert_arc(k0, σ, p, len, n = 600)
    path = [(k0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    h = len / n
    for _ in 1:n
        u = path[end]
        a = _seifert_rhs(u, σ, p)
        b = _seifert_rhs(u .+ (h / 2) .* a, σ, p)
        c = _seifert_rhs(u .+ (h / 2) .* b, σ, p)
        d = _seifert_rhs(u .+ h .* c, σ, p)
        push!(path, u .+ (h / 6) .* (a .+ 2 .* b .+ 2 .* c .+ d))
    end
    return path
end
# a free shape has two mirror axes: a quarter of the contour, from the top
function _seifert_free(x, ν, w)
    u = _seifert_arc(x[1], x[2], x[3], pi / 2)[end]
    return [u[2], u[3] - pi / 2, 4 * u[6] - pi * ν]
end
# a bound shape: half of the contour, from the top to the contact point (Eqs 3.7 and 3.8)
function _seifert_bound(x, ν, w)
    u = _seifert_arc(x[1], x[2], x[3], x[4])[end]
    return [u[3] - pi, u[1] - sqrt(2 * w), u[4] - (pi - x[4]), 2 * u[6] - pi * ν]
end
function _seifert_newton(f::F, x::Vector{Float64}, ν, w) where {F}
    for _ in 1:60
        r = f(x, ν, w)
        maximum(abs, r) < 1.0e-9 && return x
        jac = zeros(length(r), length(x))
        for j in eachindex(x)
            y = copy(x)
            y[j] += 1.0e-6
            jac[:, j] = (f(y, ν, w) .- r) ./ 1.0e-6
        end
        step = jac \ r
        x = x .- step .* min(1.0, 0.5 / sqrt(sum(abs2, step)))
    end
    throw(ArgumentError("seifert_shape: no shape found for ν = $ν and w = $w"))
end

"""
    seifert_shape(ν; w = nothing, radius = 1.0)
        -> (; width, waist, lobe, height, contact, top_curvature, contour)

Return the vesicle shape of lowest energy of Seifert (1991) for the reduced area `ν`, from a
numerical solution of the paper's shape equations (Eq 2.9) at fixed area.

Without `w` it is the free shape of the `k = 2` branch (Fig 2): elliptical, flat on top at
`ν = 0.82`, and biconcave below. With `w` it is the shape bound to a wall by a contact
potential of the scaled strength `w = W R² / κ` (Eq 3.4a), which is `W R² / 2B` in the
parameters of [`SeifertVesicle`](@ref). The bound shape can have a higher energy than the
free one: the function does not compare them.

# Arguments
- `ν::Real`: the reduced area, from 0.45 to 0.97.

# Keywords
- `w = nothing`: the scaled adhesion strength, or `nothing` for a free vesicle.
- `radius = 1.0`: the unit of length, `L / 2π`.

# Returns
- `width`, `height`: the extent along and across the long axis (`height` at the middle).
- `waist`, `lobe`: the thickness in the middle and the largest thickness. For a bound
  shape both are heights above the wall.
- `contact`: the length of contact with the wall, 0 without `w`.
- `top_curvature`: the curvature at the top, negative for a biconcave shape.
- `contour`: points `(x, y, nx, ny)` with the outward normal, from the top to the contact
  point on one side, with `y = 0` on the wall (the lowest point of a free shape).

Throws an `ArgumentError` for `ν` outside the range, or when no bound shape is found.

# Examples
```jldoctest
julia> using PottsModels

julia> s = seifert_shape(0.52);

julia> round(s.waist / s.lobe; digits = 2)
0.66
```

See also [`seifert_observables`](@ref), [`seifert_contact_curvature`](@ref).
"""
function seifert_shape(
        ν::Real; w::Union{Nothing, Real} = nothing, radius::Real = 1.0
    )
    0.45 <= ν <= 0.97 ||
        throw(ArgumentError("seifert_shape: `ν` must lie in [0.45, 0.97], got $ν"))
    # continuation from the ellipse next to the circle, where p = 3 (Eqs 2.17 and 2.18)
    νs = w === nothing ? ν : 0.9
    x = [1 - 3 * sqrt(2 * 0.03 / 3), -2.5, 3.0]
    for v in range(0.97, νs; length = 60)
        x = _seifert_newton(_seifert_free, x, v, 0.0)
    end
    if w === nothing
        quarter = _seifert_arc(x[1], x[2], x[3], pi / 2)
        mirror = [
            (u[1], -u[2], pi - u[3], u[4], 2 * quarter[end][5] - u[5], 0.0)
                for u in reverse(quarter[1:(end - 1)])
        ]
        path, contact = [quarter; mirror], 0.0
        waist = path[end][5]
        lobe = 2 * (quarter[end][5] - minimum(u -> u[5], quarter))
    else
        w > 0 || throw(ArgumentError("seifert_shape: `w` must be positive, got $w"))
        # from the ellipse that touches the wall in one point to a strong contact, then to
        # the reduced area, then to `w`
        w0, w1 = x[1]^2 / 2 * 1.05 + 0.01, max(Float64(w), 1.0)
        x = [x; pi - 0.02]
        for v in range(w0, w1; length = 80)
            x = _seifert_newton(_seifert_bound, x, 0.9, v)
        end
        for v in range(0.9, ν; length = 40)
            x = _seifert_newton(_seifert_bound, x, v, w1)
        end
        for v in range(w1, w; length = 40)
            x = _seifert_newton(_seifert_bound, x, ν, v)
        end
        path, contact = _seifert_arc(x[1], x[2], x[3], x[4]), 2 * (pi - x[4])
        waist = path[end][5]
        lobe = waist - minimum(u -> u[5], path)
    end
    zmax = path[end][5]
    contour = [
        (radius * u[4], radius * (zmax - u[5]), sin(u[3]), cos(u[3])) for u in path
    ]
    return (;
        width = 2 * radius * maximum(u -> u[4], path), waist = radius * waist,
        lobe = radius * lobe, height = radius * zmax, contact = radius * contact,
        top_curvature = x[1] / radius, contour,
    )
end

# ---------------------------------------------------------------------------------------
# Measurements of a run

"""
    seifert_observables(σ; cell = 1, wall = 0)
        -> (; area, width, waist, lobe, ratio, contact, angle)

Return the shape measures of the vesicle `cell` in the ownership matrix `σ`.

The long axis is that of the second moments of the sites. The thickness at a position on the
axis is the number of sites in a window 5 wide around it, divided by 5. The vesicle must not cross the
edge of the lattice.

# Keywords
- `cell = 1`: the cell number of the vesicle.
- `wall = 0`: the number of wall rows. `contact` counts the sites of the row above them.

# Returns
- `area`: the number of sites.
- `width`: the extent along the long axis.
- `waist`: the thickness at the centroid.
- `lobe`: the mean of the largest thickness on the two sides.
- `ratio`: `waist / lobe`, below 1 for a biconcave shape.
- `contact`: the length of contact with the wall, 0 without one.
- `angle`: the direction of the long axis, in radians.

# Examples
```jldoctest
julia> using PottsModels

julia> σ = [hypot(x - 30, (y - 30) / 0.5) <= 20 ? 1 : 0 for x in 1:60, y in 1:60];

julia> seifert_observables(σ).ratio
1.0
```

See also [`seifert_shape`](@ref), which returns the same measures of the exact shape.

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function seifert_observables(σ::AbstractMatrix; cell::Integer = 1, wall::Integer = 0)
    sites = Tuple.(findall(==(cell), σ))
    isempty(sites) &&
        throw(ArgumentError("seifert_observables: cell $cell has no sites in `σ`"))
    n = length(sites)
    mx, my = sum(first, sites) / n, sum(last, sites) / n
    sxx = sum(s -> (s[1] - mx)^2, sites)
    syy = sum(s -> (s[2] - my)^2, sites)
    sxy = sum(s -> (s[1] - mx) * (s[2] - my), sites)
    angle = atan(2 * sxy, sxx - syy) / 2
    along = [(s[1] - mx) * cos(angle) + (s[2] - my) * sin(angle) for s in sites]
    lo, hi = extrema(along)
    waist = _thickness(along, 0.0)
    left = maximum(t -> _thickness(along, t), range(lo, 0.0; step = 0.5))
    right = maximum(t -> _thickness(along, t), range(0.0, hi; step = 0.5))
    lobe = (left + right) / 2
    contact = wall > 0 ? count(==(cell), view(σ, :, wall + 1)) : 0
    return (;
        area = n, width = hi - lo + 1, waist, lobe, ratio = waist / lobe, contact, angle,
    )
end
# half open, so that the window always holds 5 columns of an axis-aligned vesicle
_thickness(along, t) = count(a -> -2.5 <= a - t < 2.5, along) / 5

"""
    seifert_contour(σ, nx, ny; cell = 1) -> Vector{NTuple{4, Float64}}

Return the contour of the vesicle `cell` as points `(x, y, nx, ny)` with the outward normal.

There is one point for each boundary site, half a site along its normal, in no order. `nx`
and `ny` are the observables of [`SeifertVesicle`](@ref), read from a solution as
`sol[sys.nx]`. Sites without a normal are left out.

# Examples
```julia
sol = solve(prob, SequentialCPM())
points = seifert_contour(ownership(sol.u[end]), sol[vesicle.nx][end], sol[vesicle.ny][end])
```

See also [`seifert_contact_curvature`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function seifert_contour(
        σ::AbstractMatrix, nx::AbstractMatrix, ny::AbstractMatrix; cell::Integer = 1
    )
    points = NTuple{4, Float64}[]
    for I in findall(==(cell), σ)
        a, b = Float64(nx[I]), Float64(ny[I])
        a == 0 && b == 0 && continue
        push!(points, (I[1] + a / 2, I[2] + b / 2, a, b))
    end
    return points
end

"""
    seifert_contact_curvature(contours; base, window = (0.6, 5.0)) -> Float64

Return the curvature of the contour where it leaves a wall at the height `base`.

On an arc of curvature `C` that leaves the wall tangentially, the angle `ψ` of the normal to
that of the contact and the height `z` obey `1 − cos ψ = C z`. The function averages the
normals of all `contours` in bins of `z` half a site wide, mirrored about the middle of each
contour, and fits `C z + D z²` to the bins in `window`, weighted by their points. `D` holds
the change of the curvature along the arc. The normals are averaged before the angle is
taken, since the angle of a rough contour has a positive mean.

The estimate is of finite resolution. Apply the function to the `contour` of
[`seifert_shape`](@ref) for the value that a smooth contour gives with the same window.

# Arguments
- `contours`: a vector of contours, each a vector of points `(x, y, nx, ny)`, from
  [`seifert_contour`](@ref).

# Keywords
- `base::Real`: the height of the wall, `rows + 0.5` for a wall of `rows` lattice rows.
- `window = (0.6, 5.0)`: the heights above the wall that enter the fit. Throws an
  `ArgumentError` when fewer than 3 bins have points.

# Examples
```julia
curvature = seifert_contact_curvature(contours; base = 8.5)
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function seifert_contact_curvature(contours; base::Real, window = (0.6, 5.0))
    lo, hi = window
    nbins = ceil(Int, (hi - lo) / 0.5)
    sx, sy, sz, n = ntuple(_ -> zeros(nbins), 4)
    for points in contours
        mid = _middle(points)
        for (x, y, a, b) in points
            z = y - base
            lo <= z < hi && b < 0.5 || continue
            k = floor(Int, (z - lo) / 0.5) + 1
            sx[k] += x < mid ? -a : a
            sy[k] += b
            sz[k] += z
            n[k] += 1
        end
    end
    count(>(0), n) >= 3 || throw(
        ArgumentError(
            "seifert_contact_curvature: fewer than 3 height bins of `window` = $window \
                have contour points; is `base` = $base the height of the wall?"
        )
    )
    # weighted least squares of 1 − cos ψ = C z + D z²
    m2, m3, m4, v1, v2 = 0.0, 0.0, 0.0, 0.0, 0.0
    for k in 1:nbins
        n[k] == 0 && continue
        z, rise = sz[k] / n[k], 1 + sy[k] / hypot(sx[k], sy[k])
        m2 += n[k] * z^2
        m3 += n[k] * z^3
        m4 += n[k] * z^4
        v1 += n[k] * z * rise
        v2 += n[k] * z^2 * rise
    end
    return (v1 * m4 - v2 * m3) / (m2 * m4 - m3^2)
end
# the mirror axis: the exact half contour starts on it, at x = 0
function _middle(points)
    lo, hi = extrema(first, points)
    return lo >= 0 && first(points)[1] == 0 ? -1.0 : (lo + hi) / 2
end

"""
    seifert_spectrum(states, modes; radius, cell = 1) -> Vector{Float64}

Return the mean square amplitudes `⟨a_k² + b_k²⟩` of a nearly circular vesicle for the wave
numbers `modes`, over the ownership matrices `states`.

The contour is `ρ(θ) = R (1 + Σ_k a_k cos kθ + b_k sin kθ)` about the centroid (Eq 2.11),
with `R = radius`. The amplitudes are sums over the sites: that of `cos(kθ) / r` over the
inside of the contour is `π R a_k`. No contour is traced. The mode `k` has the wave number
`q = k / R`.

# Examples
```julia
P = seifert_spectrum([ownership(u) for u in sol.u], 2:12; radius = 30)
```

See also [`seifert_fluctuations`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function seifert_spectrum(states, modes; radius::Real, cell::Integer = 1)
    isempty(states) && throw(ArgumentError("seifert_spectrum: `states` is empty"))
    total = zeros(length(modes))
    amplitude = zeros(ComplexF64, length(modes))
    for σ in states
        sites = Tuple.(findall(==(cell), σ))
        mx, my = sum(first, sites) / length(sites), sum(last, sites) / length(sites)
        fill!(amplitude, 0)
        for (i, j) in sites
            x, y = i - mx, j - my
            r = hypot(x, y)
            r == 0 && continue
            # smooth at the center, whose sites carry no information on the contour
            f = min(1.0, (4 * r / radius)^2) / r
            for (m, k) in enumerate(modes)
                amplitude[m] += f * cis(-k * atan(y, x))
            end
        end
        total .+= abs2.(amplitude ./ (pi * radius))
    end
    return total ./ length(states)
end

"""
    seifert_fluctuations(k; radius, B, T, tension = 0.0) -> Float64

Return the mean square amplitude `⟨a_k² + b_k²⟩` of the mode `k ≥ 2` of a circular vesicle in
the Gaussian approximation of Seifert (1991), Eq 5.1, for the modulus `B` of
[`SeifertVesicle`](@ref) (`κ = 2B`) and a line tension.

It is `T R / (π (k² − 1) (B (k² − 3/2) + tension R² / 2))`. The paper's pressure is
eliminated with the force balance of the circle, `p = 1/2 − tension R² / κ`. For
`q = k / R` far below `√(tension / 2B)` it falls as `q⁻²`, and far above as `q⁻⁴`.

# Examples
```jldoctest
julia> using PottsModels

julia> P(k) = seifert_fluctuations(k; radius = 30, B = 60, T = 1);

julia> round(log2(P(20) / P(40)); digits = 1)
4.0
```

See also [`seifert_spectrum`](@ref).
"""
function seifert_fluctuations(k::Real; radius::Real, B::Real, T::Real, tension::Real = 0.0)
    return T * radius / (pi * (k^2 - 1) * (B * (k^2 - 1.5) + tension * radius^2 / 2))
end
