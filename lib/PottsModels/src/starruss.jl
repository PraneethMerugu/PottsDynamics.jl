"""
    StarrussMyxobacteria(; name, lattice = (220, 220), contact_shell = NeighborOrder(2),
        chord = :unit, A = 12.0, D₀ = √A, λ = 0.7, ζ = 35.0, ξ = 300.0, ω = 0.5, kT = 0.8,
        J_SS = 0.3, J = [0.0 1.0; 1.0 3.0])

Build the segmented-rod model of gliding myxobacteria of Starruß et al. (2007): stiff,
self-propelled rods that interact by volume exclusion only and align into moving clusters.

A rod is a chain of Potts cells, its segments, ordered from the head (segment 1) to the
tail in the ordered relationship `chain`. The segments of a rod share a cluster.

- **Lattice.** 2D hexagonal and periodic. Copies come from the 6 nearest neighbors
  (`Hex(1)`), and contacts reach `contact_shell`.
- **Energy** (Eq 5). `λ (volume − A)²` for each segment; Eq 6 for the contacts: `J_SS`
  between adjacent segments of one rod, and `J` for every other pair, so two segments of
  one rod that are not adjacent pay the cell–cell energy as printed; `ζ (distance − D₀)²`
  for consecutive segment centroids (Eq 4); and the bending energy `ξ / R²`, with `R` the
  radius of the circle through three consecutive centroids (Eqs 2 and 3).
- **Propulsion** (Eqs 8 to 10). A copy with offset `d`, from its source to its target, adds
  `−ω (d ⋅ θ(old) + d ⋅ θ(new))` to ΔH. The direction `θ` of an inner segment is the chord
  from its successor to its predecessor, so it points to the head. The head takes the `θ`
  of its successor and the tail that of its predecessor. The medium has `θ = 0`. The
  centroids are those before the copy. A rod needs at least 3 segments to have a chord.
- **Observables**, one value per segment, both Cartesian: `cx`, `cy` (the centroid) and
  `θx`, `θy` (the direction `θ`).

Choices where the paper is silent or ambiguous:
- `θ` in Eq 9 is printed as a norm, which has no direction. `chord = :unit`, the default,
  reads it as the unit vector; `chord = :raw` keeps the length of the chord (about `2D₀`),
  which makes the drive about 7 times stronger. The default is provisional until the
  calibration of the reproduction runner compares both;
- "second-nearest neighbors" for the contacts: the first two shells together, 12 sites;
- Eq 7 is printed without a minus sign: Metropolis with `exp(−ΔH / kT)`;
- one MCS is one copy attempt per lattice site;
- a rod never loses a segment (`no_extinction`), because the paper keeps the number of
  segments fixed.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (220, 220)`: the lattice size (structural). [`starruss_dims`](@ref) gives the
  size for a rod length and a density.
- `contact_shell = NeighborOrder(2)`: the neighborhood of the contact energy (structural).
- `chord = :unit`: the propulsion direction, `:unit` or `:raw` (structural). Throws an
  `ArgumentError` for any other value.
- `A = 12.0`: the target area of a segment, in sites.
- `D₀ = √A`: the target distance of consecutive segment centroids.
- `λ = 0.7`, `ζ = 35.0`, `ξ = 300.0`: the area, length and bending strengths.
- `ω = 0.5`: the propulsion strength.
- `kT = 0.8`: the Metropolis temperature.
- `J_SS = 0.3`: the contact energy of adjacent segments of one rod.
- `J = [0.0 1.0; 1.0 3.0]`: the contact energies over (medium, segment).

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named rods = StarrussMyxobacteria(; lattice = starruss_dims(8, 0.2))
prob = PottsProblem(rods, starruss_state(rods; seed = 1), (0, 1000); seed = 1)
sol = solve(prob, SequentialCPM(); saveat = 100)
```

# References
- Starruß, Bley, Søgaard-Andersen & Deutsch, J. Stat. Phys. 128, 269 (2007).

See also [`starruss_state`](@ref), [`starruss_rod_state`](@ref), [`starruss_dims`](@ref).
"""
@potts_model StarrussMyxobacteria begin
    @structural_parameters begin
        lattice = (220, 220)                       # 100 rods of 8 segments at 20 %
        contact_shell = NeighborOrder(2)           # shells 1 and 2, 12 sites
        chord = :unit                              # or :raw (Eq 9)
    end
    @kinds medium segment
    @parameters begin
        A = 12.0                                   # target area of a segment (Table I)
        D₀ = sqrt(A)                               # target centroid distance (Table I)
        λ = 0.7                                    # area strength
        ζ = 35.0                                   # length strength (Eq 4)
        ξ = 300.0                                  # bending strength (Eq 3)
        ω = 0.5                                    # propulsion (Eq 10)
        kT = 0.8                                   # temperature (Eq 7)
        J_SS = 0.3                                 # adjacent segments of one rod (Eq 6)
        J[kind, kind] = [0.0 1.0; 1.0 3.0]         # J_CM = 1, J_CC = 3
    end
    @variables ν(cell) = 0.0                       # position in the rod: 1 is the head
    @relationship chain(cell, cell) ordered = true
    @lattice Lattice(
        lattice; geometry = Hexagonal(), boundary = Periodic(),
        neighborhood = contact_shell
    )
    @neighborhoods proposal = Hex(1)

    @energy begin
        cells(segment) => λ * (volume - A)^2                                # Eq 5
        contacts => ifelse(                                                 # Eq 6
            (cluster[owner] == cluster[neighbor_owner]) &
                (abs(ν[owner] - ν[neighbor_owner]) == 1),
            J_SS, J[kind, neighbor_kind]
        )
        links(chain) => ζ * (distance - D₀)^2                               # Eq 4
        angles(chain) => ξ * curvature^2                                    # Eq 3
    end

    chord in (:unit, :raw) || throw(
        ArgumentError(
            "StarrussMyxobacteria: `chord` must be one of :unit, :raw, got $(repr(chord))"
        )
    )
    # Eq 9: the ends of the chord of segment c, its predecessor and its successor. The tail
    # takes the chord of the segment before it, the head that of the segment after it.
    ahead(c) = ifelse(
        alive(prev(chain, c)),
        ifelse(alive(next(chain, c)), prev(chain, c), prev(chain, prev(chain, c))), c
    )
    behind(c) = ifelse(
        alive(next(chain, c)),
        ifelse(alive(prev(chain, c)), next(chain, c), next(chain, next(chain, c))), c
    )
    along(s, x, y) = chord === :raw ? s[1] * x + s[2] * y :
        ifelse(
            s[1]^2 + s[2]^2 > 0,
            (s[1] * x + s[2] * y) / sqrt(max(s[1]^2 + s[2]^2, 1.0e-12)), 0.0
        )
    θ_dot(c, x, y) = along(separation(ahead(c), behind(c)), x, y)
    @drive copy => -ω * (                                                   # Eq 10
        θ_dot(old, direction[1], direction[2]) + θ_dot(new, direction[1], direction[2])
    )
    @constraint no_extinction
    @observed begin
        cx(cell) ~ centroid(1)
        cy(cell) ~ centroid(2)
        θx(cell) ~ θ_dot(id, 1.0, 0.0)
        θy(cell) ~ θ_dot(id, 0.0, 1.0)
    end
    @sweep Metropolis(; temperature = kT)
end

"""
    starruss_dims(segments, density; rods = 100, area = 12) -> (L, L)

Return the lattice size of [`StarrussMyxobacteria`](@ref) on which `rods` rods of
`segments` segments cover the fraction `density` of the sites.

`L = round(√(rods ⋅ segments ⋅ area / density))`. The paper does not state its lattice
sizes; its Fig 6 shows 100 rods at a density of about 0.1, so the number of rods is fixed
and the lattice follows. Throws an `ArgumentError` for a density outside `(0, 1]`.

# Examples
```jldoctest
julia> using PottsModels

julia> starruss_dims(8, 0.3)
(179, 179)
```

See also [`starruss_state`](@ref).
"""
function starruss_dims(segments::Integer, density::Real; rods::Integer = 100, area = 12)
    0 < density <= 1 ||
        throw(ArgumentError("starruss_dims: `density` must lie in (0, 1], got $density"))
    L = round(Int, sqrt(rods * segments * area / density))
    return (L, L)
end

# A segment of `area` sites covers `area ⋅ √3/2` of the plane (the area of a site of the
# hexagonal lattice with unit spacing), `√area` long: its width is `√(3 area) / 2`.
_segment_width(area) = sqrt(3 * area) / 2

# the operating point of a layer whose rods are runs of `segments` consecutive cells
function _rod_point(op, segments)
    n = length(op[findfirst(p -> isequal(p.first, kind), op)].second)
    return [
        op; cluster => [c - mod(c - 1, segments) for c in 1:n];
        :ν => [Float64(mod1(c, segments)) for c in 1:n]
    ]
end

"""
    starruss_state(sys; rods = 100, segments = 8, area = 12, seed)
        -> [ownership => σ, kind => kinds, :chain => links, cluster => ids, :ν => index]

Return a random start of [`StarrussMyxobacteria`](@ref) on the lattice of `sys`: straight
rods at random positions and in random directions.

A rod that would cover an occupied site is drawn again, so the rods do not overlap. The
paper drops its cells at random and does not say how it treats overlaps. Rod `r` is the
cells `(r − 1) ⋅ segments + 1` (the head) to `r ⋅ segments` (the tail).

Excluded volume aligns the axes of long rods a little already in a dense start (nematic
order about 0.15 for 100 rods of 8 segments at a density of 0.3, and 0.09 for independent
directions), but not their heads. Placement can jam: 100 rods of 20 segments at a density
of 0.3 throw an `ArgumentError` for some seeds. Try another seed then.

# Keywords
- `rods = 100`: the number of rods.
- `segments = 8`: the segments per rod, at least 3 for the propulsion of Eq 9. Throws an
  `ArgumentError` for fewer.
- `area = 12`: the area of a segment, in sites (the model's `A`).
- `seed::Integer`: the seed of the placement.

# Examples
```julia
sys = StarrussMyxobacteria(; name = :rods, lattice = starruss_dims(8, 0.3))
op = starruss_state(sys; seed = 1)
```

See also [`starruss_rod_state`](@ref), [`starruss_dims`](@ref).
"""
function starruss_state(
        sys; rods::Integer = 100, segments::Integer = 8, area = 12, seed::Integer
    )
    _check_segments(segments, "starruss_state")
    rod = Rod(segments; length = sqrt(area), width = _segment_width(area), link = :chain)
    return _rod_point(
        layout(InsertUntil(rod; kinds = [:segment], number = rods, seed), sys), segments
    )
end
function _check_segments(segments, what)
    return segments >= 3 ||
        throw(ArgumentError("$what: a rod needs at least 3 segments, got $segments"))
end

"""
    starruss_rod_state(sys; segments = 8, area = 12, shape = :straight, angle = 0.0)
        -> [ownership => σ, kind => kinds, :chain => links, cluster => ids, :ν => index]

Return one rod in the middle of the lattice of `sys`, for the single-cell runs of
[`StarrussMyxobacteria`](@ref).

# Keywords
- `segments = 8`: the segments of the rod (at least 3).
- `area = 12`: the area of a segment, in sites.
- `shape = :straight`: `:straight`, or `:bent` for a U with two right-angle corners and
  three sides of equal length, the start of the relaxation test. The paper shows its bent
  cell only as a picture.
- `angle = 0.0`: the direction the head points in, in radians from the first axis (for
  `:bent`, the direction of the side that holds the head).

Throws an `ArgumentError` for another shape or fewer than 3 segments.

# Examples
```julia
sys = StarrussMyxobacteria(; name = :rod, lattice = (120, 120), ω = 0.0)
op = starruss_rod_state(sys; segments = 12, shape = :bent)
```

See also [`starruss_state`](@ref).
"""
function starruss_rod_state(
        sys; segments::Integer = 8, area = 12, shape::Symbol = :straight,
        angle::Real = 0.0
    )
    _check_segments(segments, "starruss_rod_state")
    shape in (:straight, :bent) || throw(
        ArgumentError(
            "starruss_rod_state: `shape` must be :straight or :bent, got $(repr(shape))"
        )
    )
    L1, L2 = PottsDynamics.lattice(sys).dims
    mid = (L1 / 2 + L2 / 4, L2 * sqrt(3) / 4)              # the Cartesian middle
    len = segments * sqrt(area)
    h = len / 6
    corners = shape === :straight ? [(len / 2, 0.0), (-len / 2, 0.0)] :
        [(h, h), (-h, h), (-h, -h), (h, -h)]
    c, s = cos(angle), sin(angle)
    path = [Point(mid[1] + c * x - s * y, mid[2] + s * x + c * y) for (x, y) in corners]
    chain = Chains(
        path; segments, width = _segment_width(area), kinds = [:segment], link = :chain
    )
    return _rod_point(layout(chain, sys), segments)
end
