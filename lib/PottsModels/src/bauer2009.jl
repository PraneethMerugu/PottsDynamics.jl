# The VEGF field of Bauer, Jackson & Jiang (2009), Eq. 2, as a plain MTK `PDESystem`.
module Bauer2009Fields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: laplacian, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables V(..) uptake(..) [input = true]

    # `∂V/∂t = D ΔV − λ V − min(V, B)`, with `B` the share of the uptake of a cell at a
    # site (0 in the stroma) and `min(V, B) = V − max(V − B, 0)`; `V = 0` at the parent
    # vessel, `V = S` at the tumor, periodic in y
    function vegf(lattice)
        @parameters D_V = 1956.35 λ_V = 0.01083 S = 0.035
        dom = lattice_domain(t, (x, y), lattice)
        Lx, Ly = maximum(dom[2].domain), maximum(dom[3].domain)
        W, B = V(t, x, y), uptake(t, x, y)
        eq = Dt(W) ~ D_V * laplacian(W) - λ_V * W - (W - max(W - B, 0))
        bcs = [
            V(0, x, y) ~ 0.0, V(t, 0, y) ~ 0.0, V(t, Lx, y) ~ S, V(t, x, 0) ~ V(t, x, Ly),
        ]
        return PDESystem(
            [eq], bcs, dom, [t, x, y], [W, B], [D_V, λ_V, S]; name = :vegf
        )
    end
end

"""
    Bauer2009(; name, lattice = (300, 192), adhesion = NeighborOrder(2),
        chemotaxis = :gain_or_loss, continuity = :face, fluid_matrix = false,
        detached = :center, …)

Build the model of sprouting angiogenesis on a fibrous matrix of Bauer, Jackson and Jiang
(2009): one capillary sprout leaves its parent vessel, climbs a VEGF gradient over a layer
of matrix fibers, and pulls new cells out of the vessel behind it.

One site is 0.5538 μm and 1 MCS is 1 min. The parent vessel is at `x = 1` and the tumor at
the far face. The lattice is closed in `x` and periodic in `y`. A copy takes the state of a
random neighbor in another cell (`UnlikeNeighbor(Moore(1))`).

- **Kinds.** `stroma` (the medium), `vessel` (the wall of the parent vessel, frozen), and
  the endothelial cells `tip`, `stalk` and `proliferating`.
- **Matrix.** The cells move on top of the fibers. The site variable `fiber` is 1 on matrix
  and 0 on interstitial fluid, also under a cell, and a site that a cell leaves is stroma of
  its old type again.
- **Energies.** Eq. 1: contacts `J_ee`, `J_em` (matrix) and `J_ef` (fluid);
  `γ_e (volume − V_target)²`; and `α` for each endothelial cell in more than one piece.
- **Chemotaxis.** A copy adds `−χ χ_kind (V[target] − V[source])`, with the kind of the cell
  that gains the site, or of the cell that loses it to the stroma.
- **VEGF.** Eq. 2: `∂V/∂t = D_V ΔV − λ_V V − min(V, B)`, with `V = 0` at the vessel and
  `V = S` at the tumor. A cell takes up `β` per MCS, shared by its sites.
- **Activation.** A cell feels the gradient from the first MCS on in which its mean VEGF is
  at least `v_a`.
- **Recruitment.** When the cell at the base of the sprout has left the vessel wall
  (`detached`), the wall cell in the same row becomes a `stalk` cell. It starts as one site
  and grows to `A_e`.
- **Proliferation.** A stalk cell that touches the tip becomes `proliferating`. Its target
  area grows from `A_e` to `2A_e` in `cycle` MCS, and then it divides.
- **Degradation** (off by default). The tip turns `degradation` of the matrix sites below it
  into fluid per MCS, on average.

!!! warning "Provisional"
    The paper has no published code and leaves several rules open. The reproduction page
    lists each choice, its evidence, and the checks that fail.

The parameters are those of the 2009 paper. The model of 2007 has another time scale and
other values.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (300, 192)`: the lattice size (structural), see [`bauer2009_dims`](@ref).
- `adhesion = NeighborOrder(2)`: the neighborhood of the contact energy (structural). The
  paper states neither this rule nor `chemotaxis` and `detached`. A screen of 12
  combinations chose them.
- `chemotaxis = :gain_or_loss`: which copies feel the gradient (structural). `:gain` leaves
  out the copies that a cell loses to the stroma. Throws an `ArgumentError` for any other
  value.
- `continuity = :face`: the adjacency of the pieces of a cell, `:face` or `:full`
  (structural).
- `fluid_matrix = false`: `true` adds the energy `J_fm` of the uncovered contacts of matrix
  and fluid (structural). A cell then gains energy when it covers a fiber edge.
- `detached = :center`: when the base has left the wall (structural). `:contact`: no
  endothelial cell touches the wall. `:center`: the center nearest to the wall is more than
  the radius of a resting cell away from the face of the wall. Throws an `ArgumentError`
  for any other value.
- `T = 2.5`, `J_ee = 30.0`, `J_em = 66.0`, `J_ef = 76.0`, `J_fm = 85.0`, `γ_e = 0.8`,
  `α = 300.0`: the temperature and the energies (Table 1).
- `χ = 1.11e6`, `χ_kind`: the chemotactic sensitivity, and its factor per kind (1.45 for
  the tip, 1.42 for a stalk cell, 1.40 for a proliferating cell).
- `v_a = 1.0e-4`: the activation threshold, in pg.
- `β = 1.0e-3`: the uptake of a cell, in pg per MCS.
- `A_e = 256.0`: the resting area, in sites (a disc of 10 μm).
- `cycle = 1080.0`: the cell cycle, 18 h.
- `clock₀ = 0.0`: a recruited cell starts at a random phase, up to this share of the cycle.
- `recruiting = 1.0`: 0 switches the recruitment off.
- `degradation = 0.0`: the matrix sites that the tip degrades per MCS (1 in the paper).
- `D_V = 1956.35`, `λ_V = 0.01083`, `S = 0.035`: the VEGF field, in sites, MCS and pg.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named sprout = Bauer2009()
start = bauer2009_state(; fibers = bauer2009_fibers(0.4; seed = 1))
prob = PottsProblem(sprout, start, (0, 840); seed = 1, capacity = 256,
    field_solver = BackwardEuler())
sol = solve(prob, SequentialCPM(; skip_interior = true); saveat = 60)
```

# References
- Bauer, Jackson & Jiang, PLoS Comput. Biol. 5, e1000445 (2009).

See also [`bauer2009_state`](@ref), [`bauer2009_fibers`](@ref), [`bauer2009_cords`](@ref),
[`bauer2009_dims`](@ref), [`bauer2009_observables`](@ref).
"""
@potts_model Bauer2009 begin
    @structural_parameters begin
        lattice = (300, 192)
        adhesion = NeighborOrder(2)
        chemotaxis = :gain_or_loss
        continuity = :face
        fluid_matrix = false
        detached = :center
    end
    @kinds begin
        stroma
        vessel[frozen]
        tip
        stalk
        proliferating
        endothelial = (tip, stalk, proliferating)
    end
    @parameters begin
        T = 2.5
        J_ee = 30.0
        J_em = 66.0
        J_ef = 76.0
        J_fm = 85.0
        γ_e = 0.8
        α = 300.0
        χ = 1.11e6
        χ_kind[kind] = [0.0, 0.0, 1.45, 1.42, 1.4]
        v_a = 1.0e-4
        β = 1.0e-3
        A_e = 256.0
        cycle = 1080.0
        clock₀ = 0.0
        recruiting = 1.0
        degradation = 0.0
    end
    @variables begin
        fiber(site) = 0.0
        V_target(cell) = ifelse(kind == vessel, 1.0, A_e)
        active(cell) = 0.0
        clock(cell) = 0.0
        base(cell) = 0.0
        x_c(cell) = 0.0
        y_c(cell) = 0.0
        fibers_below(cell) = 0.0
        attached(model) = 1.0
        root_y(model) = 96.5
        recruit(model) = 0.0
    end
    @lattice Lattice(lattice; boundary = (Closed(), Periodic()), neighborhood = adhesion)
    @neighborhoods begin
        proposal = UnlikeNeighbor(Moore(1))
        faces = VonNeumann(1)
    end
    @fields V = Bauer2009Fields.vegf(lattice) (
        Bauer2009Fields.uptake =>
            ifelse(ismember(kind, endothelial), β / volume[owner], 0.0),
    )
    # the wall of the vessel stands for the edge of the domain: its contacts cost nothing
    @energy begin
        contacts => ifelse(
            (kind == vessel) | (neighbor_kind == vessel), 0.0,
            ifelse(
                (owner != 0) & (neighbor_owner != 0), J_ee,
                ifelse(ifelse(owner == 0, fiber, neighbor(fiber)) > 0.5, J_em, J_ef)
            )
        )
        cells(endothelial) => γ_e * (volume - V_target)^2
        cells(endothelial) => α * (pieces(; adjacency = continuity) > 1)
    end
    if fluid_matrix
        # J_fm on the pairs of a matrix and a fluid site that are both uncovered: half of
        # the pairs of each uncovered site, less half of those with a covered neighbor
        @energy begin
            sites => ifelse(owner == 0, J_fm / 2, 0.0) *
                count(fiber[n] != fiber[site] for n in adhesion(site))
            contacts => ifelse(
                ((owner == 0) | (neighbor_owner == 0)) & (fiber != neighbor(fiber)),
                -J_fm / 2, 0.0
            )
        end
    end
    chemotaxis in (:gain, :gain_or_loss) || throw(
        ArgumentError(
            "Bauer2009: `chemotaxis` must be :gain or :gain_or_loss, got \
            $(repr(chemotaxis))"
        )
    )
    if chemotaxis === :gain
        @drive copy => -χ * ifelse(new != 0, active[new] * χ_kind[kind[new]], 0.0) *
            (V[target] - V[source])
    else
        @drive copy => -χ * ifelse(
            new != 0, active[new] * χ_kind[kind[new]], active[old] * χ_kind[kind[old]]
        ) * (V[target] - V[source])
    end

    detached in (:contact, :center) || throw(
        ArgumentError(
            "Bauer2009: `detached` must be :contact or :center, got $(repr(detached))"
        )
    )
    @before_mcs active ~ max(
        Pre(active), (kind ∈ endothelial) & (integral(V) / volume >= v_a)
    )
    @after_mcs begin
        clock ~ Pre(clock) + (kind == proliferating)
        V_target ~ ifelse(
            kind == proliferating, A_e * (1 + min(clock / cycle, 1.0)), Pre(V_target)
        )
        # each matrix site below the tip is lost with the same probability
        fibers_below ~ integral(Pre(fiber))
        fiber ~ ifelse(
            (kind == tip) & (rand() * fibers_below[owner] < degradation), 0.0, Pre(fiber)
        )
        # the wall cell nearest to the row `root_y` follows a base cell that has left
        recruit ~ ifelse(
            (attached == 0) & (recruiting > 0),
            argmax(-abs(y_c[c] - root_y) for c in cells(vessel)), 0
        )
    end
    if detached === :contact
        # the sites at the wall and their mean row, kept from the last contact
        at_wall = position[1] < 2.5
        @after_mcs begin
            base ~ integral(at_wall)
            y_c ~ integral(ifelse(at_wall, position[2], 0.0)) / max(base, 1.0)
            attached ~ sum(base[c] for c in cells(endothelial))
            root_y ~ ifelse(
                attached > 0,
                sum(base[c] * y_c[c] for c in cells(endothelial)) / max(attached, 1.0),
                Pre(root_y)
            )
        end
    else
        # the endothelial cell whose center is nearest to the wall, and its row
        @after_mcs begin
            x_c ~ centroid(1)
            y_c ~ centroid(2)
            base ~ id == argmax(-x_c[c] for c in cells(endothelial))
            # from the face of the wall, x = 1.5: a resting disc at the wall is attached
            attached ~ minimum(x_c[c] for c in cells(endothelial)) - 1.5 <= sqrt(A_e / π)
            root_y ~ sum(base[c] * y_c[c] for c in cells(endothelial))
        end
    end
    @transition cells(vessel) => stalk when = id == recruit, V_target => A_e,
        clock => clock₀ * cycle * rand()
    @transition cells(stalk) => proliferating when =
        count(neighbor_kind == tip for _ in contacts(faces)) > 0
    @divide cells(proliferating) when = (clock >= cycle) & (volume >= 2A_e),
        along = minor_axis(), clock => 0.0, V_target => A_e
    @observed begin
        n_cells ~ count(true for c in cells(endothelial))
        sprout_sites ~ sum(volume for c in cells(endothelial))
    end
    @sweep Metropolis(; temperature = T)
end

"""
    bauer2009_dims(; domain = (166.0, 106.0), spacing = 0.5538) -> (X, Y)

Return the lattice size of [`Bauer2009`](@ref) for a `domain` in μm, with sites of `spacing`
μm, rounded to a multiple of 4. The defaults give the paper's domain on 300 × 192 sites.

The paper does not state the size of a site. 0.5538 μm is inferred from its figures, and the
rates and areas of the model hold for it only.

# Examples
```jldoctest
julia> using PottsModels

julia> bauer2009_dims()
(300, 192)
```
"""
function bauer2009_dims(; domain = (166.0, 106.0), spacing = 0.5538)
    length(domain) == 2 && all(>(0), domain) && spacing > 0 || throw(
        ArgumentError(
            "bauer2009_dims: `domain` must be two positive lengths and `spacing` \
            positive, got $domain, $spacing"
        )
    )
    return Tuple(4 .* round.(Int, domain ./ (4spacing)))
end

"""
    bauer2009_fibers(ρ; lattice = (300, 192), seed = 1,
        angles = (0, 30, -30, 45, -45, 60, -60, 90), len = 6) -> BitMatrix

Return a random fiber matrix for [`bauer2009_state`](@ref): `true` on matrix sites, which
are the share `ρ` of the lattice, and `false` on fluid.

The bundles are 2 sites (1.1 μm) thick and `len` sites long, at random places and at
directions drawn from `angles`, in degrees from the VEGF gradient. They may cross
([`Fibers`](@ref)). The paper gives the thickness and the angles. It does not give the
length: 6 sites is the median of the straight bundles in its Fig. 3A.

# Arguments
- `ρ::Real`: the matrix density, from 0 to 1.

# Keywords
- `lattice = (300, 192)`: the lattice size.
- `seed = 1`: the seed of the bundles.
- `angles`: the directions. `(0,)` aligns the matrix with the gradient, `(90,)` sets it
  across, and `(0, 90)` mixes both.
- `len = 6`: the length of a bundle, in sites.

# Examples
```jldoctest
julia> using PottsModels

julia> m = bauer2009_fibers(0.4);

julia> size(m), round(count(m) / length(m); digits = 2)
((300, 192), 0.4)
```

See also [`bauer2009_cords`](@ref).
"""
function bauer2009_fibers(
        ρ::Real; lattice = (300, 192), seed::Integer = 1,
        angles = (0, 30, -30, 45, -45, 60, -60, 90), len::Real = 6
    )
    0 <= ρ <= 1 ||
        throw(ArgumentError("bauer2009_fibers: the density must be in [0, 1], got $ρ"))
    ρ == 0 && return falses(lattice)
    ρ == 1 && return trues(lattice)
    bundles = Fibers(
        :matrix; length = len, width = 2, angles = [deg2rad(float(a)) for a in angles],
        density = ρ, seed, splits = :allow
    )
    geometry = Lattice(lattice; boundary = (Closed(), Periodic()))
    return BitMatrix(layout(bundles, geometry)[1].second .> 0)
end

"""
    bauer2009_cords(pattern::Symbol; lattice = (300, 192)) -> BitMatrix

Return a patterned matrix of Bauer et al. (2009, Fig. 5) for [`bauer2009_state`](@ref):
`true` on the cords.

| `pattern` | Cords | Panel |
|:--|:--|:--|
| `:wide` | along the gradient, 13 sites (7.2 μm) thick, about 60 sites apart | B |
| `:thin` | along the gradient, 4 sites (2.2 μm) thick, 24 sites apart | C |
| `:across` | across the gradient, 4 sites (2.2 μm) thick, 16 sites apart | D |
| `:crossed` | at ±45°, 4 sites wide along `x`, 24 sites apart along `x` | E |

The paper gives the thicknesses of B, C and D. The spacings and the width of E are measured
on the figure. Panel A is `bauer2009_cords(:wide) .| bauer2009_fibers(0.4)`.

Throws an `ArgumentError` for another `pattern`.

# Examples
```jldoctest
julia> using PottsModels

julia> findall(bauer2009_cords(:thin)[1, :])[1:5] == [21, 22, 23, 24, 45]
true
```

See also [`bauer2009_fibers`](@ref).
"""
function bauer2009_cords(pattern::Symbol; lattice = (300, 192))
    length(lattice) == 2 ||
        throw(ArgumentError("bauer2009_cords: the lattice must be 2D, got $lattice"))
    X, Y = lattice
    cord = if pattern === :wide
        n = max(1, round(Int, (Y - 13) / 59.7))         # evenly spaced, from edge to edge
        starts = [round(Int, (Y - 13) * k / n) for k in 0:n]
        (x, y) -> any(s -> 0 < y - s <= 13, starts)
    elseif pattern === :thin
        (x, y) -> mod(y - 1, 24) >= 20
    elseif pattern === :across
        (x, y) -> mod(x - 1, 16) < 4
    elseif pattern === :crossed
        (x, y) -> mod(x + y, 24) < 4 || mod(x - y, 24) < 4
    else
        throw(
            ArgumentError(
                "bauer2009_cords: `pattern` must be :wide, :thin, :across or :crossed, \
                got $(repr(pattern))"
            )
        )
    end
    return BitMatrix(cord(x, y) for x in 1:X, y in 1:Y)
end

# The steady state of Eq. 2 without uptake on the lattice: `V = 0` and `V = S` at the faces,
# half a site beyond the first and last sites
function _bauer2009_vegf((X, Y); D_V = 1956.35, λ_V = 0.01083, S = 0.035)
    κ = acosh(1 + λ_V / (2D_V))
    A = S / (sinh(κ * X) * cosh(κ / 2))
    return [A * sinh(κ * (x - 0.5)) for x in 1:X, _ in 1:Y]
end

"""
    bauer2009_state(; lattice = (300, 192), fibers = bauer2009_fibers(0.4; lattice),
        row = lattice[2] / 2) -> Vector{Pair}

Return the start of [`Bauer2009`](@ref): one activated tip cell that has budded from the
parent vessel, on a matrix, with the steady VEGF profile.

- **Vessel.** The column `x = 1`: one frozen cell per site (cells `1:Y`).
- **Tip.** Cell `Y + 1`, a disc of about 256 sites (10 μm) that touches the vessel.
- **Matrix.** `fibers`, `true` on matrix sites.
- **VEGF.** The steady state of Eq. 2 without uptake, for the default parameters.

# Keywords
- `lattice = (300, 192)`: the 2D lattice size.
- `fibers`: the matrix, from [`bauer2009_fibers`](@ref) or [`bauer2009_cords`](@ref).
- `row = lattice[2] / 2`: the `y` of the center of the tip.

Throws an `ArgumentError` for a lattice that is not 2D or has fewer than 24 sites on an
axis, a matrix of another size, and a `row` off the lattice.

# Returns
- `Vector{Pair}`: the operating point, with `ownership`, `kind`, `:fiber`, `:root_y` and
  `:V`.

# Examples
```jldoctest
julia> using PottsModels

julia> σ, kinds = last.(bauer2009_state()[1:2]);

julia> count(==(:vessel), kinds), kinds[end], count(==(193), σ)
(192, :tip, 256)
```

See also [`bauer2009_dims`](@ref).
"""
function bauer2009_state(;
        lattice = (300, 192), fibers = bauer2009_fibers(0.4; lattice),
        row::Real = lattice[2] / 2
    )
    length(lattice) == 2 && minimum(lattice) >= 24 || throw(
        ArgumentError(
            "bauer2009_state: the lattice must be 2D with at least 24 sites per axis, got \
            $lattice"
        )
    )
    size(fibers) == Tuple(lattice) || throw(
        ArgumentError(
            "bauer2009_state: `fibers` must have the size $lattice of the lattice, got \
            $(size(fibers))"
        )
    )
    X, Y = lattice
    1 <= row <= Y ||
        throw(ArgumentError("bauer2009_state: `row` must be in 1:$Y, got $row"))
    σ = zeros(Int32, X, Y)
    σ[1, :] .= 1:Y
    cy = floor(Int, row) + 0.5
    for x in 2:19, j in -10:10
        y = floor(Int, cy) + j
        (x - 10.5)^2 + (y - cy)^2 <= 82 && (σ[x, mod1(y, Y)] = Y + 1)
    end
    kinds = [fill(:vessel, Y); :tip]
    return [
        ownership => σ, kind => kinds, :fiber => float.(fibers), :root_y => cy,
        :V => _bauer2009_vegf((X, Y)),
    ]
end

"""
    bauer2009_observables(u; spacing = 0.5538) -> NamedTuple

Return the measures of Bauer et al. (2009) for one state `u` of [`Bauer2009`](@ref).

Lengths are in μm, with sites of `spacing` μm. The sprout is the set of all endothelial
sites.

# Returns
- `NamedTuple`:
  - `tip_x`: the largest distance of the tip cell from the vessel wall;
  - `front_x`: the largest distance of any endothelial cell from the wall;
  - `cells`: the number of endothelial cells;
  - `recruited`: the number of cells that came from the vessel;
  - `thickness`: the mean width of the sprout across the gradient
    ([`Analysis.sprout_thickness`](@ref PottsModels.Analysis.sprout_thickness));
  - `cell_length`: the mean, over the cells, of the larger side of the bounding box;
  - `area`: the mean area of a cell, in sites;
  - `parts`: the number of connected parts of the sprout (face neighbors);
  - `branches`, `loops`: the side shoots of at least 10 μm and the closed loops of the
    skeleton of the sprout
    ([`Analysis.skeleton_counts`](@ref PottsModels.Analysis.skeleton_counts)).

# Examples
```jldoctest
julia> using PottsModels, PottsDynamics

julia> @named sprout = Bauer2009(; lattice = (48, 48));

julia> prob = PottsProblem(
           sprout, bauer2009_state(; lattice = (48, 48)), (0, 1);
           field_solver = BackwardEuler()
       );

julia> bauer2009_observables(prob.u0).cells
1
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function bauer2009_observables(u; spacing::Real = 0.5538)
    σ, k = Array(u.ownership), Array(u.cell.kind)
    X, Y = size(σ)
    ec = [c for c in eachindex(k) if k[c] >= 2 && u.cell.volume[c] > 0]
    isec(c) = c > 0 && k[c] >= 2
    mask = isec.(σ)
    # the rows from the widest empty gap on, so that no sprout lies across the periodic edge
    turn = _empty_row(mask)
    σ, mask = circshift(σ, (0, -turn)), circshift(mask, (0, -turn))
    tip_x = front_x = 0
    low, high = Dict{Int, NTuple{2, Int}}(), Dict{Int, NTuple{2, Int}}()
    for I in CartesianIndices(σ)
        mask[I] || continue
        c, x = Int(σ[I]), Tuple(I)
        low[c] = min.(get(low, c, x), x)
        high[c] = max.(get(high, c, x), x)
        front_x = max(front_x, x[1])
        k[c] == 2 && (tip_x = max(tip_x, x[1]))
    end
    n = length(ec)
    half = isempty(ec) ? 0.0 : Analysis.sprout_thickness(mask) / 2
    skeleton = Analysis.skeletonize(mask)
    # a bud of 10 μm from the edge of the body, as a length on the skeleton (which starts at
    # the center line of the body and ends about half a bud width short)
    counts = Analysis.skeleton_counts(skeleton; min_length = 10 / spacing + half / 2)
    return (;
        tip_x = spacing * max(tip_x - 1, 0), front_x = spacing * max(front_x - 1, 0),
        cells = n, recruited = count(c -> c <= Y, ec),
        thickness = 2half * spacing,
        cell_length = n == 0 ? NaN :
            spacing * sum(c -> maximum(high[c] .- low[c]) + 1, ec) / n,
        area = n == 0 ? NaN : count(mask) / n,
        parts = _parts(mask), counts.branches, counts.loops,
    )
end

# the last row of the longest run of rows without a set site (periodic in y), or 0
function _empty_row(mask)
    Y = size(mask, 2)
    empty = [!any(view(mask, :, y)) for y in 1:Y]
    best = last_row = run = 0
    for y in 1:2Y
        run = empty[mod1(y, Y)] ? run + 1 : 0
        run > best && ((best, last_row) = (run, mod1(y, Y)))
    end
    return mod(last_row, Y)
end

# the number of face-connected parts of a mask
function _parts(mask)
    left, n = copy(mask), 0
    stack = CartesianIndex{2}[]
    for I in CartesianIndices(mask)
        left[I] || continue
        n += 1
        left[I] = false
        push!(stack, I)
        while !isempty(stack)
            J = pop!(stack)
            for o in ((1, 0), (-1, 0), (0, 1), (0, -1))
                K = J + CartesianIndex(o)
                checkbounds(Bool, left, K) && left[K] || continue
                left[K] = false
                push!(stack, K)
            end
        end
    end
    return n
end
