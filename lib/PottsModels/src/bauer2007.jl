# The VEGF field of Bauer, Jackson & Jiang (2007), Eq. 1, as a plain MTK `PDESystem`.
module Bauer2007Fields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: laplacian, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables V(..) ec(..)::Bool [input = true]

    # `∂V/∂t = D ΔV − λ V − B`, with `B = min(V, β) = V − max(V − β, 0)` on endothelial
    # sites; `V = 0` at the parent vessel, `V = S` at the tumor, periodic in y
    function vegf(lattice)
        @parameters D_V = 117381.0 λ_V = 0.6498 β = 2.34375e-4 S = 0.035
        dom = lattice_domain(t, (x, y), lattice)
        Lx, Ly = maximum(dom[2].domain), maximum(dom[3].domain)
        W = V(t, x, y)
        eq = Dt(W) ~ D_V * laplacian(W) - λ_V * W - (W - max(W - β, 0)) * ec(t, x, y)
        bcs = [
            V(0, x, y) ~ 0.0, V(t, 0, y) ~ 0.0, V(t, Lx, y) ~ S, V(t, x, 0) ~ V(t, x, Ly),
        ]
        return PDESystem(
            [eq], bcs, dom, [t, x, y], [W, ec(t, x, y)], [D_V, λ_V, β, S]; name = :vegf
        )
    end
end

"""
    Bauer2007(; name, lattice = (300, 192), buds = 1, proliferation = :region, …)

Build the model of tumor-induced sprouting angiogenesis of Bauer, Jackson and Jiang (2007):
endothelial cells leave a parent vessel, follow VEGF through a stroma of matrix fibers,
fluid and tissue cells, and divide behind the leading cell.

One site is 0.5538 μm and 1 MCS is 1 h. The parent vessel is at `x = 0` and the tumor at
the far face; the lattice is closed in `x` and periodic in `y`. A copy takes the state of a
neighbor in another cell (`UnlikeNeighbor(Moore(1))`).

- **Kinds.** `fluid`, `matrix`, `tissue`, and the endothelial cells `tip`, `stalk`,
  `proliferating` and `inactive`. As in the paper, all fluid is one cell and all matrix is
  one cell. The kind `medium` is not used.
- **Energies.** Eq. 2: contacts `J` (Table 1), and `γ (volume − target)²` of the endothelial
  and tissue cells. The target of a proliferating cell is twice `A_e`.
- **Chemotaxis.** Eq. 3: a copy won by the tip cell adds `μ (V[target] − V[source])`.
- **Who may copy.** Endothelial cells. Fluid fills only sites that an endothelial cell
  gives up (`refill`). Matrix and tissue never copy.
- **VEGF.** Eq. 1: `∂V/∂t = D_V ΔV − λ_V V − min(V, β)` on endothelial sites, with `V = 0`
  at the vessel and `V = S` at the tumor.
- **Roles**, once per MCS. A cell with a mean VEGF below `v_a` is `inactive`: it neither
  gains nor loses sites. The active cell with the largest mean `x` is the tip of its bud. A
  proliferating cell does not migrate.
- **Proliferation.** With `:region`, one cell of each bud at a time runs a cell cycle: the
  one nearest to `d_p` sites behind the tip, or the tip itself with `d_p = 0`. With
  `:vegf`, every active cell with a mean VEGF of at least `v_p` does, except the tip. A cell
  that is alone always may.
- **Division** after `cycle` MCS and at `2 doubled A_e` sites, across the long axis.
- **Degradation.** The tip turns `k_deg` adjacent matrix sites per MCS into fluid, on
  average.

!!! warning "Provisional: the sprouts are too short and too wide"
    The cells divide at the paper's rate, but they form a broad front in place of a thin
    sprout, and with `proliferation = :vegf` the first cell does not divide. The
    reproduction page has the comparison, and the choices made where the paper is silent.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (300, 192)`: the lattice size (structural), see [`bauer2007_dims`](@ref).
- `buds = 1`: the number of buds (structural). Each has its own tip.
- `proliferation = :region`: `:region` or `:vegf` (structural). Throws an `ArgumentError`
  for any other value.
- `adhesion = NeighborOrder(2)`: the neighborhood of the contact energy (structural).
- `chemotaxis = :gain`: `:gain` counts copies that the tip wins, `:gain_or_loss` also those
  it loses (structural). Throws an `ArgumentError` for any other value.
- `T = 0.01`, `J`, `γ_e = 0.7`, `γ_t = 0.8`, `μ = -1.5e5`: Table 1, with the elasticities of
  the paper's Figs. 3 and 5.
- `A_e = 256.0`: the resting area of an endothelial cell, in sites (10 μm across).
- `γ_m = 0.0`, `γ_f = 0.0`: the elasticity of the matrix and of the fluid as a whole. The
  paper prints 0.4 and 0.1.
- `v_a = 1.0e-4`, `v_p = 5.0e-3`: the activation and proliferation thresholds.
- `cycle = 18.0`, `doubled = 0.9`: the cell cycle, and the share of the doubled area that a
  division needs.
- `d_p = 16.0`: the distance of the proliferating cell behind the tip, in sites. With
  `0` the leading cell itself proliferates. There is then almost never a `tip`, and so
  almost no degradation.
- `both = 0.0`: `1.0` lets a proliferating cell migrate too.
- `k_deg = 1.0`: the matrix sites that a tip degrades per MCS.
- `refill = 1.0`: `0.0` forbids fluid to fill vacated sites.
- `D_V = 117381.0`, `λ_V = 0.6498`, `β = 2.34375e-4`, `S = 0.035`: the VEGF field.
  `β` is the paper's uptake per cell over `A_e` sites. `D_V = λ_V = 0` is VEGF bound to the
  matrix without a source.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
using PottsDynamics.LatticePDE: LatticePCG
@named sprout = Bauer2007()
prob = PottsProblem(sprout, bauer2007_state(), (0, 398); seed = 1, capacity = 64,
    field_solver = BackwardEuler(; linsolve = LatticePCG(; maxiters = 200)))
sol = solve(prob, SequentialCPM(); save_everystep = false)
bauer2007_observables(sol.u[end]; mcs = 398)
```

# References
- Bauer, Jackson & Jiang, Biophys. J. 92, 3105–3121 (2007).

See also [`bauer2007_state`](@ref), [`bauer2007_dims`](@ref),
[`bauer2007_observables`](@ref).
"""
@potts_model Bauer2007 begin
    @structural_parameters begin
        lattice = (300, 192)
        buds = 1
        proliferation = :region
        adhesion = NeighborOrder(2)
        chemotaxis = :gain
    end
    @kinds begin
        medium
        fluid
        matrix
        tissue
        tip
        stalk
        proliferating
        inactive
        endothelial = (tip, stalk, proliferating, inactive)
    end
    @parameters begin
        T = 0.01
        A_e = 256.0
        γ_e = 0.7
        γ_t = 0.8
        γ_m = 0.0
        γ_f = 0.0
        μ = -1.5e5
        v_a = 1.0e-4
        v_p = 5.0e-3
        cycle = 18.0
        doubled = 0.9
        d_p = 16.0
        both = 0.0
        k_deg = 1.0
        refill = 1.0
        J[kind, kind] = [
            0 0 0 0 0 0 0 0
            0 35 35 32 32 32 32 32
            0 35 5 30 16 16 16 16
            0 32 30 2 31 31 31 31
            0 32 16 31 1 1 1 1
            0 32 16 31 1 1 1 1
            0 32 16 31 1 1 1 1
            0 32 16 31 1 1 1 1
        ]
    end
    @variables begin
        bud(cell) = 1.0
        A_rest(cell)
        clock(cell) = 0.0
        x_c(cell) = 0.0
        V_c(cell) = 0.0
        active(cell) = 1.0
        front(cell) = 0.0
        lead(cell) = 0.0
        zone(cell) = 0.0
        pick(cell) = 0.0
        pore(cell)::CellRef
        rim(cell) = 0.0
    end
    @initialization_equations A_rest ~ volume
    @lattice Lattice(lattice; boundary = (Closed(), Periodic()), neighborhood = adhesion)
    @neighborhoods begin
        proposal = UnlikeNeighbor(Moore(1))
        ring = Moore(1)
    end
    @fields V = Bauer2007Fields.vegf(lattice) (
        Bauer2007Fields.ec => ismember(kind, endothelial),
    )
    @energy begin
        contacts => J[kind, neighbor_kind]
        cells(endothelial) =>
            γ_e * (volume - A_e * ifelse(kind == proliferating, 2, 1))^2
        cells(tissue) => γ_t * (volume - A_rest)^2
        cells(matrix) => γ_m * (volume - A_rest)^2
        cells(fluid) => γ_f * (volume - A_rest)^2
    end
    wins = (kind[new] == tip) | ((kind[new] == proliferating) & (both > 0.5))
    loses = (kind[old] == tip) | ((kind[old] == proliferating) & (both > 0.5))
    chemotaxis in (:gain, :gain_or_loss) || throw(
        ArgumentError(
            "Bauer2007: `chemotaxis` must be :gain or :gain_or_loss, got \
            $(repr(chemotaxis))"
        )
    )
    counts = chemotaxis === :gain ? wins : wins | loses
    @drive copy => ifelse(counts, μ * (V[target] - V[source]), 0.0)
    @constraint (kind[new] ∈ endothelial) |
        ((kind[new] == fluid) & (kind[old] ∈ endothelial) & (refill > 0.5))
    @constraint (kind[new] != inactive) & (kind[old] != inactive)

    proliferation in (:region, :vegf) || throw(
        ArgumentError(
            "Bauer2007: `proliferation` must be :region or :vegf, got \
            $(repr(proliferation))"
        )
    )
    far = 1.0e6
    # over the cells of the same bud: the maximum of `x`, and whether this cell has it
    highest(x) = sum(
        ifelse(
            bud == b, maximum(ifelse(bud == b, x, -far) for c in cells(endothelial)), 0.0
        ) for b in 1:buds
    )
    is_highest(x) = sum(
        ifelse(
            (bud == b) & (x > -far),
            id == argmax(ifelse(bud == b, x, -far) for c in cells(endothelial)), false
        ) for b in 1:buds
    )
    in_bud(p) = sum(
        ifelse(bud == b, count(p & (bud == b) for c in cells(endothelial)), 0)
            for b in 1:buds
    )
    tip_grows = (proliferation === :region) & (d_p <= 0)
    done = (active > 0) & (clock >= cycle) & (volume >= 2 * doubled * A_e)
    @after_mcs begin
        x_c ~ centroid(1)
        V_c ~ integral(V) / volume
        active ~ (kind ∈ endothelial) & (V_c >= v_a)
        clock ~ ifelse(kind == proliferating, Pre(clock) + 1, 0.0)
        # the leading active cell of each bud; a proliferating cell does not migrate
        front ~ ifelse((active > 0) & ((kind != proliferating) | tip_grows), x_c, -far)
        lead ~ is_highest(front)
    end
    if proliferation === :region
        # one cell of each bud at a time: the one nearest to `d_p` behind the leading cell
        @after_mcs begin
            zone ~ ifelse(
                (active > 0) & (kind != proliferating),
                -abs(highest(front) - x_c - d_p) -
                    ifelse((lead > 0) & (d_p > 0), far / 2, 0.0),
                -far
            )
            pick ~ is_highest(zone) & (in_bud(kind == proliferating) == 0)
        end
    else
        # every active cell with enough VEGF, but not the leading one, unless it is alone
        @after_mcs pick ~ (active > 0) & (kind != proliferating) & (V_c >= v_p) &
            ((lead == 0) | (in_bud(active > 0) == 1))
    end
    @transition cells(tip, stalk, proliferating) => inactive when = active == 0,
        clock => 0.0
    @transition cells(proliferating) => stalk when = done, clock => 0.0
    @transition cells(tip, stalk, inactive) => proliferating when = pick > 0, clock => 1.0
    @transition cells(stalk, inactive) => tip when = lead > 0
    @transition cells(tip) => stalk when = lead == 0
    @transition cells(inactive) => stalk when = active > 0
    @divide cells(proliferating) when = done, along = minor_axis()

    # the tip turns matrix sites next to it into fluid, `k_deg` of them per MCS on average
    touches_tip = any(kind[n] == tip for n in ring(site))
    @after_mcs begin
        pore ~ ifelse(kind == matrix, argmax(volume for c in cells(fluid)), 0)
        rim ~ integral((kind == matrix) & touches_tip)
    end
    @convert_sites degradation cells(matrix) begin
        to = pore
        at = touches_tip
        p = k_deg * count(kind == tip for c in cells(endothelial)) / max(rim[owner], 1)
    end
    @observed begin
        n_cells ~ count(true for c in cells(endothelial))
        sprout_sites ~ sum(volume for c in cells(endothelial))
    end
    @sweep Metropolis(; temperature = T)
end

"""
    bauer2007_dims(; buds = 1) -> (X, Y)

Return the lattice size of [`Bauer2007`](@ref): `(300, 192)`, the paper's 166 × 106 μm, for
one bud, and `(300, 576)`, its 166 × 318 μm, for more.

# Examples
```jldoctest
julia> using PottsModels

julia> bauer2007_dims(; buds = 5)
(300, 576)
```
"""
bauer2007_dims(; buds::Integer = 1) = (300, buds == 1 ? 192 : 576)

# lower-left corners of the 27 tissue cells on 300 x 192 sites, read off Fig 2
const _BAUER_TISSUE = (
    (17, 164), (17, 39), (17, 112), (33, 66), (38, 130), (40, 6), (81, 168), (81, 46),
    (81, 113), (97, 65), (109, 133), (109, 5), (145, 38), (145, 99), (145, 170),
    (162, 132), (166, 67), (177, 16), (209, 39), (209, 163), (209, 112), (239, 130),
    (240, 14), (241, 70), (273, 172), (273, 97), (273, 33),
)

# The steady state of Eq. 1 without uptake on the lattice: `V = 0` and `V = S` at the faces,
# half a site beyond the first and last sites
function _bauer_vegf(lattice; D_V = 117381.0, λ_V = 0.6498, S = 0.035)
    X = lattice[1]
    κ = acosh(1 + λ_V / (2 * D_V))
    A = S / (sinh(κ * X) * cosh(κ / 2))
    return [A * sinh(κ * (x - 0.5)) for x in 1:X, _ in 1:lattice[2]]
end

# the first row of bud `b`: a pitch of 96 rows (Fig 7), or the middle of a low lattice
_bauer_row(Y, b) = min(80, (Y - 16) ÷ 2 + 1) + 96 * (b - 1)

"""
    bauer2007_state(; buds = 1, lattice = bauer2007_dims(; buds), fibers = true,
        tissue = true, seed = 1, fraction = 0.37, len = 7) -> Vector{Pair}

Return the start of [`Bauer2007`](@ref): one 16 × 16 endothelial cell per bud on the vessel
wall, in the stroma of the paper's Fig. 2, with the steady VEGF profile.

- **Tissue.** 27 cells of 16 × 16 sites, at the places of Fig. 2, read off the figure. A
  taller lattice repeats them every 192 rows, as in Fig. 7.
- **Matrix.** Bundles 2 sites (1.1 μm) wide and `len` long, at random places and at 12
  angles from 0 to 165°, until they cover `fraction` of the lattice ([`Fibers`](@ref)).
- **VEGF.** The steady state of Eq. 1 without uptake, for the default parameters.

# Keywords
- `buds = 1`: the number of buds, 96 rows apart. Give the same number to the model.
- `lattice`: the 2D lattice size. A small one keeps the tissue cells that fit.
- `fibers = true`, `tissue = true`: `false` leaves the fibers or the tissue cells out.
- `seed = 1`: the seed of the fibers.
- `fraction = 0.37`, `len = 7`: the matrix fraction and the bundle length in sites.

Throws an `ArgumentError` for a lattice that is not 2D or is too small, for buds that do not
fit, and for a `fraction` outside `[0, 1)`.

# Returns
- `Vector{Pair}`: the operating point, with `ownership`, `kind`, `:bud` and `:V`.

# Examples
```jldoctest
julia> using PottsModels

julia> σ, kinds = last.(bauer2007_state()[1:2]);

julia> size(σ), count(==(:tissue), kinds), count(==(:tip), kinds)
((300, 192), 27, 1)
```

See also [`Bauer2007`](@ref).
"""
function bauer2007_state(;
        buds::Integer = 1, lattice = bauer2007_dims(; buds), fibers::Bool = true,
        tissue::Bool = true, seed::Integer = 1, fraction::Real = 0.37, len::Real = 7
    )
    length(lattice) == 2 && minimum(lattice) >= 24 || throw(
        ArgumentError(
            "bauer2007_state: the lattice must be 2D with at least 24 sites per axis, got \
            $lattice"
        )
    )
    0 <= fraction < 1 || throw(
        ArgumentError("bauer2007_state: fraction must be in [0, 1), got $fraction")
    )
    X, Y = lattice
    buds >= 1 && _bauer_row(Y, buds) + 15 <= Y || throw(
        ArgumentError("bauer2007_state: $buds buds do not fit on $lattice")
    )
    stroma = Any[Fill(:fluid)]
    # the bundles cut the fluid into pores, and both stay one cell
    fibers && fraction > 0 && push!(
        stroma, Fibers(
            :matrix; length = len, width = 2, angles = [k * π / 12 for k in 0:11],
            density = fraction, seed, splits = :allow
        )
    )
    geometry = Lattice(lattice; boundary = (Closed(), Periodic()))
    σ, kinds = last.(layout(overlay(stroma...), geometry))
    ground = length(kinds)
    bud = ones(ground)
    function square!(x, y, k, b)
        push!(kinds, k)
        push!(bud, b)
        σ[x:(x + 15), y:(y + 15)] .= length(kinds)
        return nothing
    end
    foreach(b -> square!(1, _bauer_row(Y, b), :tip, float(b)), 1:buds)
    if tissue
        for k in 0:(cld(Y, 192) - 1), (x, y) in _BAUER_TISSUE
            free = x + 15 <= X && y + 192k + 15 <= Y &&
                all(<=(ground), view(σ, x:(x + 15), (y + 192k):(y + 192k + 15)))
            free && square!(x, y + 192k, :tissue, 1.0)
        end
    end
    return [ownership => σ, kind => kinds, :bud => bud, :V => _bauer_vegf(lattice)]
end

# Fill the holes of a mask with fewer than `least` sites: drops of fluid inside a sprout.
function _bauer_fill(mask, least)
    out, seen = copy(mask), copy(mask)
    for i in CartesianIndices(mask)
        seen[i] && continue
        seen[i] = true
        hole = [i]
        k = 1
        while k <= length(hole)
            for o in ((1, 0), (-1, 0), (0, 1), (0, -1))
                j = hole[k] + CartesianIndex(o)
                checkbounds(Bool, mask, j) && !seen[j] && (seen[j] = true; push!(hole, j))
            end
            k += 1
        end
        length(hole) < least && (out[hole] .= true)
    end
    return out
end

# The ends of a sprout: the maxima of the distance from the vessel wall (4-neighbor steps
# inside the mask) that rise at least `rise` steps above the path to a farther maximum.
# Returns `(ends, distance)`; a site that the wall does not reach has distance -1.
function _bauer_ends(mask, rise)
    dist = fill(-1, size(mask))
    order = [i for i in CartesianIndices(mask) if mask[i] && i[1] <= 3]
    dist[order] .= 0
    around = CartesianIndex.(((1, 0), (-1, 0), (0, 1), (0, -1)))
    k = 1
    while k <= length(order)
        for o in around
            j = order[k] + o
            checkbounds(Bool, mask, j) && mask[j] && dist[j] < 0 || continue
            dist[j] = dist[order[k]] + 1
            push!(order, j)
        end
        k += 1
    end
    parent = Dict{CartesianIndex{2}, CartesianIndex{2}}()
    function peak(i)
        while parent[i] != i
            i = parent[i]
        end
        return i
    end
    ends = isempty(order) ? 0 : 1
    for i in Iterators.reverse(order)                 # from the far sites to the wall
        parent[i] = i
        for o in around
            haskey(parent, i + o) || continue
            a, b = peak(i), peak(i + o)
            a == b && continue
            dist[a] < dist[b] && ((a, b) = (b, a))
            dist[b] - dist[i] >= rise && (ends += 1)
            parent[b] = a
        end
    end
    return ends, dist
end

"""
    bauer2007_observables(u; mcs, spacing = 0.5538) -> NamedTuple
    bauer2007_observables(σ, kinds, bud = ones(length(kinds)); mcs, spacing) -> NamedTuple

Return the sprout measures of one state of [`Bauer2007`](@ref) at time `mcs`.

- `cells`, `sites`: the endothelial cells, and the sites they cover.
- `length` (μm): from the center of the first cell at the start to the center of the leading
  cell, the paper's sprout length. With several buds it is their mean.
- `speed` (μm/day): `length` over the time.
- `diameter` (μm): the mean width of a strand across `x`, with holes smaller than one cell
  filled. Where a line across `x` crosses two strands, it counts the mean of their widths,
  not the sum (`PottsModels.Analysis.sprout_thickness`). On the four sprouts of the paper's
  Fig. 6 this gives 14.4, 15.2, 18.0 and 19.5 μm; the means of its Table 2 are 14.2, 14.4,
  19.1 and 19.3 μm.
- `reach` (μm): the largest `x` of an endothelial site.
- `branches`: the side branches of one bud, at least 26 sites long. A branch is an extra
  maximum of the distance from the vessel, measured inside the sprout. This gives 1, 1, 1
  and 0 on Fig. 6, as the paper says. It is `missing` with several buds.
- `attached`: the fraction of the sprout that is connected to the vessel.
- `pieces`: the groups of touching endothelial cells.
- `fused`: the pairs of buds whose cells touch.
- `inactive`: the fraction of inactive cells.

# Arguments
- `u`: a saved state, or its ownership `σ`, the kind of each cell and the bud of each cell.

Throws an `ArgumentError` when there is no endothelial cell.

# Examples
```jldoctest
julia> using PottsModels

julia> σ = ones(Int, 300, 192); σ[1:100, 80:99] .= 2;

julia> o = bauer2007_observables(σ, [:fluid, :tip]; mcs = 240);

julia> o.cells, o.branches, round(o.diameter; digits = 2)
(1, 0, 11.08)
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function bauer2007_observables(
        σ::AbstractMatrix{<:Integer}, kinds::AbstractVector{Symbol},
        bud::AbstractVector = ones(length(kinds)); mcs::Real, spacing::Real = 0.5538
    )
    A = Analysis
    ecs = (:tip, :stalk, :proliferating, :inactive)
    is_ec = [k in ecs for k in kinds]
    mask = [c > 0 && is_ec[c] for c in σ]
    any(mask) || throw(ArgumentError("bauer2007_observables: no endothelial cell in σ"))
    live = sort!(unique(Int(σ[i]) for i in eachindex(σ) if mask[i]))
    X, Y = size(σ)
    # cut the periodic axis at the row farthest from any endothelial site
    rows = findall(vec(any(mask; dims = 1)))
    gap(y) = minimum(r -> min(mod(y - r, Y), mod(r - y, Y)), rows)
    cut = argmax(y -> gap(y), 1:Y)
    solid = _bauer_fill(circshift(mask, (0, Y - cut)), 256)
    ends, dist = _bauer_ends(solid, 26)
    x = zeros(length(kinds))
    y = zeros(length(kinds))
    n = zeros(Int, length(kinds))
    for i in CartesianIndices(σ)
        mask[i] || continue
        c = σ[i]
        x[c] += i[1]
        y[c] += mod1(i[2] + Y - cut, Y)
        n[c] += 1
    end
    x ./= max.(n, 1)
    y ./= max.(n, 1)
    # each bud: from the center of its first cell to the center of its leading cell
    lengths = map(sort!(unique(bud[live]))) do b
        own = [c for c in live if bud[c] == b]
        lead = argmax(c -> x[c], own)
        dy = y[lead] - mod1(_bauer_row(Y, Int(b)) + 7.5 + Y - cut, Y)
        spacing * hypot(x[lead] - 8.5, dy - Y * round(dy / Y))
    end
    g = A.cell_graph(map(c -> c > 0 && is_ec[c] ? c : zero(c), σ); periodic = (false, true))
    nbuds = length(lengths)
    len = sum(lengths) / length(lengths)
    return (;
        cells = length(live), sites = count(mask), length = len,
        speed = len / (mcs / 24), diameter = spacing * A.sprout_thickness(solid),
        reach = spacing * A.sprout_length(mask),
        pieces = length(A.contact_components(g, live)),
        fused = count(
            a < b && any(bud[c] == a && bud[d] == b for c in live for d in g[c])
                for a in unique(bud[live]), b in unique(bud[live])
        ),
        branches = nbuds == 1 ? max(ends - 1, 0) : missing,
        attached = count(>=(0), dist) / count(solid),
        inactive = count(c -> kinds[c] === :inactive, live) / length(live),
    )
end

function bauer2007_observables(u; mcs::Real, kwargs...)
    names = (:medium, :fluid, :matrix, :tissue, :tip, :stalk, :proliferating, :inactive)
    codes = Array(u.cell.kind)
    return bauer2007_observables(
        Array(u.ownership), [names[k + 1] for k in codes], Array(u.cell.bud); mcs, kwargs...
    )
end
