# 2D bending energy as a weighted sum over pairs of sites: the weight tables, the
# neighborhood `BendingPair(reach)` that carries them, and the reserved neighborhoods
# `bending_pair_<reach>` that `Bending(…)` (vocabulary.jl) reads.
#
# The sum Σ w(o) over the unlike pairs of offset o around a smooth wall of curvature κ is
# T L + B ∮κ² ds with T = Σ w |o| / (π a) and B = -Σ w |o|³ / (24 π a), a the area of a
# site (1 on the square lattice, √3/2 on the hexagonal one). Each table has T = 0 and B = 1
# to the 7 decimals of its literals. `mu` is the regularization of the design: the r = 6
# table uses mu = 1, which relaxes rounder and leaves fewer fragments than mu = 0.

# offset class => weight; a square class is (larger, smaller) of the offset's |components|,
# a hexagonal class is the squared length a² + ab + b² of the axial offset (a, b)
const _BENDING_SQUARE_5 = Dict(                       # 80 offsets, mu = 0
    (1, 0) => -0.0061691, (1, 1) => 0.019884, (2, 0) => 0.0050785, (2, 1) => 0.0621993,
    (2, 2) => 0.0555034, (3, 0) => 0.0335502, (3, 1) => 0.0418016, (3, 2) => 0.0767808,
    (4, 0) => 0.0475973, (4, 1) => -0.0242905, (3, 3) => -0.0012952,
    (4, 2) => -0.0533807, (4, 3) => -0.062713, (5, 0) => -0.0531937,
)
const _BENDING_SQUARE_6 = Dict(                       # 112 offsets, mu = 1
    (1, 0) => 0.0056989, (1, 1) => 0.013825, (2, 0) => 0.0122458, (2, 1) => 0.0238443,
    (2, 2) => 0.0226587, (3, 0) => 0.0182894, (3, 1) => 0.0218927, (3, 2) => 0.0263218,
    (4, 0) => 0.0200952, (4, 1) => 0.0116214, (3, 3) => 0.0157772, (4, 2) => 0.0109121,
    (4, 3) => -0.0020284, (5, 0) => 0.00596, (5, 1) => -0.0113709, (5, 2) => -0.0170393,
    (4, 4) => -0.0237027, (5, 3) => -0.0284946, (6, 0) => -0.0313345,
)
const _BENDING_HEX_5 = Dict(                          # 90 offsets, mu = 0
    1 => -0.0134644, 3 => 0.0478484, 4 => 0.0204081, 7 => 0.0440563, 9 => 0.0442696,
    12 => 0.0244693, 13 => 0.0410324, 16 => 0.036093, 19 => -0.0480446,
    21 => -0.0336744, 25 => -0.0547421,
)
const _BENDING_SQUARE = Dict(5 => _BENDING_SQUARE_5, 6 => _BENDING_SQUARE_6)
const _BENDING_HEX = Dict(5 => _BENDING_HEX_5)
const _BENDING_REACHES = (5, 6)                       # the reaches of any geometry

# the weight of a lattice offset, read from its class (a callable struct, no closure)
struct _BendingWeight{K}
    table::Dict{K, Float64}
end
function (w::_BendingWeight{Tuple{Int, Int}})(o)
    a, b = abs(o[1]), abs(o[2])
    return w.table[(max(a, b), min(a, b))]
end
(w::_BendingWeight{Int})(o) = w.table[o[1]^2 + o[1] * o[2] + o[2]^2]

"""
    BendingPair(reach)

The weighted neighborhood of a 2D bending energy: every offset up to length `reach`, with
weights whose sum over the unlike pairs of a wall is ``∮ κ^2 ds``.

`contacts(bend) => B * weight` over `@neighborhoods bend = BendingPair(5)` is `B ∮κ² ds` of
every wall, once. `Bending(kinds…; modulus, reach)` is the term to use for a modulus per
cell; it reads this neighborhood. The weights sum to zero tension, so the term adds no
energy per length. They are in lattice units: `B` is an energy times a site length.

The weights exist for 2D lattices: `reach` 5 (80 offsets) and 6 (112) on a square lattice,
and 5 (90) on a hexagonal one. `relation` throws an `ArgumentError` for any other lattice
or reach, and `mtkcompile` refuses a lattice whose `spacing` differs between its axes.

# Arguments
- `reach::Integer`: the length of the longest offset, in sites.

# Examples
```jldoctest
julia> using PottsDynamics

julia> r = relation(PottsDynamics.BendingPair(5), Lattice((40, 40)));

julia> length(r)
80
```

See also [`Weighted`](@ref), [`PottsDynamics.Bending`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct BendingPair <: CorePotts.AbstractRelationSpec
    reach::Int
end

function CorePotts.relation(s::BendingPair, l::Lattice{N}) where {N}
    N == 2 || throw(
        ArgumentError(
            "`BendingPair($(s.reach))`: bending weights exist for 2D lattices only, got a \
                $(N)D lattice"
        )
    )
    hex = l.geometry isa CorePotts.Hexagonal
    tables = hex ? _BENDING_HEX : _BENDING_SQUARE
    haskey(tables, s.reach) || throw(
        ArgumentError(
            "`BendingPair($(s.reach))`: no bending weights of reach $(s.reach) on a \
                $(hex ? "hexagonal" : "square") lattice; the valid reach is \
                $(join(sort!(collect(keys(tables))), " or "))"
        )
    )
    w = CorePotts.OnIndices(_BendingWeight(tables[s.reach]))
    return CorePotts.relation(CorePotts.Weighted(CorePotts.EuclideanBall(s.reach), w), l)
end
# a weighted relation has none: its error
function CorePotts.per_length_scale(s::BendingPair, l::Lattice)
    return CorePotts.per_length_scale(CorePotts.relation(s, l), l)
end

# The neighborhood that `Bending(…; reach)` reads, by its reserved name
_bending_name(reach) = Symbol(:bending_pair_, reach)
function _bending_reach(name::Symbol)
    m = match(r"^bending_pair_(\d+)$", String(name))
    return m === nothing ? nothing : tryparse(Int, m[1])
end
"""
The neighborhoods `relations` of a model with those that its `Bending` terms read added. A
reserved name with another value is an `ArgumentError`.
"""
function _with_bending_pairs(relations, energies)
    for (name, spec) in relations
        r = _bending_reach(name)
        r === nothing || spec == BendingPair(r) || throw(
            ArgumentError(
                "the neighborhood name `$name` is reserved for the weights of \
                    `Bending(…; reach = $r)`; choose another name"
            )
        )
    end
    names = Symbol[e.domain.relation for e in energies if e.domain isa ContactDomain]
    filter!(n -> _bending_reach(n) !== nothing && !haskey(relations, n), names)
    isempty(names) && return relations
    out = copy(relations)
    foreach(n -> out[n] = BendingPair(_bending_reach(n)), names)
    return out
end

"""The payload `part` with the neighborhoods that its `Bending` terms read."""
function _bending_part(part)
    relations = _with_bending_pairs(part.relations, part.energies)
    relations === part.relations && return part
    fields = (f => getfield(part, f) for f in fieldnames(typeof(part)))
    return PottsPart(; fields..., relations)
end

"""
Refuse, at the statement that reads it, a `BendingPair` that has no weights on the model's
lattice: 3D, a reach without a table, or a `spacing` that differs between the axes.
"""
function _check_bending(sys)
    lat = _p(sys, :lattice)
    seen = Set{Symbol}()
    function check(name)
        spec = get(_p(sys, :relations), name, nothing)
        spec isa BendingPair || return nothing
        push!(seen, name)
        h = lat.spacing
        h === nothing || allequal(h) || throw(
            PottsCompileError(
                "neighborhood `$name`: the bending weights need isotropic `@lattice \
                    spacing`, got $h. Use one spacing on all axes"
            )
        )
        try
            CorePotts.relation(spec, core_lattice(lat))
        catch e
            e isa ArgumentError || rethrow()
            throw(PottsCompileError("neighborhood `$name`: $(e.msg)"))
        end
        return nothing
    end
    for e in _p(sys, :energies)
        e.domain isa ContactDomain && _located(() -> check(e.domain.relation), sys, e)
    end
    foreach(n -> n in seen || check(n), sort!(collect(keys(_p(sys, :relations)))))
    return nothing
end
