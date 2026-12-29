# The unit normal of a cell's boundary at a site: one fold in integers over the unlike sites
# around it. The sum stays in `Int32` until the end, so a sum that cancels is exactly zero
# on every backend. A sum of embedded `Float32` offsets does not always cancel (hexagonal
# lattices), and normalizing its rounding error would give a unit vector in a false
# direction.

"""
    boundary_normal(T, σ, ctx, relation, i) -> NTuple{N, T}

Return the unit outward normal, at site `i`, of the cell that owns `i`.

The normal is `g / |g|`, where `g` is the sum of the offsets from `i` to the sites of
`relation` that another cell (or the medium) owns, mapped by [`embed`](@ref) and divided by
the lattice spacing of each axis: `g` is a gradient, so it scales with the inverse of the
spacing. At a site of the medium the normal points into the cells.

The result is the zero vector at a site without an unlike face neighbor, and where `g` is
zero. A pair that does not interact (across a closed face, or outside the domain) is
skipped, as [`shift`](@ref) reports it, so a closed wall is not a boundary.

# Arguments
- `T`: the floating-point type of the result.
- `σ`: the ownership array.
- `ctx`: the run context, with `lattice` and, on a lattice with one, `spacing`.
- `relation`: a relation from `relation(EuclideanBall(reach), lattice)`. Its offsets are
  sorted by length, so it starts with the face neighbors.
- `i`: a linear site index (not bounds-checked).

# Returns
- `NTuple{N, T}`: a unit vector, or the zero vector.

# Examples
```jldoctest
julia> using CorePotts

julia> l = Lattice((8, 8)); r = relation(EuclideanBall(3), l);

julia> σ = zeros(Int32, 8, 8); σ[1:4, :] .= 1;

julia> normal(i) = CorePotts.boundary_normal(Float64, σ, (; lattice = l), r, i);

julia> normal(4), normal(5), normal(3)
((1.0, 0.0), (-1.0, 0.0), (0.0, 0.0))
```

See also [`EuclideanBall`](@ref), [`fold_neighbors`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
@inline function boundary_normal(
        ::Type{T}, σ, ctx, rel::Relation{N}, i
    ) where {T, N}
    lat = ctx.lattice
    g = _unlike_offsets(σ, lat, rel, Int(i))
    # tested on the integers: an exact zero is a zero vector
    all(iszero, g) && return ntuple(_ -> zero(T), Val(N))
    e = _per_spacing(T, ctx, embed(lat, map(T, g)))
    r = inv(sqrt(sum(abs2, e)))
    return map(x -> x * r, e)
end

# The sum of the lattice offsets from `i` to its unlike neighbors, or zero when none of them
# is a face neighbor
@inline function _unlike_offsets(σ, lat::Lattice{N}, rel::Relation{N}, i::Int) where {N}
    x = coordinates(lat, i)
    # bounds: i is a site of the lattice, as the caller states
    c = @inbounds σ[i]
    g = ntuple(_ -> Int32(0), Val(N))
    face = false
    @unroll 1 for k in 1:_face_count(lat)
        face |= _unlike(σ, lat, rel, x, c, k)[1]
    end
    face || return g
    # `@unroll 1` keeps the loop rolled, as in `fold_neighbors`
    @unroll 1 for k in 1:length(rel)
        unlike, o = _unlike(σ, lat, rel, x, c, k)
        g = _add_if(unlike, g, o)
    end
    return g
end

# Whether offset `k` of the relation leads from `x` to a site that `c` does not own, and the
# offset
@inline function _unlike(σ, lat, rel, x, c, k)
    # bounds: k ≤ length(rel), an offset of the relation (a ball has every face neighbor)
    o = @inbounds rel.offsets[k]
    inside, y = shift(lat, x, o)
    # bounds: `shift` wraps or clamps `y` into the lattice, also when `inside` is false
    return inside & ((@inbounds σ[linear_index(lat, y)]) != c), o
end
@inline _add_if(c::Bool, g::NTuple{N, Int32}, o::NTuple{N, Int32}) where {N} =
    ntuple(d -> g[d] + ifelse(c, o[d], Int32(0)), Val(N))

# the number of face neighbors of a site: the shortest offsets of the lattice
@inline _face_count(::Lattice{N}) where {N} = 2N
@inline _face_count(::Lattice{2, M, Hexagonal}) where {M} = 6

# The gradient `e` per physical length, up to a positive factor: relative to the smallest
# spacing, so its square stays in the range of `Float32` in any unit of length
@inline function _per_spacing(::Type{T}, ctx, e) where {T}
    haskey(ctx, :spacing) || return e
    h = map(T, ctx.spacing)
    s = minimum(h)
    return map((x, hd) -> x * (s / hd), e, h)
end
