# Membrane quantities on a 2D lattice: one value per angular bin of each cell. A membrane
# column is a cell column of size `(N, capacity)`, so daughters copy it, `with_capacity`
# grows it, and a field phase steps it as a grid whose first axis is the angle.
#
# Bin `b` of `N` covers the angles `[(b - 1) Δφ, b Δφ)`, `Δφ = 2π / N`, measured at the
# cell's centroid from the first axis toward the second.

"""
    membrane_bin(T, cell, ctx, c, x, Val(N)) -> Int

Return the angular bin, in `1:N`, of site `x` seen from the centroid of cell `c`.

The offset from the centroid is the nearest image on a periodic axis. It is computed in
integers (`V · x - Σ x`), and the angle is reduced to an eighth of the circle first, so a
site on an axis or a diagonal through the centroid is in the same bin on every backend. A
site at the centroid is in bin 1.

# Arguments
- `T`: the float type of the angle.
- `cell`: the cell columns, with `volume`, `anchor` and `m1`.
- `ctx`: the kernel context; the function reads `ctx.lattice` and `ctx.spacing`, if present.
- `c`: the cell number, in `1:capacity`, of a cell that is not empty.
- `x::NTuple{2, Int}`: the site's coordinates.
- `Val(N)`: the number of bins.
"""
@inline function membrane_bin(
        ::Type{T}, cell, ctx, c, x::NTuple{2, Int}, bins::Val
    ) where {T}
    l = ctx.lattice
    # bounds: c is a cell id ≤ capacity; d ≤ 2, the rows of m1
    V = Int(@inbounds cell.volume[c])
    δ = min_image(l, x, anchor(cell, c, Val(2)))
    d = ntuple(Val(2)) do k
        u = V * δ[k] - Int(@inbounds cell.m1[k, c])
        L = V * l.dims[k]
        # the nearest image to the centroid, which the anchor's image can miss
        l.periodic[k] || return u
        2u > L ? u - L : 2u < -L ? u + L : u
    end
    h = haskey(ctx, :spacing) ? map(T, ctx.spacing) : (one(T), one(T))
    return _sector(h[1] * T(d[1]), h[2] * T(d[2]), bins)
end

# the bin of the direction (u, v)
@inline function _sector(u::T, v::T, ::Val{N}) where {T, N}
    (iszero(u) && iszero(v)) && return 1
    # the quarter `q` and the direction (a, b) turned back by it: a > 0, b ≥ 0
    q, a, b = if u > 0 && v >= 0
        (0, u, v)
    elseif u <= 0 && v > 0
        (1, v, -u)
    elseif u < 0
        (2, -u, -v)
    else
        (3, -v, u)
    end
    s = T(N) / (2 * T(π))
    w = if b < a
        atan(b / a) * s
    elseif b > a
        T(N) / 4 - atan(a / b) * s
    else
        T(N) / 8
    end
    return clamp(unsafe_trunc(Int, T(q * N) / 4 + w), 0, N - 1) + 1
end

"""
    membrane_value(T, col, st, ctx, c, i, Val(N))

Return the value of the membrane column `col` of cell `c` in the bin of site `i`: 0 for the
medium and for an empty cell.
"""
@inline function membrane_value(::Type{T}, col, st, ctx, c, i, bins::Val) where {T}
    # bounds: 0 < c ≤ capacity; the bin is in 1:N, the rows of `col`
    (c <= 0 || c > length(st.cell.volume)) && return zero(T)
    @inbounds(st.cell.volume[c]) > 0 || return zero(T)
    b = membrane_bin(T, st.cell, ctx, c, coordinates(ctx.lattice, i), bins)
    return T(@inbounds col[b, c])
end

# ---------------------------------------------------------------------------------------
# The inputs of a ring: means of a site expression over the rim sites of each bin

_ring_name(N, x) = Symbol("#cr_ring", N, "_", x)
const _RING_CELL = (:sum, :count, :acc, :lo, :hi, :exp, :flag)

"""
    membrane_scratch(T, N, ncell, dims) -> (; cell, site, model)

Return the state that [`MembraneFill`](@ref) needs for `N` bins: per-bin sums and counts for
`ncell` cell slots, the bin of each site of a lattice of size `dims`, and the status word of
[`reduce_scratch`](@ref).
"""
function membrane_scratch(::Type{T}, N::Int, ncell::Integer, dims::Dims) where {T}
    m(E) = zeros(E, N, ncell)
    names = map(x -> _ring_name(N, x), _RING_CELL)
    return (;
        cell = NamedTuple{names}(
            (m(T), m(Int32), m(Int64), m(UInt32), m(Int32), m(Int32), m(Int32))
        ),
        site = NamedTuple{(_ring_name(N, :site),)}((zeros(Int32, dims),)),
        reduce_scratch(0).model,
    )
end

"""
    MembraneFill{N}(states, metric, inputs)

Construct the phase that prepares the ring grid of `N` angular bins per cell before a field
phase steps it.

- `metric`: the column that takes `1 / (R Δφ)²`, with `R` the radius of the disc of the
  cell's area. It is 0 for an empty slot, whose columns `states` are set to 0.
- `inputs`: pairs `column => f`. Each takes the mean of the site function
  `f(st, p, ctx, key, mcs, i)` over the rim sites of the cell in the bin. A rim site has a
  neighbor of another owner over the contact relation. A bin with no rim site takes the
  value of the nearest bin that has one, and of the lower angle when two are equally near.
  A cell with no rim site has 0 in every bin.

The sums are the exact sums of [`CellReduce`](@ref), so they do not depend on the order of
the sites.

# Arguments
- `states::Tuple`: the names of the cell columns stepped on the ring.
- `metric::Symbol`: the name of the metric's cell column.
- `inputs::Tuple`: pairs `name => f`, with `name` a cell column.
"""
struct MembraneFill{N, S <: Tuple, M <: Part, I <: Tuple, R <: NamedTuple}
    states::S
    metric::M
    inputs::I
    # the parts of `membrane_scratch`
    scratch::R
end
function MembraneFill{N}(states::Tuple, metric::Symbol, inputs::Tuple) where {N}
    s = map(n -> Part((:cell, n)), states)
    m = Part((:cell, metric))
    i = map(((n, f),) -> (Part((:cell, n)), f), inputs)
    r = (;
        NamedTuple{_RING_CELL}(map(x -> Part((:cell, _ring_name(N, x))), _RING_CELL))...,
        site = Part((:site, _ring_name(N, :site))),
    )
    return MembraneFill{N, typeof(s), typeof(m), typeof(i), typeof(r)}(s, m, i, r)
end

# bounds: launched over j ∈ 1:(N * capacity), the entries of `metric` and of every column
# of `cols`; c ≤ capacity
@inline function _ring_metric_body!(
        j, metric, cols::NTuple{K, Any}, volume, ctx, ::Val{N}
    ) where {N, K}
    T = eltype(metric)
    V = @inbounds volume[(j - 1) ÷ N + 1]
    if V > 0
        h = haskey(ctx, :spacing) ? T(ctx.spacing[1]) * T(ctx.spacing[2]) : one(T)
        @inbounds metric[j] = T(N)^2 / (4 * T(π) * T(V) * h)
    else
        @inbounds metric[j] = zero(T)
        # `ntuple`, not `foreach`: the phases run inside a fold, and inference stops at a
        # fold in a fold
        ntuple(k -> (@inbounds cols[k][j] = zero(eltype(cols[k])); nothing), Val(K))
    end
    return nothing
end

# bounds: launched over i ∈ 1:nsites, the length of `slots` and of the ownership
@inline function _ring_slot_body!(i, slots, st, ctx, metric, bins::Val{N}) where {N}
    T = eltype(metric)
    c = Int(@inbounds st.ownership[i])
    s = 0
    if c != 0 && is_boundary_site(st.ownership, ctx, i)
        x = coordinates(ctx.lattice, i)
        s = (c - 1) * N + membrane_bin(T, st.cell, ctx, c, x, bins)
    end
    @inbounds slots[i] = Int32(s)
    return nothing
end

# bounds: launched over j ∈ 1:(N * capacity), the entries of `dst`, `sums` and `counts`; lo
# and hi are bins of the cell of j
@inline function _ring_mean_body!(j, dst, sums, counts, ::Val{N}) where {N}
    b = mod1(j, N)
    base = j - b
    mean(k) = @inbounds sums[base + k] / eltype(sums)(counts[base + k])
    v = zero(eltype(dst))
    for d in 0:(N ÷ 2)
        lo, hi = mod1(b - d, N), mod1(b + d, N)
        if @inbounds(counts[base + lo]) > 0
            v = mean(lo)
            break
        elseif @inbounds(counts[base + hi]) > 0
            v = mean(hi)
            break
        end
    end
    @inbounds dst[j] = v
    return nothing
end

# the site function of an input on the state behind `_ring_state`, and the count's
struct _RingValue{F}
    f::F
end
@inline (r::_RingValue)(w, p, ctx, key, mcs, i) = r.f(w.inner, p, ctx, key, mcs, i)
struct _RingOne end
@inline (::_RingOne)(w, p, ctx, key, mcs, i) = Int32(1)

# The state that a cell reduction reads, with the bins in place of the cells: a site's owner
# is its slot of the ring grid (0 outside the rims), so `CellReduce`'s kernels sum per bin
@inline function _ring_state(st, r)
    return (;
        ownership = r.site(st),
        cell = NamedTuple{(_CR_ACC, _CR_LO, _CR_HI, _CR_EXP, _CR_FLAG)}(
            (r.acc(st), r.lo(st), r.hi(st), r.exp(st), r.flag(st))
        ),
        model = NamedTuple{(REDUCE_STATUS,)}((getfield(st.model, REDUCE_STATUS),)),
        inner = st,
    )
end

function (ph::MembraneFill)(st, p, ctx, key, mcs, backend)
    return _membrane_fill!(ph, st, p, ctx, key, mcs, backend)
end
function _membrane_fill!(
        ph::MembraneFill{N}, st, p, ctx, key, mcs, launcher
    ) where {N}
    bins = Val(N)
    metric = ph.metric(st)
    cells = length(metric)
    cols = map(a -> a(st), ph.states)
    _run_launch!(
        launcher, _ring_metric_body!, cells, (metric, cols, st.cell.volume, ctx, bins)
    )
    isempty(ph.inputs) && return 1
    w = _ring_state(st, ph.scratch)
    slots = w.ownership
    _run_launch!(
        launcher, _ring_slot_body!, length(slots), (slots, st, ctx, metric, bins)
    )
    s = (; sum = ph.scratch.sum(st), count = ph.scratch.count(st))
    n = 2 + _cell_reduce_atomic!(+, _RingOne(), s.count, w, p, ctx, key, mcs, launcher)
    for launches in map(_RingInput(s, w, p, ctx, key, mcs, launcher, bins, cells), ph.inputs)
        n += launches
    end
    return n
end
# the launches of one input: its sums, then the means
struct _RingInput{S, W, P, C, K, M, L, B}
    s::S
    w::W
    p::P
    ctx::C
    key::K
    mcs::M
    launcher::L
    bins::B
    cells::Int
end
function (r::_RingInput)(input::Tuple{D, F}) where {D, F}
    (; s, w, p, ctx, key, mcs, launcher, bins, cells) = r
    dst = input[1](w.inner)
    n = _cell_reduce!(
        +, _RingValue(input[2]), s.sum, D, w, p, ctx, key, mcs, launcher
    )
    _run_launch!(launcher, _ring_mean_body!, cells, (dst, s.sum, s.count, bins))
    return n + 1
end
