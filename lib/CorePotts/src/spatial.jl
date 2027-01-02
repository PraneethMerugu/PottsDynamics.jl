# Spatial queries: site predicates, per-cell reductions and the cell contact
# graph. Site predicates are device functions; `CellReduce` and `ContactPhase` are phases;
# the host `contact_graph` (CSR) is built at a synchronization point.

"""
    is_boundary_site(σ, ctx, i; relation = ctx.contact) -> Bool

Return `true` if some in-domain `relation` neighbor of site `i` has another owner.

# Arguments
- `σ`: the `ownership` array.
- `ctx`: the kernel context; the function reads `ctx.lattice` and, by default,
  `ctx.contact`.
- `i`: the linear site index.

# Keywords
- `relation = ctx.contact`: the resolved relation of the neighbors.

# Returns
- `Bool`.

# Examples
```jldoctest
julia> using CorePotts

julia> l = Lattice((3, 1); boundary = Closed()); σ = Int32[1, 1, 2];

julia> ctx = (; lattice = l, contact = relation(VonNeumann(), l));

julia> is_boundary_site(σ, ctx, 1), is_boundary_site(σ, ctx, 2)
(false, true)
```

See also [`count_neighbors`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
@inline function is_boundary_site(σ, ctx, i; relation = ctx.contact)
    lat = ctx.lattice
    x = coordinates(lat, i)
    # bounds: i ≤ nsites = length(σ); inside neighbors are ≤ nsites as well
    a = @inbounds σ[i]
    for k in 1:length(relation)
        inside, y = shift(lat, x, @inbounds relation.offsets[k])
        (inside && @inbounds(σ[linear_index(lat, y)]) != a) && return true
    end
    return false
end

"""
    count_neighbors(pred, σ, ctx, i; relation = ctx.contact)

Return the weighted count of the in-domain `relation` neighbors `j` of site `i` with
`pred(σ[j])`.

# Arguments
- `pred`: a predicate on owners.
- `σ`: the `ownership` array.
- `ctx`: the kernel context; the function reads `ctx.lattice` and, by default,
  `ctx.contact`.
- `i`: the linear site index.

# Keywords
- `relation = ctx.contact`: the resolved relation of the neighbors.

# Returns
- The sum of the weights of the matching neighbors, of the relation's weight type.

# Examples
```jldoctest
julia> using CorePotts

julia> l = Lattice((3, 1); boundary = Closed()); σ = Int32[1, 1, 2];

julia> ctx = (; lattice = l, contact = relation(VonNeumann(), l));

julia> count_neighbors(==(1), σ, ctx, 2)
1
```

See also [`is_boundary_site`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
@inline function count_neighbors(pred::F, σ, ctx, i; relation = ctx.contact) where {F}
    lat = ctx.lattice
    x = coordinates(lat, i)
    n = zero(weight(relation, 1))
    for k in 1:length(relation)
        # bounds: k ≤ length(relation); inside sites have linear indices ≤ nsites
        inside, y = shift(lat, x, @inbounds relation.offsets[k])
        (inside && pred(@inbounds σ[linear_index(lat, y)])) && (n += weight(relation, k))
    end
    return n
end

"""
The most sums that one [`CellReduce`](@ref) joins: its kernels take the arguments of each.
"""
const MAX_JOINED_SUMS = 4

"""
    CellReduce((:cell, :name), f; op = +)
    CellReduce(a::CellReduce, b::CellReduce, more::CellReduce...)

Construct a phase that reduces a site function over every cell's sites:
`st.cell.name[c] = op_{i ∈ c} f(st, p, ctx, key, mcs, i)`.

It covers owner sums, means (divide by the volume), counts of the sites that satisfy a
predicate (return a `Bool` or `Int32`), and structured owner sums.

The result is the same for every order of the sites:

- An integer column, and `max` or `min`, use atomics, which are exact.
- A float sum (Float16, Float32, Float64) is an exact Int64 fixed-point sum with a
  power-of-two scale per cell, chosen from the largest value `m` in the cell (two passes
  over the sites). Each term is rounded to a unit of about `m * N * 2^-62`, with `N` the
  number of lattice sites (at most about 1.5e-11 m at 300³ sites). So the cell average is
  within about `m * N * 2^-62` of the exact average. For a cell whose values are mostly
  far below `m`, the relative error of the sum can reach `n_c * N * 2^-62`, with `n_c`
  the cell's sites. That is about 3.7e-6 for one cell of 2048² sites with one site at
  `m`: coarser than a Float64 sum and no finer than a sequential Float32 sum. The integer
  sum cannot overflow. A NaN in a cell gives NaN; ±Inf give ±Inf (NaN if both). A sum
  beyond its column's number type is stored as ±Inf, and the integrator warns at its next
  read point. On a device without 64-bit atomics (Metal), the sum is held in a pair of
  32-bit words, with the same result.
- A `ForwardDiff.Dual` of a float with `N` partials is summed by parts: `N + 1` float
  sums as above (the value, then each partial), each with its own scale, NaN and ±Inf,
  on every backend. It costs `N + 1` times the launches of a float sum.
- Any other number type (a `Rational`) is refused on every backend when the integrator
  is created (`ArgumentError`): its addition can throw (overflow), and a kernel cannot
  throw. Use a float, a `Dual` of a float, or an integer column. A non-isbits column
  (`BigFloat`) is refused by [`initial_state`](@ref): kernels take isbits values only.

A slot without sites gets the identity of `op`: 0 for `+`, `typemin` of the column's type for
`max` (`-Inf` for a float) and `typemax` for `min` (`Inf`). `max` and `min` give NaN for a
cell with a NaN, and they refuse a `ForwardDiff.Dual` column when the integrator is created
(`ArgumentError`).

`f` must not read the destination column: it keeps its old values until the sum is
written.

A float or `Dual` sum needs the reduction scratch in the state. Merge
`sc = CorePotts.reduce_scratch(ncell)` into the cell and model state, as in
`initial_state(σ, kinds; cell = (; …, sc.cell...), model = sc.model)`. PottsDynamics adds it
to every model with an `integral`.

`CellReduce(a, b, more...)` joins up to $(MAX_JOINED_SUMS) sums into one phase: the launches
and the two passes over the sites of one sum, for all of them. Each sum keeps its own scale
and accumulator, so its result is the same bit for bit. The scratch must hold them:
`reduce_scratch(ncell; outputs = n)`. The phases are `+` reductions whose `f` read none of
the destination columns. Columns that are not all of one float or `Dual` type are reduced
one after another.

# Arguments
- `(:cell, :name)`: the destination cell column.
- `f`: the site function, `f(st, p, ctx, key, mcs, i)`.

# Keywords
- `op = +`: the reduction, `+`, `max` or `min`.

See also [`reduce_scratch`](@ref), [`REDUCE_STATUS`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct CellReduce{D <: Union{Part, Tuple{Vararg{Part}}}, F, O}
    dst::D          # joined sums: the destinations, and in `f` their functions
    f::F
    op::O
end
CellReduce(dst::Tuple{Symbol, Symbol}, f; op = +) = CellReduce(Part(dst), f, op)
const _OneReduce = CellReduce{<:Part}
# (the bound of the field: with a wider one the alias is no subtype of `CellReduce`, and a
# method for every `CellReduce` can win over one for the joined sums)
const _JoinedReduce = CellReduce{<:Tuple{Vararg{Part}}}
function CellReduce(a::CellReduce, b::CellReduce, more::CellReduce...)
    phs = (a, b, more...)
    all(ph -> ph isa _OneReduce && ph.op === (+), phs) ||
        throw(ArgumentError("CellReduce: only single `+` reductions join into one phase"))
    length(phs) <= MAX_JOINED_SUMS || throw(
        ArgumentError(
            "CellReduce: at most $MAX_JOINED_SUMS sums join into one phase; got \
                $(length(phs))"
        )
    )
    dst = map(ph -> ph.dst, phs)
    allunique(dst) ||
        throw(ArgumentError("CellReduce: two of the joined sums have the same column"))
    return CellReduce(dst, map(ph -> ph.f, phs), +)
end
"""The phases that a [`CellReduce`](@ref) joins, or the phase itself, as a tuple."""
_each_reduce(ph::_OneReduce) = (ph,)
_each_reduce(ph::_JoinedReduce) = map((d, f) -> CellReduce(d, f, ph.op), ph.dst, ph.f)

_identity(::typeof(+), T) = zero(T)
_identity(::typeof(max), T) = typemin(T)
_identity(::typeof(min), T) = typemax(T)

@inline function _cell_reduce_body!(i, f, op, dst, st, p, ctx, key, mcs)
    # bounds: launched over i ∈ 1:nsites = length(st.ownership)
    c = @inbounds st.ownership[i]
    return if c != 0
        v = convert(eltype(dst), f(st, p, ctx, key, mcs, i))
        _atomic!(op, dst, c, v)
    end
end
@inline _atomic!(::typeof(+), a, c, v) = (Atomix.@atomic :monotonic a[c] += v; nothing)
@inline function _atomic!(op::Union{typeof(max), typeof(min)}, a, c, v::Integer)
    op === max ? (Atomix.@atomic :monotonic a[c] max v) :
        (Atomix.@atomic :monotonic a[c] min v)
    return nothing
end
# floats: a CAS loop that writes `op(old, v)` and stops when that equals `old` (`isequal`: a
# NaN stays, as `max` and `min` propagate it in either order)
@inline function _atomic!(op::Union{typeof(max), typeof(min)}, a, c, v)
    # bounds: c is a cell id ≤ capacity = length(a)
    old = @inbounds a[c]
    while true
        new = op(old, v)
        isequal(new, old) && break
        old, ok = Atomix.@atomicreplace :monotonic :monotonic a[c] old => new
        ok && break
    end
    return nothing
end

function (ph::CellReduce{D, F, O})(st, p, ctx, key, mcs, backend) where {D, F, O}
    return _launch_reduce!(ph, st, p, ctx, key, mcs, backend)
end
# (`backend` may be a batch: `_run_launch!`)
function _launch_reduce!(
        ph::CellReduce{D, F, O}, st, p, ctx, key, mcs, backend
    ) where {D <: Part, F, O}
    return _cell_reduce!(ph.op, ph.f, ph.dst(st), D, st, p, ctx, key, mcs, backend)
end

# integer sums, and max/min of any type: one atomic per site (exact, order-free)
function _cell_reduce!(op::O, f::F, dst, ::Type, st, p, ctx, key, mcs, backend) where {O, F}
    return _cell_reduce_atomic!(op, f, dst, st, p, ctx, key, mcs, backend)
end
function _cell_reduce!(
        ::typeof(+), f::F, dst::AbstractArray{<:Integer},
        ::Type, st, p, ctx, key, mcs, backend
    ) where {F}
    return _cell_reduce_atomic!(+, f, dst, st, p, ctx, key, mcs, backend)
end
function _cell_reduce_atomic!(op::O, f::F, dst, st, p, ctx, key, mcs, backend) where {O, F}
    _device_fill!(backend, dst, _identity(op, eltype(dst)))
    _run_launch!(
        backend, _cell_reduce_body!, length(st.ownership), (
            f, op, dst, st, p, ctx, key, mcs,
        )
    )
    return 2
end

# ---------------------------------------------------------------------------------------
# Float sums in Int64 fixed point
#
#   zero      (cells)  the scratch
#   exponent  (sites)  `exp[c]` = the largest biased exponent of a finite nonzero value in c
#                      (an Int32 atomic max); a NaN/±Inf sets bit 1/2/4 of `flag[c]` instead
#   sum       (sites)  `acc[c] += round(ldexp(v, e_c))`, e_c = 62 − (exp[c] − bias + 1) − L,
#                      L = ⌈log₂ N⌉: every |term| < 2^(62 − L), so |acc| < 2^62 + N
#   finalize  (cells)  `dst[c] = T(ldexp(W(acc[c]), −e_c))`, or the flags' NaN/±Inf
#
# The work type `W` widens Float16 to Float32 (v·2^e reaches 2^62). Without 64-bit atomics
# the accumulator is a pair: a UInt32 low word (its carry read from the returned sum) and an
# Int32 high word, exact modulo 2^64.

const _CR_ACC = Symbol("#cr_acc")
const _CR_LO = Symbol("#cr_lo")
const _CR_HI = Symbol("#cr_hi")
const _CR_EXP = Symbol("#cr_exp")
const _CR_FLAG = Symbol("#cr_flag")
"""
    REDUCE_STATUS

The `st.model` key of the cell-sum status word of [`CellReduce`](@ref), a `UInt32[1]`.

Bit `STATUS_SUM_RANGE` is set when a cell sum exceeded the range of its column's
number type (and was stored as ±Inf). Bits 9 to 32 hold the position of that column in
the cell state (the largest one, if several). The integrator warns at its next host read
point, names the column, and clears the word; the run continues.

See also [`reduce_scratch`](@ref).
"""
const REDUCE_STATUS = Symbol("#cr_status")
"""
    STATUS_SUM_RANGE

The status bit of [`REDUCE_STATUS`](@ref) that is set when a cell sum exceeded its
column's number type (`0x00000001`).
"""
const STATUS_SUM_RANGE = UInt32(1)

"""
    reduce_scratch(ncell; outputs = 1) -> (; cell, model)

Return the state that a float-sum [`CellReduce`](@ref) needs.

The `cell` part holds columns for `ncell` slots, which grow with the state. The `model`
part holds the status word [`REDUCE_STATUS`](@ref). Every name starts with `#cr_`, and a
division daughter never copies them. The scratch is zero between reductions.

# Arguments
- `ncell::Integer`: the number of cell slots.

# Keywords
- `outputs::Integer = 1`: the most sums that one `CellReduce` of the model joins. Above 1
  each column has `outputs` rows.

# Returns
- `(; cell, model)`: two `NamedTuple`s of arrays, to merge into the cell and the model
  state.

# Examples
```jldoctest
julia> using CorePotts

julia> sc = CorePotts.reduce_scratch(3);

julia> length(sc.cell), sc.model
(5, (var"#cr_status" = UInt32[0x00000000],))
```
"""
function reduce_scratch(ncell::Integer; outputs::Integer = 1)
    1 <= outputs <= MAX_JOINED_SUMS || throw(
        ArgumentError(
            "reduce_scratch: `outputs` is in 1:$MAX_JOINED_SUMS; got $outputs"
        )
    )
    dims = outputs == 1 ? (ncell,) : (outputs, ncell)
    return (;
        cell = NamedTuple{(_CR_ACC, _CR_LO, _CR_HI, _CR_EXP, _CR_FLAG)}(
            (
                zeros(Int64, dims), zeros(UInt32, dims),
                zeros(Int32, dims), zeros(Int32, dims), zeros(Int32, dims),
            )
        ),
        model = NamedTuple{(REDUCE_STATUS,)}((zeros(UInt32, 1),)),
    )
end

# Without 64-bit atomics (`_atomic64`, Metal) a float cell sum (`_cell_reduce!`) takes
# the paired 32-bit form (`_PairedArray`); `_FORCE_PAIRED` (tests) takes it on any
# backend. The lifecycle and `@convert_sites` pipelines always take it and read neither.
const _FORCE_PAIRED = Ref(false)
_paired(backend) = _FORCE_PAIRED[] || !_atomic64(backend)
# Negative controls only (tests): `true` restores the float atomics (order-dependent) of a
# float cell sum, of the weight-unit sums (`_units_for`: the sweep's, and the weighted float
# surfaces, cluster surfaces and counts of the lifecycle and `@convert_sites` walks) and of
# the `@convert_sites` compound writes
const _FLOAT_ATOMICS = Ref(false)

_has_reduce_scratch(st) = haskey(st.cell, _CR_ACC) && haskey(st.model, REDUCE_STATUS)
@inline function _cr(st)
    return (;
        acc = getfield(st.cell, _CR_ACC), lo = getfield(st.cell, _CR_LO),
        hi = getfield(st.cell, _CR_HI),
        exp = getfield(st.cell, _CR_EXP), flag = getfield(st.cell, _CR_FLAG),
        status = getfield(
            st.model, REDUCE_STATUS
        ),
    )
end

# ⌈log₂ N⌉ for N lattice sites (every cell has at most N); refused above 2^61 sites, where
# the Int64 sum could no longer hold N terms below 2^(62 − L)
function _reduce_bits(n::Integer)
    n <= 2^61 || throw(
        ArgumentError(
            "a float cell sum (`integral`, `CellReduce`) over $n lattice sites cannot be " *
                "held exactly in Int64 fixed point (at most 2^61 sites); use a smaller \
                    lattice"
        )
    )
    return n <= 1 ? 0 : 64 - leading_zeros(n - 1)
end

# Float parts. An exact sum (a cell sum, a `@convert_sites` compound write) takes a column
# type with float parts and sums each part by the float path above: Float16, Float32 and
# Float64 have one part, the value; the ForwardDiff extension gives a `Dual{Tg, V, N}` of
# such a float N + 1 parts (the value, then the partials). The column value is rebuilt part
# by part (`_set_part`). An integer column takes atomic adds. Any other type has no parts
# (`nothing`), and its sum is refused at setup (`_check_sum_type`): its addition can throw,
# and a kernel cannot throw.
const _PartFloat = Union{Float16, Float32, Float64}
"""The number of float parts of type `T` (1 for a float), or `nothing`."""
_nparts(::Type) = nothing
_nparts(::Type{<:_PartFloat}) = 1
"""The float type of the parts of `T`."""
_part_type(::Type{T}) where {T <: _PartFloat} = T
"""Part `k` of `x` (static `k ≤ _nparts(typeof(x))`)."""
@inline _get_part(x::_PartFloat, ::Val{1}) = x
"""`x` with part `k` set to `v`, of the part type (static `k ≤ _nparts(typeof(x))`)."""
@inline _set_part(::T, ::Val{1}, v::T) where {T <: _PartFloat} = v
"""Whether type `T` has part `k`."""
@inline function _has_part(::Type{T}, ::Val{k}) where {T, k}
    P = _nparts(T)
    return P !== nothing && k <= P
end

"""Throws an `ArgumentError` when `what` (an exact sum) into the column `name` of type `T`
is refused: `T` is neither a float, a `Dual` of a float, nor an integer."""
function _check_sum_type(::Type{T}, what, name) where {T}
    (T <: Integer || _nparts(T) !== nothing) && return nothing
    throw(
        ArgumentError(
            string(
                what, " into the ", T, " column `", name, "` is refused on every backend: ",
                T, " is neither a float, a ForwardDiff.Dual of a float, nor an integer. ",
                "Its addition can throw (overflow), and a kernel cannot throw. ",
                "Use a float (Float16, Float32, Float64), a Dual of a float, ",
                "or an integer column"
            )
        )
    )
end

_cr_work(::Type{Float16}) = Float32
_cr_work(::Type{T}) where {T <: Union{Float32, Float64}} = T
# (unsigned type, significand bits, exponent bias) of the work type
_cr_bits(::Type{Float32}) = (UInt32, 23, 127)
_cr_bits(::Type{Float64}) = (UInt64, 52, 1023)
# the biased exponent of finite nonzero `w`, at least 1 (a subnormal's bound is the smallest
# normal's)
@inline function _cr_biased(w::W) where {W}
    U, m, _ = _cr_bits(W)
    return max((reinterpret(U, abs(w)) >> m) % Int32, Int32(1))
end
# the scale e_c of a cell whose largest biased exponent is `b`
@inline function _cr_shift(::Type{W}, b::Int32, L::Int) where {W}
    return 62 -
        (Int(b) - _cr_bits(W)[3] + 1) - L
end
# part `k` of the value of site `i` in the column's type, then in the work type
@inline function _cr_value(
        f::F, ::Type{T}, part::Val, st, p, ctx, key, mcs, i
    ) where {F, T}
    return _cr_work(_part_type(T))(_get_part(convert(T, f(st, p, ctx, key, mcs, i)), part))
end

@inline function _cr_zero_body!(c, sc)
    @inbounds begin                                  # c ≤ capacity = length of every column
        sc.acc[c] = 0
        sc.lo[c] = 0
        sc.hi[c] = 0
        sc.exp[c] = 0
        sc.flag[c] = 0
    end
    return nothing
end

# The site passes take a run of `k` consecutive sites per work item and keep a local
# exponent maximum or integer sum while the owner stays the same (sites of a cell are mostly
# contiguous along the first axis): one atomic per run of a cell instead of one per site. A
# local integer sum is exact, so the result is unchanged; a partial sum is bounded by the
# cell's. Measured on ROCm (300³, Float32): runs of 1, 4, 8, 16 sites take 3.8, 2.9, 4.0,
# 8.2 ms; on the
# CPU (-t 8, Float64) runs of 1, 64, 256, 1024 take 48, 23, 22, 40 ms.
# `_CR_RUN_DEVICE` / `_CR_RUN_HOST` are Refs for such probes.
const _CR_RUN_HOST = Ref(256)
const _CR_RUN_DEVICE = Ref(4)
_cr_run_length(backend) = Exec.ishost(backend) ? _CR_RUN_HOST[] : _CR_RUN_DEVICE[]
@inline _cr_runs(n, k) = cld(n, k)
@inline _cr_run(j, n, k) = ((j - 1) * k + 1):min(j * k, n)

@inline function _cr_exp_flush!(sc, c, b)
    # an atomic (monotonic) load: a stale value only adds an atomic; c ≤ capacity
    (c != 0 && b > (@inbounds Atomix.@atomic :monotonic sc.exp[c])) &&
        Atomix.@atomic :monotonic sc.exp[c] max b
    return nothing
end
@inline function _cr_exp_body!(j, k, f::F, dst, sc, st, p, ctx, key, mcs, part) where {F}
    σ = st.ownership
    cur = zero(eltype(σ))
    b = Int32(0)
    for i in _cr_run(j, length(σ), k)                       # i ≤ length(σ)
        # bounds: i ≤ length(σ), from the run's range
        c = @inbounds σ[i]
        c != cur && (_cr_exp_flush!(sc, cur, b); cur = c; b = Int32(0))
        c == 0 && continue
        w = _cr_value(f, eltype(dst), part, st, p, ctx, key, mcs, i)
        if !isfinite(w)
            # (rare: no local form)
            Atomix.@atomic :monotonic sc.flag[c] |= _nonfinite_flag(w)
        elseif !iszero(w)
            b = max(b, _cr_biased(w))
        end
    end
    _cr_exp_flush!(sc, cur, b)
    return nothing
end

# the flag of a value that is not finite: NaN 1, Inf 2, -Inf 4
@inline _nonfinite_flag(w) = isnan(w) ? Int32(1) : w > 0 ? Int32(2) : Int32(4)

# the fixed-point term of value `w` at scale `e` (0 for a zero or non-finite value)
@inline function _cr_term(w, e)
    (isfinite(w) && !iszero(w)) || return Int64(0)
    return unsafe_trunc(Int64, round(ldexp(w, e)))       # |ldexp(w, e)| < 2^(62 − L)
end

@inline function _cr_add!(sc, c, q, ::Val{false})
    # (relaxed: the sum is read by the next launch only)
    q != 0 && Atomix.@atomic :monotonic sc.acc[c] += q
    return nothing
end
# the paired 32-bit form (`_PairedArray`) of the (lo, hi) columns
@inline _cr_add!(sc, c, q, ::Val{true}) = _atomic_add!(_PairedArray(sc.lo, sc.hi), (c,), q)

@inline function _cr_sum_body!(
        j, k, f::F, dst, L, sc, st, p, ctx, key, mcs, paired::Val, part::Val
    ) where {F}
    σ = st.ownership
    W = _cr_work(_part_type(eltype(dst)))
    cur = zero(eltype(σ))
    q = Int64(0)
    e = 0
    for i in _cr_run(j, length(σ), k)                       # i ≤ length(σ)
        # bounds: i ≤ length(σ), from the run's range
        c = @inbounds σ[i]
        if c != cur
            cur != 0 && _cr_add!(sc, cur, q, paired)
            cur = c
            q = Int64(0)
            c != 0 && (e = _cr_shift(W, @inbounds(sc.exp[c]), L))
        end
        c == 0 && continue
        q += _cr_term(_cr_value(f, eltype(dst), part, st, p, ctx, key, mcs, i), e)
    end
    cur != 0 && _cr_add!(sc, cur, q, paired)
    return nothing
end

# bounds: c ≤ length of the accumulator columns (a cell id, or a cell's pair row)
@inline _cr_acc(sc, c, ::Val{false}) = @inbounds sc.acc[c]
# bounds: as above, for the paired (hi, lo) accumulator columns
@inline _cr_acc(sc, c, ::Val{true}) = @inbounds _PairedArray(sc.lo, sc.hi)[c]

# The sum of a cell in type `T` from the flags of its values that are not finite, its
# largest biased exponent `b` and its fixed-point sum `acc`
@inline function _cr_result(::Type{T}, flags::Int32, b::Int32, acc::Int64, L::Int) where {T}
    if flags != 0
        (flags & Int32(1) != 0 || flags & Int32(6) == Int32(6)) && return T(NaN)
        return flags & Int32(2) != 0 ? T(Inf) : T(-Inf)
    end
    b == 0 && return zero(T)
    W = _cr_work(T)
    return T(ldexp(W(acc), -_cr_shift(W, b, L)))
end

@inline function _cr_final_body!(c, dst, L, sc, paired::Val, col::UInt32, part::Val)
    return _cr_store!(dst, c, c, L, sc, paired, col, part)
end
# part `part` of `dst[c]` from the scratch entry `j` (`c`, or `_crn_at`)
@inline function _cr_store!(
        dst, c, j, L, sc, paired::Val, col::UInt32, part::Val
    )
    T = _part_type(eltype(dst))
    # bounds: j ≤ the length of the scratch columns
    fl = @inbounds sc.flag[j]
    v = _cr_result(T, fl, @inbounds(sc.exp[j]), _cr_acc(sc, j, paired), L)
    # finite terms, sum out of T's range: the bit and the column's position
    fl == 0 && isinf(v) &&
        Atomix.@atomic :monotonic sc.status[1] max ((col << 8) | STATUS_SUM_RANGE)
    # bounds: c ≤ capacity = length(dst)
    @inbounds dst[c] = _set_part(@inbounds(dst[c]), part, v)
    return nothing
end

# a column with float parts (`_nparts`): the four launches below for each part
function _cell_reduce!(
        ::typeof(+), f::F, dst::AbstractArray{T}, ::Type{D}, st, p, ctx, key, mcs,
        backend
    ) where {F, T, D}
    (T <: _PartFloat && _FLOAT_ATOMICS[]) &&
        return _cell_reduce_atomic!(+, f, dst, st, p, ctx, key, mcs, backend)
    _has_reduce_scratch(st) || _no_reduce_scratch(T, _part_name(D), 1)
    col = _sum_column(D, st)
    return _cr_parts!(T, f, dst, col, st, p, ctx, key, mcs, backend)
end
@noinline function _no_reduce_scratch(T, name, outputs)
    call = outputs == 1 ? "reduce_scratch(ncell)" :
        "reduce_scratch(ncell; outputs = $outputs)"
    throw(
        ArgumentError(
            string(
                "the cell sum into the ", T, " column `", name,
                "` (`CellReduce`) needs the reduction scratch in the ",
                "state: merge `sc = CorePotts.", call, "` into it \
                    (`initial_state(σ, kinds; cell = (; …, sc.cell...), ",
                "model = sc.model)`)"
            )
        )
    )
end
# the position of the column of `D` in the cell state, for the range warning
_sum_column(::Type{D}, st) where {D} =
    UInt32(something(findfirst(==(_part_name(D)), keys(st.cell)), 0))
function _cr_parts!(::Type{T}, f::F, dst, col, st, p, ctx, key, mcs, backend) where {T, F}
    parts = ntuple(Val, Val(_nparts(T)))
    return if _paired(_launcher_backend(backend))
        sum(map(_CrPart(f, dst, st, p, ctx, key, mcs, backend, col, Val(true)), parts))
    else
        sum(map(_CrPart(f, dst, st, p, ctx, key, mcs, backend, col, Val(false)), parts))
    end
end

# Joined sums. Columns of one type with float parts take the launches of one sum; any others
# are reduced one after another.
function _launch_reduce!(ph::_JoinedReduce, st, p, ctx, key, mcs, backend)
    dsts = map(d -> d(st), ph.dst)
    T = _joined_type(dsts)
    (T === Nothing || (T <: _PartFloat && _FLOAT_ATOMICS[])) && return sum(
        map(x -> _launch_reduce!(x, st, p, ctx, key, mcs, backend), _each_reduce(ph))
    )
    N = length(dsts)
    (
        _has_reduce_scratch(st) &&
            length(getfield(st.cell, _CR_ACC)) >= N * length(first(dsts))
    ) || _no_reduce_scratch(T, _part_name(typeof(first(ph.dst))), N)
    cols = map(d -> _sum_column(typeof(d), st), ph.dst)
    return _cr_parts!(T, ph.f, dsts, cols, st, p, ctx, key, mcs, backend)
end
# the element type of columns that sum in one launch, or `Nothing`
_joined_type(dsts::Tuple) = Nothing
_joined_type(::Tuple{AbstractArray{T}, Vararg{AbstractArray{T}}}) where {T} =
    _nparts(T) === nothing ? Nothing : T

# the launches of one part of a cell sum: zero, exponent, sum, final
struct _CrPart{F, A, S, P, C, K, M, B, I, Q}
    f::F
    dst::A
    st::S
    p::P
    ctx::C
    key::K
    mcs::M
    backend::B
    col::I
    paired::Q
end
function (r::_CrPart)(part::Val)
    (; f, dst, st, p, ctx, key, mcs, backend, col, paired) = r
    sc = _cr(st)
    n = length(st.ownership)
    L = _reduce_bits(n)
    ncap = length(dst)
    k = _cr_run_length(_launcher_backend(backend))
    _run_launch!(backend, _cr_zero_body!, ncap, (sc,))
    _run_launch!(
        backend, _cr_exp_body!, _cr_runs(n, k), (
            k, f, dst, sc, st, p, ctx, key, mcs, part,
        )
    )
    _run_launch!(
        backend, _cr_sum_body!, _cr_runs(n, k),
        (k, f, dst, L, sc, st, p, ctx, key, mcs, paired, part)
    )
    _run_launch!(backend, _cr_final_body!, ncap, (dst, L, sc, paired, col, part))
    return 4
end

# The same four launches for `N` joined sums. Sum `n` of cell `c` has the scratch entry
# `(c - 1) N + n` (`_crn_at`), so one launch over the entries clears them, and the helpers
# of one sum take an entry in place of a cell. The functions are a tuple of at most
# `MAX_JOINED_SUMS`, and every value made from them is an `NTuple` of one type.
function (r::_CrPart{<:Tuple})(part::Val)
    (; f, dst, st, p, ctx, key, mcs, backend, col, paired) = r
    sc = _cr(st)
    n = length(st.ownership)
    L = _reduce_bits(n)
    ncap = length(first(dst))
    k = _cr_run_length(_launcher_backend(backend))
    _run_launch!(backend, _cr_zero_body!, length(dst) * ncap, (sc,))
    _run_launch!(
        backend, _crn_exp_body!, _cr_runs(n, k), (
            k, f, dst, sc, st, p, ctx, key, mcs, part,
        )
    )
    _run_launch!(
        backend, _crn_sum_body!, _cr_runs(n, k),
        (k, f, dst, L, sc, st, p, ctx, key, mcs, paired, part)
    )
    _run_launch!(backend, _crn_final_body!, ncap, (dst, L, sc, paired, col, part))
    return 4
end

@inline _crn_at(c, n, ::Val{N}) where {N} = (Int(c) - 1) * N + n
@inline function _crn_values(fs::F, ::Type{T}, part, st, p, ctx, key, mcs, i) where {F, T}
    return map(f -> _cr_value(f, T, part, st, p, ctx, key, mcs, i), fs)
end
@inline _crn_max(b::Int32, w) =
    isfinite(w) && !iszero(w) ? max(b, _cr_biased(w)) : b
# bounds of the entries: 0 < c ≤ capacity and n ≤ N, so an entry is ≤ N capacity, which the
# scratch holds (`_launch_reduce!`)
@inline function _crn_flags!(sc, c, ws::NTuple{N, Any}) where {N}
    ntuple(Val(N)) do n
        w = ws[n]
        isfinite(w) ||
            (Atomix.@atomic :monotonic sc.flag[_crn_at(c, n, Val(N))] |= _nonfinite_flag(w))
        nothing
    end
    return nothing
end
@inline function _crn_exp_flush!(sc, c, bs::NTuple{N, Int32}) where {N}
    c == 0 && return nothing
    ntuple(n -> _cr_exp_flush!(sc, _crn_at(c, n, Val(N)), bs[n]), Val(N))
    return nothing
end
@inline function _crn_exp_body!(
        j, k, fs::F, dsts::Tuple, sc, st, p, ctx, key, mcs, part
    ) where {F <: Tuple}
    σ = st.ownership
    T = eltype(first(dsts))
    outputs = Val(length(dsts))
    cur = zero(eltype(σ))
    bs = ntuple(Returns(Int32(0)), outputs)
    for i in _cr_run(j, length(σ), k)
        # bounds: i ≤ length(σ), from the run's range
        c = @inbounds σ[i]
        if c != cur
            _crn_exp_flush!(sc, cur, bs)
            cur = c
            bs = ntuple(Returns(Int32(0)), outputs)
        end
        c == 0 && continue
        ws = _crn_values(fs, T, part, st, p, ctx, key, mcs, i)
        _crn_flags!(sc, c, ws)
        bs = map(_crn_max, bs, ws)
    end
    _crn_exp_flush!(sc, cur, bs)
    return nothing
end

@inline function _crn_sum_flush!(sc, c, qs::NTuple{N, Int64}, paired::Val) where {N}
    c == 0 && return nothing
    ntuple(n -> _cr_add!(sc, _crn_at(c, n, Val(N)), qs[n], paired), Val(N))
    return nothing
end
@inline function _crn_shifts(::Type{W}, sc, c, L, ::Val{N}) where {W, N}
    c == 0 && return ntuple(Returns(0), Val(N))
    return ntuple(
        n -> _cr_shift(W, @inbounds(sc.exp[_crn_at(c, n, Val(N))]), L), Val(N)
    )
end
@inline function _crn_sum_body!(
        j, k, fs::F, dsts::Tuple, L, sc, st, p, ctx, key, mcs, paired::Val, part::Val
    ) where {F <: Tuple}
    σ = st.ownership
    T = eltype(first(dsts))
    W = _cr_work(_part_type(T))
    outputs = Val(length(dsts))
    cur = zero(eltype(σ))
    qs = ntuple(Returns(Int64(0)), outputs)
    es = ntuple(Returns(0), outputs)
    for i in _cr_run(j, length(σ), k)
        # bounds: i ≤ length(σ), from the run's range
        c = @inbounds σ[i]
        if c != cur
            _crn_sum_flush!(sc, cur, qs, paired)
            cur = c
            qs = ntuple(Returns(Int64(0)), outputs)
            es = _crn_shifts(W, sc, c, L, outputs)
        end
        c == 0 && continue
        ws = _crn_values(fs, T, part, st, p, ctx, key, mcs, i)
        qs = map(+, qs, map(_cr_term, ws, es))
    end
    _crn_sum_flush!(sc, cur, qs, paired)
    return nothing
end

@inline function _crn_final_body!(
        c, dsts::NTuple{N, AbstractArray}, L, sc, paired::Val, cols, part::Val
    ) where {N}
    ntuple(Val(N)) do n
        _cr_store!(dsts[n], c, _crn_at(c, n, Val(N)), L, sc, paired, cols[n], part)
    end
    return nothing
end

"""The setup check of a cell sum (`phase_context`, once per integrator): a sum into a
column without float parts that is not an integer column is refused."""
function phase_context(
        ph::CellReduce{D, F, typeof(+)}, st, p, backend
    ) where {D <: Part, F}
    _check_sum_type(eltype(ph.dst(st)), "the cell sum (`CellReduce`)", _part_name(D))
    return (;)
end
# `max` and `min` compare and swap the whole value, so the column is one machine number (a
# `Dual` has no such atomic, and its order would drop the partials of a tie)
function phase_context(
        ph::CellReduce{D, F, <:Union{typeof(max), typeof(min)}}, st, p, backend
    ) where {D <: Part, F}
    T = eltype(ph.dst(st))
    T <: Union{Integer, _PartFloat} && return (;)
    throw(
        ArgumentError(
            string(
                "the cell ", ph.op === max ? "maximum" : "minimum", " (`CellReduce`) into ",
                "the ", T, " column `", _part_name(D), "` is refused on every backend: it ",
                "takes an integer or a float (Float16, Float32, Float64). A ",
                "ForwardDiff.Dual cannot be compared and swapped in one atomic step; ",
                "reduce the plain value"
            )
        )
    )
end
function phase_context(ph::_JoinedReduce, st, p, backend)
    foreach(x -> phase_context(x, st, p, backend), _each_reduce(ph))
    return (;)
end
_part_name(::Type{Part{A, B}}) where {A, B} = B

# ---------------------------------------------------------------------------------------
# Integer weight units. A float sum of relation weights over the sites (the device
# lifecycle's surface and cluster surface recomputes, `ContactPhase`) adds each weight as an
# integer number of units 2^-e, in Int64, so the sum is exact and does not depend on the
# order. The scale is static: one site adds at most W = Σ_k |w_k| to an entry and at most n
# sites add to it, so e = 62 − ⌈log₂ n⌉ − ⌈log₂ W⌉ − 1 keeps the sum below 2^62. A weight is
# held to 2^-e (2^-31 for Moore(1) 1/|o| weights at 300³; 2^-40 at 512²), and the sum of the
# quantized weights is then exact. Unweighted relations (`weight` = 1) and integer columns
# keep their atomic adds: their sums are integers, exact in any order (in a float column,
# below 2^24 for Float32 and 2^53 for Float64 per entry).

"""
    _weight_units(rel, n) -> (; e, q) or nothing

The integer weight units of relation `rel` for sums over at most `n` sites: `q[k]` is
`round(weight(rel, k) · 2^e)` (`Int64`). `nothing` for an unweighted relation. A weight
below half a unit, `2^-(e+1)`, rounds to 0 units (its bonds add nothing); its contribution
is then below `2^-(e+1)` per bond. Copies add the float weights, so a weighted tracker can
differ from `recompute_surface` by up to `4 N W 2^-62` per division, plus the tracker
column's own rounding, about `eps(T)/2` of its value per add (each copy commit and each
division round; the larger term in Float32): compare with a tolerance.
"""
_weight_units(::Relation{N, K, Nothing}, n::Integer) where {N, K} = nothing
function _weight_units(rel::Relation{N, K}, n::Integer) where {N, K}
    W = sum(k -> abs(Float64(weight(rel, k))), 1:K; init = 0.0)
    e = W == 0 ? 0 : 62 - _reduce_bits(n) - (exponent(W) + 1) - 1
    return (; e, q = ntuple(k -> round(Int64, ldexp(Float64(weight(rel, k)), e)), Val(K)))
end
# the units of a sum into a column of type T: float columns of a weighted relation (and
# Float16, whose integers are exact only to 2048), else nothing (atomic adds). The types of
# `T` and `rel` decide between the two.
_sum_units(::Type{T}, rel, n) where {T} = nothing
_sum_units(::Type{T}, rel, n) where {T <: AbstractFloat} = _weight_units(rel, n)
_sum_units(::Type{Float16}, rel, n) = _weight_units(rel, n)
_sum_units(::Type{Float16}, rel::Relation{N, K, Nothing}, n) where {N, K} =
    _unit_weights(rel, n)
# the same with the form of the sums, which the backend decides at run time: the type of the
# result is not inferred
function _units_for(::Type{T}, rel, n, backend) where {T}
    u = _sum_units(T, rel, n)
    # `_FLOAT_ATOMICS`: negative controls only (tests)
    (u === nothing || _FLOAT_ATOMICS[]) && return nothing
    return (; u.e, u.q, paired = Val(_paired(backend)))
end
"""
    contact_scratch(T, rel) -> Bool

Whether [`ContactPhase`](@ref) over relation `rel` in a state of number type `T` sums in
integer units, and so needs the `#ct_` scratch columns of [`empty_contacts`](@ref): a
weighted relation in a float table, or a Float16 table. The answer does not depend on the
number of cells or the backend.
"""
contact_scratch(::Type{T}, rel) where {T} = _units_for(T, rel, 1, CPU()) !== nothing

function _unit_weights(::Relation{N, K}, n) where {N, K}
    e = 62 - _reduce_bits(n) - (exponent(Float64(K)) + 1) - 1
    return (; e, q = ntuple(_ -> Int64(1) << e, Val(K)))
end
# the k-th weight as added: units, or the weight in the column's type
@inline _wt(::Nothing, rel, k, ::Type{T}) where {T} = T(weight(rel, k))
# bounds: k ≤ length(rel) = length(u.q), one unit weight per offset
@inline _wt(u::NamedTuple, rel, k, ::Type{T}) where {T} = @inbounds u.q[k]
@inline _wzero(::Nothing, ::Type{T}) where {T} = zero(T)
@inline _wzero(::NamedTuple, ::Type{T}) where {T} = Int64(0)
# the value of `a` units in type T (`e = nothing`: `a` is a float sum of the weights)
@inline _wvalue(::Type{T}, a::Int64, e) where {T} = T(ldexp(_cr_work(T)(a), -e))
@inline _wvalue(::Type{T}, a::AbstractFloat, ::Nothing) where {T} = T(a)

"""
Warn when a cell sum exceeded its column's number type since the last read point
(`REDUCE_STATUS`), and clear the word. The run continues (the sum is ±Inf in the state).
"""
function _check_reduce_status!(stats, st, t, backend)
    model = st.model
    haskey(model, REDUCE_STATUS) || return nothing
    w = getfield(model, REDUCE_STATUS)
    s = _readback(stats, w)
    s & STATUS_SUM_RANGE == 0 && return nothing
    j = Int(s >> 8)
    names = keys(st.cell)
    name, T = if 1 <= j <= length(names)
        (names[j], eltype(getfield(st.cell, names[j])))
    else
        (Symbol("?"), Float32)
    end
    route = if T <: Float64
        "rescale the summed expression"
    elseif _atomic64(backend)
        "build the problem in Float64 (`PottsProblem(…; T = Float64)`) or rescale the \
            summed expression"
    else
        "rescale the summed expression (this device has no Float64)"
    end
    @warn string(
        j == 0 ? "a sum of an input of `@membrane`" :
            "the cell sum `$name` (`integral`, `CellReduce`)", " exceeded floatmax(", T,
        ") = ", floatmax(T),
        " by MCS ", t, " and is stored as ±Inf; ", route
    )
    fill!(w, zero(eltype(w)))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Contact graph (host)

"""
    ContactGraph

The cells that touch over a relation and their shared interface measure (weighted bond
count), in compressed sparse row form.

Build one with [`contact_graph`](@ref) and query it with [`contact_neighbors`](@ref) and
[`contact_measure`](@ref).

# Fields
- `row_ptr::Vector{Int32}`: the neighbors of cell `c` are
  `col[row_ptr[c]:row_ptr[c+1]-1]`.
- `col::Vector{Int32}`: the neighbor cells, sorted within each row.
- `measure::Vector{T}`: the interface measure of each neighbor, alongside `col`.
- `medium::Vector{T}`: the interface of each cell with the medium.
"""
struct ContactGraph{T}
    row_ptr::Vector{Int32}
    col::Vector{Int32}
    measure::Vector{T}
    medium::Vector{T}
end

"""
    contact_graph(σ, lattice, relation, ncell) -> ContactGraph

Build the contact graph of cells `1:ncell` from scratch, on the host.

Any resolved relation works, weighted or not. A face-sharing graph uses the relation of
`VonNeumann()`.

# Arguments
- `σ`: the `ownership` array, on the host.
- `lattice::Lattice`: the lattice of `σ`.
- `relation`: a resolved relation (see [`relation`](@ref)).
- `ncell::Integer`: the number of cell slots.

# Returns
- `ContactGraph`: with measures of the relation's weight type.

# Examples
```jldoctest
julia> using CorePotts

julia> using CorePotts: contact_measure

julia> l = Lattice((2, 2); boundary = Closed()); σ = Int32[1 2; 0 2];

julia> g = contact_graph(σ, l, relation(VonNeumann(), l), 2);

julia> collect(contact_neighbors(g, 2)), contact_measure(g, 1, 2), contact_measure(g, 2, 0)
(Int32[1], 1, 1)
```

See also [`ContactGraph`](@ref), [`empty_contacts`](@ref).
"""
function contact_graph(σ, lat::Lattice, r::Relation, ncell::Integer)
    T = typeof(weight(r, 1))
    pairs = Dict{Tuple{Int32, Int32}, T}()
    medium = zeros(T, ncell)
    for i in 1:nsites(lat)
        a = σ[i]
        x = coordinates(lat, i)
        for k in 1:length(r)
            inside, y = shift(lat, x, r.offsets[k])
            inside || continue
            b = σ[linear_index(lat, y)]
            (a == b || a == 0) && continue
            w = weight(r, k)
            if b == 0
                medium[a] += w
            else
                pairs[(a, b)] = get(pairs, (a, b), zero(T)) + w
            end
        end
    end
    counts = zeros(Int32, ncell)
    for (a, _) in keys(pairs)
        counts[a] += 1
    end
    row_ptr = Int32[1; 1 .+ cumsum(counts)]
    col = zeros(Int32, length(pairs))
    measure = zeros(T, length(pairs))
    fill_ptr = copy(row_ptr[1:ncell])
    for ((a, b), m) in sort!(collect(pairs); by = first)
        col[fill_ptr[a]] = b
        measure[fill_ptr[a]] = m
        fill_ptr[a] += 1
    end
    return ContactGraph(row_ptr, col, measure, medium)
end

"""
    contact_neighbors(g::ContactGraph, c)

Return the neighboring cells of cell `c`, sorted by number.

# Arguments
- `g::ContactGraph`: the contact graph.
- `c`: the cell number.

# Returns
- A view of `g.col`.

See also [`contact_measure`](@ref), [`contact_graph`](@ref).
"""
contact_neighbors(g::ContactGraph, c) = view(g.col, g.row_ptr[c]:(g.row_ptr[c + 1] - 1))
"""
    contact_measure(g::ContactGraph, c, n)

Return the shared interface measure of cells `c` and `n` in the contact graph.

The result is zero if they do not touch. With `n = 0` it is `c`'s interface with the
medium.

# Arguments
- `g::ContactGraph`: the contact graph.
- `c`: the cell number.
- `n`: the other cell number, or `0` for the medium.

# Returns
- The measure, of the graph's measure type.

See also [`contact_neighbors`](@ref), [`contact_graph`](@ref).
"""
function contact_measure(g::ContactGraph{T}, c, n) where {T}
    n == 0 && return g.medium[c]
    r = g.row_ptr[c]:(g.row_ptr[c + 1] - 1)
    j = searchsortedfirst(view(g.col, r), n)
    return j <= length(r) && g.col[r[j]] == n ? g.measure[r[j]] : zero(T)
end

# ---------------------------------------------------------------------------------------
# Contact table (device)

"""
    empty_contacts(maxdeg, ncell; T = Float32, table = :contact, points = 0) -> NamedTuple

Return an empty contact table to merge into the cell state, filled by
[`ContactPhase`](@ref).

The columns are:

- `contact_nbr[k, c]`: the neighbor in slot `k` of cell `c` (`0` for an empty slot); a row
  holds its neighbors in increasing number, then its empty slots.
- `contact_measure[k, c]`: the shared weighted bond count.
- `contact_medium[c]`: the interface with the medium.
- `contact_overflow[c]`: the bonds dropped because `c`'s row was full. A nonzero value
  means `maxdeg` is too small; which bonds were dropped then depends on the order.
- `#contact_filled[c]`: 1 when slot 1 of `c`'s row holds a neighbor, 0 for an empty row, so
  a rebuild reads no row of a cell without neighbors.
- The `#ct_` columns: the scratch of a weighted relation's exact sums, in integer weight
  units.
- `#contact_point[r, c]` (with `points = N`): the sums of the contact points, read by
  `CorePotts.contact_position`. Slot `k` has `N + 1` rows from `(k - 1) * (N + 1) + 1` on:
  the sum of `2δ + d` over its links, with `δ` the minimum-image offset of the link's site
  from the anchor of `c` and `d` the step to the other site, then the number of links. Slot
  `maxdeg + 1` is the medium.

# Arguments
- `maxdeg::Integer`: the number of neighbor slots per cell.
- `ncell::Integer`: the number of cell slots.

# Keywords
- `T::Type = Float32`: the element type of the measures.
- `table::Symbol = :contact`: the name of the table. Another name gives columns of other
  names (`CorePotts.contact_columns`), so a state can hold a table for each of several
  relations.
- `points::Integer = 0`: the number of lattice axes, to add the `#contact_point` column.

# Returns
- `NamedTuple`: the columns above.

See also [`ContactPhase`](@ref), [`contact_slot`](@ref).
"""
function empty_contacts(
        maxdeg::Integer, ncell::Integer; T::Type = Float32, table::Symbol = :contact,
        points::Integer = 0
    )
    names = contact_columns(table)
    arrays = (
        zeros(Int32, maxdeg, ncell), zeros(T, maxdeg, ncell), zeros(T, ncell),
        zeros(Int32, ncell), zeros(Int32, ncell), zeros(Int64, maxdeg + 1, ncell),
        zeros(UInt32, maxdeg + 1, ncell), zeros(Int32, maxdeg + 1, ncell),
    )
    t = NamedTuple{values(names)[1:8]}(arrays)
    points == 0 && return t
    sums = zeros(Int32, (points + 1) * (maxdeg + 1), ncell)
    return merge(t, NamedTuple{(names.point,)}((sums,)))
end
"""
    contact_columns(table = :contact) -> NamedTuple

The names of the columns of contact table `table` ([`empty_contacts`](@ref)): `nbr`,
`measure`, `medium`, `overflow`, `filled`, the scratch `acc`, `lo` and `hi` of a weighted
relation, and `point`. For the table `:contact` they are `contact_nbr`, `contact_measure`,
`contact_medium`, `contact_overflow`, `#contact_filled`, `#ct_acc`, `#ct_lo`, `#ct_hi` and
`#contact_point`.
"""
function contact_columns(table::Symbol = :contact)
    table === :contact && return _ContactColumns(
        (
            :contact_nbr, :contact_measure, :contact_medium, :contact_overflow,
            Symbol("#contact_filled"), _CT_ACC, _CT_LO, _CT_HI, Symbol("#contact_point"),
        )
    )
    # the scratch columns keep the `#ct_` prefix (`_is_scratch_column`). `filled` has none:
    # a daughter takes its parent's row, so it takes the flag of the row too
    s(k) = Symbol("#ct_", table, "_", k)
    n(k) = Symbol("#", table, "_contact_", k)
    return _ContactColumns(
        (
            n("nbr"), n("measure"), n("medium"), n("overflow"), n("filled"), s("acc"),
            s("lo"), s("hi"), n("point"),
        )
    )
end
const _ContactColumns = NamedTuple{
    (:nbr, :measure, :medium, :overflow, :filled, :acc, :lo, :hi, :point),
}
const _CT_ACC = Symbol("#ct_acc")         # row maxdeg + 1: the medium
const _CT_LO = Symbol("#ct_lo")
const _CT_HI = Symbol("#ct_hi")

"""
    ContactPhase(relation = :contact; table = :contact)

Construct a phase that rebuilds the contact table of [`empty_contacts`](@ref) from `σ` on
the device.

Rows are built with atomic insertion, then each row is sorted by neighbor number, so the
filled slots come first, in increasing neighbor number, whatever the order of the
insertions; query the table with [`contact_slot`](@ref) and
`contact_measure(cell, a, b)`. The measures do not depend
on the order: a weighted relation in a float table is summed in integer weight units, and
unit weights are integer counts. A weighted relation needs the `#ct_` columns of
`empty_contacts`; without them the phase throws an `ArgumentError`. A link dropped because
a row is full adds to `contact_overflow` and, when `st.model` has a status word
([`MODEL_STATUS`](@ref CorePotts.MODEL_STATUS)), sets
[`STATUS_CONTACT_OVERFLOW`](@ref CorePotts.STATUS_CONTACT_OVERFLOW) in it, which fails the
run (after the MCS on the CPU, at the next host read point on a device).

A rebuild clears only the filled slots of each row, up to the first empty one, so it costs
the cells and their neighbors and not `maxdeg`. It reads no row of a cell without
neighbors, as most free cell slots are (the column `#contact_filled`). It relies on rows
without a gap and on that column, which `empty_contacts`, this phase, a division and
[`with_capacity`](@ref) leave right. Among the `at_init` phases of [`Phases`](@ref) it
clears the whole table first, so a state that you supply can hold any rows; a run without it
there needs a table that one of these four left.

# Arguments
- `relation::Symbol = :contact`: the name of the relation in the run context.

# Keywords
- `table::Symbol = :contact`: the name of the table (`empty_contacts(…; table)`).

See also [`empty_contacts`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct ContactPhase{R, C}       # `C`: the values of `contact_columns`
    full::Bool                  # clear the whole table first, not only the filled slots
end
function ContactPhase(relation::Symbol = :contact; table::Symbol = :contact)
    return ContactPhase{relation, values(contact_columns(table))}(false)
end
# a start may hold any rows, so its rebuild clears them whole (`Phases`)
_at_init(::ContactPhase{R, C}) where {R, C} = ContactPhase{R, C}(true)

# Clear cell a's row up to its first empty slot. That is all of it, since a row has no gap:
# an insertion claims a slot only after it read every earlier one as taken, the sort keeps
# the filled slots first, and a daughter copies its parent's whole row. A slot holds a
# measure or point sums only when it is filled; the medium's point sums have a slot of
# their own, the last.
#
# `filled[a]` says whether the row holds a neighbor. The rows are far apart in memory, so on
# a device even one read per row costs time, and most slots of a run with a large capacity
# are free. The volume does not tell: a cell that died since the last rebuild has volume 0
# and a filled row.
@inline function _contact_clear_body!(a, nbr, measure, medium, overflow, filled, S, rows)
    # bounds: a ≤ the cells, the columns of every array; k ≤ D = size(nbr, 1) =
    # size(measure, 1), and S has D + 1 slots
    D = size(nbr, 1)
    @inbounds medium[a] = zero(eltype(medium))
    @inbounds overflow[a] = zero(eltype(overflow))
    _pt_zero!(S, rows, D + 1, a)
    @inbounds(filled[a]) == 0 && return nothing
    @inbounds filled[a] = zero(eltype(filled))
    for k in 1:D
        @inbounds(nbr[k, a]) == 0 && break
        @inbounds nbr[k, a] = zero(eltype(nbr))
        @inbounds measure[k, a] = zero(eltype(measure))
        _pt_zero!(S, rows, k, a)
    end
    return nothing
end

# The slot of neighbor `b` in cell `a`'s row, claimed if it is new; 0 when the row is full.
# The one work item that claims slot 1 sets `filled[a]`, which only later launches read.
@inline function _contact_claim!(nbr, filled, a, b)
    for s in 1:size(nbr, 1)
        # bounds: s ≤ the slots; a ≤ capacity, the columns of nbr and the length of filled
        cur = @inbounds nbr[s, a]
        cur == b && return s
        if cur == 0
            old, ok = @inbounds Atomix.@atomicreplace(
                :monotonic, :monotonic, nbr[s, a], Int32(0) => b
            )
            ok && s == 1 && (@inbounds filled[a] = one(eltype(filled)))
            (ok || old == b) && return s
        end
    end
    return 0
end

# `pt`: `nothing`, or the contact-point sums and the cells' anchors
#
# The atomics are `:monotonic`. The adds are sums that no work item reads before the next
# launch, and a slot is written once: a claim that read a stale 0 fails and returns the
# owner. The default order makes a device wait for its stores and drop its caches after each
# atomic, so the reads that follow miss (on ROCm, 42 % of this kernel's time in a model of
# 128 replicas of 200² sites).
@inline function _contact_body!(
        i, nbr, measure, medium, overflow, filled, σ, lat, r, u, sc, status, pt
    )
    # bounds: i ≤ nsites = length(σ); a ≤ capacity, the columns of nbr and measure
    a = @inbounds σ[i]
    return if a != 0
        x = coordinates(lat, i)
        maxdeg = size(nbr, 1)
        for k in 1:length(r)
            inside, y = shift(lat, x, @inbounds r.offsets[k])
            inside || continue
            b = @inbounds σ[linear_index(lat, y)]
            b == a && continue
            w = _wt(u, r, k, eltype(measure))
            if b == 0
                _ct_add!(u, sc, medium, a, maxdeg + 1, a, w)
                _pt_add!(pt, lat, x, (@inbounds r.offsets[k]), maxdeg + 1, a)
                continue
            end
            slot = _contact_claim!(nbr, filled, a, b)
            if slot == 0
                Atomix.@atomic :monotonic overflow[a] += Int32(1)
                _set_status!(status, STATUS_CONTACT_OVERFLOW)
            else
                _ct_add!(u, sc, measure, CartesianIndex(slot, a), slot, a, w)
                _pt_add!(pt, lat, x, (@inbounds r.offsets[k]), slot, a)
            end
        end
    end
end

# The same table on a device, without contact points. Most sites link to one or two cells
# over several offsets each, so a work item reads every owner first, in registers, and then
# makes one slot search and one add per distinct neighbor: on ROCm, 40 % less time than one
# per link. A sum of unit weights is a count, and a sum of weight units is exact, so the
# table is the same. The host keeps the loop over the links, which takes 15 % less time
# there and keeps the neighbors of a row that overflows.
#
# The most offsets: Base's `map` over a tuple of 32 or more entries goes through a
# `Vector{Any}`, which is not device code (D-461). A longer relation, such as 3D
# `NeighborOrder(4)` with 32 offsets, takes the loop over the links.
const _CONTACT_LINKS_MAX = 31
@inline function _contact_links_body!(
        i, nbr, measure, medium, overflow, filled, σ, lat, r::Relation{N, K}, u, sc, status
    ) where {N, K}
    # bounds: as in `_contact_body!`; `shift` returns a site of the lattice
    a = @inbounds σ[i]
    a == 0 && return nothing
    x = coordinates(lat, i)
    # the owner at each offset, `a` itself where there is no link
    owners = ntuple(Val(K)) do k
        inside, y = shift(lat, x, @inbounds r.offsets[k])
        ifelse(inside, (@inbounds σ[linear_index(lat, y)]), a)
    end
    T, M = eltype(measure), size(nbr, 1) + 1
    b = _next_owner(owners, a, oftype(a, -1))
    while b != typemax(b)
        w = _links_weight(u, owners, b, T)
        if b == 0
            _ct_add!(u, sc, medium, a, M, a, w)
        else
            slot = _contact_claim!(nbr, filled, a, b)
            if slot == 0
                @inbounds Atomix.@atomic :monotonic overflow[a] += _links(owners, b)
                _set_status!(status, STATUS_CONTACT_OVERFLOW)
            else
                _ct_add!(u, sc, measure, CartesianIndex(slot, a), slot, a, w)
            end
        end
        b = _next_owner(owners, a, b)
    end
    return nothing
end
# the smallest owner above `last` other than `a`, or `typemax`: each is above the one before
@inline _next_owner(owners, a, last) =
    minimum(map(b -> ifelse((b > last) & (b != a), b, typemax(b)), owners))
@inline _links(owners, b) = foldl(+, map(x -> Int32(x == b), owners))
@inline _links_weight(::Nothing, owners, b, ::Type{T}) where {T} = T(_links(owners, b))
@inline _links_weight(u::NamedTuple, owners, b, ::Type{T}) where {T} =
    foldl(+, map((x, q) -> ifelse(x == b, q, zero(q)), owners, u.q))
# whether `_contact_links_body!` builds a table of measures `T`: sums that do not depend on
# the order, so weight units, or counts in a float type (`u === nothing` with a weighted
# relation: an integer table, or a test control)
function _reads_links_first(launcher, r::Relation{N, K}, u, pt, ::Type{T}) where {N, K, T}
    Exec.ishost(_launcher_backend(launcher)) && return false
    exact = u !== nothing || (r.weights === nothing && T <: AbstractFloat)
    return exact && pt === nothing && 1 <= K <= _CONTACT_LINKS_MAX
end

# The link from site `x` of cell `a` over the step `d`, into the point sums of slot `slot`:
# twice the offset of its midpoint from the anchor of `a`, and one link. Integers, so the
# sums do not depend on the order.
@inline _pt_add!(::Nothing, lat, x, d, slot, a) = nothing
@inline function _pt_add!(pt::NamedTuple, lat::Lattice{N}, x, d, slot, a) where {N}
    δ = min_image(lat, x, anchor(pt, a, Val(N)))
    r = (slot - 1) * (N + 1)
    S = pt.sums
    # bounds: slot ≤ maxdeg + 1, so r + N + 1 ≤ the rows of the sums; a ≤ capacity
    ntuple(Val(N)) do e
        @inbounds Atomix.@atomic :monotonic S[r + e, a] += (2 * δ[e] + d[e]) % Int32
        nothing
    end
    @inbounds Atomix.@atomic :monotonic S[r + N + 1, a] += Int32(1)
    return nothing
end

"""
    contact_position(T, sums, cell, lattice, a, slot) -> NTuple{N, T}

Return the mean contact point of cell `a` in slot `slot` of a contact table with the
`#contact_point` column `sums` ([`empty_contacts`](@ref)), as a Cartesian position in the
convention of [`centroid_position`](@ref): the mean midpoint of the links, each counted once
whatever its weight. The mean is taken in the minimum image about the anchor of `a`, then
wrapped into the lattice on periodic axes. A slot without links gives zeros.
"""
@inline function contact_position(
        ::Type{T}, sums, cell, l::Lattice{N}, a, slot
    ) where {T, N}
    r = (slot - 1) * (N + 1)
    # bounds: a is a cell id ≤ capacity; slot ≤ maxdeg + 1 (`contact_slot`, or the medium)
    n = @inbounds sums[r + N + 1, a]
    n > 0 || return ntuple(_ -> zero(T), Val(N))
    A = anchor(cell, a, Val(N))
    x = ntuple(Val(N)) do e
        y = T(A[e]) + T(@inbounds sums[r + e, a]) / T(2 * Int(n))
        l.periodic[e] ? mod(y - one(T), T(l.dims[e])) + one(T) : y
    end
    return embed(l, x)
end

# a weight into the table: an atomic add, or its units into row `s` of column `a` of the
# scratch
@inline _ct_add!(::Nothing, sc, col, I, s, a, w) =
    (Atomix.@atomic :monotonic col[I] += w; nothing)
@inline function _ct_add!(u::NamedTuple, sc, col, I, s, a, w)
    return _cr_add!(sc, (a - 1) * size(sc.acc, 1) + s, w, u.paired)
end
# cell a's measures from their units, the scratch cleared. The units of a slot are 0 unless
# it is filled, so the walk ends at the first empty slot and an empty row has none, unless
# the table may have come with any scratch (`full`). The medium has units without a row.
@inline function _contact_fold_body!(a, nbr, measure, medium, filled, sc, u, full)
    M = size(sc.acc, 1)
    # bounds: s < M = size(nbr, 1) + 1 = size(measure, 1) + 1; a ≤ the columns of both, the
    # length of medium and filled; _contact_units!: s ≤ M
    @inbounds medium[a] = _contact_units!(eltype(medium), sc, a, M, M, u)
    full || @inbounds(filled[a]) != 0 || return nothing
    for s in 1:(M - 1)
        full || @inbounds(nbr[s, a]) != 0 || break
        @inbounds measure[s, a] = _contact_units!(eltype(measure), sc, a, s, M, u)
    end
    return nothing
end
@inline function _contact_units!(::Type{T}, sc, a, s, M, u) where {T}
    j = (a - 1) * M + s
    v = _wvalue(T, _cr_acc(sc, j, u.paired), u.e)
    @inbounds begin                             # j ≤ M · cells, the length of each column
        sc.acc[j] = 0
        sc.lo[j] = 0
        sc.hi[j] = 0
    end
    return v
end

function (ph::ContactPhase)(st, p, ctx, key, mcs, backend)
    return _contact_table!(ph, st, ctx, backend)
end
# The launches of the contact table on `launcher`: a backend, or a batch (`_run_launch!`).
# One branch per form of the sums, each with units of a concrete type (`_units_for` has
# none): a launch whose argument types are not inferred boxes them in every step.
function _contact_table!(ph::ContactPhase{R, C}, st, ctx, launcher) where {R, C}
    T = eltype(getfield(st.cell, _ContactColumns(C).measure))
    u = _sum_units(T, getfield(ctx, R), length(st.ownership))
    return if u === nothing || _FLOAT_ATOMICS[]             # the controls of the tests
        _contact_launches!(ph, st, ctx, launcher, nothing)
    elseif _paired(_launcher_backend(launcher))
        _contact_launches!(ph, st, ctx, launcher, (; u.e, u.q, paired = Val(true)))
    else
        _contact_launches!(ph, st, ctx, launcher, (; u.e, u.q, paired = Val(false)))
    end
end
function _contact_launches!(ph::ContactPhase{R, C}, st, ctx, launcher, u) where {R, C}
    c = st.cell
    names = _ContactColumns(C)
    rel = getfield(ctx, R)
    n = length(st.ownership)
    nbr, measure = getfield(c, names.nbr), getfield(c, names.measure)
    medium, overflow = getfield(c, names.medium), getfield(c, names.overflow)
    haskey(c, names.filled) || throw(
        ArgumentError(
            string(
                "the contact table (`ContactPhase`) over the relation `", R, "` needs the \
                    column `", names.filled, "`: build the table with \
                    `empty_contacts(maxdeg, ncell; T)` and merge all of its columns"
            )
        )
    )
    filled = getfield(c, names.filled)
    u === nothing || haskey(c, names.acc) || throw(
        ArgumentError(
            string(
                "the contact table (`ContactPhase`) over the weighted relation `", R,
                "` needs the `#ct_` scratch columns ",
                "of `empty_contacts`: build the table with `empty_contacts(maxdeg, ncell; \
                    T)` and merge all of its columns"
            )
        )
    )
    sc = if u === nothing
        nothing
    else
        (;
            acc = getfield(c, names.acc), lo = getfield(c, names.lo),
            hi = getfield(c, names.hi),
        )
    end
    pt = if haskey(c, names.point)
        (; sums = getfield(c, names.point), c.anchor)
    else
        nothing
    end
    sums, rows = pt === nothing ? nothing : pt.sums, _pt_rows(ctx.lattice)
    if ph.full
        foreach(
            x -> _device_fill!(launcher, x, 0), (nbr, measure, medium, overflow, filled)
        )
        sums === nothing || _device_fill!(launcher, sums, 0)
    else
        _run_launch!(
            launcher, _contact_clear_body!, size(nbr, 2),
            (nbr, measure, medium, overflow, filled, sums, rows)
        )
    end
    args = (
        nbr, measure, medium, overflow, filled, st.ownership, ctx.lattice, rel, u, sc,
        _model_status_word(st.model),
    )
    if _reads_links_first(launcher, rel, u, pt, eltype(measure))
        _run_launch!(launcher, _contact_links_body!, n, args)
    else
        _run_launch!(launcher, _contact_body!, n, (args..., pt))
    end
    if u !== nothing
        _run_launch!(
            launcher, _contact_fold_body!, size(measure, 2),
            (nbr, measure, medium, filled, sc, u, ph.full)
        )
    end
    if Exec.ishost(_launcher_backend(launcher)) || pt !== nothing
        _run_launch!(
            launcher, _contact_sort_body!, size(nbr, 2), (nbr, measure, filled, sums, rows)
        )
    else
        _run_launch!(launcher, _contact_rank_body!, size(nbr, 2), (nbr, measure, filled))
    end
    return 2 + (ph.full ? 5 + (pt !== nothing) : 1) + (u !== nothing)
end
_pt_rows(::Lattice{N}) where {N} = Val(N + 1)

# cell a's row in increasing neighbor number (an insertion sort of its filled slots, which
# precede the empty ones), so a fold over the row runs in an order that does not depend
# on the order of the insertions
@inline function _contact_sort_body!(a, nbr, measure, filled, S, rows)
    D = size(nbr, 1)
    # bounds: j, k ≤ D = size(nbr, 1) = size(measure, 1); a ≤ the columns of both, the
    # length of filled
    @inbounds(filled[a]) == 0 && return nothing
    for j in 2:D
        b = @inbounds nbr[j, a]
        b == 0 && break
        m = @inbounds measure[j, a]
        s = _pt_get(S, rows, j, a)
        k = j
        while k > 1 && (@inbounds nbr[k - 1, a]) > b
            @inbounds nbr[k, a] = nbr[k - 1, a]
            @inbounds measure[k, a] = measure[k - 1, a]
            _pt_set!(S, rows, k, a, _pt_get(S, rows, k - 1, a))
            k -= 1
        end
        @inbounds nbr[k, a] = b
        @inbounds measure[k, a] = m
        _pt_set!(S, rows, k, a, s)
    end
    return nothing
end
# The same sort on a device, without contact points. The insertion sort is a chain of reads
# that wait for each other, and a wave of work items waits for its longest row. A short row
# is read at once, in registers, and each entry goes to the slot of its rank: the neighbors
# of a row are distinct. On ROCm 8 slots took less time than 12, 16 or 24.
const _CONTACT_RANK_SLOTS = 8
@inline function _contact_rank_body!(a, nbr, measure, filled)
    D, W = size(nbr, 1), _CONTACT_RANK_SLOTS
    # bounds: every slot is ≤ D = size(nbr, 1) = size(measure, 1); a ≤ the columns of both,
    # the length of filled
    @inbounds(filled[a]) == 0 && return nothing
    (D > 1 && @inbounds(nbr[2, a]) != 0) || return nothing
    D > W && @inbounds(nbr[W + 1, a]) != 0 &&
        return _contact_sort_body!(a, nbr, measure, filled, nothing, Val(1))
    ids = ntuple(k -> k <= D ? @inbounds(nbr[k, a]) : zero(eltype(nbr)), Val(W))
    ms = ntuple(k -> k <= D ? @inbounds(measure[k, a]) : zero(eltype(measure)), Val(W))
    ntuple(Val(W)) do k
        b = ids[k]
        # the filled slots precede the empty ones, so a rank is ≤ their number ≤ D
        r = 1 + foldl(+, map(x -> Int32((x != 0) & (x < b)), ids))
        if b != 0 && r != k
            @inbounds nbr[r, a] = b
            @inbounds measure[r, a] = ms[k]
        end
        nothing
    end
    return nothing
end
# the `M` point sums of slot `k` of cell `a`, or `nothing` without them
@inline _pt_get(::Nothing, ::Val{M}, k, a) where {M} = nothing
@inline function _pt_get(S, ::Val{M}, k, a) where {M}
    # bounds: k ≤ the slots of the table and a ≤ its cells, so k·M ≤ the rows of S
    return ntuple(e -> (@inbounds S[(k - 1) * M + e, a]), Val(M))
end
@inline _pt_set!(::Nothing, ::Val{M}, k, a, s) where {M} = nothing
@inline function _pt_set!(S, ::Val{M}, k, a, s) where {M}
    ntuple(e -> (@inbounds S[(k - 1) * M + e, a] = s[e]; nothing), Val(M))   # as `_pt_get`
    return nothing
end

@inline _pt_zero!(::Nothing, ::Val{M}, k, a) where {M} = nothing
@inline function _pt_zero!(S, rows::Val{M}, k, a) where {M}
    return _pt_set!(S, rows, k, a, ntuple(_ -> zero(eltype(S)), Val(M)))
end

# the model status word of `model` (a `NamedTuple`), or `nothing`
function _model_status_word(model::NamedTuple)
    return haskey(model, MODEL_STATUS) ? getfield(model, MODEL_STATUS) : nothing
end
_model_status_word(model) = nothing

"""
    contact_slot(cell, a, b) -> Int

Return the slot of cell `b` in cell `a`'s contact row, or `0` if `b` is not there.

It works on the device and on the host.

# Arguments
- `cell`: the cell state, with a `contact_nbr` column.
- `a`, `b`: the cell numbers.

# Returns
- `Int`: the slot, or `0`.

# Examples
```jldoctest
julia> using CorePotts

julia> using CorePotts: contact_slot

julia> cell = (; contact_nbr = Int32[3 1; 0 0]);

julia> contact_slot(cell, 1, 3), contact_slot(cell, 2, 3)
(1, 0)
```

See also [`ContactPhase`](@ref).
"""
@inline function contact_slot(cell, a, b)
    for k in 1:size(cell.contact_nbr, 1)
        # bounds: k over the rows of contact_nbr; a is a cell id ≤ capacity
        @inbounds(cell.contact_nbr[k, a]) == b && return k
    end
    return 0
end
"""
    contact_measure(cell, a, b)

Return the shared interface measure of cells `a` and `b` from the contact table.

With `b = 0` it is `a`'s interface with the medium. The result is zero if `b` is not in
`a`'s row.

# Arguments
- `cell`: the cell state, with the columns of [`empty_contacts`](@ref).
- `a`: the cell number.
- `b`: the other cell number, or `0` for the medium.

# Returns
- The measure, of the table's measure type.

See also [`contact_slot`](@ref), [`ContactPhase`](@ref).
"""
@inline function contact_measure(cell, a, b)
    # bounds: a is a cell id ≤ capacity = length(cell.contact_medium)
    b == 0 && return @inbounds cell.contact_medium[a]
    k = contact_slot(cell, a, b)
    return if k == 0
        zero(eltype(cell.contact_measure))
    else
        @inbounds cell.contact_measure[k, a]
    end
end
