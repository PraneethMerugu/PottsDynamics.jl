# The sites of each cell, and a phase that runs one function per cell over all of its sites
# (`CellSitePhase`): the substrate of a solver for site variables that share a sum over
# their cell (`dN/dt = f(N, ΣN)`), with the sum refreshed at every solver stage.
#
# The lists. `offsets[c]:(offsets[c + 1] - 1)` are the positions of cell `c` in `sites`,
# which holds the linear index of every site with an owner, cell after cell. The phase
# builds them from the ownership each time it runs, so no copy, division or removal can
# leave them stale. All launches, no host read:
#
#   zero      (cells)  the counts
#   count     (runs)   `cursor[c]` = the sites of c (atomic adds)
#   tiles     (tiles)  the sum of each tile of `⌈√cells⌉` counts
#   spine     (one)    the exclusive scan of the tile sums
#   offsets   (tiles)  the exclusive scan inside each tile; `cursor[c] = offsets[c]`
#   fill      (runs)   each run claims its positions with one atomic add, then writes them
#
# The order of the sites inside a cell depends on the schedule of the last launch. Nothing
# in a result may depend on it: the reductions below do not.
#
# The launch. On a device one workgroup of `CELL_LANES` work items ("lanes") runs one cell:
# lane l takes the positions l, l + 256, … of the cell. On the host one call runs one cell
# with one lane, and the thread team shares the cells by their sites
# (`Exec.host_launch_weighted!`). An empty slot runs nothing. Both run the same function on
# a `CellWork`, whose reductions hold the barriers.
#
# Barriers. Every lane of a workgroup runs the same cell, so it reaches the same barriers
# if each branch and loop around a reduction depends on reduced values only. The step size,
# the error and the number of steps of a solver are such values; cells take different step
# counts in different workgroups.
#
# The sums. `cell_sum` is the fixed-point sum of `CellReduce` (spatial.jl: the same scale,
# terms and rounding), with the lanes' parts added in workgroup memory. It equals a
# `CellReduce` over the same values bit for bit, on every backend, in any order.

"""Work items per cell of a [`CellSitePhase`](@ref) on a device."""
const CELL_LANES = 256
# the lanes that one lane adds in a stage of `_lane_fold!`: two stages for 256 lanes
const _FOLD_FAN = 16

# ---------------------------------------------------------------------------------------
# The lists

"""
    _cell_site_lists(backend, st) -> NamedTuple

Unfilled site lists for the cells of the state `st` (`offsets`, `sites`) with the scratch of
their build (`cursor`, `tiles`), in the trajectory's record of a batch (`_run_zeros`).
[`_build_cell_sites!`](@ref) fills them.
"""
function _cell_site_lists(backend, st)
    n, nc = length(st.ownership), ncells(st)
    I = site_index_type(n)
    return (;
        offsets = _run_zeros(backend, I, (nc + 1,)), sites = _run_zeros(backend, I, (n,)),
        cursor = _run_zeros(backend, I, (nc,)),
        tiles = _run_zeros(backend, I, (cld(nc, _cell_tile(nc)),)),
    )
end
# the cells per tile of the scan: ⌈√nc⌉
_cell_tile(nc) = max(ceil(Int, sqrt(nc)), 1)

"""
    _build_cell_sites!(launcher, lists, σ) -> Int

Fill the site lists `lists` from the ownership `σ`, and return the number of launches.
`launcher` is a backend, or a batch (`_run_launch!`). Does not synchronize.
"""
function _build_cell_sites!(launcher, lists, σ)
    (; offsets, sites, cursor, tiles) = lists
    n, nc = length(σ), length(cursor)
    k = _cr_run_length(_launcher_backend(launcher))
    m, T, nt = _cr_runs(n, k), _cell_tile(nc), length(tiles)
    _device_fill!(launcher, cursor, 0)
    _run_launch!(launcher, _cs_count_body!, m, (k, cursor, σ))
    _run_launch!(launcher, _cs_tile_body!, nt, (T, tiles, cursor))
    _run_launch!(launcher, _cs_spine_body!, 1, (tiles,))
    _run_launch!(launcher, _cs_offsets_body!, nt, (T, offsets, tiles, cursor))
    _run_launch!(launcher, _cs_fill_body!, m, (k, sites, cursor, σ))
    return 6
end

# Bounds of the bodies: a run's sites are ≤ length(σ) (`_cr_run`); an owner is ≤ the
# capacity = length(cursor); a tile t is ≤ the tiles, and its cells ≤ the capacity
# (`_cr_run`). The counts sum to at most length(σ) = length(sites), which bounds every
# claimed position.

# the end of the piece of one owner that starts at site `i` of a run that ends at `hi`
@inline function _same_owner(σ, i, hi)
    j = i
    while j < hi && @inbounds(σ[j + 1] == σ[i])
        j += 1
    end
    return j
end
@inline function _cs_count_body!(r, k, cursor, σ)
    run = _cr_run(r, length(σ), k)
    i = first(run)
    while i <= last(run)
        j = _same_owner(σ, i, last(run))
        c = @inbounds σ[i]
        c != 0 &&
            @inbounds Atomix.@atomic :monotonic cursor[c] += (j - i + 1) % eltype(cursor)
        i = j + 1
    end
    return nothing
end
@inline function _cs_tile_body!(t, T, tiles, cursor)
    s = zero(eltype(tiles))
    for c in _cr_run(t, length(cursor), T)
        s += @inbounds cursor[c]
    end
    @inbounds tiles[t] = s
    return nothing
end
@inline function _cs_spine_body!(_, tiles)
    s = one(eltype(tiles))
    for t in 1:length(tiles)
        m = @inbounds tiles[t]
        @inbounds tiles[t] = s
        s += m
    end
    return nothing
end
@inline function _cs_offsets_body!(t, T, offsets, tiles, cursor)
    nc = length(cursor)
    s = @inbounds tiles[t]
    for c in _cr_run(t, nc, T)
        m = @inbounds cursor[c]
        @inbounds offsets[c] = s
        @inbounds cursor[c] = s
        s += m
        c == nc && (@inbounds offsets[nc + 1] = s)       # length(offsets) = nc + 1
    end
    return nothing
end
@inline function _cs_fill_body!(r, k, sites, cursor, σ)
    I = eltype(sites)
    run = _cr_run(r, length(σ), k)
    i = first(run)
    while i <= last(run)
        j = _same_owner(σ, i, last(run))
        c = @inbounds σ[i]
        if c != 0
            m = (j - i + 1) % I
            # the first of the m positions that this piece claims
            q = @inbounds(Atomix.@atomic :monotonic cursor[c] += m) - m
            for s in i:j
                @inbounds sites[q + (s - i)] = s % I
            end
        end
        i = j + 1
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# One cell in one work item

"""
    CellWork

One cell as its [`CellSitePhase`](@ref) function sees it, in one of the work items
("lanes") that share the cell's sites: one lane on the host, 256 on a device.

A function visits its lane's sites and reduces over the whole cell:

- `for j in CorePotts.cell_positions(w)` runs over the lane's positions in the site list.
  `CorePotts.cell_site(w, j)` is the linear index of the site at position `j`.
- `w.scratch.name[j]` is the scratch of the phase. It is addressed by position, not by site.
- [`cell_sum`](@ref) and [`cell_max`](@ref) reduce over every site of the cell. All lanes
  get the same value.
- [`lead_lane`](@ref) is `true` in one lane, which writes the cell's own values.
- `length(w)` is the number of sites of the cell, at least 1.

**Every lane must make the same calls of `cell_sum` and `cell_max`, in the same order.** So
a condition or a loop count around such a call must come from reduced values, parameters or
cell values, never from one site or one lane. On a device, a lane that skips a call hangs
the launch.

A closure given to a reduction must not capture a variable that is assigned more than once
(a stage sum, a step size): Julia boxes it, and a kernel does not compile. Store the term in
the scratch instead, and reduce [`AtPosition`](@ref) of it.

The order of the sites in the list is not fixed between runs. The reductions do not depend
on it.
"""
struct CellWork{N, S, X, W, E}
    lane::Int
    first::Int                  # the cell's first and last position
    last::Int
    bits::Int                   # ⌈log₂ sites of the lattice⌉ (`_reduce_bits`)
    sites::S
    scratch::X
    word::W                     # workgroup memory, an entry per lane; `nothing` on the host
    expo::E
end
@inline function CellWork{N}(
        lane, first, last, bits, sites::S, scratch::X, word::W, expo::E
    ) where {N, S, X, W, E}
    return CellWork{N, S, X, W, E}(lane, first, last, bits, sites, scratch, word, expo)
end
@inline Base.length(w::CellWork) = w.last - w.first + 1

# every N-th position from `first` to `last` (a `StepRange` can throw, on a zero step)
struct _LanePositions{N}
    first::Int
    last::Int
end
@inline Base.iterate(r::_LanePositions, j::Int = r.first) =
    j <= r.last ? (j, j + _lanes(r)) : nothing
@inline _lanes(::_LanePositions{N}) where {N} = N
Base.eltype(::Type{<:_LanePositions}) = Int
@inline Base.length(r::_LanePositions{N}) where {N} =
    r.last < r.first ? 0 : (r.last - r.first) ÷ N + 1

"""
    cell_positions(w::CellWork)

Return the positions in the site list that this lane of `w` visits. Over all lanes, each
position of the cell comes once. A lane has none when the cell has fewer sites than lanes.

See also [`cell_site`](@ref), [`CellWork`](@ref).
"""
@inline cell_positions(w::CellWork{N}) where {N} =
    _LanePositions{N}(w.first + w.lane - 1, w.last)

"""
    cell_site(w::CellWork, j) -> Int

Return the linear index of the site at position `j` of the site list, where `j` comes from
[`cell_positions`](@ref).
"""
@inline cell_site(w::CellWork, j) = Int(@inbounds w.sites[j])    # j ≤ length(sites)

"""
    lead_lane(w::CellWork) -> Bool

Return `true` in exactly one lane of the cell. This lane writes the values of the cell
itself, for example `st.cell.x[c]`.
"""
@inline lead_lane(w::CellWork) = w.lane == 1

"""
    raise_status!(w::CellWork, status, bit::UInt32) -> nothing

[`raise_status!`](@ref) once for the cell, from its lead lane. Every lane must call it.
"""
@inline function raise_status!(w::CellWork, status, bit::UInt32)
    lead_lane(w) && raise_status!(status, bit)
    return nothing
end

"""
    AtSite(u)

The term `u[i]` of site `i`, for [`cell_sum`](@ref) and [`cell_max`](@ref): `u` is a site
array. Generated code uses it where it cannot hold a closure.

See also [`AtPosition`](@ref).
"""
struct AtSite{A}
    u::A
end
# bounds: i is a site ≤ the lattice's sites = length(u)
@inline (t::AtSite)(i, j) = @inbounds t.u[i]
"""
    AtPosition(x)

The term `x[j]` of the site at position `j`, for [`cell_sum`](@ref) and
[`cell_max`](@ref): `x` is a scratch array of the phase (`w.scratch.name`).

See also [`AtSite`](@ref).
"""
struct AtPosition{A}
    x::A
end
# bounds: j is a position ≤ the lattice's sites = length(x)
@inline (t::AtPosition)(i, j) = @inbounds t.x[j]

# ---------------------------------------------------------------------------------------
# The reductions

# `op` over one value per lane, in every lane, with the lanes' memory `mem`; `op` must be
# associative and commutative on the exact values. The memory may be written again after
# the next barrier (a lane may still read the result until then).
@inline _lane_fold!(op::O, ::Nothing, w::CellWork, x) where {O} = x
@inline function _lane_fold!(op::O, mem, w::CellWork{N}, x) where {O, N}
    l = w.lane
    # bounds: l and every k are ≤ N = length(mem)
    @inbounds mem[l] = x
    KernelInterface.barrier()
    s = 1
    while s < N
        if (l - 1) % (_FOLD_FAN * s) == 0
            a = @inbounds mem[l]
            k = l + s
            while k <= min(N, l + (_FOLD_FAN - 1) * s)
                a = op(a, @inbounds mem[k])
                k += s
            end
            @inbounds mem[l] = a
        end
        KernelInterface.barrier()
        s *= _FOLD_FAN
    end
    return @inbounds mem[1]
end
# before a reduction that writes `word` first: the last one may have ended with a read of it
@inline _word_barrier(::Nothing) = nothing
@inline _word_barrier(word) = KernelInterface.barrier()

"""
    cell_sum(f, w::CellWork, T) -> T

Return the sum of `f(i, j)` over every site of the cell, `i` the site and `j` its position,
in number type `T`. Every lane gets the sum.

The sum equals that of a [`CellReduce`](@ref) of the same values into a column of type `T`,
bit for bit. So it does not depend on the order of the sites, the lanes or the threads, or
on whether the run is part of a batch. For a float, `f` is called twice per site and must
give the same value both times: store an expensive term in the scratch, and sum
[`AtPosition`](@ref) of it. A NaN gives NaN, and a sum beyond `T` gives ±Inf without the
warning of `CellReduce`: a solver must check that it is finite. `T` may be an integer, a
float or a `ForwardDiff.Dual` of a float.

# Examples
```julia
S = CorePotts.cell_sum(CorePotts.AtSite(st.site.N), w, Float32)
```

See also [`cell_max`](@ref), [`CellWork`](@ref).
"""
@inline function cell_sum(f::F, w::CellWork, ::Type{T}) where {F, T}
    # the parts of `T` one after another, as `CellReduce` sums them
    parts = map(_SumPart{T}(f, w), ntuple(Val, Val(_nparts(T))))
    return _join_parts(zero(T), parts)
end
@inline function cell_sum(f::F, w::CellWork, ::Type{T}) where {F, T <: Integer}
    q = Int64(0)
    for j in cell_positions(w)
        q += convert(T, f(cell_site(w, j), j)) % Int64
    end
    _word_barrier(w.word)
    return _lane_fold!(+, w.word, w, q) % T
end
struct _SumPart{T, F, W}
    f::F
    w::W
end
@inline _SumPart{T}(f::F, w::W) where {T, F, W} = _SumPart{T, F, W}(f, w)
@inline (s::_SumPart{T})(part::Val) where {T} = (part, _sum_part(s.f, s.w, T, part))
@inline _join_parts(x, parts::Tuple) =
    Base.afoldl((y, (part, v)) -> _set_part(y, part, v), x, parts...)

# One float part of a sum: the largest exponent of the cell, then the fixed-point terms at
# its scale. `expo` is written first and `word` last, so the next sum needs no barrier.
@inline function _sum_part(f::F, w::CellWork, ::Type{T}, part::Val) where {F, T}
    P = _part_type(T)
    W = _cr_work(P)
    x = Int32(0)
    for j in cell_positions(w)
        x = _join_class(x, _value_class(_term(f, w, j, T, part)))
    end
    x = _lane_fold!(_join_class, w.expo, w, x)
    b, flags = x & _CLASS_EXPONENT, x >> _CLASS_SHIFT
    e = _cr_shift(W, b, w.bits)
    q = Int64(0)
    for j in cell_positions(w)
        q += _cr_term(_term(f, w, j, T, part), e)
    end
    return _cr_result(P, flags, b, _lane_fold!(+, w.word, w, q), w.bits)
end
@inline function _term(f::F, w, j, ::Type{T}, part) where {F, T}
    return _cr_work(_part_type(T))(_get_part(convert(T, f(cell_site(w, j), j)), part))
end
# The class of a term in one word: its biased exponent (0 for a zero), or the flag of a NaN
# (1), Inf (2) or -Inf (4) above it, as the `exp` and `flag` columns of `CellReduce`
const _CLASS_SHIFT = 16
const _CLASS_EXPONENT = Int32(0xffff)
@inline function _value_class(v)
    isfinite(v) && return iszero(v) ? Int32(0) : _cr_biased(v)
    return _nonfinite_flag(v) << _CLASS_SHIFT
end
@inline _join_class(a::Int32, b::Int32) =
    max(a & _CLASS_EXPONENT, b & _CLASS_EXPONENT) | ((a | b) & ~_CLASS_EXPONENT)

const _MaxInteger = Union{Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32}
"""
    cell_max(f, w::CellWork, T) -> T

Return the largest `f(i, j)` over every site of the cell, `i` the site and `j` its position,
in number type `T`: a float, or an integer that fits in `Int64`. Every lane gets it.

It does not depend on the order of the sites. A NaN gives NaN, so an error norm that is not
a number is not lost.

See also [`cell_sum`](@ref), [`CellWork`](@ref).
"""
@inline function cell_max(
        f::F, w::CellWork, ::Type{T}
    ) where {F, T <: Union{_PartFloat, _MaxInteger}}
    k = typemin(Int64)
    for j in cell_positions(w)
        k = max(k, _max_key(convert(T, f(cell_site(w, j), j))))
    end
    _word_barrier(w.word)
    return _max_value(T, _lane_fold!(max, w.word, w, k))
end
# a number as an `Int64` that orders as `max` does: -Inf < … < -0.0 < 0.0 < … < Inf < NaN
@inline _max_key(x::_MaxInteger) = Int64(x)
@inline _max_value(::Type{T}, k::Int64) where {T <: _MaxInteger} = k % T
@inline _max_key(x::Float16) = _max_key(Float32(x))
@inline _max_value(::Type{Float16}, k::Int64) = Float16(_max_value(Float32, k))
for (T, I) in ((Float32, Int32), (Float64, Int64))
    @eval begin
        @inline _max_key(x::$T) =
            Int64(_flip(reinterpret($I, ifelse(isnan(x), $T(NaN), x))))
        @inline _max_value(::Type{$T}, k::Int64) = reinterpret($T, _flip(k % $I))
    end
end
# the bits of a negative float order the other way; its own inverse
@inline _flip(b::I) where {I} = b ⊻ ((b >> (8 * sizeof(I) - 1)) & typemax(I))

# ---------------------------------------------------------------------------------------
# The phase

"""
    CellSitePhase(name, f!; scratch = (;))

A phase that runs `f!(w, st, p, ctx, key, mcs, c)` for every cell `c` that has sites, with
all of the cell's sites in the [`CellWork`](@ref) `w`.

It serves solvers of site variables that share a sum over their cell: the sum is taken again
at every stage, inside one launch. On a device each cell is one workgroup. On the CPU the
cells spread over the threads by their number of sites. The site lists are built from the
ownership at the start of the phase. The phase makes 7 launches and no host read, and a
batch ([`EnsembleBatched`](@ref)) shares them between its trajectories. `f!` does not run
for an empty slot, but on a device the slot still launches a workgroup, so the cost grows
with the capacity.

`f!` may write the site values of its own cell, its scratch and, in the lead lane, the
values of cell `c`. In a loop over its positions, a lane may read an array that the phase
writes only at its own sites. It must not read there the value of another site, of the same
cell or of another one: on a device another lane or workgroup may be writing it. The
reductions are the way to read the other sites of the cell.

`f!` must not throw: a solver that fails calls `raise_status!(w, status, bit)`, for example
with [`STATUS_ODE_STEPS`](@ref CorePotts.STATUS_ODE_STEPS), and the run ends with
`ReturnCode.Failure`.

# Arguments
- `name::Symbol`: the name of the phase's lists and scratch in the run context. Two
  different phases of a model need different names, else `init` throws an `ArgumentError`.
  One phase may be listed several times.
- `f!`: the cell function.

# Keywords
- `scratch = (;)`: a `NamedTuple` of scratch arrays with one value per position of the site
  list. Each entry is a number type, or the `(part, array)` path of a state array whose
  element type it takes: `(; k1 = (:site, :N))`. The values do not persist between runs of
  the phase.

# Examples
```julia
# one explicit Euler step of dN/dt = a (P - ΣN)
function euler!(w, st, p, ctx, key, mcs, c)
    N = st.site.N
    S = CorePotts.cell_sum(CorePotts.AtSite(N), w, eltype(N))
    for j in CorePotts.cell_positions(w)
        N[CorePotts.cell_site(w, j)] += p.a * (p.P - S)
    end
    return nothing
end
phases = Phases(; after_mcs = (CorePotts.CellSitePhase(:N, euler!),))
```

See also [`cell_sum`](@ref), [`cell_max`](@ref), [`CellPhase`](@ref), [`SitePhase`](@ref).
"""
struct CellSitePhase{K, F, S <: NamedTuple}
    f!::F
    scratch::S
end
function CellSitePhase(name::Symbol, f!::F; scratch::NamedTuple = (;)) where {F}
    s = map(x -> x isa Tuple ? Part(x) : x, scratch)
    return CellSitePhase{Symbol(_CELL_SITES, name), F, typeof(s)}(f!, s)
end
const _CELL_SITES = "#cell_sites_"           # before the name, in the run context

# The lists and the scratch of a phase in one trajectory. In the run context it is host
# data: a kernel gets `nothing` for it, and the phase passes the arrays that it needs.
mutable struct _CellSiteCache{L <: NamedTuple, X <: NamedTuple}
    const lists::L
    const scratch::X
end
Adapt.adapt_structure(to, ::_CellSiteCache) = nothing

function phase_context(ph::CellSitePhase{K}, st, p, backend) where {K}
    n = length(st.ownership)
    scratch = map(x -> _run_zeros(backend, _scratch_type(x, st), (n,)), ph.scratch)
    lists = _cell_site_lists(backend, st)
    return NamedTuple{(K,)}((_CellSiteCache(lists, scratch),))
end
# Two phases of one name would share one entry of the run context, the later one's
function _check_cell_site_names(phases::Phases)
    seen = Dict{String, Any}()
    # `Any` vectors: Julia 1.13.4 compiles a loop over the tuples themselves to a trap for
    # some orders, such as `(Repeat(2, ((a,), SweepPhase())), (b,), LifecyclePhase())`
    steps = Any[phases.mcs..., phases.at_init]
    for e in steps, t in (e isa Repeat ? Any[e.entries...] : Any[e])
        t isa Tuple || continue
        for ph in Any[t...]
            ph isa CellSitePhase || continue
            name = chopprefix(string(_context_key(ph)), _CELL_SITES)
            get!(seen, String(name), ph) === ph || throw(
                ArgumentError(
                    "two different `CellSitePhase`s have the name `:$name`: give each its \
                        own name, since the name holds the phase's lists and scratch"
                )
            )
        end
    end
    return nothing
end
_context_key(::CellSitePhase{K}) where {K} = K
_scratch_type(::Type{T}, st) where {T} = T
_scratch_type(part::Part, st) = eltype(part(st))

function (ph::CellSitePhase{K})(st, p, ctx, key, mcs, backend) where {K}
    return _cell_site_phase!(backend, ph.f!, getfield(ctx, K), st, p, ctx, key, mcs)
end

# the launches of the phase on `launcher`: a backend, or a batch
function _cell_site_phase!(launcher, f!::F, cache, st, p, ctx, key, mcs) where {F}
    (; lists, scratch) = cache
    nc = ncells(st)
    (nc == length(lists.cursor) && length(st.ownership) == length(lists.sites)) ||
        throw(
        DimensionMismatch(
            "the site lists hold $(length(lists.cursor)) cells and \
                $(length(lists.sites)) sites, the state $nc and $(length(st.ownership))"
        )
    )
    nc == 0 && return 0
    n = _build_cell_sites!(launcher, lists, st.ownership)
    bits = _reduce_bits(length(st.ownership))
    args = (f!, lists.offsets, lists.sites, scratch, bits, st, p, ctx, key, mcs)
    _launch_cells!(launcher, nc, args)
    return n + 1
end

"""
    _launch_cells!(launcher, nc, args)

One launch of the function of a [`CellSitePhase`](@ref) for the cells `1:nc`, without
synchronizing. `args` are those of `_cell_lane!` after the workgroup memory.
"""
function _launch_cells!(backend, nc::Int, args::A) where {A}
    if Exec.ishost(backend)
        Exec.host_launch_weighted!(_cell_host_body!, nc, args, args[2])
    else
        Exec._check_launch(backend, CELL_LANES * nc, "a `CellSitePhase`")
        cell_sites_kernel!(backend)(
            args, Val(CELL_LANES); ndrange = CELL_LANES * nc, workgroupsize = CELL_LANES
        )
    end
    return nothing
end

# lane `lane` of `N` of cell `c`, with the workgroup memory `word` and `expo`
@inline function _cell_lane!(
        c, lane, ::Val{N}, word, expo, f!::F, offsets, sites, scratch, bits, st, p, ctx,
        key, mcs
    ) where {N, F}
    # bounds: c ≤ the capacity = length(offsets) - 1
    lo, hi = Int(@inbounds offsets[c]), Int(@inbounds offsets[c + 1]) - 1
    if lo <= hi
        w = CellWork{N}(lane, lo, hi, bits, sites, scratch, word, expo)
        f!(w, st, p, ctx, key, mcs, c % Int32)
    end
    return nothing
end
@inline function _cell_host_body!(c, args::Vararg{Any, M}) where {M}
    return _cell_lane!(c, 1, Val(1), nothing, nothing, args...)
end

# One workgroup of `N` lanes per cell. `unsafe_indices`: the ndrange is whole workgroups,
# and no lane may skip the barriers inside `f!`.
@kernel unsafe_indices = true function cell_sites_kernel!(args, ::Val{N}) where {N}
    word = @localmem Int64 (N,)
    expo = @localmem Int32 (N,)
    c, l = @index(Group, Linear), @index(Local, Linear)
    _cell_lane!(c, l, Val(N), word, expo, args...)
end
# The same for every running replica of a batch, over an (N·cells, replicas) grid in
# workgroups of (N, 1): the arguments reach `f!` as replica r's (`_rs`)
@kernel unsafe_indices = true function batched_cell_sites_kernel!(
        args, slots, m, ::Val{N}
    ) where {N}
    word = @localmem Int64 (N,)
    expo = @localmem Int32 (N,)
    c, g = @index(Group, NTuple)
    l = @index(Local, Linear)
    r = _run_slot(slots, g)
    if r != 0
        _cell_lane!(c, l, Val(N), word, expo, map(x -> _rs(x, r, m), args)...)
    end
end
