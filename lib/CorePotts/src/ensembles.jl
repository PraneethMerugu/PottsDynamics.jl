# Batched device ensembles (D-408, D-416): R trajectories of a `CheckerboardCPM` stepped
# together, their sweeps, phases and lifecycles in launches that they share.
#
# The replica slice. In a batch, launch position g runs replica r = `slots[g]`: each
# per-replica device array is replica 1's array moved by (r - 1)·S bytes (`_rs`), rebuilt
# as a device array of the same type, so the generated copy functions and the atomics see
# the solo types; everything else (the context, the layout, the device functions, the
# law) is read in place from the one launch argument, as in a solo run. The key and, when
# they differ, the parameters come from the replicas' vectors.
#
# The launches of a sweep. A lattice of at most `BATCH_GROUP_MAX` blocks runs one workgroup
# per replica (`batched_mcs_kernel!`), whose work items stride over the blocks of each phase
# with a barrier after it, for one or several MCS per launch. A larger lattice launches per
# phase, as a solo run: `batched_phase_kernel!` over (blocks, R), and
# `batched_recenter_kernel!` after the last phase. Its replicas run as several batches at
# once, each on a queue of its own, and in rounds of a bounded size (`_batch_plan`).
#
# The arena. The per-replica arrays of the R trajectories live in one device buffer of
# R records of S bytes: replica r's record at (r - 1)·S, each array at the same offset in
# every record. `init` builds each trajectory's state, frozen mask and sweep arrays
# directly in its record (`_ArenaAlloc`), so the phases that do not batch, the lifecycle,
# the count folds, the saves and the end of the run read and write each trajectory's own
# arrays as in a solo run. A first `init` of trajectory 1 with plain arrays measures S.
# The lattice is not in the records: nothing writes its domain mask, so the trajectories of
# an arena hold one device copy of it (`_SharedLattice`), read in place as the rest of the
# context.
#
# What a batch needs, checked on the host before the first MCS (`_batch_build`): a device
# backend with an arena (`_arena_supported`), no host callbacks (but the frames of
# `FrameWritingCallback`, frames_batch.jl) and no phase that runs on the host
# (`_batch_trait`), and replicas of one type, one time span and one record.
# The last check is generic: the converted launch arguments of replica r must equal those
# of replica 1 moved by `_rs`, bit for bit (apart from the key). A per-replica array that
# is not in the arena (a field runtime, a flood scratch) fails it, and the
# ensemble runs with `EnsembleThreads()` instead, or is refused. A trajectory on another
# lattice (its size, boundary, geometry or domain) is refused before that, in its `init`.

# ---------------------------------------------------------------------------------------
# The replica slice

"""The slice of a batch: replica r's per-replica arrays at (r - 1)·S bytes past replica
1's, S the arena's record size."""
struct _ArenaSlice
    S::Int
end

# the byte offset of replica r's record
@inline _roff(r, m::_ArenaSlice) = (r - 1) * m.S

# `x` of replica r: device arrays moved to replica r's record, through `NamedTuple`s,
# tuples and the state; every other value unchanged. A tuple of at most 31 entries goes
# through Base's `map`, which inference follows into nested tuples; over more, `map` is not
# device code, and `ntuple` with an inlined body is, but not nested (`_map_entries`).
@inline _rs(x, r, m::_ArenaSlice) = _slice_device_array(x, _roff(r, m))
@inline _rs(x::Tuple, r, m::_ArenaSlice) = _map_entries(y -> _rs(y, r, m), x)
@inline _rs(x::NamedTuple, r, m::_ArenaSlice) = _map_entries(y -> _rs(y, r, m), x)
@inline function _map_entries(f::F, x::X) where {F, X}
    length(x) <= 31 && return map(f, x)
    y = ntuple(@inline(i -> f(getfield(x, i))), Val(length(x)))
    return X <: NamedTuple ? NamedTuple{fieldnames(X)}(y) : y
end
@inline function _rs(x::CPMState, r, m::_ArenaSlice)
    return CPMState(
        _rs(x.ownership, r, m), _rs(x.cell, r, m), _rs(x.site, r, m), _rs(x.model, r, m),
        _rs(x.history, r, m)
    )
end
@inline _rs(x::MaskMobility, r, m::_ArenaSlice) = MaskMobility(_rs(x.frozen, r, m), x.sites)

"""
    _slice_device_array(a, off) -> typeof(a)

The device array `a` moved by `off` bytes (`LatticeFields.Exec.replica_array`, a method of
each backend's extension), and a struct of device arrays with each of them moved. Any other
value is returned unchanged.
"""
@inline _slice_device_array(x, off) = Exec.replica_array(x, off)

# The context of replica r: only the frozen mask and the flood scratch (`_rs_flood`,
# pieces.jl) are per replica. The context is not
# rebuilt otherwise: it holds tuples that a work item indexes at run time (the proposal
# offsets), read in place from the launch argument.
@inline function _rs_ctx(ctx::NamedTuple, r, m::_ArenaSlice)
    c = haskey(ctx, :mobility) ? _rs_mobility(ctx, ctx.mobility, r, m) : ctx
    return _rs_flood(c, r, m)
end
@inline _rs_mobility(ctx, mob, r, m) = ctx
@inline function _rs_mobility(ctx, mob::MaskMobility, r, m)
    return merge(ctx, (; mobility = _rs(mob, r, m)))
end

# The key and the parameters of replica r: entry r of the replicas' vectors, or the launch's
# own parameters when they share them (`nothing`). bounds: r ≤ R = length(keys) =
# length(ps), a batch launches R workgroups (and R columns of a batched phase).
@inline _rk(keys, r) = @inbounds keys[r]
@inline _rp(::Nothing, p, r) = p
@inline _rp(ps, p, r) = @inbounds ps[r]

# ---------------------------------------------------------------------------------------
# The arena

"""A run that a batch cannot hold; `EnsembleBatched` names the reason."""
struct _BatchIneligible <: Exception
    msg::String
end
Base.showerror(io::IO, e::_BatchIneligible) = print(io, "EnsembleBatched: ", e.msg)

"""
    _arena_supported(backend) -> Bool

Whether `backend` can hold a batch's arena and slice its device arrays: the device
extensions (ROCm, Metal, CUDA) say so. The CPU does not batch: `SequentialCPM` under
`EnsembleThreads()` is the faster CPU ensemble.
"""
_arena_supported(backend) = false

"""
    _auto_batched_supported(backend) -> Bool

Whether `solve(ens, CheckerboardCPM(); backend)` without an ensemble algorithm may batch on
`backend`: the device extensions whose batches are tested and fast at the replica counts of
`_auto_replicas` say so (ROCm). Another backend with an arena batches only with an explicit
`EnsembleBatched()`: Metal is untested, and on an NVIDIA T4 the rule of ROCm selects cases
where a batch is slower than `EnsembleThreads()` (D-419).
"""
_auto_batched_supported(backend) = false

"""
    _device_free_memory(backend) -> Union{Int, Nothing}

The free device memory of `backend` in bytes, or `nothing` without a query (the device
extensions add one: ROCm).
"""
_device_free_memory(backend) = nothing

# The launches of a batch, measured on gfx1151 (40 compute units; the tables are in
# docs/design/research/v05/ensemble-multiwg). A lattice of at most `BATCH_GROUP_MAX` blocks
# runs one workgroup per replica, with all the phases of an MCS in one launch, on one queue.
# A larger lattice fills the device with one launch per phase, where several queues are
# faster than one: on one queue, every replica waits for the others at each phase.
const BATCH_GROUP_MAX = 1024
"""The most queues that a batch of large lattices uses: HIP's default of hardware queues."""
const BATCH_QUEUES = 4
# The most replicas at once, and the most blocks × replicas at once: with one workgroup per
# replica, and with one launch per phase on all the queues together. Past the second limit
# (about 8 lattices of 1024², or 4 of 128³) each replica takes up to twice the time, also in
# solo runs side by side.
const BATCH_REPLICA_MAX = 512
const BATCH_GROUP_ITEMS_MAX = 2^18
const BATCH_PHASE_ITEMS_MAX = 2^17
# When `solve` batches by itself: with at least 2 replicas of a lattice that runs in one
# workgroup, and with at least `BATCH_AUTO_REPLICAS` of a larger one, up to the largest
# lattice of which a replica per queue fits the limit above. A model with a heavy phase or a
# lifecycle (`_BatchTrait`) needs `BATCH_AUTO_REPLICAS` on every lattice, of at most
# `BATCH_AUTO_HEAVY_BLOCKS`: at 4096 blocks, field models are slower than side by side.
const BATCH_AUTO_REPLICAS = 16
const BATCH_AUTO_BLOCKS = BATCH_PHASE_ITEMS_MAX ÷ BATCH_QUEUES
const BATCH_AUTO_HEAVY_BLOCKS = 1024
# the most MCS of a pure sweep in one launch, and the most attempts per replica in it (a
# short launch). Several MCS in one launch save 1–4 % and most of the host's launches.
const BATCH_FUSE_MAX = 64
const BATCH_LAUNCH_SITES = 2^22
# The most solo runs at once of `EnsembleThreads()` on one device (`_device_tasks`). On
# gfx1151, about 8 queues ran at once with 16 and with 32 runs, so more than 16 runs gain
# nothing there (D-407). On an NVIDIA T4, 1 to 8 runs were compared, not 16 (D-419).
const THREADS_TASKS_MAX = 16

"""
    _batch_plan(R, blocks; serial = false, cells = 0, S = 0, free = nothing, cap = 0,
                queues = 1) -> (n, q)

How the next batches run `R` trajectories of `blocks` blocks: the next `n` of them at once,
in `q` batches of a queue each. The rounds that `R` needs have equal sizes, up to one
trajectory. A round holds:
- at most `BATCH_GROUP_ITEMS_MAX` blocks with one workgroup per replica, on one queue, or
  `BATCH_PHASE_ITEMS_MAX` with one launch per phase (a larger lattice, or a model with the
  `serial` pass); a larger lattice uses at most `queues` queues;
- at most `BATCH_REPLICA_MAX` replicas, and `cap` when it is positive;
- at most half of the `free` device memory (when it is known) in records of `S` bytes;
- at most `typemax(Int32)` blocks and `cells`: a launch counts its work items in 32 bits.
"""
function _batch_plan(
        R::Int, blocks::Int; serial::Bool = false, cells::Int = 0, S::Int = 0,
        free = nothing, cap::Int = 0, queues::Int = 1
    )
    group = blocks <= BATCH_GROUP_MAX && !serial
    items = group ? BATCH_GROUP_ITEMS_MAX : BATCH_PHASE_ITEMS_MAX
    launch = fld(typemax(Int32), max(blocks, cells))
    most = min(BATCH_REPLICA_MAX, fld(items, blocks), launch)
    cap > 0 && (most = min(most, cap))
    free === nothing || (most = min(most, fld(Int(free) ÷ 2, max(S, 1))))
    n = cld(R, cld(R, max(most, 1)))
    return n, blocks <= BATCH_GROUP_MAX ? 1 : min(queues, n)
end
# the queues of a solve with `threads` Julia threads: a task of its own drives each
_batch_queues(threads::Int = Threads.nthreads()) = min(BATCH_QUEUES, threads)

# The size of an element of `T` in an array (its stride)
_esize(::Type{T}) where {T} = Base.aligned_sizeof(T)

# The alignment of an array of `T` in the arena: 256 bytes, and a whole number of elements
# from the arena's start, so the array is the arena's memory at an element offset
_arena_align(::Type{T}) where {T} = lcm(256, max(_esize(T), 1))

"""
    _SharedLattice(lattice)

The lattice of the trajectories of one arena: trajectory 1's `lattice` on the host, and its
one copy on the device (`device`), which the first `init` in the arena makes
(`_alloc_lattice`). Each arena has its own copy, since a buffer belongs to one queue.
"""
mutable struct _SharedLattice
    const host::Lattice
    device::Union{Nothing, Lattice}
end
_SharedLattice(lattice::Lattice) = _SharedLattice(lattice, nothing)

"""
    _ArenaAlloc(arena, base, record, lattice = nothing)

The allocations of one trajectory's `init` in a batch's arena: its record starts at byte
`base` of `arena`, and holds at most `record` bytes. With `arena = nothing` (a sizing run)
the arrays are plain ones, and `used` and `align` measure the record (`_arena_record`).
`lattice` is the arena's `_SharedLattice`, or `nothing`: the trajectory then has a copy of
its own. `callback` is the trajectory's `callback` keyword, which its `init` leaves to the
batch.
"""
mutable struct _ArenaAlloc{A}
    const arena::A
    const base::Int
    const record::Int
    const lattice::Union{Nothing, _SharedLattice}
    used::Int
    align::Int
    callback::Any
end
function _ArenaAlloc(arena, base::Integer, record::Integer, lattice = nothing)
    return _ArenaAlloc(arena, Int(base), Int(record), lattice, 0, 256, nothing)
end

"""The records of `n` trajectories on `lattice` in `arena`, of `S` bytes each."""
function _arena_records(arena, n::Integer, S::Integer, lattice::Lattice)
    shared = _SharedLattice(lattice)
    return [_ArenaAlloc(arena, (i - 1) * S, S, shared) for i in 1:n]
end

# the record's next array of `T` and size `dims`: its offset in the record
function _arena_take!(a::_ArenaAlloc, ::Type{T}, dims::Dims) where {T}
    isbitstype(T) || throw(
        _BatchIneligible("a state array of element type $T is not plain data")
    )
    al = _arena_align(T)
    off = cld(a.used, al) * al
    nb = prod(dims; init = 1) * _esize(T)
    a.record > 0 && off + nb > a.record && throw(
        _BatchIneligible(
            "a trajectory needs more device memory than the first ($(off + nb) bytes \
                against $(a.record)): their capacities or sizes differ"
        )
    )
    a.used = off + nb
    a.align = lcm(a.align, al)
    return off
end

"""The record size of a sizing run: its bytes, rounded up to every array's alignment."""
_arena_record(a::_ArenaAlloc) = max(cld(a.used, a.align), 1) * a.align

"""A zeroed array of `T` and size `dims` in the record (a plain one in a sizing run)."""
function _arena_zeros!(a::_ArenaAlloc, backend, ::Type{T}, dims::Dims) where {T}
    off = _arena_take!(a, T, dims)
    a.arena === nothing && return KernelAbstractions.zeros(backend, T, dims)
    # the arena is zeroed when it is made, and each byte is in one array only
    return _arena_slice_array(a.arena, T, dims, a.base + off)
end

"""A copy of the host array `x` in the record (on the backend, in a sizing run)."""
function _arena_copy!(a::_ArenaAlloc, backend, x::AbstractArray{T}) where {T}
    if a.arena === nothing
        _arena_take!(a, T, size(x))
        return _to_backend(backend, x)
    end
    y = _arena_zeros!(a, backend, T, size(x))
    copyto!(y, x)
    return y
end

"""
    _arena_slice_array(arena, T, dims, off)

The arena's memory from byte `off` as an array of `T` and size `dims`: the device
extensions derive an array of the backend's own type (`GPUArrays.derive`, `off` a
multiple of `T`'s element size, `_esize`). On the host, a reinterpreted view (for tests
of the layout).
"""
function _arena_slice_array(arena::Array{UInt8}, ::Type{T}, dims::Dims, off::Int) where {T}
    v = view(arena, (off + 1):(off + prod(dims; init = 1) * _esize(T)))
    return reshape(reinterpret(T, v), dims)
end
"""The offset in bytes of `a`, an array of the arena, from the arena's start."""
_arena_offset(arena, a) = Int(UInt(pointer(a)) - UInt(pointer(arena)))

# The state in the record: each host array of the initial state copied into the arena
struct _ArenaAdaptor{A, B}
    alloc::A
    backend::B
end
Adapt.adapt_storage(to::_ArenaAdaptor, x::Array) = _arena_copy!(to.alloc, to.backend, x)
function Adapt.adapt_storage(::_ArenaAdaptor, x::AbstractArray)
    isbits(x) && return x
    throw(_BatchIneligible("a state array of type $(typeof(x)) cannot go in the arena"))
end

# `init`'s allocations (`_init`, `CheckerboardCache`): the plain ones without an arena
_alloc_lattice(::Nothing, backend, lat) = _to_backend(backend, lat)
_alloc_lattice(a::_ArenaAlloc, backend, lat) = _shared_lattice!(a.lattice, backend, lat)
_shared_lattice!(::Nothing, backend, lat) = _to_backend(backend, lat)
function _shared_lattice!(s::_SharedLattice, backend, lat)
    # `==` compares the sites of the domain, so an equal domain of its own array shares too
    lat == s.host || throw(
        _BatchIneligible(
            "a trajectory's lattice differs from the first's (its size, boundary, geometry \
                or `domain`): the trajectories of a batch share one lattice"
        )
    )
    s.device === nothing && (s.device = _to_backend(backend, lat))
    return s.device
end
_alloc_state(::Nothing, backend, u0) = _to_backend(backend, deepcopy(u0))
function _alloc_state(a::_ArenaAlloc, backend, u0)
    return Adapt.adapt(_ArenaAdaptor(a, backend), deepcopy(u0))
end
_alloc_mobility(::Nothing, backend, m) = _backend_mobility(backend, m)
_alloc_mobility(a::_ArenaAlloc, backend, m::AllMobile) = m
function _alloc_mobility(a::_ArenaAlloc, backend, m::MaskMobility)
    return MaskMobility(_arena_copy!(a, backend, m.frozen), nothing)
end
function _alloc_zeros(::Nothing, backend, ::Type{T}, n) where {T}
    return KernelAbstractions.zeros(backend, T, n)
end
function _alloc_zeros(a::_ArenaAlloc, backend, ::Type{T}, n) where {T}
    return _arena_zeros!(a, backend, T, (Int(n),))
end

# ---------------------------------------------------------------------------------------
# The ensemble algorithm and its refusals

"""
    EnsembleBatched(; fallback = false, observe = (;), every = 1, stop = nothing)

A SciML ensemble algorithm that runs the trajectories of a `CheckerboardCPM` ensemble on a
device as one batch: the trajectories share the launches of their sweeps, phases and
lifecycles, and their states live in one device buffer. On a lattice of at most
`$(BATCH_GROUP_MAX)` blocks (256² at the default `region` and `parts`), one launch runs a
whole MCS of all the trajectories, or several MCS when nothing else runs between them. On a
larger lattice, each checkerboard phase is one launch, and up to `$(BATCH_QUEUES)` batches
run at once, each on its own device queue in a Julia task. Start Julia with at least
`$(BATCH_QUEUES)` threads for them.

A batch needs:
- a device backend with batch support (ROCm and CUDA; Metal untested);
- no `callback` other than a [`FrameWritingCallback`](@ref), and no phase that runs on the
  host (`HostPhase`, an adaptive ODE);
- trajectories of one type, time span and lattice (with the same `domain`): a `prob_func`
  may change the seed and the parameter values, not the capacity or the parameter types. It
  may also give each trajectory its own [`checkpoint`](@ref), when all of them are at the
  same MCS.

Each trajectory is the run that `EnsembleThreads()` makes, with its own random stream. A
model whose copies read cells that other work items write is not repeatable on a device,
so such a trajectory can differ from a solo run of it in individual copies.

A phase without a batched form runs once per trajectory, one after another. Such a model can
run slower in a batch than with `EnsembleThreads()`. The implicit and steady field solvers
(`BackwardEuler`, `CrankNicolson`, `BDF2`, `QuasiSteady`) have no batched form, and a batch
with one of them says so once per Julia session.

`solve(ens, CheckerboardCPM(); backend)` without an ensemble algorithm batches only when
the whole MCS order batches, on ROCm (Metal is untested, and on an NVIDIA T4 the limits
below select cases where a batch is slower, such as a 128³ lattice, so both
need an explicit `EnsembleBatched()`), without a callback other than a
`FrameWritingCallback`, and within these limits (the lattice sizes are those of the default
`region` and `parts` of `CheckerboardCPM`):
- at least 2 trajectories of at most `$(BATCH_GROUP_MAX)` blocks (256²), or
  `$(BATCH_AUTO_REPLICAS)` of at most `$(BATCH_AUTO_BLOCKS)` blocks (1448² or 128³);
- with a lifecycle, a conversion pass, explicit fields or a cell reduction, at least
  `$(BATCH_AUTO_REPLICAS)` trajectories of at most `$(BATCH_AUTO_HEAVY_BLOCKS)` blocks.
Every other ensemble runs with `EnsembleThreads()`. An explicit `EnsembleBatched()` batches
any model that can batch, also where it measured slower than `EnsembleThreads()`.

At most `$(BATCH_REPLICA_MAX)` trajectories run at once, at most as many as half of the
free device memory holds (ROCm), and at most as many as make `$(BATCH_GROUP_ITEMS_MAX)`
blocks together, or `$(BATCH_PHASE_ITEMS_MAX)` with one launch per phase (more run slower,
not faster). A larger set of trajectories (SciMLBase's `batch_size`) runs in consecutive
rounds of equal size, in order; `output_func`, `reduction` and `batch_size` see the
trajectories as without the split.

A trajectory that ends early (the stop rule, a failed status, `maxiters`) leaves the batch,
and the others run on in it.

The `solve` keyword `devices` (experimental) splits the trajectories over several GPUs, each
with batches of its own. `prob_func`, `output_func` and `rng_func` must then be thread-safe,
which one device does not need: one task calls them there.

# Keywords
- `fallback = false`: with `true`, an ensemble that cannot batch runs with
  `EnsembleThreads()`; with `false` it throws an `ArgumentError` that names the reason.
  The check builds the trajectories first, so a fallback calls `prob_func` and `rng_func`
  again for the trajectories that it had already built.
- `observe = (;)`: a `NamedTuple` of [`CorePotts.BatchObservable`](@ref)s, folded on the
  device for every trajectory. `sol.observables` holds the sampled MCS as `t` and one
  vector per name.
- `every = 1`: the MCS between two samples; the first sample is `every` MCS after the
  start.
- `stop = nothing`: a device function `stop(values, p, mcs) -> Bool` of a trajectory's
  sampled values (a `NamedTuple` with the names of `observe`) and its parameters. A
  trajectory for which it is true ends at that MCS with `ReturnCode.Terminated`.

# Examples
```julia
ens = EnsembleProblem(prob)
sol = solve(ens, CheckerboardCPM(), EnsembleBatched(); backend, trajectories = 64,
            saveat = 100)
```

See also [`CheckerboardCPM`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct EnsembleBatched{O <: NamedTuple, S} <: SciMLBase.BasicEnsembleAlgorithm
    fallback::Bool
    # private: the default's choice (a batch only when the whole MCS order batches), and
    # the most replicas in one batch (0: `BATCH_REPLICA_MAX` and the device memory)
    auto::Bool
    cap::Int
    observe::O
    every::Int
    stop::S
end
function EnsembleBatched(;
        fallback::Bool = false, observe::NamedTuple = (;), every::Integer = 1,
        stop = nothing
    )
    (fallback && !isempty(observe)) && throw(
        ArgumentError(
            "EnsembleBatched: only a batch computes `observe`, so it does not go with \
                `fallback = true`"
        )
    )
    return EnsembleBatched(fallback, false, 0, observe, Int(every), stop)
end
function EnsembleBatched(fallback::Bool, auto::Bool, cap::Integer)
    return EnsembleBatched(fallback, auto, Int(cap), (;), 1, nothing)
end

"""
    _BatchTrait(x, kind; cost = 2, polls = kind !== :batched)

How a batch runs a phase, a lifecycle or an entry of the MCS order (`_batch_trait`):
- `kind`: `:batched` (one launch for every replica), `:replica` (once per replica, on its
  own arrays) or `:refuse` (no batch: it runs on the host);
- `cost`: 0 for nothing but the sweep (MCS of only these can share a launch), 1 for a phase
  that costs little beside it, 2 for a heavy one, which the default ensemble batches only
  within narrower limits (`_auto_replicas`);
- `polls`: whether it takes its replicas from the host's list (`running`) and not from the
  device's `slots`. It then does not see that the stop rule ended a replica on the device,
  so the host reads the rule's result at each sample (`_batch_reads`);
- `name`: the type of `x`, the one that decides `kind`, for the messages.
"""
struct _BatchTrait
    kind::Symbol
    cost::Int
    polls::Bool
    name::Symbol
end
function _BatchTrait(x, kind::Symbol; cost = 2, polls = kind !== :batched)
    return _BatchTrait(kind, cost, polls, nameof(typeof(x)))
end
const _SWEEP_ONLY = _BatchTrait(:batched, 0, false, :SweepPhase)

"""
    _batch_trait(x) -> _BatchTrait

The trait of a phase or a lifecycle by its type, or of an entry of a batch's order. A new
type is heavy and runs once per replica until it has a method: a package adds methods for
its own phase types.
"""
_batch_trait(x) = _BatchTrait(x, :replica)
_batch_trait(x::HostPhase) = _BatchTrait(x, :refuse)
_batch_trait(::Union{Nothing, SweepPhase}) = _SWEEP_ONLY
_batch_trait(x::Union{SitePhase, CellPhase, ModelPhase, CopyPhase, HistoryPush}) =
    _BatchTrait(x, :batched; cost = 1)
_batch_trait(
    x::Union{HistoryFill, CellReduce, ContactPhase, MembraneFill, CellSitePhase}
) = _BatchTrait(x, :batched)

"""A phase that a batch runs once per replica, since these replicas cannot batch it."""
struct _ReplicaPhase{P}
    phase::P
end
_batch_trait(x::_ReplicaPhase) = _BatchTrait(x.phase, :replica)

# the trait of two phases that both run: the kind that batches less, the higher cost
_kind_rank(k::Symbol) = k === :batched ? 1 : k === :replica ? 2 : 3
function _join(a::_BatchTrait, b::_BatchTrait)
    w = _kind_rank(b.kind) > _kind_rank(a.kind) ? b : a
    return _BatchTrait(w.kind, max(a.cost, b.cost), a.polls | b.polls, w.name)
end
# the trait of an MCS order whose `LifecyclePhase` entry runs `lifecycle`
_order_trait(order, lifecycle) =
    mapfoldl(e -> _entry_trait(e, lifecycle), _join, order; init = _SWEEP_ONLY)
_entry_trait(e, lifecycle) = _batch_trait(e)
_entry_trait(::LifecyclePhase, lifecycle) = _batch_trait(lifecycle)
_entry_trait(e::Repeat, lifecycle) = _order_trait(e.entries, lifecycle)
_entry_trait(e::Tuple, lifecycle) = mapfoldl(_batch_trait, _join, e; init = _SWEEP_ONLY)

# the reason a backend cannot batch, or `nothing`
function _batch_backend_refusal(backend)
    Exec.ishost(backend) && return "the $(Exec.backend_name(backend)) backend runs \
        trajectories with `EnsembleThreads()` (a batch is for a device)"
    _arena_supported(backend) && return nothing
    return "the $(Exec.backend_name(backend)) backend has no batch support"
end

# the reason the MCS order of `phases` prevents a batch, or `nothing`
function _batch_phase_refusal(phases::Phases)
    t = _order_trait(phases.mcs, nothing)
    return t.kind === :refuse ? "the phase $(t.name) runs on the host" : nothing
end
# the reason the default does not batch the MCS order of `f`, or `nothing`: every phase and
# the lifecycle must run in batched launches
function _auto_order_refusal(f)
    t = _order_trait(f.phases.mcs, f.lifecycle)
    return t.kind === :batched ? nothing : "$(t.name) runs once per trajectory"
end

"""
    _auto_replicas(f, blocks = 0) -> Int

The fewest trajectories of `blocks` blocks of the model `f` that the default ensemble
batches: `typemax(Int)` for a lattice that it never batches.
"""
function _auto_replicas(f, blocks::Int = 0)
    if _order_trait(f.phases.mcs, f.lifecycle).cost > 1
        return blocks <= BATCH_AUTO_HEAVY_BLOCKS ? BATCH_AUTO_REPLICAS : typemax(Int)
    end
    blocks <= BATCH_GROUP_MAX && return 2
    return blocks <= BATCH_AUTO_BLOCKS ? BATCH_AUTO_REPLICAS : typemax(Int)
end

# the reason an integrator (the sizing run's) prevents a batch, or `nothing`
function _batch_integ_refusal(ig::PottsIntegrator)
    return ig.cache isa CheckerboardCache ? nothing : "only `CheckerboardCPM` batches"
end

"""
The ensemble that `solve(ens, alg; backend)` runs without an ensemble algorithm: a
batch (`EnsembleBatched` with `fallback` and `auto`) for a `CheckerboardCPM` ensemble of
enough trajectories (`_auto_replicas`) on a device whose batches are tested
(`_auto_batched_supported`), without callbacks but frames, and whose whole MCS order batches
(`_auto_order_refusal`); `EnsembleThreads()` otherwise. In a batch, `auto` also needs the
phases to run as batched launches (`_EnsembleBatch.whole`) and enough trajectories for the
lattice, else it falls back.
"""
function _default_ensemble(prob, alg, backend, kw::NamedTuple)
    alg isa CheckerboardCPM || return EnsembleThreads()
    _batch_backend_refusal(backend) === nothing || return EnsembleThreads()
    _auto_batched_supported(backend) || return EnsembleThreads()
    _batch_callback_refusal(get(kw, :callback, nothing)) === nothing ||
        return EnsembleThreads()
    p = prob.prob
    p isa PottsProblem || return EnsembleThreads()
    _batch_callback_refusal(get(p.kwargs, :callback, nothing)) === nothing ||
        return EnsembleThreads()
    _auto_order_refusal(p.f) === nothing || return EnsembleThreads()
    get(kw, :trajectories, 1) >= _auto_replicas(p.f) || return EnsembleThreads()
    return EnsembleBatched(true, true, 0)
end

# ---------------------------------------------------------------------------------------
# The batch

# The observables and the stop rule of a running batch (`_batch_observe!`): `outs` holds
# one (samples, R) device matrix per observable and `parts` its (lanes, R) partial folds,
# `mcs` the sampled MCS, `ended` the MCS at which the rule ended each replica (-1: it did
# not), all of them device arrays, and the same in kernel form (`kouts`, `kparts`, `kended`)
mutable struct _BatchObserver{F, S, O, P, E, KO, KP, KE, K1, K2}
    const observe::F                # NamedTuple of BatchObservable
    const stop::S
    const every::Int
    const t0::Int
    const mcs::Vector{Int}
    const outs::O
    const parts::P
    const ended::E
    const kouts::KO
    const kparts::KP
    const kended::KE
    const fold!::K1
    const stop!::K2
    unread::Int                     # samples since the host last read `ended`
end

"""
    _Roster

The replicas of a batch, as the batch and its phases share them: their integrators
`integs`, the slice `m` of their arena, the replicas that still run (`running`, in launch
order: launch position g runs replica `running[g]`, which the device reads from `slots`),
and `dev`, the slots, the keys and (when they differ) the parameters in kernel form
(`slots`, `keys`, `ps`), converted once. `kernel` converts arguments
(`_argconvert(kernel, x)`).
"""
struct _Roster{I, B, K, S, D}
    integs::Vector{I}
    backend::B
    m::_ArenaSlice
    kernel::K
    running::Vector{Int}
    slots::S
    dev::D
end

"""
    _EnsembleBatch

R trajectories stepped together. `integs` are their integrators, built in `arena`, with
the slice `m`. `order` is the MCS order with each phase in its batched form
(`_batch_phase`), and `phases` whether the phases may run as batched launches. `kargs`
holds the slots, the keys and (when they differ) the parameters of the replicas in kernel
form (`_Roster`), and
`hargs` the same for `Exec` launches; `hold` keeps their arrays alive.

`running` and `slots` are the roster's (`_Roster`).

`whole` is whether every entry of the order runs in batched launches, and `polls` whether
the host reads the stop rule's result at each sample (`_BatchTrait`).

`G` is the workgroup of a whole MCS in one launch (`mcs!`), or 0: one launch per phase
(`phase!`) and one that re-centers (`recenter!`). `fuse` is the most MCS in one launch.
`frames` holds the frames that the trajectories write (`_BatchFrames`), or `nothing`.
"""
mutable struct _EnsembleBatch{I, A, M, KA, HA, H, S, K1, K2, K3, O, F}
    const integs::Vector{I}
    const arena::A
    const m::_ArenaSlice
    const order::M
    const phases::Bool
    const whole::Bool
    const polls::Bool
    const kargs::KA
    const hargs::HA
    const hold::H
    const slots::S
    const running::Vector{Int}
    const attempts::Vector{Int}
    const G::Int
    const fuse::Int
    const mcs!::K1
    const phase!::K2
    const recenter!::K3
    const observer::O
    const frames::F
end
_nrunning(B::_EnsembleBatch) = length(B.running)

"""
    _batch_build(probs, alg; backend, whole = false, cap = 0, kwargs...) -> _EnsembleBatch
    _batch_build(next, R, alg; backend, whole = false, cap = 0, kwargs...) -> _EnsembleBatch

The batch of the problems `probs` (or of the first of the `R` problems `next(k)` returns,
with its extra `init` keywords: `next(k) = (prob_k, kw_k)`, called once for each `k` in
order), each initialized with `init(prob, alg; backend, kwargs...)`. The batch holds the
first of them that one round holds (`_batch_plan`), all `R` when they fit. Throws a
`_BatchIneligible` that names the reason when they cannot batch; with `whole`, also when a
phase of the MCS order would run once per trajectory (`_auto_order_refusal`,
`_EnsembleBatch.whole`) or `R` is too small for the lattice (`_auto_replicas`).

`group` and `fuse` are the tests' and probes' choice of the launch: the workgroup of a
whole MCS (0: one launch per phase, -1: `_batch_group`) and the most MCS in one launch (0:
`_batch_fuse`). `observe`, `every` and `stop` are the keywords of `EnsembleBatched`.
"""
function _batch_build(probs::AbstractVector, alg; backend = CPU(), kwargs...)
    return _batch_build(k -> (probs[k], (;)), length(probs), alg; backend, kwargs...)
end
function _batch_build(next::F, R::Int, alg; kwargs...) where {F}
    return only(_batch_builds(next, R, alg; queues = 1, kwargs...))
end

"""
    _batch_builds(next, R, alg; queues, kwargs...) -> Vector{<:_EnsembleBatch}

The batches of the next trajectories, to run at once on a queue each (`_batch_plan` chooses
how many trajectories, in how many batches of at most `queues`). Each batch has its own
arena: a buffer belongs to one queue at a time, and another queue's launch waits for it. The
other arguments are those of `_batch_build`.
"""
function _batch_builds(
        next::F, R::Int, alg; queues::Int, backend = CPU(), whole::Bool = false,
        cap::Int = 0, group::Int = -1, fuse::Int = 0, observe = (;), every::Int = 1,
        stop = nothing, kwargs...
    ) where {F}
    R >= 1 || throw(ArgumentError("a batch needs at least one trajectory"))
    (r = _batch_backend_refusal(backend)) === nothing || throw(_BatchIneligible(r))
    alg isa CheckerboardCPM || throw(_BatchIneligible("only `CheckerboardCPM` batches"))
    kw = NamedTuple(kwargs)
    (r = _batch_callback_refusal(get(kw, :callback, nothing))) === nothing ||
        throw(_BatchIneligible(r))
    prob1, kw1 = next(1)
    (r = _batch_phase_refusal(prob1.f.phases)) === nothing || throw(_BatchIneligible(r))
    whole && (r = _auto_order_refusal(prob1.f)) !== nothing && throw(_BatchIneligible(r))
    # trajectory 1 with plain arrays measures the record (no random draw, no save)
    plan = _ArenaAlloc(nothing, 0, 0)
    sizing = _arena_init(
        prob1, alg, plan;
        kw..., backend, save_start = false, verbose = false, _rng_seeds = false
    )
    (r = _batch_integ_refusal(sizing)) === nothing || throw(_BatchIneligible(r))
    (r = _batch_callback_refusal(plan.callback)) === nothing || throw(_BatchIneligible(r))
    S = _arena_record(plan)
    nb = nblocks(sizing.cache.layout)
    whole && R < _auto_replicas(prob1.f, nb) && throw(
        _BatchIneligible("runs of $nb blocks are faster side by side than in a batch")
    )
    free = _device_free_memory(backend)
    serial = _serial_pass(sizing.cache.serial, sizing.cache.args.f)
    n, q = _batch_plan(
        R, nb; serial, cells = ncells(sizing.state), S, free, cap, queues
    )
    parts = [_even_part(n, q, j) for j in 1:q]
    runs = map(parts) do part
        arena = KernelAbstractions.zeros(backend, UInt8, length(part) * S)
        recs = _arena_records(arena, length(part), S, prob1.lattice)
        igs = map(recs, part) do rec, k
            p, kwk = k == 1 ? (prob1, kw1) : next(k)
            _arena_init(p, alg, rec; kw..., kwk..., backend)
        end
        return (; arena, igs, callbacks = Any[rec.callback for rec in recs])
    end
    I = typeof(first(first(runs).igs))
    Bs = map(parts, runs) do part, (; arena, igs, callbacks)
        for (i, ig) in enumerate(igs)
            ig isa I || throw(
                _BatchIneligible(
                    "trajectory $(part[i])'s run has other types than the first's"
                )
            )
        end
        _batch_check(
            convert(Vector{I}, igs), arena, S, backend;
            group, fuse, observe, every, stop, callbacks
        )
    end
    whole && !all(B -> B.whole, Bs) && throw(
        _BatchIneligible("the phases run once per trajectory (their context holds arrays \
            outside the arena)")
    )
    R > 1 && first(first(Bs).integs).opts.verbose &&
        _unbatched_field_notice(prob1.f.phases)
    return Bs
end

# part `j` of `q` of `1:n`, their lengths equal or one apart
_even_part(n, q, j) = ((j - 1) * n ÷ q + 1):(j * n ÷ q)

# `init` with its arrays in the record `a`: the state, the mask and the sweep's arrays by
# the argument, and the scratch of a phase or a lifecycle that allocates it with
# `_run_zeros` by the scoped record
const _RUN_ARENA = Base.ScopedValues.ScopedValue{Union{Nothing, _ArenaAlloc}}(nothing)
function _arena_init(prob, alg, a::_ArenaAlloc; kw...)
    return Base.ScopedValues.with(() -> init(prob, alg; kw..., _arena = a), _RUN_ARENA => a)
end

"""
    _run_zeros(backend, T, dims) -> AbstractArray
    _run_copy(backend, x) -> AbstractArray

A zeroed array of `T` and size `dims` (a `Tuple`), or a copy of the host array `x`, on
`backend`: in the trajectory's record while a batch initializes it, so that `_rs` moves it
to any replica, and a plain array otherwise. A phase, its context (`phase_context`) and a
lifecycle cache allocate their per-trajectory device arrays with it, each trajectory in the
same order. `T` must be plain data.
"""
function _run_zeros(backend, ::Type{T}, dims::Dims) where {T}
    a = _RUN_ARENA[]
    a === nothing && return KernelAbstractions.zeros(backend, T, dims)
    return _arena_zeros!(a, backend, T, dims)
end
function _run_copy(backend, x::Array)
    a = _RUN_ARENA[]
    a === nothing && return _to_backend(backend, x)
    return _arena_copy!(a, backend, x)
end

function _batch_check(
        integs::Vector{I}, arena, S, backend; group::Int = -1, fuse::Int = 0,
        observe = (;), every::Int = 1, stop = nothing, callbacks = nothing
    ) where {I}
    R = length(integs)
    ig1 = first(integs)
    c1 = ig1.cache
    m = _ArenaSlice(S)
    for (k, ig) in enumerate(integs)
        (
            ig.t == ig1.t && ig.tstop == ig1.tstop && ig.opts.tstops == ig1.opts.tstops &&
                ig.opts.maxiters == ig1.opts.maxiters
        ) || throw(_BatchIneligible("trajectory $k has another time span or stops"))
        ig.retcode == SciMLBase.ReturnCode.Default ||
            throw(_BatchIneligible("trajectory $k ended at its start ($(ig.retcode))"))
        sync_launch!(ig.cache, _sweep_objects(ig))
    end
    once1 = getfield(c1.args, :once)
    isbitstype(typeof(once1)) ||
        throw(_BatchIneligible("the sweep's launch arguments are not plain data"))
    for k in 2:R
        once = getfield(integs[k].cache.args, :once)
        once === _batch_once(once1, k, m, once.key) || throw(
            _BatchIneligible(
                "trajectory $k's sweep reads device arrays outside the batch's arena \
                    (a field runtime or a flood scratch), or its model differs from the \
                    first's"
            )
        )
    end
    kernel = c1.fused
    slots = _to_backend(backend, Int32.(1:R))
    hkeys = _to_backend(backend, [ig.key for ig in integs])
    hps = _batch_parameters(integs, kernel, backend)
    conv(x) = x === nothing ? nothing : _argconvert(kernel, x)
    kargs = (; slots = conv(slots), keys = conv(hkeys), ps = conv(hps))
    # the host executor (tests) reads host arrays
    hargs = Exec.ishost(backend) ? (; slots, keys = hkeys, ps = hps) : kargs
    phases = _batch_phases_ok(integs, m, kernel)
    ros = _Roster(integs, backend, m, kernel, collect(1:R), slots, kargs)
    order = phases ? _batch_order(ros) : ig1.f.phases.mcs
    # a `LifecyclePhase` that is left in the order runs each replica's own lifecycle
    lc = ig1.f.lifecycle === nothing ? nothing : LifecyclePhase()
    trait = _order_trait(order, lc)
    pure = trait.cost == 0
    whole = trait.kind === :batched && (phases || pure)
    polls = trait.polls || !whole
    mcs! = batched_mcs_kernel!(backend)
    a = _batch_args(c1, ig1.p, ig1.t, (1, 1), 1, m, kargs)
    group > 0 && _serial_pass(c1.serial, c1.args.f) &&
        throw(ArgumentError("a model with the serial pass runs one launch per phase"))
    G = group >= 0 ? group : _batch_group(backend, mcs!, c1, a)
    # a `Repeat` re-centers the cells after each pass, and several MCS in one launch only
    # after each MCS
    fuses = pure && G > 0 && !any(e -> e isa Repeat, order)
    K = fuses ? (fuse > 0 ? fuse : _batch_fuse(c1.layout)) : 1
    observer = _batch_observer(observe, every, stop, integs, backend, conv)
    return _EnsembleBatch(
        integs, arena, m, order, phases, whole, polls, kargs, hargs, (hkeys, hps), slots,
        ros.running, zeros(Int, R), G, K, mcs!, batched_phase_kernel!(backend),
        batched_recenter_kernel!(backend), observer,
        _batch_frames(callbacks, integs, arena, Int(S))
    )
end

# replica k's converted sweep arguments as the batched kernel reads them
function _batch_once(once, k, m, key)
    return merge(
        once, (;
            st = _rs(once.st, k, m), ctx = _rs_ctx(once.ctx, k, m), key,
            tk = _rs(once.tk, k, m), cnt = _rs(once.cnt, k, m),
            status = _rs(once.status, k, m), sl = _rs(once.sl, k, m),
        )
    )
end

# The replicas' parameters: `nothing` when every converted value is replica 1's (the
# kernel reads them from its launch argument), else a device vector of them
function _batch_parameters(integs, kernel, backend)
    cps = map(ig -> _argconvert(kernel, ig.p), integs)
    c1 = first(cps)
    all(c -> c === c1, cps) && return nothing
    (isconcretetype(eltype(cps)) && isbitstype(eltype(cps))) || throw(
        _BatchIneligible("the trajectories' parameters differ in type or are not bits")
    )
    return _to_backend(backend, cps)
end

# Whether the phases batch: the state and the context of replica k, converted, are
# replica 1's moved by `_rs`. Otherwise (the context holds per-replica arrays outside the
# arena) each phase runs once per replica.
function _batch_phases_ok(integs, m, kernel)
    return _batch_sliced(ig -> (; st = ig.state), integs, m, kernel) && begin
        c1 = _batch_convert(first(integs).ctx, kernel)
        c1 !== nothing && all(2:length(integs)) do k
            _batch_convert(integs[k].ctx, kernel) === _rs_ctx(c1, k, m)
        end
    end
end

# `x` in kernel form, or `nothing` when it does not convert to plain data (a host array)
function _batch_convert(x, kernel)
    c = try
        _argconvert(kernel, x)
    catch err
        err isa Union{MethodError, ArgumentError} || rethrow()
        return nothing
    end
    return isbits(c) ? c : nothing
end

"""
    _batch_sliced(get, integs, m, kernel) -> Bool

Whether the launch arguments `get(integ)` of every replica are replica 1's moved by `_rs`,
bit for bit in kernel form: then one launch with replica 1's arguments runs them all. The
check of a phase that batches its own arrays (`_batch_phase`).
"""
function _batch_sliced(get::F, integs, m, kernel) where {F}
    a1 = _batch_convert(get(first(integs)), kernel)
    a1 === nothing && return false
    return all(2:length(integs)) do k
        _batch_convert(get(integs[k]), kernel) === _rs(a1, k, m)
    end
end

# ---------------------------------------------------------------------------------------
# The hooks of a batched phase (docs/design/research/v05/ensemble-multiwg/TRACK1_HOOKS.md)

"""
    _batch_phase(phase, ros::_Roster) -> phase

The form in which `phase` runs in the batch of the replicas `ros`, called once when the
batch is built: `phase` itself, or a phase object of the package's own that holds what its
batched launches need (converted arguments, a batched solver, the roster), with its own
`_batch_trait`. The batch runs the result through `_brun_phase!`. When these replicas cannot
batch the phase, return an object whose trait is `:replica`: it then runs once per replica.
"""
_batch_phase(ph, ros) = ph

"""
    _batch_lifecycle(lifecycle, ros::_Roster) -> entry

The entry of the batch's MCS order at which the lifecycle runs, called once when the batch
is built: `LifecyclePhase()` (each replica's own pipeline, one after another), or an entry
type of the package's own with its `_batch_trait` and a method `_brun_entry!(B, entry,
part)`.
"""
_batch_lifecycle(lc, ros) = LifecyclePhase()

function _batch_order(ros::_Roster)
    f = first(ros.integs).f
    tup(e) = map(ph -> _batch_phase(ph, ros), e)
    form(e::Tuple) = tup(e)
    form(e::SweepPhase) = e
    form(e::Repeat) = Repeat(e.n, map(form, e.entries))
    function form(e::LifecyclePhase)
        f.lifecycle === nothing && return e
        return _batch_lifecycle(f.lifecycle, ros)
    end
    return map(form, f.phases.mcs)
end

"""A launch argument with one value per replica, `xs[r]`, or `x` for all (`xs` is
`nothing`): the parameters, the key."""
struct _PerReplica{X, XS}
    x::X
    xs::XS
end
Adapt.@adapt_structure _PerReplica
@inline _rs(a::_PerReplica, r, ::_ArenaSlice) = _rp(a.xs, a.x, r)
"""The run context as a launch argument of a batch (`_rs_ctx`)."""
struct _ReplicaCtx{C}
    ctx::C
end
Adapt.@adapt_structure _ReplicaCtx
@inline _rs(a::_ReplicaCtx, r, m::_ArenaSlice) = _rs_ctx(a.ctx, r, m)

"""
    _batch_st(B), _batch_p(B), _batch_ctx(B), _batch_key(B), _batch_mcs(B)

The state, the parameters, the context, the key and the completed MCS of the replicas, as
arguments of `_batch_launch!`: the body receives replica r's.
"""
_batch_st(B::_EnsembleBatch) = first(B.integs).state
_batch_p(B::_EnsembleBatch) = _PerReplica(first(B.integs).p, B.hargs.ps)
_batch_ctx(B::_EnsembleBatch) = _ReplicaCtx(first(B.integs).ctx)
_batch_key(B::_EnsembleBatch) = _PerReplica(first(B.integs).key, B.hargs.keys)
_batch_mcs(B::_EnsembleBatch) = @inbounds B.integs[first(B.running)].t

"""
    _batch_launch!(B, body, n, args)

One launch of `body(i, args...)` for `i in 1:n` and every running replica, without
synchronizing (`Exec.launch_batched!`). Each argument reaches the body as replica r's:
device arrays of replica 1's record move to r's (also inside a `NamedTuple`, a tuple or a
`CPMState`), `_PerReplica` and `_ReplicaCtx` give r's value, and anything else is shared.
Count it with `_count_launches!`.
"""
function _batch_launch!(B::_EnsembleBatch, body::BD, n::Integer, args::A) where {BD, A}
    n > 0 && Exec.launch_batched!(
        first(B.integs).backend, _batch_body!, n, (body, B.hargs.slots, B.m, args),
        _nrunning(B)
    )
    return nothing
end
@inline function _batch_body!(i, g, body::BD, slots, m, args::A) where {BD, A}
    r = _run_slot(slots, g)
    r == 0 || body(i, map(x -> _rs(x, r, m), args)...)
    return nothing
end

# the replica at launch position g, or 0 (its trajectory ended)
# bounds: g ≤ the launch's replicas = length(running) ≤ length(slots) = R
@inline _run_slot(slots, g) = Int(@inbounds slots[g])

"""Add `n` launches to the statistics of each running replica."""
function _count_launches!(B::_EnsembleBatch, n::Integer)
    for r in B.running
        _stats(@inbounds B.integs[r]).launches += n       # running ⊆ eachindex(integs)
    end
    return nothing
end

# A phase of a solo run launches through its backend; the phase code that a batch shares
# (`_cell_reduce!`) takes the batch in its place
_launcher_backend(B::_EnsembleBatch) = first(B.integs).backend
function _run_launch!(B::_EnsembleBatch, body::F, n, args) where {F}
    return _batch_launch!(B, body, n, args)
end
function _device_fill!(B::_EnsembleBatch, dst::AbstractArray, v)
    return _batch_launch!(B, _fill_body!, length(dst), (dst, convert(eltype(dst), v)))
end
function _device_copy!(B::_EnsembleBatch, dst::AbstractArray, src::AbstractArray)
    length(dst) >= length(src) || throw(
        DimensionMismatch("destination has $(length(dst)) elements, the source \
            $(length(src))")
    )
    return _batch_launch!(B, _copy_body!, length(src), (dst, src))
end

# ---------------------------------------------------------------------------------------
# One launch of a batch: its workgroup, its MCS, its arguments

# The workgroup of a batch's MCS in one launch, or 0 for one launch per phase. A lattice
# that fuses in a solo run keeps the solo workgroup when the batched kernel holds it. One of
# up to `BATCH_GROUP_MAX` blocks strides over them in the largest workgroup that it holds.
function _batch_group(backend, mcs!, c::CheckerboardCache, a)
    # the serial pass (whole-cell connectivity) is a launch after each phase
    _serial_pass(c.serial, c.args.f) && return 0
    nblocks(c.layout) <= BATCH_GROUP_MAX || return 0
    G = c.group > 0 ? c.group : BATCH_GROUP_MAX
    return min(G, _max_group(backend, mcs!, G, a))
end

# the most MCS of a pure sweep in one launch: about `BATCH_LAUNCH_SITES` attempts per
# replica, so that a launch stays short
function _batch_fuse(l::BlockLayout)
    n = prod(l.nblocks) * prod(l.box)
    return clamp(BATCH_LAUNCH_SITES ÷ n, 1, BATCH_FUSE_MAX)
end

# the phases of pass `part = (j, n)` of an MCS (`checkerboard_mcs!`)
function _pass_phases(c::CheckerboardCache, part::NTuple{2, Int})
    j, np = part
    P = length(c.order)
    return ((j - 1) * P ÷ np + 1):(j * P ÷ np)
end

# The launch arguments of `K` MCS after `t` (or of pass `part` of one) in one launch
function _batch_args(c::CheckerboardCache, p, t, part, K, m, kargs)
    qs = _pass_phases(c, part)
    kN = c.layout.k^length(c.layout.nblocks)
    round = (; p, mcs = Int(t), K, q0 = first(qs), q1 = last(qs), kN, m, kargs...)
    return _with_round(c.args, round)
end

# Pass `part` of the MCS after `t` (or `K` whole MCS) of every running replica. Returns
# the number of launches: one, or those of a solo run (`checkerboard_mcs!`)
function _batch_sweep!(B::_EnsembleBatch, t, part, K)
    ig = first(B.integs)
    c = ig.cache
    sync_launch!(c, _sweep_objects(ig))
    n = _nrunning(B)
    if B.G > 0
        a = _batch_args(c, ig.p, t, part, K, B.m, B.kargs)
        B.mcs!(a; ndrange = B.G * n, workgroupsize = B.G)
        return 1
    end
    launches = 0
    W = BLOCK_GROUP
    kN = c.layout.k^length(c.layout.nblocks)
    nb = cld(nblocks(c.layout), W) * W
    serial = _serial_pass(c.serial, c.args.f)
    for q in _pass_phases(c, part)
        a = _with_round(c.args, (; ig.p, mcs = Int(t), q, kN, B.m, B.kargs...))
        B.phase!(a; ndrange = (nb, n), workgroupsize = (W, 1))
        launches += 1
        serial || continue
        _batch_serial!(B, a)
        launches += 1
    end
    if _recenters(c.args.st.cell, c.args.ctx)
        a = _with_round(c.args, (; B.m, B.kargs.slots))
        nc = cld(length(c.args.st.cell.volume), W) * W
        B.recenter!(a; ndrange = (nc, n), workgroupsize = (W, 1))
        launches += 1
    end
    return launches
end

# ---------------------------------------------------------------------------------------
# The MCS of a batch

"""
    _bstep!(B::_EnsembleBatch, K = 1)

`K` MCS of every running trajectory of the batch, in the model's MCS order, then each
trajectory's bookkeeping as its own `step!` does (`_after_mcs!`: the MCS count, the stops,
the saves), and the observables. `K > 1` only as `_fuse_count` allows. Enqueues without
synchronizing, as `step!`, unless a save or a frame is due or the stop rule is read.
"""
function _bstep!(B::_EnsembleBatch, K::Int = 1)
    integs = B.integs
    for r in B.running
        ig = integs[r]
        @inbounds B.attempts[r] = ig.nmobile * ig.f.attempts    # length(attempts) = R
    end
    t = _batch_mcs(B)
    if K > 1
        _count_launches!(B, _batch_sweep!(B, t, (1, 1), K))
    else
        _brun_mcs!(B, B.order)
    end
    _batch_observe!(B, B.observer, t + K)
    # an ended trajectory leaves before a save would store it past its end
    _batch_reads(B, t + K) && _batch_poll!(B, B.observer)
    for r in B.running, _ in 1:K
        _after_mcs!(integs[r], @inbounds(B.attempts[r]), false)
    end
    _batch_frames_at!(B.frames, t + K)
    _drop_ended!(B)
    return nothing
end

# The most MCS that the next launch may run: up to the next MCS at which the host acts (a
# save or a frame of any replica, the end of the run, `maxiters`) or an observable is
# sampled. The replicas share their time, stops and `maxiters` (`_batch_check`), but a
# `prob_func` can give each its own save and frame times.
function _fuse_count(B::_EnsembleBatch)
    B.fuse > 1 || return 1
    ig = B.integs[first(B.running)]
    t = ig.t
    k = min(B.fuse, _final_stop(ig) - t, ig.opts.maxiters - ig.iter)
    for r in B.running
        o = B.integs[r].opts
        o.save_everystep && return 1
        i = searchsortedfirst(o.saveat, t + 1)
        i <= length(o.saveat) && (k = min(k, o.saveat[i] - t))
    end
    return max(min(k, _until_sample(B.observer, t), _until_frame(B.frames, t)), 1)
end

# The trajectories that ended (a stop rule, a failed status, `maxiters`) leave the batch:
# the launches run the others only
function _drop_ended!(B::_EnsembleBatch)
    ended(r) = B.integs[r].retcode != SciMLBase.ReturnCode.Default
    any(ended, B.running) || return nothing
    filter!(!ended, B.running)
    s = zeros(Int32, length(B.integs))
    copyto!(s, B.running)
    copyto!(B.slots, s)
    return nothing
end

function _brun_mcs!(B::_EnsembleBatch, t::Tuple)
    (Base.afoldl((_, e) -> (_brun_entry!(B, e, (1, 1)); nothing), nothing, t...); nothing)
end

"""
    _brun_entry!(B, entry, part)

Run one entry of the batch's MCS order for every running replica. `part` is the pass
`(j, n)` of a `Repeat`.
"""
function _brun_entry!(B::_EnsembleBatch, ::SweepPhase, part::NTuple{2, Int})
    _count_launches!(B, _batch_sweep!(B, _batch_mcs(B), part, 1))
    return nothing
end
function _brun_entry!(B::_EnsembleBatch, e::LifecyclePhase, part::NTuple{2, Int})
    foreach(r -> _run_entry!(B.integs[r], e), B.running)
    return nothing
end
function _brun_entry!(B::_EnsembleBatch, r::Repeat, part::NTuple{2, Int})
    n = r.n
    for j in 1:n
        Base.afoldl(
            (_, e) -> (_brun_entry!(B, e, (j, n)); nothing), nothing, r.entries...
        )
    end
    return nothing
end
function _brun_entry!(B::_EnsembleBatch, phases::Tuple, part::NTuple{2, Int})
    if B.phases
        _each(ph -> _brun_phase!(B, ph, part), phases)
    else
        _each(ph -> _brun_replicas!(B, ph, part), phases)
    end
    return nothing
end

"""
    _brun_phase!(B, phase, part)

Run `phase` (the batched form that `_batch_phase` returned) for every running replica, and
count its launches (`_count_launches!`). Without a method, once per replica.
"""
# `B` is untyped: a file loaded before this one adds methods without its type
_brun_phase!(B, ph::P, part) where {P} = _brun_replicas!(B, ph, part)

_brun_phase!(B, ph::_ReplicaPhase, part) = _brun_replicas!(B, ph.phase, part)

# a phase once per replica, on its own arrays
function _brun_replicas!(B::_EnsembleBatch, ph::P, part) where {P}
    for r in B.running
        ig = B.integs[r]
        _stats(ig).launches += run_phase(
            ph, ig.state, ig.p, ig.ctx, ig.key, ig.t, ig.backend, _stats(ig), part
        )
    end
    return nothing
end

# the solo body of a site, cell or model phase
function _brun_launch!(B::_EnsembleBatch, body::BD, f!::F, n::Int) where {BD, F}
    _batch_launch!(
        B, body, n, (
            f!, _batch_st(B), _batch_p(B), _batch_ctx(B), _batch_key(B), _batch_mcs(B),
        )
    )
    _count_launches!(B, n > 0)
    return nothing
end
function _brun_phase!(B::_EnsembleBatch, ph::SitePhase{F}, part) where {F}
    return _brun_launch!(B, _site_phase_body!, ph.f!, nsites(first(B.integs).ctx.lattice))
end
function _brun_phase!(B::_EnsembleBatch, ph::CellPhase{F}, part) where {F}
    return _brun_launch!(B, _cell_phase_body!, ph.f!, ncells(_batch_st(B)))
end
function _brun_phase!(B::_EnsembleBatch, ph::ModelPhase{F}, part) where {F}
    return _brun_launch!(B, _model_phase_body!, ph.f!, 1)
end
# a cell reduction: the solo run's launches, each for every replica
function _brun_phase!(B::_EnsembleBatch, ph::CellReduce{D, F, O}, part) where {D, F, O}
    n = _cell_reduce!(
        ph.op, ph.f, ph.dst(_batch_st(B)), D, _batch_st(B), _batch_p(B), _batch_ctx(B),
        _batch_key(B), _batch_mcs(B), B
    )
    _count_launches!(B, n)
    return nothing
end
function _brun_phase!(B::_EnsembleBatch, ph::MembraneFill, part)
    n = _membrane_fill!(
        ph, _batch_st(B), _batch_p(B), _batch_ctx(B), _batch_key(B), _batch_mcs(B), B
    )
    _count_launches!(B, n)
    return nothing
end
function _brun_phase!(B::_EnsembleBatch, ph::ContactPhase, part)
    _count_launches!(B, _contact_table!(ph, _batch_st(B), first(B.integs).ctx, B))
    return nothing
end
function _brun_phase!(B::_EnsembleBatch, ph::HistoryFill, part)
    _count_launches!(B, _history_fill!(ph, _batch_st(B), B))
    return nothing
end
# A cell-site phase with the lists and the scratch of replica 1 (`_CellSiteCache`), which
# lie in its record, so `_rs` moves them to any replica
struct BatchedCellSites{P <: CellSitePhase, C <: _CellSiteCache}
    phase::P
    cache::C
end
_batch_trait(ph::BatchedCellSites) = _BatchTrait(ph.phase, :batched)
function _batch_phase(ph::CellSitePhase{K}, ros) where {K}
    arrays(ig) = (c = getfield(ig.ctx, K); (; c.lists, c.scratch))
    _batch_sliced(arrays, ros.integs, ros.m, ros.kernel) || return _ReplicaPhase(ph)
    return BatchedCellSites(ph, getfield(first(ros.integs).ctx, K))
end
function _brun_phase!(B::_EnsembleBatch, ph::BatchedCellSites, part)
    n = _cell_site_phase!(
        B, ph.phase.f!, ph.cache, _batch_st(B), _batch_p(B), _batch_ctx(B), _batch_key(B),
        _batch_mcs(B)
    )
    _count_launches!(B, n)
    return nothing
end
function _launch_cells!(B::_EnsembleBatch, nc::Int, args::A) where {A}
    backend, slots, n = _launcher_backend(B), B.hargs.slots, _nrunning(B)
    if Exec.ishost(backend)                      # the tests' batches
        for g in 1:n
            r = _run_slot(slots, g)
            r == 0 || _launch_cells!(backend, nc, map(x -> _rs(x, r, B.m), args))
        end
    else
        Exec._check_launch(backend, CELL_LANES * nc, "a `CellSitePhase`")
        batched_cell_sites_kernel!(backend)(
            args, slots, B.m, Val(CELL_LANES); ndrange = (CELL_LANES * nc, n),
            workgroupsize = (CELL_LANES, 1)
        )
    end
    return nothing
end
# The terminate condition of every running replica in one launch, and one host read of the
# results `flags` (one `Int32` per replica); `_after_mcs!` ends the replicas that it names
struct BatchedTerminate{F, A, K, L}
    phase::TerminatePhase{F}
    flags::A
    host::Vector{Int32}     # `flags` on the host, read at each check
    kflags::K               # `flags` in kernel form
    launch!::L
end
# It takes its replicas from the host's list and shortens it (`_drop_ended!`), so the host
# reads the stop rule's result first (`polls`): the shortened list would otherwise restart a
# trajectory that the rule ended since the last read
function _batch_trait(ph::Union{TerminatePhase, BatchedTerminate})
    return _BatchTrait(ph, :batched; polls = true)
end
function _batch_phase(ph::TerminatePhase, ros)
    flags = KernelAbstractions.zeros(ros.backend, Int32, length(ros.integs))
    return BatchedTerminate(
        ph, flags, zeros(Int32, length(flags)), _argconvert(ros.kernel, flags),
        batch_terminate_kernel!(ros.backend)
    )
end
@kernel function batch_terminate_kernel!(f, a, flags)
    r = _run_slot(a.slots, @index(Global, Linear))
    if r != 0
        st = _rs(a.st, r, a.m)
        _terminate_body!(
            1, f, st, _rp(a.ps, a.p, r), _rs_ctx(a.ctx, r, a.m), _rk(a.keys, r), a.mcs
        )
        # bounds: r ≤ R = length(flags); the column has one entry
        @inbounds flags[r] = getfield(st.model, TERMINATE)[1]
    end
end
function _brun_phase!(B::_EnsembleBatch, ph::BatchedTerminate, part)
    mcs = _batch_mcs(B)
    _checks(ph.phase, mcs) || return nothing
    ig = first(B.integs)
    a = _with_round(ig.cache.args, (; ig.p, mcs, B.m, B.kargs...))
    ph.launch!(ph.phase.f, a, ph.kflags; ndrange = _nrunning(B))
    _count_launches!(B, 1)
    copyto!(ph.host, ph.flags)
    for r in B.running
        _stats(B.integs[r]).terminated |= ph.host[r] != 0
    end
    return nothing
end
function _brun_phase!(B::_EnsembleBatch, ph::CopyPhase, part)
    st = _batch_st(B)
    _device_copy!(B, ph.dst(st), ph.src(st))
    _count_launches!(B, 1)
    return nothing
end
function _brun_phase!(B::_EnsembleBatch, ph::HistoryPush, part)
    st = _batch_st(B)
    ring, s = ph.ring(st), ph.src(st)
    size(ring)[1:(end - 1)] == size(s) || throw(
        DimensionMismatch(
            "history ring $(size(ring)) does not match its source $(size(s)) plus a \
                    depth axis"
        )
    )
    depth = size(ring, ndims(ring))
    n = length(s)
    slot = mod1(_batch_mcs(B) + 1, depth)
    if ph.births === nothing
        _batch_launch!(B, _history_body!, n, (ring, s, slot, n))
    else
        stamp, gen = ph.births(st), st.cell.generation
        (size(s, ndims(s)) == length(gen) == length(stamp)) || throw(
            DimensionMismatch(
                "the birth stamp ($(length(stamp))) and the cell quantity's last axis \
                    ($(size(s, ndims(s)))) need one entry per cell slot ($(length(gen)))"
            )
        )
        if n > 0
            m = n ÷ length(gen)
            _batch_launch!(
                B, _history_births_body!, n, (ring, s, stamp, gen, slot, depth, n, m)
            )
            _batch_launch!(B, _copy_body!, length(gen), (stamp, gen))
        end
    end
    _count_launches!(B, 1)
    return nothing
end

# ---------------------------------------------------------------------------------------
# Observables and the stop rule

"""
    BatchObservable{T}(f; over = :cells, op = +)

One number per trajectory, folded on the device while a batch runs
([`EnsembleBatched`](@ref)`(; observe)`).

At each sampled MCS the batch folds `f(st, p, ctx, key, mcs, i)` with `op` over the cell
slots (`over = :cells`; `i` is an `Int32` slot, free slots included, volume 0) or the sites
(`over = :sites`; `i` is the linear site index) of every trajectory, in one launch. The
arguments are those of a [`CellPhase`](@ref) or [`SitePhase`](@ref) function, with the
trajectory's own parameters. The fold order is fixed, so a float sum repeats.

# Arguments
- `T`: the type of the value. A device without Float64 needs `Float32` or an integer.
- `f`: the function; its values convert to `T`.

# Keywords
- `over = :cells`: `:cells` or `:sites`.
- `op = +`: `+`, `max` or `min`.

# Examples
```julia
alive = CorePotts.BatchObservable{Int32}(
    (st, p, ctx, key, mcs, c) -> Int32(st.cell.volume[c] > 0))
ens = EnsembleBatched(; observe = (; alive), every = 10)
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct BatchObservable{T, F, O}
    f::F
    op::O
    sites::Bool
    function BatchObservable{T}(f::F; over::Symbol = :cells, op::O = +) where {T, F, O}
        isbitstype(T) || throw(ArgumentError("BatchObservable{$T}: `T` must be plain data"))
        over in (:cells, :sites) || throw(
            ArgumentError("BatchObservable: `over` is :cells or :sites; got $(repr(over))")
        )
        op in (+, max, min) || throw(
            ArgumentError("BatchObservable: `op` is +, max or min; got $op")
        )
        return new{T, F, O}(f, op, over === :sites)
    end
end
_observable_type(::BatchObservable{T}) where {T} = T

# the lanes of a fold: one workgroup per replica
const OBSERVE_GROUP = 256
# samples between two reads of the stop rule's result; the trajectories that ended in
# between are skipped on the device
const OBSERVE_POLL = 8

# One observable of every running replica, workgroup g on replica `slots[g]`: lane l folds
# the elements l, l + W, … into `part[l, r]`, then lane 1 folds the lanes into `out[s, r]`
@kernel function observe_kernel!(o, a, n, s, part, out)
    r = _run_slot(a.slots, @index(Group, Linear))
    if r != 0
        l = @index(Local, Linear)
        # bounds: l ≤ OBSERVE_GROUP, the rows of part; r ≤ R, its columns
        @inbounds part[l, r] = _observe_lane(
            o, l, prod(@groupsize()), n, _rs(a.st, r, a.m), _rp(a.ps, a.p, r),
            _rs_ctx(a.ctx, r, a.m), _rk(a.keys, r), a.mcs
        )
    end
    @synchronize
    r = _run_slot(a.slots, @index(Group, Linear))
    if r != 0 && @index(Local, Linear) == 1
        # bounds: s ≤ the samples of the run, the rows of out; r ≤ R, its columns
        @inbounds out[s, r] = _observe_fold(o, part, prod(@groupsize()), r)
    end
end
@inline function _observe_lane(
        o::BatchObservable{T}, l, W, n, st, p, ctx, key, mcs
    ) where {T}
    acc = _identity(o.op, T)
    i = l
    while i <= n
        if o.sites
            in_domain(ctx.lattice, i) &&
                (acc = o.op(acc, convert(T, o.f(st, p, ctx, key, mcs, i))))
        else
            acc = o.op(acc, convert(T, o.f(st, p, ctx, key, mcs, i % Int32)))
        end
        i += W
    end
    return acc
end
@inline function _observe_fold(o::BatchObservable{T}, part, W, r) where {T}
    acc = _identity(o.op, T)
    for l in 1:W
        acc = o.op(acc, @inbounds part[l, r])       # bounds: as `observe_kernel!`
    end
    return acc
end

# The stop rule on the sampled values: an ended replica gives up its launch position and
# keeps the MCS at which it ended
@kernel function batch_stop_kernel!(stop, a, s, outs, ended)
    g = @index(Global, Linear)
    r = _run_slot(a.slots, g)
    # bounds: s and r index the (samples, R) matrices; g ≤ length(slots)
    if r != 0 && stop(map(o -> @inbounds(o[s, r]), outs), _rp(a.ps, a.p, r), a.mcs)
        @inbounds ended[r] = a.mcs % Int32
        @inbounds a.slots[g] = Int32(0)
    end
end

_batch_observer(::NamedTuple{()}, every, ::Nothing, integs, backend, conv) = nothing
function _batch_observer(observe::NamedTuple, every, stop, integs, backend, conv)
    isempty(observe) &&
        throw(ArgumentError("EnsembleBatched: `stop` reads the values of `observe`"))
    all(o -> o isa BatchObservable, values(observe)) || throw(
        ArgumentError("EnsembleBatched: `observe` is a NamedTuple of `BatchObservable`s")
    )
    every >= 1 || throw(ArgumentError("EnsembleBatched: `every` must be at least 1"))
    ig = first(integs)
    R = length(integs)
    n = fld(_final_stop(ig) - ig.t, every)
    z(T, dims...) = KernelAbstractions.zeros(backend, T, dims)
    outs = map(o -> z(_observable_type(o), max(n, 1), R), observe)
    parts = map(o -> z(_observable_type(o), OBSERVE_GROUP, R), observe)
    ended = z(Int32, R)
    fill!(ended, Int32(-1))
    mcs = sizehint!(Int[], n)
    return _BatchObserver(
        observe, stop, every, ig.t, mcs, outs, parts, ended, conv(outs), conv(parts),
        conv(ended), observe_kernel!(backend), batch_stop_kernel!(backend), 0
    )
end

_until_sample(::Nothing, t) = typemax(Int)
_until_sample(ob::_BatchObserver, t) = ob.every - mod(t - ob.t0, ob.every)

# Fold the observables at MCS `t` when it is a sampled one, and apply the stop rule
_batch_observe!(B::_EnsembleBatch, ::Nothing, t) = nothing
function _batch_observe!(B::_EnsembleBatch, ob::_BatchObserver, t)
    mod(t - ob.t0, ob.every) == 0 || return nothing
    push!(ob.mcs, t)
    s = length(ob.mcs)
    ig = first(B.integs)
    a = _with_round(ig.cache.args, (; ig.p, mcs = Int(t), B.m, B.kargs...))
    R = _nrunning(B)
    lattice = ig.ctx.lattice
    nc = ncells(ig.state)
    W = OBSERVE_GROUP
    map(ob.observe, ob.kparts, ob.kouts) do o, part, out
        n = o.sites ? nsites(lattice) : nc
        ob.fold!(o, a, n, s, part, out; ndrange = W * R, workgroupsize = W)
        nothing
    end
    n = length(ob.observe)
    if ob.stop !== nothing
        ob.stop!(ob.stop, a, s, ob.kouts, ob.kended; ndrange = R)
        n += 1
        ob.unread += 1
    end
    _count_launches!(B, n)
    return nothing
end

# Whether the host reads the stop rule's result after MCS `t`: before a save or a frame of
# any replica, at the end of the run or at `maxiters` (which would hide an earlier stop),
# every `OBSERVE_POLL` samples, and at each sample when an entry does not see that a replica
# ended (`polls`). It runs before `_after_mcs!`, so a replica's time and count are still the
# old.
_batch_reads(B::_EnsembleBatch, t) = _batch_reads(B, B.observer, t)
_batch_reads(B, ::Nothing, t) = false
function _batch_reads(B, ob::_BatchObserver, t)
    ob.unread > 0 || return false
    ig = B.integs[first(B.running)]
    return B.polls || ob.unread >= OBSERVE_POLL || t >= _final_stop(ig) ||
        _frame_due(B.frames, t) ||
        ig.iter + (t - ig.t) >= ig.opts.maxiters || any(B.running) do r
        o = B.integs[r].opts
        o.save_everystep || insorted(t, o.saveat)
    end
end

# Read the stop rule's result: a trajectory that ended has its end as its time and stops
# with `Terminated`, as a callback's `terminate!` stops a solo run
_batch_poll!(B, ::Nothing) = nothing
function _batch_poll!(B::_EnsembleBatch, ob::_BatchObserver)
    ob.unread = 0
    ended = Array(ob.ended)
    for r in B.running
        e = Int(ended[r])
        e < 0 && continue
        ig = B.integs[r]
        d = e - ig.t                    # MCS counted past the end (≤ 0), or not yet
        ig.t += d
        ig.iter += d
        _stats(ig).mcs += d
        _stats(ig).attempts += d * B.attempts[r]
        ig.retcode = SciMLBase.ReturnCode.Terminated
    end
    _drop_ended!(B)
    return nothing
end

# trajectory r's sampled values: `(; t, name = values, …)` to its end, or `nothing`. The end
# is its integrator's time, whatever ended it: the stop rule, a failed status, `maxiters`.
_batch_observed(::Nothing, integs) = r -> nothing
function _batch_observed(ob::_BatchObserver, integs)
    outs = map(Array, ob.outs)
    return function (r)
        n = searchsortedlast(ob.mcs, integs[r].t)
        return merge((; t = ob.mcs[1:n]), map(o -> o[1:n, r], outs))
    end
end

# ---------------------------------------------------------------------------------------
# A batch's run

"""
    _batch_solve!(B::_EnsembleBatch, abort = nothing) -> Vector{PottsSolution}

Run the batch to its end, then end each trajectory's run as `solve!` does. A trajectory
that ends early (the stop rule, a failed status, `maxiters`) leaves the batch, and the
others run on in it. When the flag `abort` is set (a batch beside this one failed, or the
caller was interrupted), the run stops at the next launch and returns no solution, when the
launches before it are complete. However it ends, the frame writers of the trajectories are
closed.
"""
function _batch_solve!(B::_EnsembleBatch, abort = nothing)
    try
        return _batch_run!(B, abort)
    finally
        # a run that failed or stopped early; does nothing after a normal end
        _abort_batch_frames!(B.frames)
    end
end
function _batch_run!(B::_EnsembleBatch, abort)
    aborted() = abort !== nothing && abort[]
    integs = B.integs
    kerr = nothing
    try
        aborted() || _start_batch_frames!(B.frames)
        _drop_ended!(B)
        while _nrunning(B) > 0 && !aborted() &&
                _batch_mcs(B) < _final_stop(integs[first(B.running)])
            _bstep!(B, _fuse_count(B))
        end
    catch err
        # past an inference barrier, as `_solve!`
        kerr = Base.invokelatest(_kernel_data_error, err, catch_backtrace())
        kerr === nothing && rethrow()
    end
    kerr === nothing || throw(kerr)
    if aborted()
        KernelAbstractions.synchronize(first(integs).backend)
        return PottsSolution[]
    end
    observed = _batch_observed(B.observer, integs)
    # every trajectory at its end: only the end of each run is left
    sols = map(eachindex(integs)) do r
        _with_observables(solve!(integs[r]), observed(r))
    end
    _end_batch_frames!(B.frames)
    return sols
end

"""
    _batch_solve!(Bs::Vector, abort = Threads.Atomic{Bool}(false)) -> Vector{PottsSolution}

Run the batches `Bs` at once, each in a task and so on a queue of its own (`_run_tasks`),
and return their solutions in order. A failure stops the others at their next launch. A
single batch runs in the calling task, and its error is thrown as it is. No arena is
released while a kernel uses it. When `abort` was set from outside (another device's shard
failed), the solutions are incomplete.
"""
function _batch_solve!(Bs::Vector{<:_EnsembleBatch}, abort = Threads.Atomic{Bool}(false))
    backend = first(first(Bs).integs).backend
    length(Bs) == 1 && return _settled(() -> _batch_solve!(only(Bs), abort), backend)
    # the arrays that `init` filled on this task's queue are complete before another queue
    # reads them: the launch arguments hold plain pointers, which no queue waits for
    KernelAbstractions.synchronize(backend)
    runs = [() -> _batch_solve!(B, abort) for B in Bs]
    return reduce(vcat, _run_tasks(runs, backend, abort))
end

"""
    _run_tasks(fs, backend, abort, devices = nothing) -> Vector

Run the functions `fs` at once, each in a task and so on a device queue of its own, and
return their results in order. Task `j` runs on device `devices[j]`, or on the caller's
device.

A failure sets the flag `abort`, which the functions read to stop early. When every task
ended, the failure of the first task in `fs` that failed is thrown: an `ArgumentError` as it
is, any other as a `TaskFailedException`, which shows where it came from. An interrupt of
the caller sets the flag too, and is rethrown when the tasks ended. A second interrupt ends
that wait: the tasks then settle on their own, and each keeps the memory that it uses until
it ends.
"""
function _run_tasks(fs, backend, abort, devices = nothing)
    ids = devices === nothing ?
        fill(Int(KernelAbstractions.device(backend)), length(fs)) : devices
    tasks = Task[]
    settled() = foreach(t -> wait(t; throw = false), tasks)
    try
        for (f, id) in zip(fs, ids)
            # not `KernelAbstractions.@spawn`: choosing the device can fail, and then sets
            # `abort` too
            task = Threads.@spawn try
                _settled(backend) do
                    KernelAbstractions.device!(backend, id)
                    f()
                end
            catch
                abort[] = true
                rethrow()
            end
            push!(tasks, task)
        end
        settled()
    catch
        abort[] = true
        settled()
        rethrow()
    end
    j = findfirst(istaskfailed, tasks)
    if j !== nothing
        cause = _task_cause(tasks[j].exception)
        cause isa ArgumentError && throw(cause)
    end
    return map(fetch, tasks)
end
# the exception that a failure in nested tasks started with
_task_cause(e) = e
_task_cause(e::TaskFailedException) = _task_cause(e.task.exception)

# `f()`; when it throws, wait for the task's queue first, and report the error of `f`
function _settled(f::F, backend) where {F}
    try
        return f()
    catch
        try
            KernelAbstractions.synchronize(backend)
        catch err
            @debug "the device queue of a failed ensemble task failed too" err
        end
        rethrow()
    end
end

# ---------------------------------------------------------------------------------------
# SciML

# The `solve` keywords of trajectory `ctx.sim_id` as SciMLBase passes them (its RNG mode:
# `rng` for a `PottsProblem`), and its progress name
function _trajectory_kwargs(mode, rng, seed, ctx, kw)
    r = if mode === Val(:rng)
        (; rng)
    elseif mode === Val(:seed) && seed !== nothing
        (; seed)
    else
        (;)
    end
    get(kw, :progress, false) || return r
    name = get(kw, :progress_name, "Ensemble")
    i = ctx.sim_id
    return merge(r, (; progress_name = "$name #$i", progress_id = Symbol("SciMLBase_$i")))
end

# A checkpoint holds its run's random stream (seed, replica, repeat), so trajectories that
# share one and nothing else are copies of one run: `solve` refuses it before any of them
# runs. The checkpoint comes as a keyword of `solve`, or with the ensemble's own problem
# (`remake(prob; checkpoint)`) and no `prob_func`. With a `prob_func` the problem's
# checkpoint is allowed: the function can change the parameters or give another checkpoint.
function SciMLBase.solve(
        ens::SciMLBase.EnsembleProblem{<:PottsProblem}, args...; kwargs...
    )
    _refuse_shared_checkpoint(ens, NamedTuple(kwargs))
    return invoke(
        SciMLBase.solve, Tuple{SciMLBase.EnsembleProblem, Vararg{Any}}, ens, args...;
        kwargs...
    )
end
function _refuse_shared_checkpoint(ens, kw::NamedTuple)
    n = get(kw, :trajectories, 1)
    n > 1 || return nothing
    shared = if haskey(kw, :checkpoint)     # it wins over the problem's, also as `nothing`
        kw.checkpoint !== nothing
    else
        _default_prob_func(ens.prob_func) && _held_checkpoint(ens.prob) !== nothing
    end
    shared || return nothing
    throw(
        ArgumentError(
            "one `checkpoint` for $n trajectories: a checkpoint continues its own random \
                stream, so the trajectories would be copies of one run. To continue $n \
                runs, give each its own checkpoint: `EnsembleProblem(prob; prob_func = \
                (p, ctx) -> remake(p; checkpoint = cks[ctx.sim_id]))`. To scan a \
                parameter from one checkpoint, give the checkpoint to the problem and \
                change the parameter in `prob_func`: `EnsembleProblem(remake(prob; \
                checkpoint = ck); prob_func)`. For independent replicates from one \
                state, start new runs from it: `EnsembleProblem(remake(prob; u0 = \
                ck.state, tspan = (ck.t, tend)))`. That is a fresh start: field clamps \
                and steady starts run again, and the statistics and the division log \
                start again"
        )
    )
end
_held_checkpoint(prob::PottsProblem) = get(prob.kwargs, :checkpoint, nothing)
_default_prob_func(f::_ReplicaProbFunc) = _default_prob_func(f.f)
_default_prob_func(f) = f === SciMLBase.DEFAULT_PROB_FUNC

# The problem `q` that a `prob_func` made from `prob` with another seed or replica. A
# checkpoint in it brings its own stream, which would silently win: refused, unless the new
# values are the checkpoint's.
_check_stream(q, prob) = q
function _check_stream(q::PottsProblem, prob)
    ck = _held_checkpoint(q)
    ck === nothing && return q
    for k in (:seed, :replica)
        new = getproperty(q, k)
        new == getproperty(prob, k) || new == getproperty(ck, k) || throw(
            ArgumentError(
                "`prob_func` gave a trajectory the $k $(Int128(new)) and a checkpoint \
                    with the $k $(Int128(getproperty(ck, k))): a checkpoint continues its \
                    own random stream, so the new $k would have no effect. Leave out \
                    `$k`, or start a new run from the checkpoint's state: `remake(p; u0 \
                    = ck.state, tspan = (ck.t, tend), $k, checkpoint = nothing)`"
            )
        )
    end
    return q
end

_rng_snapshot(rng) = applicable(copy, rng) ? copy(rng) : rng

function _output(prob, sol, ctx)
    x = prob.output_func(sol, ctx)
    x isa Tuple && return x
    @warn "output_func should return (out,rerun). See docs for updated details"
    return (x, false)
end

# The trajectories `II` on the current device, with all Julia threads. One method per type:
# a method for their `Union` is ambiguous with SciMLBase's for `EnsembleThreads`.
for E in (:EnsembleThreads, :EnsembleBatched)
    @eval function SciMLBase.solve_batch(
            prob::SciMLBase.AbstractEnsembleProblem, alg::AbstractCPMAlgorithm,
            ens::$E, II, pmap_batch_size, ensemble_rng_state; kwargs...
        )
        return _solve_part(
            prob, alg, ens, II, pmap_batch_size, ensemble_rng_state,
            Threads.Atomic{Bool}(false), Threads.nthreads(); kwargs...
        )
    end
end

# The trajectories `II` in consecutive rounds of one batch, or of several at once
# (`_batch_plan`), in order (or, past a refusal, as `EnsembleThreads()` with
# `fallback = true`); the outputs of `output_func`, a requested rerun as a solo run. When
# `abort` is set, it stops early and the outputs are incomplete.
function _solve_part(
        prob, alg, ens::EnsembleBatched, II, pmap_batch_size, ensemble_rng_state,
        abort, threads::Int; worker_id = 0, kwargs...
    )
    kw = NamedTuple(kwargs)
    sim_seeds, mode = ensemble_rng_state.sim_seeds, ensemble_rng_state._solve_rng_mode
    rng_func, master = ensemble_rng_state.rng_func, ensemble_rng_state.master_rng
    R = length(II)
    ctxs = Vector{Any}(undef, R)
    # each trajectory's random stream after its `init` drew its seed, for a rerun: the
    # default `rng_func` hands every trajectory the one task-local RNG, which the next
    # trajectory reseeds before a rerun runs
    snaps = Vector{Any}(undef, R)
    function next(k)
        if k > 1 && !isassigned(snaps, k - 1)
            snaps[k - 1] = _rng_snapshot(ctxs[k - 1].rng)
        end
        i = II[k]
        seed = sim_seeds === nothing ? nothing : sim_seeds[i]
        rng = rng_func(EnsembleContext(i, 1, worker_id, seed, nothing, master))
        ctx = EnsembleContext(i, 1, worker_id, seed, rng, master)
        ctxs[k] = ctx
        base = prob.safetycopy ? deepcopy(prob.prob) : prob.prob
        return prob.prob_func(base, ctx), _trajectory_kwargs(mode, rng, seed, ctx, kw)
    end
    outs = Vector{Any}(undef, R)
    lo = 1
    while lo <= R
        abort[] && return Any[]
        done = lo - 1       # `lo` is reassigned, so no closure captures it
        Bs = try
            _batch_builds(
                k -> next(done + k), R - done, alg; kw..., whole = ens.auto && lo == 1,
                cap = ens.cap, queues = _batch_queues(threads), ens.observe, ens.every,
                ens.stop
            )
        catch err
            err isa _BatchIneligible || rethrow()
            ens.fallback || throw(
                ArgumentError(
                    "EnsembleBatched: $(err.msg); run this ensemble with \
                        `EnsembleThreads()` (or `EnsembleBatched(; fallback = true)`)"
                )
            )
            # the trajectories from `lo` on (a refusal comes at the first batch, before
            # any trajectory ran, unless a later one differs from the first)
            rest = _solve_part(
                prob, alg, EnsembleThreads(), II[lo:R], pmap_batch_size,
                ensemble_rng_state, abort, threads; worker_id, kwargs...
            )
            abort[] && return Any[]
            outs[lo:R] .= rest
            break
        end
        ns = [length(B.integs) for B in Bs]
        hi = lo + sum(ns) - 1
        snaps[hi] = _rng_snapshot(ctxs[hi].rng)
        B = first(Bs)
        @debug "EnsembleBatched: $(join(ns, " + ")) replicas, one launch per \
            $(B.G > 0 ? "$(B.fuse) MCS" : "checkerboard phase")"
        sols = _batch_solve!(Bs, abort)
        for k in lo:hi
            abort[] && return Any[]     # another shard failed: `sols` can be incomplete
            sol = sols[k - lo + 1]
            outs[k] = _batch_output(prob, alg, ens, sol, ctxs[k], snaps[k], mode, abort, kw)
        end
        lo = hi + 1
    end
    return [x for x in outs]    # the outputs' own element type, as a `map` gives
end

# trajectory `ctx.sim_id`'s output, a requested rerun as a solo run from its random
# stream after its `init` (`snap`), or as a batch of one when it has observables (no more
# reruns when `abort` is set)
function _batch_output(prob, alg, ens, sol, ctx, snap, mode, abort, kw)
    out, rerun = _output(prob, sol, ctx)
    while rerun && !abort[]
        ctx = EnsembleContext(
            ctx.sim_id, ctx.repeat + 1, ctx.worker_id, ctx.sim_seed, snap, ctx.master_rng
        )
        base = prob.safetycopy ? deepcopy(prob.prob) : prob.prob
        q = prob.prob_func(base, ctx)
        tk = _trajectory_kwargs(mode, ctx.rng, ctx.sim_seed, ctx, kw)
        out, rerun = _output(prob, _batch_rerun(q, alg, ens; kw..., tk...), ctx)
    end
    return out
end
function _batch_rerun(q, alg, ens; kw...)
    isempty(ens.observe) && return solve(q, alg; kw...)
    B = _batch_build([q], alg; kw..., ens.observe, ens.every, ens.stop)
    return only(_batch_solve!(B))
end

# ---------------------------------------------------------------------------------------
# Solo runs at once on a device

"""
    _device_tasks(prob, alg::CheckerboardCPM) -> Int
    _device_tasks(blocks::Int) -> Int

The most trajectories, of `blocks` blocks each, that `EnsembleThreads()` runs at once on one
device: together at most `BATCH_PHASE_ITEMS_MAX` blocks, and at most `THREADS_TASKS_MAX`.
The blocks are those of the ensemble's own problem, before `prob_func`.
"""
function _device_tasks(prob, alg::CheckerboardCPM)
    p = prob.prob
    return p isa PottsProblem ? _device_tasks(_solo_blocks(p, alg)) : THREADS_TASKS_MAX
end
_device_tasks(blocks::Int) = clamp(BATCH_PHASE_ITEMS_MAX ÷ blocks, 1, THREADS_TASKS_MAX)

# the blocks of the run `init(p, alg)`, without the run (`CheckerboardCache`)
function _solo_blocks(p::PottsProblem, alg::CheckerboardCPM)
    lat = p.lattice
    min_read = _copy_step_reach(p, merge((; p.contact), p.relations))
    b, k, _ = _region_parts(
        p.f, relation(proposal_relation(_proposal(alg, p)), lat), length(lat.dims);
        alg.region, alg.parts, alg.switches, min_read
    )
    return nblocks(BlockLayout(lat.dims, b, k))
end

# `EnsembleThreads()`. On a device, SciMLBase's method would run as many trajectories at
# once as Julia has threads, all of them on the default device. It is used on the host, and
# for an algorithm without a device run (its `init` throws).
function _solve_part(
        prob, alg, ens::EnsembleThreads, II, pmap_batch_size, ensemble_rng_state,
        abort, threads::Int; kwargs...
    )
    if alg isa CheckerboardCPM && !Exec.ishost(get(kwargs, :backend, CPU()))
        return _solve_threads(
            prob, alg, II, pmap_batch_size, ensemble_rng_state, abort, threads; kwargs...
        )
    end
    return invoke(
        SciMLBase.solve_batch, Tuple{Any, Any, EnsembleThreads, Any, Any, Any},
        prob, alg, ens, II, pmap_batch_size, ensemble_rng_state; kwargs...
    )
end

# The trajectories `II` as solo runs on the current device, in at most `threads` tasks at
# once (and `_device_tasks`). Each task takes the next index, so runs of unequal length keep
# every task busy, and runs it as `EnsembleSerial()` does: its `rng_func`, `prob_func`,
# `init` and `output_func` share one task, so the task-local random stream is the
# trajectory's own. When `abort` is set, each task stops after its current run, and the
# outputs are incomplete.
function _solve_threads(
        prob, alg, II, pmap_batch_size, ensemble_rng_state, abort, threads::Int;
        backend, kwargs...
    )
    R = length(II)
    outs = Vector{Any}(undef, R)
    counter = Threads.Atomic{Int}(1)
    function work()
        while !abort[]
            k = Threads.atomic_add!(counter, 1)
            k <= R || break
            outs[k] = only(
                SciMLBase.solve_batch(
                    prob, alg, EnsembleSerial(), II[k:k], pmap_batch_size,
                    ensemble_rng_state; backend, kwargs...
                )
            )
        end
        return nothing
    end
    n = min(_device_tasks(prob, alg), threads, R)
    n <= 1 ? _settled(work, backend) : _run_tasks(fill(work, n), backend, abort)
    abort[] && return Any[]
    return [x for x in outs]    # the outputs' own element type, as a `map` gives
end

# ---------------------------------------------------------------------------------------
# Several devices (`solve(ens, alg; devices)`)

"""
    _Sharded(ens, devices)

The ensemble algorithm `ens` on several devices at once: each device runs a contiguous part
of the trajectories as `ens` runs them on one device. `solve` makes it from its keyword
`devices`, whose ids `_device_ids` checked.
"""
struct _Sharded{E <: SciMLBase.BasicEnsembleAlgorithm} <: SciMLBase.BasicEnsembleAlgorithm
    ens::E
    devices::Vector{Int}
end

# the device ids of the `solve` keyword `devices`, checked; `nothing`: the current device
_device_ids(::Nothing, backend) = nothing
function _device_ids(devices, backend)
    bad(msg) = throw(ArgumentError("`devices = $devices`: $msg"))
    name = Exec.backend_name(backend)
    Exec.ishost(backend) && bad("the $name backend has no devices to choose from; pass a \
        GPU backend, or leave `devices` out")
    devices isa Integer &&
        bad("give a collection of device ids, such as `[$devices]` or `1:$devices`")
    all(d -> d isa Integer && !(d isa Bool), devices) || bad("device ids are integers")
    ids = Int[d for d in devices]
    isempty(ids) && bad("give at least one device id")
    n = Int(KernelAbstractions.ndevices(backend))
    all(in(1:n), ids) || bad("the $name backend has the device ids 1:$n")
    allunique(ids) || bad("a device id is repeated")
    return ids
end

_sharded(ens, ::Nothing) = ens
function _sharded(ens::Union{EnsembleThreads, EnsembleBatched}, ids::Vector{Int})
    return _Sharded(ens, ids)
end
function _sharded(ens, ids::Vector{Int})
    throw(
        ArgumentError(
            "`devices` goes with `EnsembleThreads()` and `EnsembleBatched()`, not with \
                `$(nameof(typeof(ens)))`"
        )
    )
end

# Each device gets a part of `II`, a task, and an equal share of the Julia threads. The
# first failure stops the other shards: batches at their next launch, solo runs after the
# current trajectory.
function SciMLBase.solve_batch(
        prob::SciMLBase.AbstractEnsembleProblem, alg::AbstractCPMAlgorithm,
        s::_Sharded, II, pmap_batch_size, ensemble_rng_state; backend, kwargs...
    )
    n = length(II)
    D = min(length(s.devices), n)
    abort = Threads.Atomic{Bool}(false)
    threads = max(1, Threads.nthreads() ÷ D)
    fs = map(1:D) do j
        part = II[_even_part(n, D, j)]
        () -> _solve_part(
            prob, alg, s.ens, part, pmap_batch_size, ensemble_rng_state, abort, threads;
            backend, kwargs...
        )
    end
    parts = _run_tasks(fs, backend, abort, s.devices[1:D])
    # not `vcat`, which would convert outputs of different number types to one
    return [x for part in parts for x in part]
end
