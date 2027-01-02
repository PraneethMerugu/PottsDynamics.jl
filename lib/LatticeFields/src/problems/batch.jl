# R replicas of one explicit field group in one launch per kernel (batched ensembles).
#
# A batch is built from R solo runtimes (`GroupRuntime`), each bound to its replica's own
# arrays and parameters. Everything that decides a replica's values comes from its solo
# binding: the launches, the derived parameters, the masked values and the substep count.
# The batch only changes how they are launched. Work item (i, q) of an (n, count) grid runs
# the solo body of site i on replica r = order[q].
#
# The replica slice. The launch passes replica 1's arrays and one byte stride per array;
# replica r's array is replica 1's moved by (r - 1) strides, with the same type
# (`Exec.replica_array`), so the body is the solo body. A stride of 0 is an array that the
# replicas share. A dense `(sites..., R)` array has the stride of one replica's array, and
# an arena of records has the record size. The build checks every replica's array against
# this rule, bit for bit.
#
# The order. `order` lists the active replicas by decreasing substep count, so substep j is
# launched over the first replicas of the list only (those with more than j substeps). An
# inactive replica is not in the list: it costs no work item. The second half of `order`
# lists the replicas with an odd count, whose fields are copied back to slot 1.
#
# The gate. `ended[r] >= 0` in a device vector stops replica r on the device at once, before
# the host knows it (a stop rule evaluated in a kernel). Its work items then do nothing.
#
# On the host the batch steps the solo runtimes, spread over the threads by replica.

"""
    BatchRefusal(msg)

The exception of [`group_batch`](@ref) for runtimes that cannot step as one batch. `msg`
names the reason.

# Fields
- `msg::String`: the reason.
"""
struct BatchRefusal <: Exception
    msg::String
end
function Base.showerror(io::IO, e::BatchRefusal)
    return print(io, "the field groups do not batch: ", e.msg)
end

# ---------------------------------------------------------------------------------------
# The launches

# values that change between launches: written on the host, copied when they changed
struct _Upload{T, V <: AbstractVector{T}}
    host::Vector{T}
    dev::V
end

# a replica's parameters derived at each launch (`TimedDerived`)
struct _Derive{F, PR, C}
    f::F
    Praw::Vector{PR}
    c::C
end

# One launch of a batch: the launches `Exec.Launch(body, (S, P, G))` of R replicas.
# `S` holds replica 1's arrays; `P`, `vals` and `rt` hold one value for all replicas, or a
# device vector with one per replica, or an `_Upload` (`rt = nothing`: the `(t, dt)` of the
# launch, the same for all replicas)
struct ReplicaLaunch{K, B, SA <: Tuple, ST <: Tuple, P, G, RT, VA, D, N}
    kernel::K
    body::B
    S::SA
    strides::ST
    P::P
    G::G
    rt::RT
    vals::VA                            # a fused clamp's masked values (`_MaskClamp`)
    derive::D
    n::Int
    dims::N                             # the space of a Cartesian body, or nothing
end

# What a launch of the batch covers: `count` replicas of `order` from `lo + 1`, at substep
# `j` of the window that starts at `t` with clock step `k`. `settled`: both slots of the
# fields already agree outside the domain (`_OutsideSkip`)
struct _Substep{O, E}
    backend::Any
    order::O
    ended::E
    horder::Vector{Int32}
    hs::Vector{Float64}
    lo::Int
    count::Int
    t::Float64
    j::Int
    k::Int
    settled::Bool
end
_Substep(args::Vararg{Any, 10}) = _Substep(args..., false)
_first(w::_Substep) = Int(w.horder[w.lo + 1])

function (l::ReplicaLaunch)(w::_Substep)
    h = w.hs[_first(w)]
    P = _launch_parameters(l.P, l.derive, w)
    rt = _launch_times(l.rt, w)
    n = l.n
    l.kernel(
        _replica_item!,
        (
            _settle(l.body, w.settled), l.S, l.strides, P,
            _with_time(l.G, w.t + w.j * h, h), rt, l.vals,
            w.order, w.ended, w.lo, l.dims,
        ), n; ndrange = (n, w.count), workgroupsize = (min(n, Exec.BATCH_GROUP), 1)
    )
    return nothing
end
_with_time(G::Geom, t, h) = typeof(G)(G.n, G.dims, (t, h))
_with_time(G, t, h) = G

_launch_parameters(P, ::Nothing, w) = P
# every replica has the same raw parameters: derived once
function _launch_parameters(P::Tuple, d::_Derive, w)
    return d.f(d.Praw[1], d.c, w.t + w.j * w.hs[_first(w)], w.k)
end
function _launch_parameters(P::_Upload, d::_Derive, w)
    changed = false
    for q in 1:(w.count)
        r = Int(w.horder[w.lo + q])
        x = d.f(d.Praw[r], d.c, w.t + w.j * w.hs[r], w.k)
        changed |= x !== P.host[r]
        P.host[r] = x
    end
    changed && _upload!(w.backend, P)
    return P.dev
end
_launch_times(rt, w) = rt
function _launch_times(rt::_Upload{T}, w) where {T}
    changed = false
    for q in 1:(w.count)
        r = Int(w.horder[w.lo + q])
        x = convert(T, (w.t + w.j * w.hs[r], w.hs[r]))
        changed |= x !== rt.host[r]
        rt.host[r] = x
    end
    changed && _upload!(w.backend, rt)
    return rt.dev
end
_upload!(backend, u::_Upload) = _batch_copy!(backend, u.dev, u.host)
# A copy to a device is queued after the launches made before it. Host memory (a device
# kernel on the CPU, tests only) is written at once, so the launches are awaited first.
function _batch_copy!(backend, dst, src)
    Exec.ishost(backend) && KA.synchronize(backend)
    copyto!(dst, src)
    return nothing
end

# The body of a batched launch: site `i` of replica `r = order[lo + q]`.
# bounds: q ≤ count, and lo + count ≤ length(order); r ≤ R, the length of every
# per-replica vector
@inline function _replica_item!(
        i, q, body::B, S, strides, P, G, rt, vals, order, ended, lo, dims
    ) where {B}
    r = Int(@inbounds order[lo + q])
    if @inbounds(ended[r]) < 0
        f = _replica_body(body, vals, r)
        f(
            _replica_site(i, dims), _replica_arrays(S, strides, r), _replica_value(P, r),
            _replica_geometry(G, rt, r)
        )
    end
    return nothing
end
@inline _replica_value(x, r) = x
@inline _replica_value(x::AbstractVector, r) = @inbounds x[r]          # r ≤ R = length(x)
@inline _replica_body(body, ::Nothing, r) = body
@inline function _replica_body(body::_MaskClamp, vals::Union{Tuple, AbstractVector}, r)
    return _MaskClamp(body.body, _replica_value(vals, r))
end
@inline _replica_geometry(G, ::Nothing, r) = G
@inline function _replica_geometry(G::Geom, rt::AbstractVector, r)
    return typeof(G)(G.n, G.dims, _replica_value(rt, r))
end
@inline _replica_arrays(S::Tuple, strides::Tuple, r) =
    map((as, ss) -> _replica_lane(as, ss, r), S, strides)
# (a lane can hold more than 32 arrays, where Base's `map` of a tuple allocates)
@inline function _replica_lane(as::NTuple{J, Any}, ss::NTuple{J, Any}, r) where {J}
    return ntuple(j -> _replica_entry(as[j], ss[j], r), Val(J))
end
@inline _replica_entry(a, s::Int, r) = Exec.replica_array(a, (r - 1) * s)
# (a fused clamp's lane holds pairs: the field and its mask)
@inline _replica_entry(as::Tuple, ss::Tuple, r) =
    map((a, s) -> Exec.replica_array(a, (r - 1) * s), as, ss)
# the site of a work item: linear, or the Cartesian index of a Cartesian body. The division
# is in the type of `dims`, the kernel's site index type (`Int32` where the sites fit it)
@inline _replica_site(i, ::Nothing) = i
@inline _replica_site(i, ::NTuple{1, I}) where {I <: Union{Int32, Int64}} = (Int(i),)
@inline function _replica_site(i, d::NTuple{2, I}) where {I <: Union{Int32, Int64}}
    b, a = divrem((i - 1) % I, d[1])
    return (Int(a) + 1, Int(b) + 1)
end
@inline function _replica_site(i, d::NTuple{3, I}) where {I <: Union{Int32, Int64}}
    t, a = divrem((i - 1) % I, d[1])
    c, b = divrem(t, d[2])
    return (Int(a) + 1, Int(b) + 1, Int(c) + 1)
end

# the clamps and the slot copies of a runtime as bodies of the launch form
_clamp_item!(i, S, P, G) = _clamp_body!(i, S[1][1], S[2][1], P, G)
_clamp_field_item!(i, S, P, G) = _clamp_field_body!(i, S[1][1], S[2][1], P, S[3][1], G)
_copy_item!(i, S, P, G) = _copy_body!(i, S[1][1], S[2][1])

function compile!(l::ReplicaLaunch, w::_Substep)
    P = l.P isa _Upload ? l.P.dev : l.P
    rt = l.rt isa _Upload ? l.rt.dev : l.rt
    l.kernel(
        _replica_item!,
        (
            l.body, l.S, l.strides, P, l.G, rt, l.vals, w.order, w.ended, w.lo, l.dims,
        ), 0;
        ndrange = (1, 1), workgroupsize = (1, 1)
    )
    return nothing
end

# ---------------------------------------------------------------------------------------
# The batch

# the launches of a batch on a device, and the arrays that only they hold
struct _DeviceBatch{M, C, S1, S2, CP, AX, O}
    masks::M
    clamps::C
    odd::S1                             # the step from slot 1 (substeps 1, 3, …)
    even::S2                            # the step from slot 2
    copies::CP
    aux::AX                             # the aux kernels alone (`eval_aux!`)
    order::O
    ended::O                            # all -1: no replica ended on the device
    hold::Vector{Any}
end

"""
    GroupBatch

R replicas of one explicit field group that step together. Made by [`group_batch`](@ref),
stepped by [`advance_batch!`](@ref).

# Fields
- `rts`: the replicas' solo runtimes.
- `backend`: the backend.
- `active::Vector{Bool}`: the replicas that step ([`set_active!`](@ref)).
- `ns::Vector{Int}`, `hs::Vector{Float64}`: each replica's substep count and substep length.
- `window::Float64`: the window.
- other fields: the order of the replicas in a launch, and the batched launches.
"""
mutable struct GroupBatch{RT, D}
    const rts::Vector{RT}
    const backend::Any
    const active::Vector{Bool}
    const ns::Vector{Int}
    const hs::Vector{Float64}
    const window::Float64
    const sites::Int                    # of one replica
    const order::Vector{Int32}          # 2R: the active replicas, then those to copy back
    nactive::Int
    nodd::Int
    const dev::D                        # nothing on the host
end

# what a build shares: the kernel, the arena's record size and the arrays resolved so far
struct _BatchBuild{K}
    backend::Any
    kernel::K
    R::Int
    record::Int
    scratch::Base.IdSet{Any}
    tables::Base.IdSet{Any}
    arrays::IdDict{Any, Tuple{Any, Int}}
    hold::Vector{Any}
end

"""
    group_batch(rts; record = 0, scratch = Int[], device = nothing)
        -> GroupBatch

The batch of the bound runtimes `rts`, one per replica, of one explicit field group
(`ExplicitEuler`, `ExplicitMap`, or aux fields only). Each [`advance_batch!`](@ref) gives
every active replica the values that [`advance!`](@ref) of its own runtime gives.

The runtimes may differ in their parameters, their table values and their substep counts.
They have one program, algorithm, value type and window, and `ends_in = :slot1`. On a device
the arrays of replica `r` must lie at a fixed distance from replica 1's: in one
`(sites..., R)` array ([`batch_stores`](@ref)), or in an arena of `record` bytes per
replica. The batch reads the parameters when it is built: after a parameter write
([`rebind!`](@ref)), build it again.

# Arguments
- `rts::AbstractVector`: the runtimes ([`bind_group`](@ref)).

# Keywords
- `record::Integer = 0`: the bytes between the arrays of two consecutive replicas in an
  arena (0: no arena).
- `scratch = Int[]`: the program's field ids that no one reads outside a window (a face
  value, a varying masked value). They may lie anywhere: the batch gives them its own
  arrays.
- `device = nothing`: whether to use the batched kernels. By default a device does, and on
  the host the solo runtimes step on the host threads.

# Returns
- The [`GroupBatch`](@ref), all replicas active. A batch that cannot be made throws a
  [`BatchRefusal`](@ref) that names the reason.

See also [`set_active!`](@ref), [`bind_batch`](@ref).
"""
function group_batch(
        rts::AbstractVector; record::Integer = 0, scratch = Int[],
        device::Union{Nothing, Bool} = nothing
    )
    isempty(rts) && throw(ArgumentError("a batch needs at least one runtime"))
    rt1 = first(rts)
    for (r, rt) in enumerate(rts)
        why = _batch_refusal(rt, rt1)
        why === nothing || throw(BatchRefusal(string("replica ", r, ": ", why)))
    end
    R = length(rts)
    ns = Int[rt.n for rt in rts]
    hs = Float64[n == 0 ? rt1.dt : rt1.dt / n for n in ns]
    on_device = something(device, !Exec.ishost(rt1.backend))
    dev = on_device ? _device_batch(rts, ns, hs, Int(record), scratch) : nothing
    b = GroupBatch(
        collect(typeof(rt1), rts), rt1.backend, fill(true, R), ns, hs, rt1.dt,
        nsites(rt1.program, 0), zeros(Int32, 2R), 0, 0, dev
    )
    set_active!(b, b.active)
    return b
end

# the reason runtime `rt` cannot join a batch of `rt1`, or nothing
function _batch_refusal(rt::GroupRuntime, rt1::GroupRuntime)
    rt.cache === nothing ||
        return "its algorithm is implicit (only `ExplicitEuler` and `ExplicitMap` batch)"
    rt.recount === nothing ||
        return "its stability bound reads the time, so its substep count can change"
    rt.ends_in === :slot1 || return "its fields do not end in slot 1 (`ends_in = :slot1`)"
    all(f -> rt.store.cur[f] == 1, rt.swaps) || return "its fields are not in slot 1"
    typeof(rt) === typeof(rt1) ||
        return "its types differ from the first replica's"
    _same_plan(rt.step, rt1.step) && _same_plan(rt.init, rt1.init) ||
        return "its program differs from the first replica's"
    rt.dt == rt1.dt || return "its window differs from the first replica's"
    rt.backend == rt1.backend || return "its backend differs from the first replica's"
    (rt.n == 0) == (rt1.n == 0) || return "it takes no substep and the first replica does"
    return nothing
end

# whether two plans make the same launches (the plans of a copied problem are other objects)
function _same_plan(a::StepPlan, b::StepPlan)
    a === b && return true
    a.swaps == b.swaps && length(a.launches) == length(b.launches) || return false
    return all(
        ((x, y),) -> x.kernel.hash == y.kernel.hash && x.bind == y.bind &&
            x.ndrange == y.ndrange && x.kernel.timed == y.kernel.timed,
        zip(a.launches, b.launches)
    )
end

"""
    set_active!(b::GroupBatch, active) -> b

Choose the replicas that step: replica `r` steps when `active[r]`. An inactive replica keeps
its fields and costs no work item. Host work and one small copy to a device; call it when
the set changes, not per window.

# Arguments
- `b::GroupBatch`: the batch.
- `active`: one `Bool` per replica.

# Returns
- `b`.
"""
function set_active!(b::GroupBatch, active::AbstractVector{Bool})
    R = length(b.rts)
    length(active) == R ||
        throw(DimensionMismatch("$(length(active)) flags for $R replicas"))
    b.active === active || copyto!(b.active, active)
    order, ns = b.order, b.ns
    c = 0
    for r in 1:R
        b.active[r] || continue
        order[c += 1] = r
    end
    sort!(view(order, 1:c); by = r -> ns[r], rev = true)
    m = 0
    for q in 1:c
        isodd(ns[order[q]]) && (order[R + (m += 1)] = order[q])
    end
    b.nactive, b.nodd = c, m
    b.dev === nothing || _batch_copy!(b.backend, b.dev.order, order)
    return b
end

"""
    advance_batch!(b::GroupBatch, clock, ended = nothing, before = nothing) -> Int

One window of every active replica, as [`advance!`](@ref)`(rt, clock)` steps each: the masks
and the clamps at the window's start, each replica's substeps, and the copy back to slot 1
after an odd count. On a device each kernel is one launch for all replicas, and nothing
synchronizes. A replica with fewer substeps leaves the later launches.

# Arguments
- `b::GroupBatch`: the batch.
- `clock::Tuple{Real, Integer}`: `(t0, k)`, the window's start time and the clock's step
  index.
- `ended = nothing`: a vector of `Int32` on the backend, one per replica. An active replica
  `r` with `ended[r] >= 0` does nothing: a kernel can end a replica before the host calls
  [`set_active!`](@ref).
- `before = nothing`: a function `before(slot, t)` called before each substep, as in
  [`advance!`](@ref), for all replicas together. It needs the batched kernels and one
  substep count for all replicas ([`takes_hook`](@ref)).

# Returns
- The number of device launches (0 on the host), without those of `before`.
"""
function advance_batch!(
        b::GroupBatch, clock::Tuple{Real, Integer}, ended = nothing, before::F = nothing
    ) where {F}
    t, k = Float64(clock[1]), Int(clock[2])
    b.nactive == 0 && return 0
    return _advance_batch!(b, b.dev, t, k, ended, before)
end
"""
    eval_aux!(b::GroupBatch, clock, ended = nothing) -> Int

[`eval_aux!`](@ref) of every active replica's runtime, in the batched kernels. `clock` and
`ended` are those of [`advance_batch!`](@ref), at the time of the evaluation. Returns the
number of device launches. A batch on the host without batched kernels throws an
`ArgumentError`.
"""
function eval_aux!(b::GroupBatch, clock::Tuple{Real, Integer}, ended = nothing)
    d = b.dev
    d === nothing && throw(ArgumentError("`eval_aux!` of a batch needs batched kernels"))
    b.nactive == 0 && return 0
    stops = ended === nothing ? d.ended : ended
    t, k = Float64(clock[1]), Int(clock[2])
    d.aux(_Substep(b.backend, d.order, stops, b.order, b.hs, 0, b.nactive, t, 0, k))
    return length(d.aux.launches)
end
"""
    takes_hook(b::GroupBatch) -> Bool

Whether [`advance_batch!`](@ref) of `b` takes a function `before`: the batch has batched
kernels, and its replicas have one substep count, so that every replica is at the same time
and in the same slot before each substep.
"""
takes_hook(b::GroupBatch) = b.dev !== nothing && allequal(b.ns)

function _advance_batch!(b::GroupBatch, ::Nothing, t::Float64, k::Int, ended, ::Nothing)
    Exec.host_replicas!(_advance_replica!, b.nactive, b.sites, (b, t, k, ended))
    return 0
end
function _advance_replica!(q, b::GroupBatch, t, k, ended)
    r = b.order[q]
    (ended === nothing || ended[r] < 0) && advance!(b.rts[r], (t, k))
    return nothing
end
function _advance_batch!(
        b::GroupBatch, d::_DeviceBatch, t::Float64, k::Int, stops, before::F
    ) where {F}
    ended = stops === nothing ? d.ended : stops
    c, order, ns = b.nactive, b.order, b.ns
    if b.window > 0
        # the windows of the status texts and of the bounds check, as `advance!` counts them
        for q in 1:c
            tot = b.rts[order[q]].totals
            tot.windows += 1
            tot.windows == 1 && (tot.t1 = t)
        end
    end
    launches = length(d.masks.launches) + length(d.clamps.launches)
    w0 = _Substep(b.backend, d.order, ended, order, b.hs, 0, c, t, 0, k)
    d.masks(w0)
    d.clamps(w0)
    nmax = ns[order[1]]
    # (no state: the aux kernels once)
    nmax == 0 && (
        before === nothing || before(1, t);
        d.odd(w0);
        launches += length(d.odd.launches)
    )
    for j in 0:(nmax - 1)
        while ns[order[c]] <= j
            c -= 1                      # order[1] has nmax > j substeps, so c ≥ 1
        end
        # (`before` may write the domain, so with it every substep writes the sites outside)
        settled = j > 0 && before === nothing
        w = _Substep(b.backend, d.order, ended, order, b.hs, 0, c, t, j, k, settled)
        before === nothing || before(iseven(j) ? 1 : 2, t + j * b.hs[order[1]])
        iseven(j) ? d.odd(w) : d.even(w)
        launches += length(d.odd.launches)
    end
    if b.nodd > 0
        R = length(b.rts)
        d.copies(_Substep(b.backend, d.order, ended, order, b.hs, R, b.nodd, t, 0, k))
        launches += length(d.copies.launches)
    end
    return launches
end

"""
    compile!(backend, b::GroupBatch)

Compile the batched kernels of `b` before the first window (`Exec.compile_all!`). Nothing
for a batch on the host.
"""
function compile!(backend, b::GroupBatch)
    d = b.dev
    d === nothing && return nothing
    w = _Substep(backend, d.order, d.ended, b.order, b.hs, 0, 1, 0.0, 0, 0)
    ls = Any[
        d.masks.launches..., d.clamps.launches..., d.odd.launches..., d.even.launches...,
        d.copies.launches..., d.aux.launches...,
    ]
    # (a launch of both parities has one kernel)
    unique!(typeof, ls)
    jobs = Any[() -> compile!(l, w) for l in ls]
    if Exec.ishost(backend)
        foreach(f -> f(), jobs)
        KA.synchronize(backend)
    else
        Exec.compile_all!(backend, jobs)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# The build

function _device_batch(rts, ns, hs, record::Int, scratch)
    rt1 = first(rts)
    backend, R = rt1.backend, length(rts)
    Exec.ishost(backend) || Exec.supports_replicas(backend) || throw(
        BatchRefusal("the $(Exec.backend_name(backend)) backend has no batched kernels")
    )
    st = rt1.store
    bb = _BatchBuild(
        backend, Exec._batched_kernel!(backend), R, record,
        Base.IdSet{Any}(a for f in scratch for a in st.bufs[f]),
        Base.IdSet{Any}(st.tables), IdDict{Any, Tuple{Any, Int}}(), Any[]
    )
    same_n = all(==(ns[1]), ns)
    timed(l) = l.kernel.timed || _reads_time_slot(l.kernel.kernel)
    stage(ls, plan) = _batch_stage(
        bb, ls, same_n ? nothing : hs, !same_n && any(timed, plan.launches)
    )
    masks = rt1.masks === nothing ? _stage(()) :
        stage([rt.masks[1].launches for rt in rts], rt1.init)
    clamps = _stage(
        Tuple(
            _batch_clamp(bb, [_clamp_launch(rt, i) for rt in rts])
                for i in eachindex(rt1.stepclamps)
        )
    )
    odd = stage([rt.steps[1].launches for rt in rts], rt1.step)
    even = stage([rt.steps[2].launches for rt in rts], rt1.step)
    copies = _stage(
        Tuple(
            _batch_plain(
                bb, _copy_item!, [_lanes(rt.copies[i]...) for rt in rts],
                [() for _ in rts], 0, length(rt1.copies[i][2])
            )
                for i in eachindex(rt1.copies)
        )
    )
    aux = rt1.aux === nothing ? _stage(()) :
        stage([rt.aux.launches for rt in rts], rt1.auxplan)
    order = _device_vector(bb, zeros(Int32, 2R))
    ended = _device_vector(bb, fill(Int32(-1), R))
    for s in (masks, clamps, odd, even, copies, aux), l in s.launches
        _check_argument_bytes(bb, l, order)
    end
    return _DeviceBatch(masks, clamps, odd, even, copies, aux, order, ended, bb.hold)
end
_stage(ls::Tuple) = BoundStep(ls, each(length(ls)))
_reads_time_slot(k) = any(n -> n.op == RUNTIME && n.imm == RT_T, k.nodes)
_lanes(as...) = map(a -> (a,), as)

function _batch_stage(bb, lss, hs, times::Bool)
    ls1 = first(lss)
    all(ls -> typeof(ls) === typeof(ls1), lss) ||
        throw(BatchRefusal("the replicas' launches have different types"))
    one(i) = _batch_launch(bb, [ls[i] for ls in lss], hs, times)
    return _stage(Tuple(one(i) for i in eachindex(ls1)))
end

# the batched launch of the solo launches `ls` (`Timed` or `TimedDerived`), one per replica
function _batch_launch(bb, ls::Vector, hs, times::Bool)
    x = first(ls)
    body, (_, _, G), nd = x.launch.params
    args(l) = l.launch.params[2]
    S, strides = _batch_arrays(bb, [args(l)[1] for l in ls])
    derive = x isa TimedDerived ? _Derive(x.derive, [l.Praw for l in ls], x.c) : nothing
    P = if derive === nothing
        _batch_values(bb, [args(l)[2] for l in ls])
    elseif all(p -> p === derive.Praw[1], derive.Praw) && !(times)
        args(x)[2]
    else
        _batch_upload(bb, [args(l)[2] for l in ls])
    end
    T = typeof(G.rt)
    rt = if hs === nothing
        nothing
    elseif times
        _batch_upload(bb, T[convert(T, (0.0, h)) for h in hs])
    else
        _device_vector(bb, T[convert(T, (0.0, h)) for h in hs])
    end
    vals = body isa _MaskClamp ?
        _batch_values(bb, [l.launch.params[1].vals for l in ls]) : nothing
    dims = nd isa Tuple ? map(typeof(G.n), nd) : nothing
    _check_batch_launch(bb.backend, prod(nd))
    return ReplicaLaunch(
        bb.kernel, body, S, strides, P, G, rt, vals, derive, Int(prod(nd)), dims
    )
end

# a batch launches the sites of a Cartesian body along one axis, so it can pass a limit that
# the solo launch does not reach
function _check_batch_launch(backend, n)
    limit = Exec.launch_limit(backend)
    (limit === nothing || n <= limit) || throw(
        BatchRefusal(
            "the $(Exec.backend_name(backend)) backend launches at most $limit work items \
                on one axis, and a replica has $n sites"
        )
    )
    return nothing
end

# the clamp `i` of runtime `rt` as `(arrays, value)`
function _clamp_launch(rt::GroupRuntime, i)
    bufs, _, m, c, vf = rt.stepclamps[i]
    u = bufs[1]
    v = convert(eltype(u), c.param == 0 ? c.value : c.value * rt.p[c.param])
    return (vf === nothing ? _lanes(u, m) : _lanes(u, m, vf), v)
end
function _batch_clamp(bb, cs)
    S = first(cs)[1]
    f = length(S) == 2 ? _clamp_item! : _clamp_field_item!
    return _batch_plain(
        bb, f, [c[1] for c in cs], [c[2] for c in cs], length(S[2][1]), length(S[1][1])
    )
end
# a launch of a body with no time: values `vs`, the last argument `G`, `n` work items
function _batch_plain(bb, body, Ss, vs, G, n)
    S, strides = _batch_arrays(bb, Ss)
    return ReplicaLaunch(
        bb.kernel, body, S, strides, _batch_values(bb, vs), G, nothing, nothing, nothing,
        Int(n), nothing
    )
end

# one value when the replicas have the same (bit for bit), else a device vector
function _batch_values(bb, vs::Vector{T}) where {T}
    v1 = first(vs)
    all(v -> v === v1, vs) && return v1
    isbitstype(T) || throw(BatchRefusal("the replicas' parameters are not plain data"))
    return _device_vector(bb, vs)
end
function _batch_upload(bb, vs::Vector{T}) where {T}
    isbitstype(T) || throw(BatchRefusal("the replicas' parameters are not plain data"))
    return _Upload(copy(vs), _device_vector(bb, vs))
end
function _device_vector(bb, vs::Vector{T}) where {T}
    a = KA.allocate(bb.backend, T, length(vs))
    copyto!(a, vs)
    push!(bb.hold, a)
    return a
end

# replica 1's arrays and the byte strides of the lanes `Ss[r][l][j]`
function _batch_arrays(bb, Ss::Vector)
    S1 = first(Ss)
    found = map(eachindex(S1)) do l
        [_batch_array(bb, Any[S[l][j] for S in Ss]) for j in eachindex(S1[l])]
    end
    return Tuple(Tuple(x[1] for x in f) for f in found),
        Tuple(Tuple(x[2] for x in f) for f in found)
end
function _batch_array(bb::_BatchBuild, as::Vector)
    a = first(as)
    if a isa Tuple                      # a fused clamp's pair
        xs = [_batch_array(bb, Any[b[i] for b in as]) for i in eachindex(a)]
        return Tuple(x[1] for x in xs), Tuple(x[2] for x in xs)
    end
    x = get(bb.arrays, a, nothing)
    x === nothing || return x
    x = _find_array(bb, as)
    bb.arrays[a] = x
    return x
end
function _find_array(bb::_BatchBuild, as::Vector)
    a = first(as)
    n, E = length(a), eltype(a)
    all(b -> typeof(b) === typeof(a) && length(b) == n, as) ||
        throw(BatchRefusal("an array has another size or type than the first replica's"))
    all(b -> b === a, as) && return (a, 0)
    dense = n * sizeof(E)                # a number: its stride in an array is its size
    conv(b) = KA.argconvert(bb.kernel, b)
    c1 = conv(a)
    at(r, s) = Exec.replica_array(c1, (r - 1) * s) === conv(as[r])
    for s in (bb.record, dense)
        s > 0 && all(r -> at(r, s), eachindex(as)) && return (a, s)
    end
    table = a in bb.tables
    if table
        hosts = map(Array, as)
        all(h -> isequal(h, hosts[1]), hosts) && return (a, 0)
    elseif !(a in bb.scratch)
        throw(
            BatchRefusal(
                "the replicas' arrays are not at a fixed distance from one another"
            )
        )
    end
    # tables with other values, and scratch: arrays of the batch
    d = KA.allocate(bb.backend, E, n * bb.R)
    table ? copyto!(d, reduce(vcat, hosts)) : fill!(d, zero(E))
    push!(bb.hold, d)
    return (_first_part(d, n), dense)
end
_first_part(d::AbstractVector, n) = view(d, 1:n)
# (a device kernel on the CPU: an `Array`, as the solo runtime's; the batch holds `d`)
_first_part(d::Vector, n) = unsafe_wrap(Array, pointer(d), n)

function _check_argument_bytes(bb, l::ReplicaLaunch, order)
    budget = Exec.kernel_argument_bytes(bb.backend)
    budget === nothing && return nothing
    P = l.P isa _Upload ? l.P.dev : l.P
    rt = l.rt isa _Upload ? l.rt.dev : l.rt
    args = (
        _replica_item!,
        (l.body, l.S, l.strides, P, l.G, rt, l.vals, order, order, 0, l.dims), l.n,
    )
    bytes = Exec.batched_argument_bytes(l.kernel, l.n, bb.R, args)
    bytes <= budget || throw(
        BatchRefusal("a kernel's arguments take $bytes bytes (at most $budget)")
    )
    return nothing
end

# ---------------------------------------------------------------------------------------
# Batches without a front end

"""
    batch_stores(backend, p::Program, R; E = nothing, tables = nothing)
        -> (arrays, stores)

Zero-filled arrays for `R` replicas of every field of `p`, and one [`FieldStore`](@ref) per
replica over them. `arrays[f][slot]` has the size `(dims..., R)`, or `(dims..., ncomp, R)`
for a field with components. Replica `r`'s store holds views of its slice: no copy.

# Arguments
- `backend`: a KernelAbstractions backend.
- `p::Program`: the program ([`group_program`](@ref)).
- `R::Integer`: the number of replicas.

# Keywords
- `E = nothing`: the element type of the state, as for [`FieldStore`](@ref).
- `tables = nothing`: the table arrays, one per table of `p`, shared by the replicas. The
  default is an empty slot per table.

# Returns
- `(arrays, stores)`.

See also [`bind_batch`](@ref).
"""
function batch_stores(backend, p::Program, R::Integer; E = nothing, tables = nothing)
    arrays = map(p.fields) do f
        nc = ncomp(f)
        dims = (leveldims(p, f.levels[1])..., (nc == 1 ? () : (nc,))..., Int(R))
        T = _eltype(f.storage, E, f.fixed)
        Any[fill!(KA.allocate(backend, T, dims), zero(T)) for _ in 1:(f.buffers)]
    end
    tabs = if tables === nothing
        Any[_zeros(backend, _tabletype(t.storage, E, nothing), 1) for t in p.tables]
    else
        Any[tables...]
    end
    stores = map(1:Int(R)) do r
        bufs = map(arrays) do bs
            n = length(bs[1]) ÷ Int(R)
            Any[view(vec(a), ((r - 1) * n + 1):(r * n)) for a in bs]
        end
        FieldStore(backend, bufs, ones(Int, length(p.fields)), copy(tabs))
    end
    return arrays, stores
end

"""
    bind_batch(g::FieldGroup, alg, stores, ps; n, kwargs...) -> GroupBatch

Bind group `g` to each replica's store at its parameters ([`bind_group`](@ref) with
`ends_in = :slot1`), and make the batch ([`group_batch`](@ref)).

# Arguments
- `g::FieldGroup`: the group.
- `alg`: an explicit algorithm.
- `stores`: one [`FieldStore`](@ref) per replica ([`batch_stores`](@ref)).
- `ps`: one parameter collection per replica.

# Keywords
- `n`: the substep count: one integer, or one per replica.
- `kwargs...`: the keywords of [`bind_group`](@ref) (`dt`, `c`, `backend`, `options`, `V`).

# Returns
- The [`GroupBatch`](@ref).
"""
function bind_batch(g::FieldGroup, alg, stores, ps; n, kwargs...)
    length(stores) == length(ps) ||
        throw(DimensionMismatch("$(length(ps)) parameter sets, $(length(stores)) stores"))
    count(r) = n isa Integer ? n : n[r]
    return group_batch(
        [
            bind_group(g, alg, st, p; n = count(r), ends_in = :slot1, kwargs...)
                for (r, (st, p)) in enumerate(zip(stores, ps))
        ]
    )
end
