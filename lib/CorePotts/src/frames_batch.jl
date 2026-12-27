# Frames written by the trajectories of a batch (`EnsembleBatched`, ensembles.jl).
#
# Each trajectory keeps its own `FrameWritingCallback` and writer, as in a solo run, but the
# batch drives them: one pair of host buffers (slabs), one writer task and one event per
# frame time for all of them, on the batch's own device queue. The callbacks are taken out
# of the integrators (`_batch_callback!`), so the MCS loop of a batch runs none.
#
# A slab holds one slot per trajectory that writes. In the arena, the state arrays of a
# record come before the sweep's and the lifecycle's scratch, so what a frame needs is one
# range of bytes of each record (`span`). When the record is at most `SLAB_RECORD_RATIO`
# times that range, a slot is as long as a record, and one copy takes the ranges of all
# neighboring trajectories with the scratch between them (Graner-Glazier, fields: a ratio of
# 1.0 to 1.1). Otherwise a slot holds the range alone, with one copy per trajectory (the
# lifecycle models: 2.3 to 3.5, or a few leaves of `save_idxs`), which keeps the slabs as
# small as the frames. A copy per state array would be 3.7 to 11 times as slow as one per
# range (gfx1151, 16 and 64 trajectories). Either way the writers get
# states of plain `Array`s that lie in the slab.

"""The largest ratio of the arena's record to a trajectory's frame at which a batch copies
whole records."""
const SLAB_RECORD_RATIO = 2

# ---------------------------------------------------------------------------------------
# The callbacks of a batch's trajectories

# `init`'s callback: a batch keeps it in the record for its own use
_batch_callback!(::Nothing, callback) = callback
_batch_callback!(a::_ArenaAlloc, callback) = (a.callback = callback; nothing)

# the frame writings of a `callback` keyword, or `nothing` when it holds another callback
function _frame_writings(callback)
    fws = Any[]
    for cb in _callbacks(callback)
        cb isa DiscreteCallback && cb.affect! isa _FrameWriting || return nothing
        push!(fws, cb.affect!)
    end
    return fws
end

# the reason a `callback` prevents a batch, or `nothing`
function _batch_callback_refusal(callback)
    fws = _frame_writings(callback)
    fws === nothing && return "a `callback` runs on the host after every MCS of each \
        trajectory (a batch takes a `FrameWritingCallback` only)"
    all(fw -> fw.region === nothing, fws) || return "a batch writes whole arrays, and a \
        `FrameWritingCallback` has a `region`"
    return nothing
end

# One trajectory's frames: its writing `fw`, its replica, its slot in a slab, and its frame
# times, copied from `fw` when the run starts
mutable struct _BatchFrameEntry
    const fw::Any               # a `_FrameWriting`
    const r::Int
    const slot::Int
    times::Vector{Int}
    everystep::Bool
    last::Int                   # the MCS of the last frame sent
end

# The frames of a batch: `rs[j]` is the replica of slot j, and `session` a `_FrameSession`
# of slabs while the batch writes. The batch's own type holds this one (`nothing` when no
# trajectory writes), so a batch without frames runs the code it ran before.
mutable struct _BatchFrames{I, A}
    const owner::UInt           # 0: no integrator's `objectid` (`_start_frames!` reads it)
    const integs::Vector{I}
    const arena::A
    const S::Int
    const entries::Vector{_BatchFrameEntry}
    const rs::Vector{Int}
    lo::Int                     # the range of a record that the frames need, in bytes
    span::Int
    stride::Int                 # the length of a slot
    session::Any
end

# `callbacks[r]` is trajectory r's `callback` keyword
_batch_frames(::Nothing, integs, arena, S) = nothing
function _batch_frames(callbacks::Vector, integs, arena, S)
    entries, rs = _BatchFrameEntry[], Int[]
    for (r, callback) in enumerate(callbacks)
        why = _batch_callback_refusal(callback)
        why === nothing || throw(_BatchIneligible(why))
        fws = _frame_writings(callback)
        isempty(fws) && continue
        push!(rs, r)
        for fw in fws
            push!(entries, _BatchFrameEntry(fw, r, length(rs), Int[], false, typemin(Int)))
        end
    end
    isempty(entries) && return nothing
    return _BatchFrames(UInt(0), integs, arena, S, entries, rs, 0, 0, 0, nothing)
end

# the bytes of a slot, for a frame that needs `span` bytes of a record of `S`
_slab_stride(S::Int, span::Int) = S <= SLAB_RECORD_RATIO * span ? S : cld(span, 256) * 256

_leaf_bytes(a::AbstractArray) = length(a) * _esize(eltype(a))

# ---------------------------------------------------------------------------------------
# The slabs

# One host buffer of a batch: its bytes, the frame of each entry (a state of `Array`s in
# them), and the entries of the frame time that it holds now, each with its MCS
struct _Slab
    bytes::Vector{UInt8}
    frames::Vector{Any}
    due::Vector{Tuple{Int, Int}}
end
_frame_leaves(s::_Slab) = (s.bytes,)        # what the session unpins

# Adaptor: each array of a state in `arena` becomes the `Array` at its place in the slab,
# `shift` bytes from its place in the arena
struct _SlabFrame{A}
    arena::A
    bytes::Vector{UInt8}
    shift::Int
end
function Adapt.adapt_storage(to::_SlabFrame, a::AbstractArray{T}) where {T}
    isbits(a) && return Array(a)            # the same in every frame: not in the arena
    isempty(a) && return Array{T}(undef, size(a))
    off = _arena_offset(to.arena, a) + to.shift
    (off >= 0 && off + _leaf_bytes(a) <= length(to.bytes)) ||
        error("a state array is outside the batch's arena")
    bytes = to.bytes
    h = GC.@preserve bytes unsafe_wrap(Array, Ptr{T}(pointer(bytes) + off), size(a))
    # A writer that keeps the array (it should copy) then reads later frames in it, as in a
    # solo run, and not freed memory: a finalizer keeps the slab alive. It is on the array's
    # `Memory`, which `vec` and `reshape` share, and `donotdelete` keeps the compiler from
    # dropping the unused capture.
    finalizer(_ -> (Base.donotdelete(bytes); nothing), h.ref.mem)
    return h
end

function _slab(bf::_BatchFrames, srcs)
    bytes = Vector{UInt8}(undef, (length(bf.rs) - 1) * bf.stride + bf.span)
    frames = map(bf.entries, srcs) do e, src
        shift = (e.slot - 1) * bf.stride - (e.r - 1) * bf.S - bf.lo
        Adapt.adapt(_SlabFrame(bf.arena, bytes, shift), src)
    end
    return _Slab(bytes, frames, sizehint!(Tuple{Int, Int}[], length(frames)))
end

# the writer of a batch: each due frame to its trajectory's own writer
struct _BatchWriter <: AbstractFrameWriter
    writers::Vector{Any}
end
function write_frame!(w::_BatchWriter, _, s::_Slab)
    for (k, t) in s.due
        write_frame!(w.writers[k], t, s.frames[k])
    end
    return nothing
end
# close every writer, also after one that fails, and then throw the first error
function Base.close(w::_BatchWriter)
    err = nothing
    for x in w.writers
        try
            close(x)
        catch e
            err === nothing && (err = e)
        end
    end
    err === nothing || throw(err)
    return nothing
end

# ---------------------------------------------------------------------------------------
# The run

# Start the frames of a batch, on the task that runs it: claim the callbacks, open the
# writers, start the writer task, and send the frames of the start. When it fails, nothing
# stays open.
_start_batch_frames!(::Nothing) = nothing
function _start_batch_frames!(bf::_BatchFrames)
    claimed, opened, slabs = Any[], Any[], _Slab[]
    backend = first(bf.integs).backend
    try
        for e in bf.entries
            _claim_writing!(bf, e.fw)
            push!(claimed, e.fw)
        end
        srcs = map(e -> _start_entry!(bf, e), bf.entries)
        _slab_layout!(bf, srcs)
        for _ in 1:2
            s = _slab(bf, srcs)
            # (an empty array cannot be pinned on every backend: `save_idxs = Symbol[]`)
            isempty(s.bytes) || _pin!(backend, s.bytes)
            push!(slabs, s)
        end
        for (e, u) in zip(bf.entries, slabs[1].frames)
            _warn_frames(e.fw, bf.integs[e.r], u)
            open_frames!(e.fw.writer, u)
            push!(opened, e.fw.writer)
        end
        s = _FrameSession(
            (slabs[1], slabs[2]), nothing, backend, UInt(0), Channel{Int}(2),
            Channel{Tuple{Int, Int, Any}}(2), nothing, nothing, typemin(Int)
        )
        put!(s.free, 1)
        put!(s.free, 2)
        w = _BatchWriter(opened)
        s.task = KernelAbstractions.@spawn backend _frame_writer_loop($w, $s)
        bf.session = s
    catch
        _log_frame_errors(() -> close(_BatchWriter(opened)))
        _unpin_buffers!(backend, slabs)
        foreach(_release_writing!, claimed)
        rethrow()
    end
    _send_batch_frames!(e -> e.fw.save_start, bf)
    return nothing
end

# one callback writes one trajectory at a time, also when two batches start at once
function _claim_writing!(bf, fw::_FrameWriting)
    @lock fw.lock begin
        fw.session === nothing || throw(
            ArgumentError(
                "this FrameWritingCallback is writing another run; give each run (each \
                    trajectory of an ensemble) its own callback and writer"
            )
        )
        fw.session = bf
    end
    return nothing
end
function _release_writing!(fw::_FrameWriting)
    fw.session = nothing
    fw.ended = true
    return nothing
end

# an entry's frame times; returns the device arrays that its frames hold
function _start_entry!(bf::_BatchFrames, e::_BatchFrameEntry)
    fw, ig = e.fw::_FrameWriting, bf.integs[e.r]
    _refuse_tangent_frames(ig)
    fw.times = fw.save_everystep ? Int[] : _saveat_list(fw.saveat, ig.t, ig.tstop)
    fw.leaves = _saved_leaves(ig.prob, fw.save_idxs)
    fw.warned = false
    e.times, e.everystep, e.last = fw.times, fw.save_everystep, typemin(Int)
    return _select(ig.state, fw.leaves)
end

# The range of a record that the frames need, over all entries (the leaves of `save_idxs`
# can differ), and the slots.
function _slab_layout!(bf::_BatchFrames, srcs)
    lo, hi = typemax(Int), 0
    for (e, src) in zip(bf.entries, srcs), a in _frame_leaves(src)
        (a === nothing || isempty(a) || isbits(a)) && continue
        off = _arena_offset(bf.arena, a) - (e.r - 1) * bf.S
        lo, hi = min(lo, off), max(hi, off + _leaf_bytes(a))
    end
    bf.lo, bf.span = hi == 0 ? (0, 0) : (lo, hi - lo)
    bf.stride = _slab_stride(bf.S, bf.span)
    return nothing
end

# Copy the frames of the entries for which `due` is true into a free slab, and hand it to
# the writer task: one event for all of them. A frame holds the state at its trajectory's
# own time, and is sent once per MCS. Raises the writer's failure, if any.
_send_batch_frames!(due, ::Nothing) = nothing
function _send_batch_frames!(due::F, bf::_BatchFrames) where {F}
    now(e) = bf.integs[e.r].t
    any(e -> now(e) != e.last && due(e), bf.entries) || return nothing
    s = bf.session::_FrameSession
    (@atomic s.failure) === nothing || _finish_batch_frames!(bf)
    try
        i = take!(s.free)
        slab = s.buffers[i]::_Slab
        empty!(slab.due)
        for (k, e) in enumerate(bf.entries)
            (now(e) != e.last && due(e)) || continue
            e.last = now(e)
            push!(slab.due, (k, e.last))
        end
        _copy_slots!(bf, slab)
        put!(s.work, (i, 0, _frame_copied(s.backend)))
    catch err
        # the writer task failed and closed its channels: its error is the one to raise
        err isa InvalidStateException && _finish_batch_frames!(bf)
        rethrow()
    end
    return nothing
end

# the ranges of the due trajectories: one copy for neighbors when a slot is a whole record,
# else one copy each
function _copy_slots!(bf::_BatchFrames, slab::_Slab)
    bf.span == 0 && return nothing
    whole = bf.stride == bf.S
    a = b = 0
    for (k, _) in slab.due
        j = bf.entries[k].slot
        j == b && continue                  # a second writer of the same trajectory
        if whole && b > 0 && j == b + 1 && bf.rs[j] == bf.rs[b] + 1
            b = j
            continue
        end
        b > 0 && _copy_slots!(bf, slab, a, b)
        a = b = j
    end
    _copy_slots!(bf, slab, a, b)
    return nothing
end
function _copy_slots!(bf::_BatchFrames, slab::_Slab, a::Int, b::Int)
    n = (b - a) * bf.stride + bf.span
    src = _arena_slice_array(bf.arena, UInt8, (n,), (bf.rs[a] - 1) * bf.S + bf.lo)
    bytes = slab.bytes
    GC.@preserve bytes begin
        dst = unsafe_wrap(Array, pointer(bytes) + (a - 1) * bf.stride, n)
        _LeafCopy(first(bf.integs).backend, nothing)(dst, src)
    end
    # a copy that trajectories share counts for each of them, as a launch does
    _ondevice(src) && for j in a:b
        _count_transfer!(_stats(bf.integs[bf.rs[j]]), 0, 1, bf.span)
    end
    return nothing
end

# The frames at MCS `t`, after the MCS's bookkeeping: of the trajectories that reached it
_frame_time(e::_BatchFrameEntry, t) = e.everystep || insorted(t, e.times)
_batch_frames_at!(::Nothing, t) = nothing
function _batch_frames_at!(bf::_BatchFrames, t)
    return _send_batch_frames!(e -> bf.integs[e.r].t == t && _frame_time(e, t), bf)
end

# whether a trajectory that still runs has a frame at MCS `t`, and the MCS from `t` to the
# next such frame
_frame_runs(bf, e) = bf.integs[e.r].retcode == SciMLBase.ReturnCode.Default
_frame_due(::Nothing, t) = false
function _frame_due(bf::_BatchFrames, t)
    return any(e -> _frame_runs(bf, e) && _frame_time(e, t), bf.entries)
end
_until_frame(::Nothing, t) = typemax(Int)
function _until_frame(bf::_BatchFrames, t)
    k = typemax(Int)
    for e in bf.entries
        _frame_runs(bf, e) || continue
        e.everystep && return 1
        i = searchsortedfirst(e.times, t + 1)
        i <= length(e.times) && (k = min(k, e.times[i] - t))
    end
    return k
end

# The end of the batch: the last frame of each trajectory, at its own end, and the end of
# the writing. A failure of the writer task is raised here.
_end_batch_frames!(::Nothing) = nothing
function _end_batch_frames!(bf::_BatchFrames)
    _send_batch_frames!(e -> e.fw.save_end, bf)
    _finish_batch_frames!(bf)
    return nothing
end
function _finish_batch_frames!(bf::_BatchFrames)
    s = bf.session
    s === nothing && return nothing
    bf.session = nothing
    try
        _end_session!(s)
    finally
        foreach(e -> _release_writing!(e.fw), bf.entries)
    end
    return nothing
end

# the batch failed, was interrupted or was stopped: as `_abort_frames!`. Never throws.
_abort_batch_frames!(::Nothing) = nothing
_abort_batch_frames!(bf::_BatchFrames) = _log_frame_errors(() -> _finish_batch_frames!(bf))
