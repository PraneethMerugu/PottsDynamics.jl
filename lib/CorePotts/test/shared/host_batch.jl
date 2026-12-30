# A batch on the CPU, which `solve` refuses: an arena in host memory whose records are
# plain `Array`s (`unsafe_wrap`; the batch keeps the memory alive), so their kernel form is
# PoCL's device array, moved by a byte offset as the device extensions move theirs.
struct HostArena
    bytes::Vector{UInt8}
end
function CorePotts._arena_slice_array(
        a::HostArena, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    return unsafe_wrap(Array, Ptr{T}(pointer(a.bytes) + off), dims)
end
CorePotts._arena_offset(a::HostArena, x::Array) = Int(pointer(x)) - Int(pointer(a.bytes))
const CLArray = KernelAbstractions.POCL.CLDeviceArray
@inline function CorePotts.Exec.replica_array(
        a::CLArray{T, N, A}, off::Int
    ) where {T, N, A}
    return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end
# the host executor runs the batched phases on the `Array`s themselves
@inline function CorePotts.Exec.replica_array(a::Array, off::Int)
    return off == 0 ? a : unsafe_wrap(Array, pointer(a) + off, size(a))
end
# `kw`: the launch and the observables of `_batch_check`; `run`: more keywords of `init`.
# A `solve` keyword that a problem holds itself wins over the saves that are off here.
function host_batch(probs, alg; run = (;), kw...)
    cpu = KernelAbstractions.CPU()
    nosave = (; save_start = false, save_everystep = false, save_end = false, run...)
    plan = CorePotts._ArenaAlloc(nothing, 0, 0)
    CorePotts._arena_init(first(probs), alg, plan; nosave..., _rng_seeds = false)
    S = CorePotts._arena_record(plan)
    arena = HostArena(zeros(UInt8, S * length(probs)))
    recs = [CorePotts._ArenaAlloc(arena, (r - 1) * S, S) for r in eachindex(probs)]
    integs = [
        CorePotts._arena_init(q, alg, a; Base.structdiff(nosave, NamedTuple(q.kwargs))...)
            for (a, q) in zip(recs, probs)
    ]
    callbacks = Any[a.callback for a in recs]
    return CorePotts._batch_check(integs, arena, S, cpu; callbacks, kw...)
end
# The solo run (an integrator) that a trajectory of `host_batch` is compared with. A batch
# runs the blocks of a phase in linear order, as a device does, and a solo run on the CPU in
# a drawn one, so with a volume term the two differ unless the solo run is linear too.
function host_solo(prob, alg; kw...)
    integ = init(prob, alg; kw...)
    CorePotts._linear_walk!(integ.cache)
    return integ
end
