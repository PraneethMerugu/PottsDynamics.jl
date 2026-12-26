# CUDA's answer to the site walk's grid (`CorePotts._concurrent_groups`), and the arena of a
# batched ensemble. Untested: written without an NVIDIA GPU.
module CorePottsCUDAExt

using CorePotts: CorePotts
using CUDA: CUDA, CUDABackend

"""
The workgroups of `L` lanes that the device runs at once for the compiled kernel: CUDA's
resident blocks per multiprocessor for the kernel's registers and shared memory
(`cuOccupancyMaxActiveBlocksPerMultiprocessor`, no dynamic shared memory) times the
device's multiprocessors.
"""
function CorePotts._concurrent_groups(::CUDABackend, obj, L, args...)
    ctx = CorePotts._launch_context(obj, L)
    k = CUDA.@cuda launch = false obj.f(ctx, args...)
    n = CUDA.active_blocks(k.fun, L; shmem = 0)
    units = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    return Int(n) * Int(units)
end

# ---------------------------------------------------------------------------------------
# Batched ensembles (`EnsembleBatched`): the arena and the replica slice

# Untested on a device, so a CUDA ensemble batches only with an explicit
# `EnsembleBatched()` (no `_auto_batched_supported` method). The batch compares the moved
# arrays with each replica's own, bit for bit, before the first MCS: a wrong slice is a
# refusal, not a wrong run.
CorePotts._arena_supported(::CUDABackend) = true
CorePotts._device_free_memory(::CUDABackend) = CUDA.free_memory()
function CorePotts._arena_slice_array(
        arena::CUDA.CuArray{UInt8, 1}, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    bytes = view(arena, (off + 1):(off + prod(dims) * CorePotts._esize(T)))
    return reshape(reinterpret(T, bytes), dims)          # contiguous, so a `CuArray` again
end
@inline function CorePotts._slice_device_array(
        a::CUDA.CuDeviceArray{T, N, A}, off::Int
    ) where {T, N, A}
    return CUDA.CuDeviceArray{T, N, A}(a.ptr + off, a.dims, a.maxsize - off)
end

end # module CorePottsCUDAExt
