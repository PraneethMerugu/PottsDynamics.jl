# CUDA's answer to the site walk's grid (`CorePotts._concurrent_groups`), and the arena of a
# batched ensemble; the limits that `ptxas` puts on a kernel's workgroup and registers.
module CorePottsCUDAExt

using CorePotts: CorePotts
using CUDA: CUDA, CUDABackend
using KernelAbstractions: KernelAbstractions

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

# The lanes of the allocation scan and the site walk. `ptxas` gives each kernel its own
# registers per thread, and a block holds 65536 of them, so a kernel's largest block
# depends on its code: a batch's lifecycle kernels, which slice each replica's arrays, hold
# fewer threads than the solo kernels that size the scan (384 against 512 on an L4). A
# thread has at most 255 registers, so every kernel holds a block of 256.
function CorePotts._scan_lanes(b::CUDABackend, tile)
    return CorePotts._lanes_at_least(b, min(tile, 256))
end

# The sweep's phase kernels run blocks of 256 threads (`BLOCK_GROUP`). Declared as at most
# 512 threads, `ptxas` gives them at most 128 registers per thread instead of 255. Without
# the bound, `ptxas` 13.5 (every version that CUDA.jl 6.6 installs) crashes on the phase
# kernel of a large model (an `interfaces` term on a periodic 288² lattice).
# (`DynamicSize` by name: with `<:Any` CUDA.jl's own method for every kernel is chosen.)
const PhaseKernel = KernelAbstractions.Kernel{
    CUDABackend, KernelAbstractions.NDIteration.DynamicSize,
    KernelAbstractions.NDIteration.DynamicSize,
    <:Union{
        typeof(CorePotts.gpu_block_kernel!), typeof(CorePotts.gpu_batched_phase_kernel!),
    },
}
KernelAbstractions.compiler_options(::PhaseKernel) = (; maxthreads = 512)

# ---------------------------------------------------------------------------------------
# Batched ensembles (`EnsembleBatched`): the arena

# The batch compares the moved arrays with each replica's own, bit for bit, before the first
# MCS: a wrong slice is a refusal, not a wrong run.
# Tested on an L4 (docs/design/research/v05/ensemble-multiwg/CUDA_L4_RESULTS.md), but a CUDA
# ensemble batches only with an explicit `EnsembleBatched()` (no `_auto_batched_supported`
# method): the replica counts of `_auto_replicas` are those of ROCm. On an L4 a batch is
# slower than `EnsembleThreads()` with few trajectories, on 384² and 512², and on field
# models of 200² and more.
CorePotts._arena_supported(::CUDABackend) = true
# The most blocks at once, in either launch form: 2^15 (8 lattices of 512²). With 2^16 an L4
# takes up to 2.3 times as long per trajectory and MCS. The stack that `_replica_stay_args`
# returns its tuple through is involved: inlined, there is no such limit. Measure again when
# that changes.
CorePotts._batch_blocks_max(::CUDABackend) = (2^15, 2^15)
CorePotts._device_free_memory(::CUDABackend) = CUDA.free_memory()
function CorePotts._arena_slice_array(
        arena::CUDA.CuArray{UInt8, 1}, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    # CUDA 6 keeps its arrays in CUDACore, which loads GPUArrays
    return CUDA.CUDACore.GPUArrays.derive(T, arena, dims, div(off, CorePotts._esize(T)))
end

end # module CorePottsCUDAExt
