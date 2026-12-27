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
# kernel of a large model (an `interfaces` term on a periodic 288² lattice) for an L4. For a
# T4 (`sm_75`) it crashes on that model also with the bound (CUDA_T4_RESULTS.md).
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
# A CUDA ensemble batches only with an explicit `EnsembleBatched()` (no
# `_auto_batched_supported` method, D-419): the rule of `_auto_replicas` is that of ROCm.
# On a T4 it would select cases where a batch is slower than `EnsembleThreads()`: field
# models (up to 6.5 times), Graner-Glazier 128³ (1.5 times) and the Zajac model at 384²
# (2 times). On an L4, older code also lost on field models of 200² and more. The limits of
# blocks at once are the shared ones: on the T4, 2^17 was within 14 % of the best. The
# measurements are in docs/design/research/v05/ensemble-multiwg (CUDA_T4_RESULTS.md,
# CUDA_L4_RESULTS.md).
CorePotts._arena_supported(::CUDABackend) = true
CorePotts._device_free_memory(::CUDABackend) = CUDA.free_memory()
function CorePotts._arena_slice_array(
        arena::CUDA.CuArray{UInt8, 1}, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    # CUDA 6 keeps its arrays in CUDACore, which loads GPUArrays
    return CUDA.CUDACore.GPUArrays.derive(T, arena, dims, div(off, CorePotts._esize(T)))
end

end # module CorePottsCUDAExt
