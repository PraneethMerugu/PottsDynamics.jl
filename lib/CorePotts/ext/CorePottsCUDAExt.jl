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
device's multiprocessors. The kernel is compiled with the options of its launches
(`compiler_options`): with others, its registers are not those of the kernel that runs.
"""
function CorePotts._concurrent_groups(::CUDABackend, obj, L, args...)
    ctx = CorePotts._launch_context(obj, L)
    opts = KernelAbstractions.compiler_options(obj)
    k = CUDA.@cuda launch = false opts... obj.f(ctx, args...)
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

# The compiler options of the sweep and lifecycle kernels. CUDA.jl compiles a call that
# Julia does not inline as a call, whose arguments and result go through the stack of each
# thread (up to 2.8 kB in `_alloc_count!`). `always_inline` inlines them, as AMDGPU.jl does
# for every kernel.

# A kernel of this package with a function of type `F`. The bounds `<:_Size` are those of
# `Kernel`: with `<:Any`, CUDA.jl's own method for every kernel is chosen.
const CUDAKernel{F} = KernelAbstractions.Kernel{
    CUDABackend, <:KernelAbstractions.NDIteration._Size,
    <:KernelAbstractions.NDIteration._Size, <:F,
}

# CUDA.jl's own options (`maxthreads` of a static workgroup) win over `limit`
function _inlined(k, limit::NamedTuple)
    KA = KernelAbstractions
    own = invoke(KA.compiler_options, Tuple{KA.Kernel{CUDABackend}}, k)
    return (; limit..., own..., always_inline = true)
end

# The sweep's phase kernels run blocks of 256 threads (`BLOCK_GROUP`). Declared as at most
# 512 threads, `ptxas` gives them at most 128 registers per thread instead of 255. Without
# the bound, `ptxas` 13.5 (every version that CUDA.jl 6.6 installs) crashes on the phase
# kernel of a large model (an `interfaces` term on a periodic 288² lattice) for an L4. For a
# T4 (`sm_75`, CUDA_T4_RESULTS.md) and for `sm_80` it crashes on that model also with the
# bound, inlined or not.
const PhaseKernel = CUDAKernel{
    Union{
        typeof(CorePotts.gpu_block_kernel!), typeof(CorePotts.gpu_batched_phase_kernel!),
    },
}
KernelAbstractions.compiler_options(k::PhaseKernel) = _inlined(k, (; maxthreads = 512))

# The batched whole-MCS kernel has no such bound, since its workgroup may hold up to
# `BATCH_GROUP_MAX` threads. With `(; maxthreads = 512)` here, `ptxas` gives it at most 128
# registers per thread (it may then spill), and the workgroup holds at most 512 threads.
const BATCHED_MCS_LIMIT = (;)
const BatchedMCSKernel = CUDAKernel{typeof(CorePotts.gpu_batched_mcs_kernel!)}
KernelAbstractions.compiler_options(k::BatchedMCSKernel) = _inlined(k, BATCHED_MCS_LIMIT)

const InlinedKernel = CUDAKernel{
    Union{
        typeof(CorePotts.gpu_fused_mcs_kernel!),
        # the allocation scan
        typeof(CorePotts.gpu__alloc_count!), typeof(CorePotts.gpu__alloc_spine!),
        typeof(CorePotts.gpu__alloc_compact!),
        # the site walk
        typeof(CorePotts.gpu__walk_regions!), typeof(CorePotts.gpu__walk_boxes!),
        typeof(CorePotts.gpu__walk_pass1!), typeof(CorePotts.gpu__walk_pass2!),
        typeof(CorePotts.gpu__walk_fold!), typeof(CorePotts.gpu__walk_join!),
        typeof(CorePotts.gpu__walk_label!),
        # the probe of a batched round
        typeof(CorePotts.gpu__replica_probe!),
    },
}
KernelAbstractions.compiler_options(k::InlinedKernel) = _inlined(k, (;))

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
