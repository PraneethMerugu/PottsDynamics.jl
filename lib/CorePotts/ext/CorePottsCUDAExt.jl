# CUDA's answer to the site walk's grid (`CorePotts._concurrent_groups`), and the arena of a
# batched ensemble; the limits that `ptxas` puts on a kernel's workgroup and registers.
module CorePottsCUDAExt

using CorePotts: CorePotts
using CUDA: CUDA, CUDABackend
using KernelAbstractions: KernelAbstractions, KernelInterface

include("cuda_codegen.jl")      # `_sweep_codegen`

"""
The workgroups of `L` lanes that the device runs at once for the compiled kernel: CUDA's
resident blocks per multiprocessor for the kernel's registers and shared memory
(`cuOccupancyMaxActiveBlocksPerMultiprocessor`, no dynamic shared memory) times the
device's multiprocessors. The kernel is compiled as its launches compile it (`_max_group`
does the same), with the options of the kernel and of the backend: with others, its
registers are not those of the kernel that runs.
"""
function CorePotts._concurrent_groups(b::CUDABackend, obj, L, args...)
    KA = KernelAbstractions
    _, tt = KA.prepare_arguments(b, obj.f, CorePotts._launch_context(obj, L), args)
    k = KernelInterface.kernel_function(b, obj.f, tt; KA.compiler_options(obj)...)
    n = CUDA.active_blocks(k.kern.kernel.fun, L; shmem = 0)
    units = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    return Int(n) * Int(units)
end

# the shape of a cell in the sweep: approximate division and square root in device code
CUDA.@device_override @inline CorePotts._fast_div(a::Float32, b::Float32) =
    CorePotts._approx_div(a, b)
CUDA.@device_override @inline CorePotts._fast_sqrt(x::Float32) =
    CorePotts._approx_sqrt(x)

# The lanes of the allocation scan and the site walk. `ptxas` gives each kernel its own
# registers per thread, and a block holds 65536 of them, so a kernel's largest block
# depends on its code: a batch's lifecycle kernels, which slice each replica's arrays, hold
# fewer threads than the solo kernels that size the scan (384 against 512 on an L4). A
# thread has at most 255 registers, so every kernel holds a block of 256.
function CorePotts._scan_lanes(b::CUDABackend, tile)
    return CorePotts._lanes_at_least(b, min(tile, 256))
end

# CUDA.jl's default code generator, and whether the user chose it (CUDACore's `codegen`
# preference, "nvptx" too). CUDACore reads the preference when it is precompiled, so a
# change of it precompiles CUDACore and this module again. Neither name is public in
# CUDACore, hence the fallbacks.
const DEFAULT_CODEGEN = if isdefined(CUDA.CUDACore, :default_codegen)
    CUDA.CUDACore.default_codegen::Symbol
else
    :nvptx
end
const CODEGEN_CHOSEN = isdefined(CUDA.CUDACore, :Preferences) &&
    CUDA.CUDACore.Preferences.has_preference(CUDA.CUDACore, "codegen")::Bool

# The options of the kernels that run the sweep, solo and batched, one phase or a whole MCS.
# One code generator for all of them: libNVVM and LLVM's back-end choose different
# approximate instructions for the shape of a cell (libNVVM makes `1/√x` one instruction
# where LLVM's back-end does not), so with both a batch would differ from its solo runs in
# the last bits. libNVVM below `sm_86` only: there, `ptxas` 13.5 (every version that CUDA.jl
# 6.6 installs) crashes on the PTX of LLVM's back-end for some large models (D-424).
#
# Three of them have at most 512 threads, so at most 128 registers per thread, not 255:
# - the solo phase kernel, which runs blocks of 256 threads (`BLOCK_GROUP`): without the
#   bound, `ptxas` 13.5 crashes on the kernel of a large model (an `interfaces` term on a
#   periodic 288² lattice) also for an L4;
# - the batched phase kernel, for the same reason;
# - the batched whole-MCS kernel, which strides over the blocks of its replica in the
#   largest workgroup that it holds: with the bound it holds 512 for every model (it may then
#   spill), and without it a large model has more registers and a smaller workgroup, so more
#   passes over the blocks.
#
# This runs at every launch: the code generator is a value, so the options of a kernel have
# one type, and CUDA.jl caches the capability and the compiler's version.
const BoundedSweep = Union{
    typeof(CorePotts.gpu_block_kernel!), typeof(CorePotts.gpu_batched_phase_kernel!),
    typeof(CorePotts.gpu_batched_mcs_kernel!),
}
const Sweep = Union{
    BoundedSweep, typeof(CorePotts.gpu_fused_mcs_kernel!),
    typeof(CorePotts.gpu_serial_kernel!), typeof(CorePotts.gpu_batched_serial_kernel!),
}
function _options(f::F) where {F}
    F <: Sweep || return (;)
    codegen = _sweep_codegen(
        CUDA.capability(CUDA.device()), CUDA.compiler_version(), DEFAULT_CODEGEN,
        CODEGEN_CHOSEN
    )
    return F <: BoundedSweep ? (; maxthreads = 512, codegen) : (; codegen)
end

# The calls of the solo phase kernel are all inlined without `always_inline`: the PTX is the
# same with it.
const PhaseKernel = KernelAbstractions.Kernel{
    CUDABackend, KernelAbstractions.NDIteration.DynamicSize,
    KernelAbstractions.NDIteration.DynamicSize, typeof(CorePotts.gpu_block_kernel!),
}
KernelAbstractions.compiler_options(k::PhaseKernel) = _options(k.f)

# CUDA.jl compiles a call that Julia does not inline as a call, whose arguments and result
# go through the stack of each thread (in `_walk_regions!`, up to 4,496 B in solo runs and
# 6,504 to 14,864 B in batches). `always_inline` inlines the calls of the kernels below, as
# AMDGPU.jl does for every kernel. A new kernel goes here or, with its reason, into the
# exempt ones of cuda_options_tests.jl.
const InlinedFunction = Union{
    # the sweep
    typeof(CorePotts.gpu_fused_mcs_kernel!), typeof(CorePotts.gpu_batched_mcs_kernel!),
    typeof(CorePotts.gpu_batched_phase_kernel!), typeof(CorePotts.gpu_serial_kernel!),
    typeof(CorePotts.gpu_batched_serial_kernel!),
    typeof(CorePotts.gpu_batched_recenter_kernel!),
    # the allocation scan
    typeof(CorePotts.gpu__alloc_count!), typeof(CorePotts.gpu__alloc_spine!),
    typeof(CorePotts.gpu__alloc_compact!),
    # the site walk
    typeof(CorePotts.gpu__walk_regions!), typeof(CorePotts.gpu__walk_boxes!),
    typeof(CorePotts.gpu__walk_pass1!), typeof(CorePotts.gpu__walk_pass2!),
    typeof(CorePotts.gpu__walk_fold!), typeof(CorePotts.gpu__walk_join!),
    typeof(CorePotts.gpu__walk_label!),
    # the lifecycle
    typeof(CorePotts.gpu__lc_cells!), typeof(CorePotts.gpu__lc_rules!),
    typeof(CorePotts.gpu__lc_slots!), typeof(CorePotts.gpu__lc_before!),
    typeof(CorePotts.gpu__lcc_stage!), typeof(CorePotts.gpu__lcc_race!),
    typeof(CorePotts.gpu__replica_probe!),
    # the conversion passes
    typeof(CorePotts.gpu__cv_prepare!), typeof(CorePotts.gpu__cv_middle!),
    typeof(CorePotts.gpu__cv_pre!), typeof(CorePotts.gpu__cv_wpart!),
    typeof(CorePotts.gpu__cv_cells!), typeof(CorePotts.gpu__cv_mark!),
    typeof(CorePotts.gpu__cv_root!), typeof(CorePotts.gpu__cv_tail!),
    # the per-pair contact store, after events and conversions
    typeof(CorePotts.gpu__pair_compact!),
    # the phases over the sites of each cell
    typeof(CorePotts.gpu_cell_sites_kernel!),
    typeof(CorePotts.gpu_batched_cell_sites_kernel!),
    # the observables and the stop rule of a batch
    typeof(CorePotts.gpu_observe_kernel!), typeof(CorePotts.gpu_batch_stop_kernel!),
    typeof(CorePotts.gpu_batch_terminate_kernel!),
}
# (The bounds `<:_Size` are those of `Kernel`: with `<:Any`, CUDA.jl's own method for every
# kernel is chosen.)
const InlinedKernel = KernelAbstractions.Kernel{
    CUDABackend, <:KernelAbstractions.NDIteration._Size,
    <:KernelAbstractions.NDIteration._Size, <:InlinedFunction,
}

# CUDA.jl's own options (`maxthreads` of a static workgroup) win over `_options`
function KernelAbstractions.compiler_options(k::InlinedKernel)
    KA = KernelAbstractions
    own = invoke(KA.compiler_options, Tuple{KA.Kernel{CUDABackend}}, k)
    return (; _options(k.f)..., own..., always_inline = true)
end

# ---------------------------------------------------------------------------------------
# Batched ensembles (`EnsembleBatched`): the arena

# The batch compares the moved arrays with each replica's own, bit for bit, before the first
# MCS: a wrong slice is a refusal, not a wrong run.
# A CUDA ensemble batches only with an explicit `EnsembleBatched()` (no
# `_auto_batched_supported` method, D-419): the rule of `_auto_replicas` is that of ROCm.
# On a T4 it would select cases where a batch is slower than `EnsembleThreads()`:
# Graner-Glazier 128³ and the Zajac model at 384² (both about 1.4 times). With the inlined
# kernels, field models are faster in a batch there (D-424). On an L4, older code lost on
# field models of 200² and more, and the inlined kernels were not timed. The limits of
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

# ---------------------------------------------------------------------------------------
# The host buffers of the frames (`FrameWritingCallback`): pinned

include("cuda_pin.jl")          # `_pin_or_warn!`

# Runs when a run or a batch makes its two buffers, never in a step.
#
# There is no `_unpin!` method: CUDA.jl unpins. `pagelock!` calls `CUDACore.pin`, which
# (read in 6.5.0, 6.5.1 and 6.6.0) counts the registrations of an address in each context,
# records one only after it succeeded, and adds a finalizer to the array. The finalizer does
# not free the memory: it queues the registration together with the array, so the address is
# not used again while it is registered. CUDA.jl unregisters the queued ones when it
# reclaims memory (`CUDA.reclaim()`), or at the next pin when they hold more than 5 % of the
# system's memory. `_end_session!` waits for the device before it drops the buffers. If a
# buffer is dropped without that wait, the driver's unregistration waits for the device.
function CorePotts._pin!(b::CUDABackend, a::Array)
    _pin_or_warn!(x -> KernelAbstractions.pagelock!(b, x), _can_pin, a)
    return nothing
end
# (the device of this task, on which `pagelock!` pins)
function _can_pin()
    attr = CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED
    return CUDA.attribute(CUDA.device(), attr) != 0
end

end # module CorePottsCUDAExt
