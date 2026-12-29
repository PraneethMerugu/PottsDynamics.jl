# ROCm: the pinning and release of the host buffers that frames use, and the site walk's
# grid. Waits, copies and events go through KernelAbstractions on every backend (D-341).
# KernelAbstractions has no release of a pinned buffer, and AMDGPU keeps its pins until
# `Mem.unpin`, so the release is here, next to the pin. (CUDA.jl releases its pins itself.)
module CorePottsAMDGPUExt

using AMDGPU: AMDGPU, ROCBackend
using CorePotts: CorePotts
using KernelAbstractions: KernelAbstractions

CorePotts._pin!(b::ROCBackend, a::Array) = (KernelAbstractions.pagelock!(b, a); nothing)
CorePotts._unpin!(::ROCBackend, a::Array) = (AMDGPU.Mem.unpin(pointer(a)); nothing)

# the shape of a cell in the sweep: approximate division and square root in device code
AMDGPU.Device.@device_override @inline CorePotts._fast_div(a::Float32, b::Float32) =
    CorePotts._approx_div(a, b)
AMDGPU.Device.@device_override @inline CorePotts._fast_sqrt(x::Float32) =
    CorePotts._approx_sqrt(x)

"""
The workgroups of `L` lanes that the device runs at once for the compiled kernel: HIP's
resident workgroups per compute unit for the kernel's registers and workgroup memory
(`hipModuleOccupancyMaxActiveBlocksPerMultiprocessor`, no dynamic workgroup memory)
times the device's compute units.
"""
function CorePotts._concurrent_groups(::ROCBackend, obj, L, args...)
    ctx = CorePotts._launch_context(obj, L)
    k = AMDGPU.@roc launch = false obj.f(ctx, args...)
    n = Ref{Cint}(0)
    H = AMDGPU.HIP
    H.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(n, k.fun, Cint(L), Csize_t(0))
    units = H.attribute(AMDGPU.device(), H.hipDeviceAttributeMultiprocessorCount)
    return Int(n[]) * Int(units)
end

# Batched ensembles (ensembles.jl): the arena's arrays are views of its memory
# (`GPUArrays.derive`, the arena's own buffer, no copy). LatticeFields' extension moves a
# device array to another replica's record (`Exec.replica_array`).
CorePotts._arena_supported(::ROCBackend) = true
# tested: `solve` without an ensemble algorithm may batch on ROCm (`_default_ensemble`)
CorePotts._auto_batched_supported(::ROCBackend) = true
# the free device memory bounds the replicas of one batch (`_batch_plan`)
CorePotts._device_free_memory(::ROCBackend) = AMDGPU.info()[1]
function CorePotts._arena_slice_array(
        arena::AMDGPU.ROCArray{UInt8, 1}, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    return AMDGPU.GPUArrays.derive(T, arena, dims, div(off, CorePotts._esize(T)))
end

end # module CorePottsAMDGPUExt
