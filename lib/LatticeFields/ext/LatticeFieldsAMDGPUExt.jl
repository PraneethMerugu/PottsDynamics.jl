# The kernel-argument budget of ROCm (4 KiB), which bounds kernel fusion, and the replica
# slice of a batch.
module LatticeFieldsAMDGPUExt

using AMDGPU: ROCBackend, ROCDeviceArray
using LatticeFields: Exec

# The budget of a launch's explicit argument tuple. No HIP or ROCm document states a limit
# for it; 4096 bytes is the limit CUDA documents for kernel parameters before 12.1
# (https://developer.nvidia.com/blog/cuda-12-1-supports-large-kernel-parameters), and the
# full ROCm GPU suites run at it. The hidden arguments the compiler appends (the implicit
# kernel arguments) are not counted.
Exec.kernel_argument_bytes(::ROCBackend) = 4096

# The dispatch packet holds the grid size in work items, as a `UInt32` per axis, and neither
# AMDGPU.jl nor KernelAbstractions splits a 1-D launch. KernelAbstractions rounds the grid
# up to whole workgroups, which have at most 1024 items.
Exec.launch_limit(::ROCBackend) = Int(typemax(UInt32)) - 1023

# A batch of replicas (`Problems.group_batch`): a device array moves by a byte offset.
Exec.supports_replicas(::ROCBackend) = true
@inline function Exec.replica_array(a::ROCDeviceArray{T, N, A}, off::Int) where {T, N, A}
    return ROCDeviceArray{T, N, A}(a.dims, a.ptr + off, a.maxsize - off)
end

end
