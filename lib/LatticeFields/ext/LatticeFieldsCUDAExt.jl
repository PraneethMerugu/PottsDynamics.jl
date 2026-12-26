# The kernel-argument budget of CUDA (4 KiB), which bounds kernel fusion, and the replica
# slice of a batch. Not verified on a device: written without an NVIDIA GPU.
module LatticeFieldsCUDAExt

using CUDA: CUDABackend, CuDeviceArray
using LatticeFields: Exec

# CUDA documents 4096 bytes for a kernel's parameters before CUDA 12.1; 12.1 and later
# allow 32764 bytes on Volta and newer GPUs
# (https://developer.nvidia.com/blog/cuda-12-1-supports-large-kernel-parameters). 4096
# bytes holds on every supported toolkit and GPU.
Exec.kernel_argument_bytes(::CUDABackend) = 4096

# A batch of replicas (`Problems.group_batch`): a device array moves by a byte offset.
Exec.supports_replicas(::CUDABackend) = true
@inline function Exec.replica_array(a::CuDeviceArray{T, N, A}, off::Int) where {T, N, A}
    return CuDeviceArray{T, N, A}(a.ptr + off, a.dims, a.maxsize - off)
end

end
