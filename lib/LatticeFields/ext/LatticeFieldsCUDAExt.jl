# The kernel-argument budget of CUDA (4 KiB), which bounds kernel fusion, the replica slice
# of a batch, and the compiler options of the per-site kernels. Tested on an NVIDIA L4
# (2026-12-26), not in CI; the compiler options are newer and ran on a T4 (2026-12-27,
# D-424).
module LatticeFieldsCUDAExt

using CUDA: CUDABackend, CuDeviceArray
using KernelAbstractions: KernelAbstractions
using LatticeFields: Exec, Schedule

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

# The per-site kernels, and the workgroup kernel of the reductions and the implicit solvers
# (`Schedule._workgroups!`), with every call inlined, as AMDGPU.jl compiles each kernel.
# CUDA.jl leaves the calls of a generated body and of a batch's item, whose arguments then
# go through the stack of each work item (144 to 488 bytes in the batched kernels of
# Merks2008, 48 to 160 in the solvers' workgroup kernels; inlined, 0 and 0 to 80). CUDA.jl's
# own options stay (`maxthreads` for a static workgroup).
# (`<:_Size` by name: with `<:Any` CUDA.jl's own method for every kernel is chosen.)
const InlinedKernel = KernelAbstractions.Kernel{
    CUDABackend, <:KernelAbstractions.NDIteration._Size,
    <:KernelAbstractions.NDIteration._Size,
    <:Union{
        typeof(Exec.gpu__kernel!), typeof(Exec.gpu__batched_kernel!),
        typeof(Exec.gpu__kernel_cart!), typeof(Schedule.gpu__workgroups!),
    },
}
function KernelAbstractions.compiler_options(k::InlinedKernel)
    general = Tuple{KernelAbstractions.Kernel{CUDABackend}}
    options = invoke(KernelAbstractions.compiler_options, general, k)
    return (; options..., always_inline = true)
end

end
