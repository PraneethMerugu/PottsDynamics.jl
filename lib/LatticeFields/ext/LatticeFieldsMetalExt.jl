# The kernel-argument budget of Metal (4 KiB, the limit of inline argument bytes), which
# bounds kernel fusion, and the replica slice of a batch.
module LatticeFieldsMetalExt

using Metal: MetalBackend, MtlDeviceArray
using LatticeFields: Exec

# `setBytes` takes at most 4 KB per argument (Apple, MTLComputeCommandEncoder,
# https://developer.apple.com/documentation/metal/mtlcomputecommandencoder), and Metal.jl
# sets each kernel argument on its own, so a budget on the whole argument tuple is
# conservative here. Not verified on a device.
Exec.kernel_argument_bytes(::MetalBackend) = 4096

# A batch of replicas (`Problems.group_batch`): a device array moves by a byte offset. Not
# verified on a device: written without a Mac.
Exec.supports_replicas(::MetalBackend) = true
@inline function Exec.replica_array(a::MtlDeviceArray{T, N, A}, off::Int) where {T, N, A}
    return MtlDeviceArray{T, N, A}(a.shape, a.ptr + off, a.maxsize - off)
end

end
