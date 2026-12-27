# The body of `PottsDevices` (test/shared/devices.jl): included into the one module per
# process, so this file is not a test file and ReTestItems does not scan it.

isdefined(@__MODULE__, :PottsDeviceSelect) ||
    include(joinpath(@__DIR__, "device_select.jl"))

const NAME = PottsDeviceSelect.requested()

if NAME == "metal"
    import Metal
    const PKG = Metal
elseif NAME == "rocm"
    import AMDGPU
    const PKG = AMDGPU
elseif NAME == "cuda"
    # not in the test projects: the environment of a CUDA run adds it (test/README.md)
    import CUDA
    const PKG = CUDA
else
    const PKG = nothing
end

device_name() = NAME
on_device() = PKG !== nothing
device_package() = PKG

include(joinpath(@__DIR__, "kernel_listing.jl"))
"""The `(F, tt)` pairs of the kernels compiled and loaded on the device in this process."""
device_kernels() = on_device() ? compiled_kernels(PKG) : _off()

_off() = error("no device backend requested (set POTTS_GPU=metal, rocm or cuda)")

function device_backend()
    NAME == "metal" && return PKG.MetalBackend()
    NAME == "rocm" && return PKG.ROCBackend()
    NAME == "cuda" && return PKG.CUDABackend()
    return _off()
end

function device_sync()
    on_device() || return _off()
    PKG.synchronize()
    return nothing
end

function device_arraytype()
    NAME == "metal" && return PKG.MtlArray
    NAME == "rocm" && return PKG.ROCArray
    NAME == "cuda" && return PKG.CuArray
    return _off()
end

device_array(x::AbstractArray) = device_arraytype()(x)

"""
    launches_only(n) -> Bool

Whether the `n` host bytes of a warm step are none of ours: 0, and on CUDA at most 4096.
CUDA.jl 6.6 itself allocates in a launch whose arguments hold a `CuArray` (80 bytes for one
array, for the list of arrays whose streams it orders) and in a wait for the device (16 to
416 bytes), so field phases and lifecycles are not at 0 there (measured 2026-12-26: at most
3.5 KB per MCS). The sweep converts its arguments once and is at 0 on every device.
"""
launches_only(n) = n == 0 || (NAME == "cuda" && n <= 4096)
