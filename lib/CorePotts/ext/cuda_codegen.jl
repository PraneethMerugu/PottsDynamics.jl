# The code generator of the sweep's kernels on CUDA. No CUDA.jl here, so that a host test
# checks every branch (cuda_codegen_tests.jl).

"""
    _sweep_codegen(capability, compiler, default, chosen) -> Symbol

The `codegen` option of the sweep's kernels on a device of compute capability `capability`
with the CUDA compiler (`ptxas`) of version `compiler`: `:nvvm` (NVIDIA's libNVVM,
experimental in CUDA.jl 6.6) below `sm_86` with a compiler of 13.5 or later, the first that
CUDA.jl's `:nvvm` supports; `default`, CUDA.jl's own default, otherwise. `chosen` says that
the user set CUDA.jl's `codegen` preference: then it is always `default`, which is that
preference.
"""
function _sweep_codegen(
        capability::VersionNumber, compiler::VersionNumber, default::Symbol, chosen::Bool
    )
    return !chosen && capability < v"8.6" && compiler >= v"13.5" ? :nvvm : default
end
