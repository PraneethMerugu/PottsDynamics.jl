# The code generator of the solo phase kernel on CUDA. No CUDA.jl here, so that a host test
# checks every branch (cuda_codegen_tests.jl).

"""
    _phase_codegen(cap, compiler, default, chosen) -> Symbol

The `codegen` option of the solo phase kernel (`gpu_block_kernel!`) on a device of compute
capability `cap` with the CUDA compiler (`ptxas`) of version `compiler`: `:nvvm` (NVIDIA's
libNVVM, experimental in CUDA.jl 6.6) below capability 8.6 with a compiler of 13.5 or later,
the first that CUDA.jl's `:nvvm` supports; `default`, CUDA.jl's own default, otherwise.
`chosen` says that the user set CUDA.jl's `codegen` preference: then it is always `default`,
which is that preference.
"""
function _phase_codegen(
        cap::VersionNumber, compiler::VersionNumber, default::Symbol, chosen::Bool
    )
    return !chosen && cap < v"8.6" && compiler >= v"13.5" ? :nvvm : default
end
