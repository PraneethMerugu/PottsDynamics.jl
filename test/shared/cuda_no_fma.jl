# CUDA: compile the kernels of this process without multiply-add contraction, for the tests
# that compare a device with the host, or two launch plans, bit for bit.
#
# CUDA.jl lets `ptxas` join a multiplication and an addition into one fused multiply-add,
# as `nvcc` does (GPUCompiler's `fma_contraction` target option, on by default, with no
# keyword in CUDA.jl 6.6). The host and ROCm round twice, so equal kernels differ in the
# last bits (at most 5 ulp in 1000 explicit steps, 2026-12-26). With the option off, the
# same tests are equal bit for bit, so a difference is a defect of the kernel.
#
# `POTTS_CUDA_FMA=1` keeps CUDA.jl's default, the configuration of a user's run: the bit
# comparisons with the host then fail, and the comparisons of batches with solo runs hold.
#
# Loaded once per process, into `Main`. The device IR scan (device_ir_scan.jl) has the same
# method of `mcgen`: in a process with the scan, the scan's calls `without_fma`.
module CUDANoFMA
import CUDA
const CC = CUDA.CUDACore
const GPUCompiler = CC.GPUCompiler
const Job = GPUCompiler.CompilerJob{GPUCompiler.PTXCompilerTarget, CC.CUDACompilerParams}
const KEEP_FMA = get(ENV, "POTTS_CUDA_FMA", "") == "1"

"""`job` with multiply-add contraction off, or `job` with `POTTS_CUDA_FMA=1`."""
function without_fma(@nospecialize(job::Job))
    KEEP_FMA && return job
    t = job.config.target
    fields = NamedTuple(k => getfield(t, k) for k in fieldnames(typeof(t)))
    target = GPUCompiler.PTXCompilerTarget(; fields..., fma_contraction = false)
    config = GPUCompiler.CompilerConfig(job.config; target)
    return GPUCompiler.CompilerJob(job.source, config)
end

if !KEEP_FMA && !isdefined(Main, :DeviceIRScan)
    function GPUCompiler.mcgen(
            @nospecialize(job::Job), mod::GPUCompiler.LLVM.Module, format
        )
        return invoke(
            GPUCompiler.mcgen, Tuple{CC.AnyCUDAJob, GPUCompiler.LLVM.Module, Any},
            without_fma(job), mod, format
        )
    end
    # CUDACore compiles in the world of its `__init__`, which predates this method
    CC._initialization_world[] = Base.get_world_counter()
end
end # module CUDANoFMA
