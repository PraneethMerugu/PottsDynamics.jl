# The workgroups of the batched kernels on CUDA (a probe, from the repository root, with
# CUDA in the benchmark project):
#   POTTS_GPU=cuda julia -t 4 --project=benchmark <this file> <case,...>
# Cases as in matrix.jl. For the whole-MCS and the per-phase kernel: the largest block that
# the compiled kernel allows, its registers per thread and its local memory per thread
# (spills and stack), the planned workgroup G, and 3 MCS of a batch at G and per phase.
empty!(ARGS)
const CASES = split(
    get(ENV, "CASES", "gg256,zajac384,openvt256,akeeb,merks6_256,merks8_202"), ','
)
include(joinpath(@__DIR__, "matrix.jl"))
import CUDA
const CC = CUDA.CUDACore
function stats(k, L, args)
    KA = CP.KernelAbstractions
    b = Light.device_backend()
    _, tt = KA.prepare_arguments(b, k.f, CP._launch_context(k, L), (args,))
    kf = CP.KernelInterface.kernel_function(b, k.f, tt; KA.compiler_options(k)...)
    f = CC.attributes(kf.kern.kernel.fun)
    return (;
        max = Int(f[CC.FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK]),
        regs = Int(f[CC.FUNC_ATTRIBUTE_NUM_REGS]),
        localB = Int(f[CC.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]),
        blocks_per_sm = Int(CC.active_blocks(kf.kern.kernel.fun, min(L, 1024); shmem = 0)),
    )
end
function groups(case)
    P = Light.reps(make(case), 4)
    kw = (; backend = Light.device_backend(), kw0...)
    B = CP._batch_build(P, CheckerboardCPM(); kw...)
    c = B.integs[1].cache
    a = CP._batch_args(c, B.integs[1].p, 0, (1, 1), 1, B.m, B.kargs)
    nb = CP.nblocks(c.layout)
    println(
        case, "\tblocks=", nb, "\tsolo group=", c.group, "\tG=", B.G, "\tmcs ",
        stats(B.mcs!, 1024, a)
    )
    for G in unique((B.G, 0))
        D = CP._batch_build(P, CheckerboardCPM(); kw..., group = G)
        try
            for _ in 1:3
                CP._bstep!(D)
            end
            sync()
            println(case, "\tgroup=", G, "\t3 MCS ok")
        catch e
            println(case, "\tgroup=", G, "\t", first(sprint(showerror, e), 300))
        end
    end
    return flush(stdout)
end
foreach(c -> Base.invokelatest(groups, c), CASES)
