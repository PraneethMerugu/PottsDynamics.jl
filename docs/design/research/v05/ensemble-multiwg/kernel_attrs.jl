# Attributes of the compiled sweep kernels on CUDA, solo and batched, whole MCS and one
# phase, and the latency of one trajectory (R = 1) in each form (a probe, from the root):
#   POTTS_GPU=cuda julia -t 4 --project=benchmark <this file>
# `blocks/SM` is CUDA's `active_blocks` at 256 threads and no dynamic shared memory.
empty!(ARGS)
include(joinpath(@__DIR__, "matrix.jl"))
import CUDA
const CC, KA = CUDA.CUDACore, CP.KernelAbstractions
function attrs(k, L, a)
    b = Light.device_backend()
    _, tt = KA.prepare_arguments(b, k.f, CP._launch_context(k, L), (a,))
    kf = CP.KernelInterface.kernel_function(b, k.f, tt; KA.compiler_options(k)...)
    f = CC.attributes(kf.kern.kernel.fun)
    n = Int(f[CC.FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK])
    return @sprintf(
        "registers=%d\tlocal=%d B\tshared=%d B\tmax threads=%d\tblocks/SM=%d",
        f[CC.FUNC_ATTRIBUTE_NUM_REGS], f[CC.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES],
        f[CC.FUNC_ATTRIBUTE_SHARED_SIZE_BYTES], n,
        CC.active_blocks(kf.kern.kernel.fun, min(n, 256); shmem = 0)
    )
end
# ms per MCS, the best of 5 windows
function latency(f)
    f(4)
    m = clamp(round(Int, 0.2 / ((@elapsed f(6)) / 6)), 4, 4000)
    return minimum(1.0e3 * (@elapsed f(m)) / m for _ in 1:5)
end
function forms(case)
    alg = CheckerboardCPM()
    kw = (; backend = Light.device_backend(), kw0...)
    P = Light.reps(make(case), 1)
    say(form, s, t) = println(case, '\t', form, '\t', s, "\tR=1 ms/MCS=", t)
    try1(f) = try
        @sprintf("%.4f", latency(f))
    catch e
        first(replace(sprint(showerror, e), '\n' => ' '), 120)
    end
    ig = init(P[1], alg; kw...)
    c = ig.cache
    nb, phs, kN = CP.nblocks(c.layout), length(c.order), c.layout.k^length(c.layout.nblocks)
    println(case, "\tblocks=", nb, "\tphases=", phs, "\tplanned solo group=", c.group)
    a = CP._with_round(c.args, CP._fused_round(c, ig.p, 0, 1, phs))
    s = attrs(c.fused, 256, a)
    lim = CP._max_group(kw.backend, c.fused, 1024, a)
    run(m) = (foreach(_ -> step!(ig), 1:m); sync())
    t = lim >= nb ? (CP._fuse_mcs!(c, lim); try1(run)) : "not run: $nb blocks > $lim"
    say("solo whole MCS, group $lim", s, t)
    CP._fuse_mcs!(c, 0)
    off = CP.phase_offset(c.layout, 1)
    a = CP._with_round(c.args, (; ig.p, mcs = 0, off, q = 1))
    say("solo phase", attrs(c.kernel, 256, a), try1(run))
    for g in (1024, 0)
        # 1024: the largest group that the kernel holds, at most 1024
        B = CP._batch_build(P, alg; kw..., group = 0)
        c1, p1 = B.integs[1].cache, B.integs[1].p
        am = CP._batch_args(c1, p1, 0, (1, 1), 1, B.m, B.kargs)
        ap = CP._with_round(c1.args, (; p = p1, mcs = 0, q = 1, kN, B.m, B.kargs...))
        G = g == 0 ? 0 : CP._max_group(kw.backend, B.mcs!, 1024, am)
        s = g == 0 ? attrs(B.phase!, (256, 1), ap) : attrs(B.mcs!, 256, am)
        for fuse in (g == 0 ? (1,) : (1, 0))
            D = CP._batch_build(P, alg; kw..., group = G, fuse)
            say(
                g == 0 ? "batch phase" : "batch whole MCS, group $G, fuse $(D.fuse)", s,
                try1(m -> (steps(D, m); sync()))
            )
        end
    end
    return flush(stdout)
end
foreach(c -> Base.invokelatest(forms, c), ("gg128", "gg256", "gg512", "zajac384"))
