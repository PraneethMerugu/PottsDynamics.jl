# A byte limit or a block limit? Graner-Glazier 512² on one queue, at the default region (1:
# 64 sites per block), region 2 (256 sites per block: 4 times fewer blocks for the same
# bytes) and region 8 (4096 sites per block):
#   POTTS_GPU=cuda julia -t 4 --project=benchmark <this file> [e,...]
# For 2^e blocks at once: n trajectories in one batch, launched per phase and in the form
# that the plan chooses, the best of 5 windows of 0.2 s, in ms per trajectory and MCS.
const EXPS = isempty(ARGS) ? (11:16) : parse.(Int, split(ARGS[1], ','))
empty!(ARGS)
include(joinpath(@__DIR__, "matrix.jl"))
# no limit of the device, so that a batch holds every trajectory that it is given
CP._batch_blocks_max(::typeof(Light.device_backend())) = (2^24, 2^24)
function caps(name, alg, group, es)
    P = Light.reps(make("gg512"), 64)
    kw = (; backend = Light.device_backend(), kw0...)
    nb = CP.nblocks(init(P[1], alg; kw...).cache.layout)
    for e in es
        n = 2^e ÷ nb
        1 <= n <= length(P) || continue
        B = CP._batch_build(P[1:n], alg; kw..., group)
        length(B.integs) == n || error("the batch holds $(length(B.integs)) of $n")
        run(m) = (steps(B, m); sync())
        run(4)
        m = clamp(round(Int, 0.2 / ((@elapsed run(6)) / 6)), 4, 4000)
        t = [1.0e3 * (@elapsed run(m)) / (m * n) for _ in 1:5]
        c = B.integs[1].cache
        @printf(
            "%s\tsites/block=%d\tblocks=%d\tphases=%d\tG=%d\tcap=2^%d\tn=%d\t", name,
            512^2 ÷ nb, nb, length(c.order), B.G, e, n
        )
        @printf(
            "MB=%.2f\tsites=2^%d\tms=%.4f\tmax=%.4f\n", n * B.m.S / 1.0e6,
            round(Int, log2(n * 512^2)), minimum(t), maximum(t)
        )
        flush(stdout)
        B = nothing
        GC.gc()
    end
    return nothing
end
const R2, R8 = CheckerboardCPM(; region = 2), CheckerboardCPM(; region = 8)
for (name, alg, group, es) in (
        ("default region, per phase", CheckerboardCPM(), 0, unique([EXPS; 17; 18])),
        ("region 2, per phase", R2, 0, EXPS), ("region 2, planned form", R2, -1, EXPS),
        ("region 8, per phase", R8, 0, 6:12), ("region 8, planned form", R8, -1, 6:12),
    )
    Base.invokelatest(caps, name, alg, group, es)
end
