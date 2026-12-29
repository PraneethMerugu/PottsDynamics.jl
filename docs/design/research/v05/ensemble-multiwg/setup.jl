# setup.jl: where the time of a batched solve goes, warm (minimum of 5), and spill
# statistics
include(joinpath(@__DIR__, "pre.jl"))
b = device_backend()
sync() = CP.KernelAbstractions.synchronize(b)
best(f) = 1.0e3 * minimum(_ -> (GC.gc(false); @elapsed f()), 1:5)
for case in ("gg128", "gg256", "zajac384"), R in (16, 64)
    P = reps(problem(case), R)
    P = [remake(q; tspan = (0, 100)) for q in P]
    build() = (B = CP._batch_build(P, CheckerboardCPM(); backend = b, kw0...); sync(); B)
    B = build(); CP._batch_solve!(B)
    tb = best(build)
    ti = best(() -> (init(P[1], CheckerboardCPM(); backend = b, kw0...); sync()))
    tf = minimum(1:4) do _
        B = build()
        while B.integs[1].t < 100
            CP._bstep!(B, CP._fuse_count(B))
        end
        sync()
        1.0e3 * @elapsed CP._batch_solve!(B)          # only the end of each run is left
    end
    t1 = minimum(1:4) do _
        B = build(); sync()
        1.0e3 * @elapsed (
            while B.integs[1].t < 100
                CP._bstep!(B, CP._fuse_count(B))
            end; sync()
        )
    end
    @printf("SETUP %s R=%d build=%.1f ms (%.2f per run) solo init=%.2f ms  100 MCS=%.1f ms  finish=%.1f ms (%.2f per run) load=%s\n", case, R, tb, tb / R, ti, t1, tf, tf / R, load())
end
using AMDGPU, Profile
P = [remake(q; tspan = (0, 100)) for q in reps(problem("gg256"), 64)]
Profile.init(; n = 10^7, delay = 2.0e-4)
Profile.@profile for _ in 1:20
    CP._batch_build(P, CheckerboardCPM(); backend = b, kw0...)
end
open(io -> Profile.print(io; format = :flat, sortedby = :count, mincount = 40, noisefloor = 0), joinpath(tempdir(), "batch_setup_profile.txt"), "w")
d = mktempdir()
@eval AMDGPU.@device_code dir = d begin
    B = CP._batch_build(reps(problem("zajac384"), 16), CheckerboardCPM(); backend = b, kw0..., group = 1024)
    CP._bstep!(B); sync()
end
