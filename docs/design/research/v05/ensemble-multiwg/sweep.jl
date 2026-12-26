# sweep.jl <d> <MCS> <batch|threads|cpu,..>: wall time of a 64-point Graner-Glazier scan (8
# temperatures x 8 volume strengths λ) through `solve(EnsembleProblem)`, warm, minimum
# of 3; and the marginal time per run and MCS (from runs of N and N/4 MCS).
const D, NM, SM = parse(Int, ARGS[1]), parse(Int, ARGS[2]), split(ARGS[3], ',')
const USE_F64 = SM == ["cpu"]
include(joinpath(@__DIR__, "pre.jl"))

base = problem("gg$D")
Ts, Ls = range(4.0, 18.0; length = 8), range(0.25, 2.0; length = 8)
# the 64 problems are built once, outside the timing: the scan itself is measured
probs = [remake(base; p = [:T => Ts[mod1(i, 8)], :λ => Ls[cld(i, 8)]], replica = base.replica + UInt32(i)) for i in 1:64]
pf(q, ctx) = remake(probs[ctx.sim_id]; tspan = q.tspan)
function run(mode, n)
    e = EnsembleProblem(remake(base; tspan = (0, n)); prob_func = pf, safetycopy = false)
    alg = mode == "cpu" ? SequentialCPM() : CheckerboardCPM()
    ens = mode == "batch" ? EnsembleBatched() : EnsembleThreads()
    kw = mode == "cpu" ? (;) : (; backend = device_backend())
    return solve(e, alg, ens; kw..., trajectories = 64, save_start = false, save_everystep = false)
end
for m in SM
    run(m, 2)
    t(n) = minimum(1:3) do _
        GC.gc()
        @elapsed run(m, n)
    end
    t1, t2 = t(NM ÷ 4), t(NM)
    s = run(m, NM)
    acc = [u.stats.accepted / NM for u in s.u]
    @printf(
        "sweep gg%d\t%s\tthreads=%d\tN=%d\twall=%.3f s\tmarginal=%.5f ms\taccepted/MCS T=4: %.1f T=18: %.1f\tload=%s\n",
        D, m, Threads.nthreads(), NM, t2, 1.0e3 * (t2 - t1) / (64 * (NM - NM ÷ 4)), acc[1], acc[8], load()
    )
    flush(stdout)
end
