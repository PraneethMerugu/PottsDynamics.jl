# cpu.jl: 64 SequentialCPM runs (Float64) on every thread, marginal ms per run and MCS
const USE_F64 = true
include(joinpath(@__DIR__, "pre.jl"))
for (case, n) in (("gg128", 200), ("gg256", 60), ("gg384", 30), ("gg512", 16), ("gg768", 8), ("gg1024", 6), ("gg3d", 4), ("zajac384", 20))
    prob = problem(case)
    go(n) = @elapsed solve(EnsembleProblem(remake(prob; tspan = (0, n))), SequentialCPM(), EnsembleThreads(); trajectories = 64, save_start = false, save_everystep = false)
    go(1)
    a, b = minimum(_ -> go(n), 1:2), minimum(_ -> go(2n), 1:2)
    @printf("CPU %s threads=%d ms_per_run_mcs=%.5f load=%s\n", case, Threads.nthreads(), 1.0e3 * (b - a) / (64n), load())
    flush(stdout)
end
