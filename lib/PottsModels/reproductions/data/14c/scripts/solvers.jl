# The solver check of the chemotaxis study: φ_f = 0.05, λ_F = 125, with and without the
# gradient, 6000 MCS per cell, one row per cell. From the checkout root:
#
#   julia -t 10 --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/14c/scripts/solvers.jl sequential <record dir>
#   julia -t 4 --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/14c/scripts/solvers.jl checkerboard <record dir>
#
# `sequential`: `SequentialCPM`, Float64, on the CPU's threads, 40 cells per condition
# (about 9 minutes on 10 threads). `checkerboard`: `CheckerboardCPM`, Float32, batched on a
# ROCm GPU, 64 cells per condition, over the same window.
using PottsDynamics
include(joinpath(@__DIR__, "protocol.jl"))
const P = DalCastelProtocol
const TMAX, EVERY = 6000, 10

function write_rows(io, μ, k, obs)
    r = P.analyze_set([P.stationary(obs, 0.05)], EVERY).row
    println(io, join((μ, k, r.V_d, r.V_d_cn, r.V_T, r.bias), '\t'))
    return flush(io)
end

function sequential(io; cells = 17:56)      # 1:16 were a first look
    jobs = [(μ, k) for k in cells for μ in P.MUS]
    prob = P.problem(0.05, TMAX; T = Float64)
    lk = ReentrantLock()
    Threads.@threads :greedy for (μ, k) in jobs
        seed = P.seed((0.05, 125, μ), :sequential, k)
        p = remake(prob; p = [:λ_F => 125.0, :μ => μ], seed)
        sol = solve(p, SequentialCPM(); saveat = EVERY:EVERY:TMAX, save_start = false)
        x(f) = [f(u.cell)[1] for u in sol.u]
        obs = (;
            t = sol.t, cx = x(c -> c.r_cx), cy = x(c -> c.r_cy), nx = x(c -> c.r_nx),
            ny = x(c -> c.r_ny), vc = x(c -> c.volume), vn = x(c -> c.r_vn),
        )
        lock(() -> write_rows(io, μ, k, obs), lk)
    end
    return nothing
end

function checkerboard(io, backend; n = 64)
    prob = P.problem(0.05, TMAX)
    prob_func(prob, ctx) = remake(
        prob; p = [:λ_F => 125.0, :μ => P.MUS[fldmod1(ctx.sim_id, n)[1]]],
        seed = 1_440_000_000 + ctx.sim_id
    )
    sol = solve(
        EnsembleProblem(prob; prob_func), CheckerboardCPM(),
        EnsembleBatched(; observe = P.OBSERVE, every = EVERY); backend,
        trajectories = length(P.MUS) * n, save_start = false, save_everystep = false
    )
    for (i, s) in enumerate(sol.u)
        write_rows(io, P.MUS[fldmod1(i, n)[1]], i, s.observables)
    end
    return nothing
end

solver, record = ARGS
solver == "checkerboard" && @eval using AMDGPU
open(joinpath(record, "solver_$solver.tsv"), "w") do io
    println(io, "mu\tcell\tV_d\tV_d_cn\tV_T\tbias")
    if solver == "sequential"
        sequential(io)
    else
        Base.invokelatest(() -> checkerboard(io, ROCBackend()))
    end
end
