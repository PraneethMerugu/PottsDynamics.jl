# The solver check of the chemotaxis study: φ_f = 0.05, λ_F = 125, with and without the
# gradient, 6000 MCS per cell, one row per cell, on the CPU's threads. From the checkout
# root:
#
#   julia -t 10 --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/14c/scripts/solvers.jl <solver> <record dir>
#
# <solver> is `sequential` (`SequentialCPM`, Float64) or `checkerboard` (`CheckerboardCPM`,
# Float32, the solver of the GPU batches). 40 cells per condition take about 9 minutes on 10 threads.
using PottsDynamics
include(joinpath(@__DIR__, "protocol.jl"))
const P = DalCastelProtocol
const TMAX, EVERY = 6000, 10

function solver_rows(io, alg, T; cells = 17:56)      # 1:16 were a first look
    jobs = [(μ, k) for k in cells for μ in P.MUS]
    prob = P.problem(0.05, TMAX; T)
    lk = ReentrantLock()
    Threads.@threads :greedy for (μ, k) in jobs
        seed = P.seed((0.05, 125, μ), :sequential, k)
        p = remake(prob; p = [:λ_F => 125.0, :μ => μ], seed)
        sol = solve(p, alg; saveat = EVERY:EVERY:TMAX, save_start = false)
        x(f) = [Float64(f(u.cell)[1]) for u in sol.u]
        obs = (;
            t = sol.t, cx = x(c -> c.r_cx), cy = x(c -> c.r_cy), nx = x(c -> c.r_nx),
            ny = x(c -> c.r_ny), vc = x(c -> c.volume), vn = x(c -> c.r_vn),
        )
        r = P.analyze_set([P.stationary(obs, 0.05)], EVERY).row
        row = join((μ, k, r.V_d, r.V_d_cn, r.V_T, r.bias, r.bias_y), '\t')
        lock(() -> (println(io, row); flush(io)), lk)
    end
    return nothing
end

solver, record = ARGS
alg, T = Dict(
    "sequential" => (SequentialCPM(), Float64), "checkerboard" => (CheckerboardCPM(), Float32)
)[solver]
open(joinpath(record, "solver_$solver.tsv"), "w") do io
    println(io, "mu\tcell\tV_d\tV_d_cn\tV_T\tbias\tbias_y")
    solver_rows(io, alg, T)
end
