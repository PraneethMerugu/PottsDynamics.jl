# The screens behind the model's three defaults (the switch of Eq 2, J between cytoplasm and
# lamellipodium, and the push on a retraction): R = 10, φ_f = 0.05, one row per cell. From
# the checkout root:
#
#   julia -t 6 --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/14c/scripts/screens.jl <what> <record dir>
#
# <what> is
# - `gpu`: the six rows, 16 cells of 10⁴ MCS per set, `CheckerboardCPM`, Float32, on a ROCm
#   GPU (about 2 to 4 minutes per row). Writes screen.tsv;
# - `sequential`: the two switches with J = 20 and the push on extensions only, 6 cells of
#   4000 MCS, `SequentialCPM`, Float64, on the CPU's threads (about 2 minutes). Writes
#   sequential.tsv.
#
# The committed screen.tsv is older than this file. It was reduced with `screen_row` from
# the series of a prototype of the model with the same rules and other random numbers
# (provenance.toml). A GPU run is not reproducible bit for bit either, so expect the same
# means within their errors from `gpu`, not the same rows. sequential.tsv is the output of
# `sequential`.
using PottsDynamics
"gpu" in ARGS && @eval using AMDGPU
include(joinpath(@__DIR__, "protocol.jl"))
const P = DalCastelProtocol

# name => (gate, J, drive, the λ_F of the row)
const SCREENS = [
    "A" => (:per_mcs, 20, :extension_only, (125, 175)),
    "B" => (:per_site, 20, :extension_only, (125, 175)),
    "C" => (:per_site, 10, :extension_retraction, (125, 175)),
    "D" => (:per_mcs, 10, :extension_retraction, (125, 175)),
    "E" => (:per_site, 10, :extension_only, (125,)),
    "F" => (:per_site, 20, :extension_retraction, (125,)),
]
const REPS, BASE_ID = 16, 1000
const COLUMNS = (
    :config, :gate, :J, :drive, :lambda, :mu, :cell, :seed, :V_d, :V_d_cn, :V_T, :bias,
    :bias_y,
)

function screen_problem(gate, J, drive, tmax; T)
    prob = P.problem(0.05, tmax; T, gate, drive)
    Js = Matrix(prob.ps[:J])
    Js[4, 5] = Js[5, 4] = J                             # cytoplasm, lamellipodium
    return remake(prob; p = [:J => Js])
end
screen_sets(λs) = [(λ, μ) for λ in λs for μ in P.MUS]

"The row of one cell: `obs` is its recorded series, every `every` MCS."
function screen_row(name, gate, J, drive, λ, μ, cell, seed, obs, every)
    r = P.analyze_set([P.stationary(obs, 0.05)], every).row
    speeds = (r.V_d, r.V_d_cn, r.V_T, r.bias, r.bias_y)
    return (name, gate, J, drive, λ, μ, cell, seed, speeds...)
end
function write_rows(path, rows)
    open(path, "w") do io
        println(io, join(COLUMNS, '\t'))
        foreach(r -> println(io, join(r, '\t')), rows)
    end
    return nothing
end

function gpu_rows()
    rows = []
    for (name, (gate, J, drive, λs)) in SCREENS
        prob, sets = screen_problem(gate, J, drive, 10_000; T = Float32), screen_sets(λs)
        function prob_func(prob, ctx)
            λ, μ = sets[fld1(ctx.sim_id, REPS)]
            return remake(prob; p = [:λ_F => λ, :μ => μ], seed = BASE_ID + ctx.sim_id)
        end
        sol = solve(
            EnsembleProblem(prob; prob_func), CheckerboardCPM(),
            EnsembleBatched(; observe = P.OBSERVE, every = 10); backend = ROCBackend(),
            trajectories = REPS * length(sets), save_start = false, save_everystep = false
        )
        for (i, s) in enumerate(sol.u)
            j, k = fldmod1(i, REPS)
            row = screen_row(
                name, gate, J, drive, sets[j]..., k, BASE_ID + i, s.observables, 10
            )
            push!(rows, row)
        end
    end
    return rows
end

function sequential_rows(; tmax = 4000, every = 20, cells = 1:6)
    configs = [(name, c) for (name, c) in SCREENS if name in ("A", "B")]
    jobs = [(name, c, k) for (name, c) in configs for k in cells]
    probs = Dict(n => screen_problem(c[1:3]..., tmax; T = Float64) for (n, c) in configs)
    rows = Vector{Any}(undef, length(jobs))
    Threads.@threads :greedy for i in eachindex(jobs)
        name, (gate, J, drive, _), k = jobs[i]
        p = remake(probs[name]; p = [:λ_F => 125.0, :μ => 1.0e6], seed = k)
        sol = solve(p, SequentialCPM(); saveat = every:every:tmax, save_start = false)
        x(f) = [Float64(f(u.cell)[1]) for u in sol.u]
        obs = (;
            t = sol.t, cx = x(c -> c.r_cx), cy = x(c -> c.r_cy), nx = x(c -> c.r_nx),
            ny = x(c -> c.r_ny), vc = x(c -> c.volume), vn = x(c -> c.r_vn),
        )
        rows[i] = screen_row(name, gate, J, drive, 125, 1.0e6, k, k, obs, every)
    end
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    what, record = ARGS
    mkpath(record)
    if what == "gpu"
        write_rows(joinpath(record, "screen.tsv"), gpu_rows())
    elseif what == "sequential"
        write_rows(joinpath(record, "sequential.tsv"), sequential_rows())
    else
        error("screens.jl: <what> is gpu or sequential")
    end
end
