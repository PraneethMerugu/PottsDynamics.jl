# The runner of the chemotaxis study (Dal-Castel et al. 2025): one batch of `protocol.jl`
# per lamellipodium fraction φ, on a ROCm GPU, from the checkout root:
#
#   julia -t 4 --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/14c/scripts/run.jl --tier pilot --phi 0.05 \
#       --out <dir>
#
# `--tier` is `pilot`, `full` or `crr` (which needs no `--phi`). A batch writes
# <out>/<tier>_<φ>.jls (the recorded series) and <out>/<tier>_<φ>.toml (commit, wall time,
# hardware). A batch whose files exist is skipped, so a stopped launch continues where it
# was. <out> must be outside the checkout: the series are not committed. `analyze.jl` makes
# the record from them. A dirty checkout is refused, except with `--trial`, which runs 2
# replicates of 1500 MCS.
#
# On a Radeon 8060S a batch of 72 runs takes about 0.15 ms per MCS and run: about 4 minutes
# for a pilot batch and 2.5 to 3 hours for a full one.
using AMDGPU, PottsDynamics, PottsModels, Dates, Serialization, TOML
include(joinpath(@__DIR__, "protocol.jl"))
const P = DalCastelProtocol

function options(args)
    o = Dict("tier" => "", "phi" => "", "out" => "", "trial" => "false")
    i = 1
    while i <= length(args)
        k = args[i][3:end]
        haskey(o, k) || error("run.jl: unknown argument $(args[i])")
        o[k] = k == "trial" ? "true" : args[i += 1]
        i += 1
    end
    o["tier"] in ("pilot", "full", "crr") || error("run.jl: --tier pilot, full or crr")
    isempty(o["out"]) && error("run.jl: --out <dir> is required")
    return o
end

function main(args)
    o = options(args)
    tier, trial = Symbol(o["tier"]), o["trial"] == "true"
    φ = tier === :crr ? P.CRR_SET[1] : parse(Float64, o["phi"])
    φ in P.PHIS || error("run.jl: --phi must be one of $(P.PHIS)")
    root = normpath(joinpath(@__DIR__, ntuple(_ -> "..", 6)...))
    out = abspath(o["out"])
    startswith(out * "/", root) && error("run.jl: --out must be outside the checkout")
    git(a...) = readchomp(Cmd(`git $a`; dir = root))
    dirty = !isempty(git("status", "--porcelain", "--", "src", "lib"))
    dirty && !trial && error("run.jl: the checkout is dirty; a record needs a clean commit")
    (; tmax, reps, every) = P.TIERS[tier]
    trial && ((tmax, reps) = (1500, 2))
    sets = tier === :crr ? [P.CRR_SET] : filter(s -> s[1] == φ, P.SETS)
    stem = joinpath(mkpath(out), (trial ? "trial_" : "") * "$(tier)_$φ")
    isfile(stem * ".toml") && return println("run.jl: $stem is done")

    prob = P.problem(φ, tmax)
    function prob_func(prob, ctx)
        j, k = fldmod1(ctx.sim_id, reps)
        _, λ, μ = sets[j]
        return remake(
            prob; p = [:λ_F => Float64(λ), :μ => μ], seed = P.seed(sets[j], tier, k)
        )
    end
    t0 = time()
    sol = solve(
        EnsembleProblem(prob; prob_func), CheckerboardCPM(),
        EnsembleBatched(; observe = P.OBSERVE, every); backend = ROCBackend(),
        trajectories = length(sets) * reps, save_start = false, save_everystep = false
    )
    wall = time() - t0
    serialize(
        stem * ".jls", (;
            tier, φ, sets, reps, every, tmax,
            retcodes = [string(s.retcode) for s in sol.u],
            observables = [s.observables for s in sol.u],
        )
    )
    meta = Dict(
        "tier" => string(tier), "phi" => φ, "runs" => length(sol.u), "mcs" => tmax,
        "every" => every, "wall_s" => round(wall; digits = 1),
        "commit" => git("rev-parse", "HEAD"),
        "dirty" => dirty, "trial" => trial, "julia" => string(VERSION),
        "gpu" => AMDGPU.HIP.name(AMDGPU.device()), "date" => string(today()),
    )
    open(io -> TOML.print(io, meta; sorted = true), stem * ".toml", "w")
    return println("run.jl: $stem, $(length(sol.u)) runs of $tmax MCS in $(round(wall)) s")
end
main(ARGS)
