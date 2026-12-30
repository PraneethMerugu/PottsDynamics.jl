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
# `--backend cpu` runs the same problems and seeds on the CPU's threads, with `SequentialCPM`
# in Float64: about 9 to 15 ms per MCS and thread. `CheckerboardCPM` is not used there,
# because on the CPU its cells drift to +y.
#
# The solver of the GPU path is `CheckerboardCPM`. In the pilot its cells were about 10 %
# slower than the paper's, and those of `SequentialCPM` were not. The GPU ran the shares
# 0.05 and 0.10 and the CPU 0.20, so the pilot cannot separate the solver from φ. Weigh this
# when you choose the solver of the full tier. A GPU run is not reproducible bit for bit
# from its seed: the order in which work items commit copies is not fixed. A CPU run is.
#
# On a Radeon 8060S a batch of 72 runs takes about 0.15 ms per MCS and run: about 4 minutes
# for a pilot batch and 2.5 to 3 hours for a full one.
using PottsDynamics, PottsModels, Dates, Serialization, SHA, TOML
"rocm" in ARGS || "cpu" in ARGS || push!(ARGS, "--backend", "rocm")
"rocm" in ARGS && @eval using AMDGPU
include(joinpath(@__DIR__, "protocol.jl"))
const P = DalCastelProtocol

function options(args)
    o = Dict("tier" => "", "phi" => "", "out" => "", "trial" => "false", "backend" => "")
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

# One run on the CPU, recorded as `EnsembleBatched` records: every `every` MCS
function record(prob, every)
    integ = init(prob, SequentialCPM(); save_start = false, save_everystep = false)
    ts, rows = Int[], NTuple{7, Float32}[]
    for t in 1:prob.tspan[2]
        step!(integ)
        string(integ.sol.retcode) == "Terminated" && break
        t % every == 0 || continue
        c = integ.u.cell
        fields = (c.r_cx, c.r_cy, c.r_nx, c.r_ny, c.volume, c.r_vn, c.r_vl)
        push!(ts, t)
        push!(rows, map(x -> Float32(x[1]), fields))
    end
    done = !isempty(ts) && ts[end] == prob.tspan[2]
    names = (:cx, :cy, :nx, :ny, :vc, :vn, :vl)
    cols = NamedTuple{names}(ntuple(i -> getindex.(rows, i), 7))
    return (; retcode = done ? "Success" : "Terminated", observables = (; t = ts, cols...))
end
function cpu_runs(prob, prob_func, n, every)
    out = Vector{Any}(undef, n)
    Threads.@threads :greedy for i in 1:n
        out[i] = record(prob_func(prob, (; sim_id = i)), every)
    end
    return out
end
function gpu_runs(prob, prob_func, n, every)
    sol = solve(
        EnsembleProblem(prob; prob_func), CheckerboardCPM(),
        EnsembleBatched(; observe = P.OBSERVE, every); backend = ROCBackend(),
        trajectories = n, save_start = false, save_everystep = false
    )
    return [(; retcode = string(s.retcode), s.observables) for s in sol.u]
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

    cpu = o["backend"] == "cpu"
    prob = P.problem(φ, tmax; T = cpu ? Float64 : Float32)
    function prob_func(prob, ctx)
        j, k = fldmod1(ctx.sim_id, reps)
        _, λ, μ = sets[j]
        return remake(
            prob; p = [:λ_F => Float64(λ), :μ => μ], seed = P.seed(sets[j], tier, k)
        )
    end
    t0 = time()
    runs = (cpu ? cpu_runs : gpu_runs)(prob, prob_func, length(sets) * reps, every)
    wall = time() - t0
    serialize(
        stem * ".jls", (;
            tier, φ, sets, reps, every, tmax,
            retcodes = [s.retcode for s in runs],
            observables = [s.observables for s in runs],
        )
    )
    meta = Dict(
        "tier" => string(tier), "phi" => φ, "runs" => length(runs), "mcs" => tmax,
        "every" => every, "wall_s" => round(wall; digits = 1),
        "commit" => git("rev-parse", "HEAD"),
        "dirty" => dirty, "trial" => trial,
        "solver" => cpu ? "SequentialCPM, Float64" : "CheckerboardCPM, Float32",
        "julia" => string(VERSION),
        "manifest_sha256" => bytes2hex(sha256(read(joinpath(root, "Manifest.toml")))),
        "device" => cpu ? "$(strip(Sys.cpu_info()[1].model)), $(Threads.nthreads()) threads" :
            Base.invokelatest(() -> AMDGPU.HIP.name(AMDGPU.device())), "date" => string(today()),
    )
    open(io -> TOML.print(io, meta; sorted = true), stem * ".toml", "w")
    return println("run.jl: $stem, $(length(runs)) runs of $tmax MCS in $(round(wall)) s")
end
main(ARGS)
