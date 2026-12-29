#     # ROCm for the `cb` arm
#     julia --project=lib/PottsModels/test -t 12 benchmark/kinetics/rods.jl <runs> <out> \
#         [<arms> <nmcs> <first>]
# Rods: `StarrussMyxobacteria` (Starruß et al. 2007), segmented rods with link and angle
# terms and the propulsion of Eq 9, SequentialCPM (CPU) against CheckerboardCPM on the GPU
# and on the CPU, at the same MCS clock. 100 rods of 8 segments on 30 % of the sites, from
# random starts (start i is the same in every arm but `seq2`). The seeds are <first> + 1
# to <first> + <runs>; a pilot takes a <first> that the check does not reach. The states
# are read every 100 MCS, after BURN for all but the last observable:
#   speed    mean rod displacement per MCS over 100 MCS
#   align    mean cosine between a rod's displacement and its tail-to-head direction
#   curve    mean bending energy of a rod, ξ Σ 1/R²
#   length   mean rod length (the sum of the segment distances)
#   vol_sd   standard deviation of the segment volumes
#   split    fraction of segments in more than one piece
#   psi      size of the largest aligned cluster / rods, over the second half of the run
# Arms:
#   seq      SequentialCPM, the reference
#   seq2     SequentialCPM from other starts and seeds: the positive control (must pass)
#   w0       SequentialCPM without propulsion (ω = 0): a negative control (must fail), and
#            the size of the propulsion's own effect
#   w80      SequentialCPM with ω × 0.8: a negative control near the margin (must fail)
#   cb_cpu   CheckerboardCPM on the CPU
#   cb       CheckerboardCPM on the GPU, Float32
# Two rules per observable, from docs/design/research/parallel-mechanisms.md §5.11:
#   margin   the 95 % bootstrap interval of the ratio to seq lies inside 1 ± 5 % (kinetic:
#            speed, split, psi) or 1 ± 2 % (static); "unresolved" when the half-width of
#            the interval is above half the margin
#   effect   |arm − seq|, at the 97.5 % quantile of its bootstrap, is at most 20 % of
#            |w0 − seq| (only where w0 differs from seq by more than 5 standard errors)
using PottsDynamics, PottsModels, PottsModels.Analysis, Random, Printf
using Statistics: mean, std, quantile
const NRUN = parse(Int, ARGS[1])
const OUT = expanduser(ARGS[2])
const USE = String.(split(get(ARGS, 3, "seq,seq2,w0,w80,cb_cpu,cb"), ','))
const NMCS = parse(Int, get(ARGS, 4, "5000"))
const FIRST = parse(Int, get(ARGS, 5, "0"))
"cb" in USE && using AMDGPU
const EVERY = 100
const BURN = min(500, NMCS ÷ 5)
const SEGMENTS, RODS, DENSITY = 8, 100, 0.3
const ω0, ξ0 = 0.5, 300.0
const METRICS = (:speed, :align, :curve, :length, :vol_sd, :split, :psi)
const MARGIN = Dict(
    :speed => 0.05, :align => 0.02, :curve => 0.02, :length => 0.02, :vol_sd => 0.02,
    :split => 0.05, :psi => 0.05
)
# (name, algorithm, on the GPU, ω, offset of the start seeds)
const ARMS = [
    ("seq", SequentialCPM(), false, ω0, 0), ("seq2", SequentialCPM(), false, ω0, 50_000),
    ("w0", SequentialCPM(), false, 0.0, 0), ("w80", SequentialCPM(), false, 0.8ω0, 0),
    ("cb_cpu", CheckerboardCPM(), false, ω0, 0), ("cb", CheckerboardCPM(), true, ω0, 0),
]
all(in(first.(ARMS)), USE) || error("unknown arm in $USE")
mkpath(OUT)
const SYS = StarrussMyxobacteria(;
    name = :rods, lattice = starruss_dims(SEGMENTS, DENSITY; rods = RODS)
)
start(i) = starruss_state(SYS; rods = RODS, segments = SEGMENTS, seed = 113_000_000 + i)
const RODCELLS = [collect((r - 1) * SEGMENTS .+ (1:SEGMENTS)) for r in 1:RODS]

function observables(sol, lat)
    Symbol(sol.retcode) === :Success || error("a run failed: $(sol.retcode)")
    σs = [Array(ownership(u)) for u in sol.u]
    x = [rod_centroids(σ, lat, RODCELLS) for σ in σs]
    kept = findall(>=(BURN), sol.t)
    late = findall(>=(NMCS ÷ 2), sol.t)
    moves = [rod_motion(x[k], x[k + 1], lat, EVERY) for k in kept[1:(end - 1)]]
    shapes = [rod_shape(p, lat) for k in kept for p in x[k]]
    n = RODS * SEGMENTS
    vols = Float64[v for k in kept for v in Array(volumes(sol.u[k]))[1:n]]
    return Dict(
        :speed => mean(m.speed for m in moves),
        :align => mean(m.propulsion_alignment for m in moves),
        :curve => ξ0 * mean(s.curvature² for s in shapes),
        :length => mean(s.length for s in shapes), :vol_sd => std(vols),
        :split => mean(split_segments(σs[k], lat; neighborhood = Hex(1)) for k in kept) / n,
        :psi => mean(largest_cluster_fraction(aligned_clusters(x[k], lat)) for k in late)
    )
end

const RES = Dict{String, Vector{Dict{Symbol, Float64}}}()
for (a, (name, alg, gpu, ω, shift)) in enumerate(ARMS)
    name in USE || continue
    T = gpu ? Float32 : Float64
    kw = gpu ? (; backend = ROCBackend()) : (;)
    seed(i) = 313_000_000 + 1_000_000a + FIRST + i
    base = PottsProblem(SYS, [start(shift); :ω => ω], (0, NMCS); seed = seed(0), T)
    # compile outside the timed ensemble
    warm = EnsembleProblem(remake(base; tspan = (0, 2)))
    solve(warm, alg; trajectories = gpu ? 2 : 1, saveat = 1, kw...)
    ens = EnsembleProblem(
        base;
        prob_func = (q, ctx) -> remake(
            q; u0 = [start(shift + FIRST + ctx.sim_id); :ω => T(ω)],
            seed = seed(ctx.sim_id)
        ),
        output_func = (sol, ctx) -> (observables(sol, base.lattice), false)
    )
    wall = @elapsed sol = solve(
        ens, alg; trajectories = NRUN, saveat = 0:EVERY:NMCS, kw...
    )
    v = sol.u
    RES[name] = v
    open(joinpath(OUT, "$name.tsv"), "w") do io
        println(io, join(("seed", METRICS...), '\t'))
        for i in 1:NRUN
            println(io, join((seed(i), (v[i][m] for m in METRICS)...), '\t'))
        end
    end
    @printf(
        "%-7s wall %7.1f s for %d runs of %d MCS on %d threads (%.2f ms per run and MCS)\n",
        name, wall, NRUN, NMCS, Threads.nthreads(), 1.0e3 * wall / NRUN / NMCS
    )
    flush(stdout)
end

# mean(b) of bootstrap resamples of the seeds
resample(rng, x) = mean(rand(rng, x, length(x)))
se2(x) = length(x) > 1 ? std(x)^2 / length(x) : 0.0
function verdicts(name, m; n = 4000, rng = Xoshiro(20261225))
    x, y = [d[m] for d in RES[name]], [d[m] for d in RES["seq"]]
    boot = [(resample(rng, x), resample(rng, y)) for _ in 1:n]
    r, δ = [a / b for (a, b) in boot], [abs(a - b) for (a, b) in boot]
    lo, hi = quantile(r, 0.025), quantile(r, 0.975)
    ϵ = MARGIN[m]
    margin = if lo >= 1 - ϵ && hi <= 1 + ϵ
        "PASS"
    elseif hi < 1 - ϵ || lo > 1 + ϵ
        "FAIL"
    else
        "UNDECIDED"
    end
    (hi - lo) / 2 <= ϵ / 2 || (margin *= " (unresolved)")
    effect = "-"
    if haskey(RES, "w0") && name != "w0"
        z = [d[m] for d in RES["w0"]]
        size = abs(mean(z) - mean(y))
        if size > 5 * sqrt(se2(z) + se2(y))
            effect = quantile(δ, 0.975) <= 0.2 * size ? "PASS" : "FAIL"
        end
    end
    return (mean(x), mean(y), mean(x) / mean(y), lo, hi, margin, effect)
end
if haskey(RES, "seq")
    open(joinpath(OUT, "compare.tsv"), "w") do io
        println(
            io, join(
                ("arm metric mean_arm mean_seq ratio lo hi margin effect" |> split),
                '\t'
            )
        )
        for (name, _...) in ARMS, m in METRICS
            (haskey(RES, name) && name != "seq") || continue
            v = verdicts(name, m)
            println(io, join((name, m, v...), '\t'))
            @printf(
                "%-7s %-7s arm %9.4g  seq %9.4g  r %.3f [%.3f, %.3f]  margin %s, \
                    effect %s\n",
                name, m, v...
            )
        end
    end
end
