# The pre-registered calibration and reproduction protocol of the segmented-rod model of
# Starruß et al. (2007): the jobs of every stage, one run of a job, and the decision rules.
# The candidates, targets and rules are those of
# docs/design/research/model-specs/13_starruss_myxobacteria.md §8b.2, fixed before any run.
# `run.jl` runs the jobs and `evaluate.jl` applies the rules.
#
# Targets are values read from the figures of the paper by the spec (±0.02 in Ψ̄, ±0.01 in
# velocity). `nothing` marks a point that the spec gives only as part of a range; such a
# point is scored against the range, or not at all.
module Protocol13
using PottsDynamics, PottsModels, PottsModels.Analysis
using Statistics: mean, std

# ------------------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------------------
const SEGMENTS = (3, 4, 5, 6, 8, 12, 16, 20)
κ(s) = sqrt(3) / 2 * s                             # inferred from the figures (P-S3)
# Fig 5a, nodes per 100 MCS; the spec states the ends and s = 8
const FIG5A = Dict(3 => 1.9, 4 => 1.91, 8 => 1.81, 16 => 1.74, 20 => 1.74)
# Fig 5b: values up to s = 6, then a plateau at 0.68 to 0.73
const FIG5B = Dict(
    3 => (0.36, 0.36), 4 => (0.54, 0.54), 5 => (0.61, 0.61), 6 => (0.75, 0.75),
    8 => (0.68, 0.73), 12 => (0.68, 0.73), 16 => (0.68, 0.73), 20 => (0.68, 0.73)
)
# Fig 2 at s = 12: MCS => (bending energy, tolerance)
const FIG2 = Dict(500 => (40, 8), 2000 => (18, 6), 4000 => (10, 5), 6000 => (3, 3))
# Fig 8 left, Ψ̄ over SEGMENTS
const FIG8 = Dict(
    0.1 => (0.07, 0.09, 0.15, 0.21, 0.18, 0.24, 0.19, 0.21),
    0.2 => (0.14, 0.21, 0.42, 0.61, 0.59, 0.6, 0.61, 0.53),
    0.3 => (0.36, 0.5, 0.79, 0.9, 0.89, 0.86, 0.78, 0.66)
)
const FIG8_TOLERANCE = Dict(0.1 => 0.07, 0.2 => 0.1, 0.3 => 0.1)
# Fig 8 right, ξ => Ψ̄ (read at ξ ≈ 10, 100, 200, 300, 600, 1000, 2000; the screen runs 25
# for the first point, which has no target of its own)
const FIG8_XI = Dict(
    100 => 0.39, 200 => 0.55, 300 => 0.63, 600 => 0.65, 1000 => 0.77, 2000 => 0.7
)
const XI = (25, 100, 200, 300, 600, 1000, 2000)

# ------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------
# The contact neighborhoods of S-S2: shells 1 + 2, shell 2 only, shells 1 to 3
const SHELLS = Dict(
    "n12" => NeighborOrder(2),
    "n6" => Stencil([(1, 1), (-1, -1), (2, -1), (-2, 1), (1, -2), (-1, 2)]),
    "n18" => NeighborOrder(3)
)
# The pinned head of the snake test, S-S5: `:frozen` (P1) no copy changes the head;
# `:tether` (P2) the head's centroid is held at (x₀, y₀) by `k |S₁ − S₁⁰|²`, whose exact
# change under a copy is written as a drive; `:passive` (P3, the negative control) the head
# only loses its propulsion.
@potts_model PinnedRod begin
    @structural_parameters begin
        lattice = (120, 120)
        contact_shell = NeighborOrder(2)
        chord = :unit
        pin = :tether
    end
    @extend ν, chain, ω = base = StarrussMyxobacteria(; lattice, contact_shell, chord)
    @parameters begin
        k = 10.0
        x₀ = 0.0                                   # Cartesian
        y₀ = 0.0
    end
    head(c) = (c != 0) & (ν[c] == 1)
    # the centroid of c in the plane before the copy, and its shift
    tether(c) = ifelse(
        head(c),
        k * (
            displacement(c, 1) * (2 * (centroid(c, 1) - x₀) + displacement(c, 1)) +
                displacement(c, 2) * (2 * (centroid(c, 2) - y₀) + displacement(c, 2))
        ), 0.0
    )
    # d ⋅ θ of the head, which the base's drive contains
    arm(c) = separation(c, next(chain, next(chain, c)))
    push(c) = ifelse(
        head(c),
        ω * (arm(c)[1] * direction[1] + arm(c)[2] * direction[2]) /
            (chord === :unit ? sqrt(max(arm(c)[1]^2 + arm(c)[2]^2, 1.0e-12)) : 1.0), 0.0
    )
    if pin === :frozen
        @constraint (ν[old] != 1) & (ν[new] != 1)
    elseif pin === :tether
        @drive copy => tether(old) + tether(new)
    else
        @drive copy => push(old) + push(new)
    end
end

# ------------------------------------------------------------------------------------------
# Jobs: one NamedTuple per run
# ------------------------------------------------------------------------------------------
const BOX = (120, 120)                             # the single-rod runs
const SINGLE_MCS, RELAX_MCS, PIN_MCS = 20_000, 6_000, 7_850
const WARMUP, MEASURE, PSI_EVERY = 20_000, 50_000, 500
const FIXED_SITES = 144_000                        # the fixed lattice of convention C1

job(stage, kind; key, seed, chord = "unit", shell = "n12", kw...) =
    (; stage, kind, key = "$(stage)_$(key)_r$(seed)", seed, chord, shell, kw...)
# S-S1: the unit and the raw chord at s = 8
theta_jobs() = [
    job(:theta, :track; key = chord, seed, chord, segments = 8, mcs = SINGLE_MCS)
        for chord in ("unit", "raw") for seed in 1:15
]
# S-S2 with S-S4: the relaxation of Fig 2 and the velocity and efficiency of Fig 5
shell_jobs(chord) = [
    [
        job(
            :shell, :relax; key = "relax_$shell", seed, chord, shell, segments = 12,
            mcs = RELAX_MCS
        )
            for shell in ("n12", "n6", "n18") for seed in 1:10
    ];
    [
        job(
            :shell, :track; key = "track_$(shell)_s$s", seed, chord, shell, segments = s,
            mcs = SINGLE_MCS
        )
            for shell in ("n12", "n6", "n18") for s in SEGMENTS for seed in 1:15
    ]
]
# S-S5: the pinned head of Fig 3
pin_jobs(chord, shell) = [
    job(
        :pin, :pin; key = "$(pin)_s$s", seed, chord, shell, segments = s, pin,
        mcs = PIN_MCS
    )
        for pin in ("frozen", "tether", "passive") for s in (12, 16) for seed in 1:5
]
# Added on 2026-12-29, before any of its runs. V2 of the spec: the relaxation at a low
# temperature, for which the paper gives no value (kT = 0.2, a quarter of its kT), against
# the runs of S-S2. And the control of the propulsion, ω = 0, at s = 8
control_jobs(chord, shell) = [
    [
        job(
            :control, :relax; key = "cold", seed, chord, shell, segments = 12, kT = 0.2,
            mcs = RELAX_MCS
        ) for seed in 1:10
    ];
    [
        job(
            :control, :track; key = "passive", seed, chord, shell, segments = 8, ω = 0.0,
            mcs = SINGLE_MCS
        ) for seed in 1:15
    ]
]
# S-S3: Fig 8 left under both lattice conventions. C2: 100 rods, the lattice follows the
# density. C1: a fixed lattice, the number of rods follows
# `reps`, `warmup` and `measure` default to the registered values; a run with others is
# provisional, and its records say so
function population_jobs(
        chord, shell; conventions = ("c2", "c1"), reps = 5, warmup = WARMUP,
        measure = MEASURE
    )
    return [
        job(
            :population, :psi; key = "$(c)_d$(round(Int, 100ρ))_s$s", seed, chord, shell,
            segments = s, density = ρ, ξ = 300.0, convention = c,
            rods = c == "c2" ? 100 : round(Int, ρ * FIXED_SITES / (12s)),
            warmup, mcs = warmup + measure
        )
            for c in conventions for ρ in (0.1, 0.2, 0.3) for s in SEGMENTS
            for seed in 1:reps
    ]
end
# Added on 2026-12-29, before its runs: the control of the clusters, rods without propulsion
# at 30 % and s = 8
still_jobs(chord, shell; kw...) = [
    merge(j, (; stage = :still, key = replace(j.key, "population" => "still"), ω = 0.0))
        for j in population_jobs(chord, shell; conventions = ("c2",), kw...)
        if j.density == 0.3 && j.segments == 8
]
# P-S6: Fig 8 right at 20 %, s = 8, and at 30 %, s = 4 and 5
xi_jobs(chord, shell; reps = 5, warmup = WARMUP, measure = MEASURE) = [
    job(
        :xi, :psi; key = "d$(round(Int, 100ρ))_s$(s)_xi$ξ", seed, chord, shell,
        segments = s, density = ρ, ξ = Float64(ξ), convention = "c2", rods = 100,
        warmup, mcs = warmup + measure
    )
        for (ρ, s) in ((0.2, 8), (0.3, 4), (0.3, 5)) for ξ in XI for seed in 1:reps
]
function jobs(stage; chord = "unit", shell = "n12", conventions = ("c2", "c1"), kw...)
    stage == "theta" && return theta_jobs()
    stage == "shell" && return shell_jobs(chord)
    stage == "pin" && return pin_jobs(chord, shell)
    stage == "control" && return control_jobs(chord, shell)
    stage == "population" && return population_jobs(chord, shell; conventions, kw...)
    stage == "still" && return still_jobs(chord, shell; kw...)
    stage == "xi" && return xi_jobs(chord, shell; kw...)
    throw(ArgumentError("unknown stage $stage"))
end

# the options that change the length or the number of the population runs
const LENGTHS = (:reps, :warmup, :measure)
# the setting of a job: all of it but the seed
setting(j) = Base.structdiff(j, (; seed = 0, key = ""))
dims(j) = j.kind === :psi ? starruss_dims(j.segments, j.density; rods = j.rods) : BOX
sites(j) = prod(dims(j))
occupied(j) = 12 * j.segments * (j.kind === :psi ? j.rods : 1)
# Seconds of one SequentialCPM run alone on one thread, from a pilot of 2026-12-25 on
# an AMD Ryzen AI Max+ 395: 49 ns per site and 463 ns per occupied site and MCS
cost(j) = j.mcs * (49 * sites(j) + 463 * occupied(j)) / 1.0e9

# ------------------------------------------------------------------------------------------
# One run
# ------------------------------------------------------------------------------------------
function build(j)
    kw = (;
        name = :rods, lattice = dims(j), contact_shell = SHELLS[j.shell],
        chord = Symbol(j.chord),
    )
    return j.kind === :pin ? PinnedRod(; kw..., pin = Symbol(j.pin)) :
        StarrussMyxobacteria(; kw...)
end
# One system per model and lattice (the generated code is the same for every lattice)
const SYSTEMS = Dict{Any, Any}()
const SYSTEMS_LOCK = ReentrantLock()
system(j) = @lock SYSTEMS_LOCK get!(
    () -> build(j), SYSTEMS, (j.chord, j.shell, dims(j), get(j, :pin, ""))
)
# The start and the placement seed. A placement that jams (long rods at 30 %) is drawn again
# from the run's `:starruss_place` sub-stream, at most 50 times; the seed is recorded
function start(j, sys)
    rep = j.seed
    j.kind === :psi || return (
        starruss_rod_state(
            sys; j.segments, shape = j.kind === :relax ? :bent : :straight,
            angle = 2π * (rep - 1) / 15
        ), 0,
    )
    rng = PottsDynamics.layer_rng(j.seed, :starruss_place)
    for _ in 1:50
        placement = rand(rng, UInt64)
        op = try
            starruss_state(sys; j.rods, j.segments, seed = placement)
        catch e
            (e isa ArgumentError && occursin("jammed", e.msg)) || rethrow()
            continue
        end
        return op, placement
    end
    error("no start for $(j.key): 50 placements jammed")
end
function problem(j; T = Float64, mcs = j.mcs)
    sys = system(j)
    op, placement = start(j, sys)
    extra = Any[]
    for k in (:ξ, :ω, :kT)
        haskey(j, k) && push!(extra, k => j[k])
    end
    lat = Lattice(dims(j); geometry = Hexagonal())
    rods = rod_segments(
        op[findfirst(p -> isequal(p.first, cluster), op)].second,
        op[findfirst(p -> isequal(p.first, :ν), op)].second
    )
    x = rod_centroids(op[1].second, lat, rods)
    if j.kind === :pin
        c = embed(lat, x[1][1])
        append!(extra, [:x₀ => c[1], :y₀ => c[2]])
    end
    prob = PottsProblem(sys, [op; extra], (0, mcs); seed = j.seed, T)
    return prob, lat, rods, placement
end
every(j) = j.kind === :psi ? PSI_EVERY : 10

# The measures of one run, collected state by state: `see(t, σ, volumes)` reads a state, and
# `finish(wall)` returns a dict of numbers and vectors, all plain data
function recorder(j, lat, rods, placement, mcs)
    n = length(rods) * j.segments
    ts, split, com, head, E, ψ = Int[], Int[], NTuple{2, Float64}[], NTuple{2, Float64}[],
        Float64[], Float64[]
    polar, nematic, fold = Float64[], Float64[], Float64[]
    lowest = Ref(typemax(Int))
    function see(t, σ, volumes)
        x = rod_centroids(σ, lat, rods)
        push!(ts, t)
        if j.kind === :psi
            cl = aligned_clusters(x, lat)
            o = orientational_order([first(rod_directions(p, lat)) for p in x])
            push!(ψ, largest_cluster_fraction(cl))
            push!(polar, o.polar)
            push!(nematic, o.nematic)
        else
            p = only(x)
            push!(com, reduce((a, b) -> a .+ b, p) ./ length(p))
            push!(head, first(p))
            shape = rod_shape(p, lat)
            push!(E, 300 * shape.curvature²)
            push!(fold, shape.end_to_end / shape.length)
        end
        if j.kind === :psi || t % 100 == 0
            push!(split, split_segments(σ, lat; neighborhood = Hex(1)))
            lowest[] = min(lowest[], minimum(@view volumes[1:n]))
        end
        return nothing
    end
    # tracks are unwrapped per lattice axis, then put in the plane
    plane(track) = [embed(lat, q) for q in unwrap_track(track, dims(j), true)]
    function finish(wall)
        lowest[] > 0 || error("$(j.key): a segment died")
        out = Dict{String, Any}(
            "placement" => placement, "mcs" => mcs, "wall" => wall, "t" => ts,
            "split" => split, "lowest_volume" => lowest[]
        )
        if j.kind === :psi
            out["warmup"] = j.warmup
            out["psi"], out["polar"], out["nematic"] = ψ, polar, nematic
        else
            out["com"], out["head"], out["E"], out["fold"] = plane(com), plane(head), E,
                fold
        end
        return out
    end
    return see, finish
end

# Run job `j`. `mcs` shortens a pilot.
function run_job(j, alg = SequentialCPM(); T = Float64, mcs = j.mcs, kw...)
    prob, lat, rods, placement = problem(j; T, mcs)
    integ = init(
        prob, alg; save_start = false, save_end = false, save_everystep = false, kw...
    )
    see, finish = recorder(j, lat, rods, placement, mcs)
    look(t) = see(t, Array(ownership(integ.state)), Array(volumes(integ.state)))
    look(0)
    wall = @elapsed for t in 1:mcs
        step!(integ)
        t % every(j) == 0 && look(t)
    end
    return finish(wall)
end

# Run the jobs `js` of one setting (they differ in the seed only) as one `EnsembleBatched`
# on a device, in Float32. The wall time of a run is its share of the batch. The seed of the
# ensemble's own problem is 0, which no job has: CorePotts gives a trajectory with that seed
# another random stream, and its run would not be the run of `run_job`. `backend = nothing`
# and another `alg` and `ensemblealg` run the batch on the CPU.
function run_batch(
        js, backend; mcs = first(js).mcs, alg = CheckerboardCPM(),
        ensemblealg = EnsembleBatched()
    )
    allequal(setting(j) for j in js) ||
        throw(ArgumentError("run_batch: the jobs differ in more than their seed"))
    all(j -> j.seed > 0, js) || throw(ArgumentError("run_batch: a seed must be positive"))
    starts = [problem(j; T = Float32, mcs) for j in js]
    function measure(sol, ctx)
        Symbol(sol.retcode) === :Success ||
            error("$(js[ctx.sim_id].key) ended with $(sol.retcode)")
        _, lat, rods, placement = starts[ctx.sim_id]
        see, finish = recorder(js[ctx.sim_id], lat, rods, placement, mcs)
        foreach((t, u) -> see(Int(t), Array(ownership(u)), Array(volumes(u))), sol.t, sol.u)
        return finish(NaN), false
    end
    ens = EnsembleProblem(
        remake(starts[1][1]; seed = 0);
        prob_func = (_, ctx) -> starts[ctx.sim_id][1], output_func = measure
    )
    kw = backend === nothing ? (;) : (; backend)
    wall = @elapsed sol = solve(
        ens, alg, ensemblealg; trajectories = length(js), saveat = 0:every(first(js)):mcs,
        kw...
    )
    return [merge(r, Dict("wall" => wall / length(js))) for r in sol.u]
end

# ------------------------------------------------------------------------------------------
# Decision rules. `res` maps a job key to the dict of `run_job`; `js` are the jobs.
# ------------------------------------------------------------------------------------------
select(js, res; kw...) = [
    res[j.key] for j in js if haskey(res, j.key) &&
        all(p -> get(j, p.first, nothing) == p.second, pairs(kw))
]
# fraction of sampled frames with a segment in more than one piece
split_frames(rs) = mean(mean(>(0), r["split"]) for r in rs)
speed(r, Δt) = 100 * track_speed(r["com"], Δt ÷ 10, 10)              # nodes per 100 MCS
efficiency(r, Lp) = motion_efficiency(r["com"], Lp; stride = 10)     # 100-MCS path steps

const INTERVALS = (10, 100, 1000)
const PATHS = (90, 180, 360)

# S-S1: reject a chord with more than 1 % split frames, or a speed at s = 8 off by more than
# 30 % at every interval Δt (S-S4 is open at this point)
function theta_table(js, res)
    return map(("unit", "raw")) do chord
        rs = select(js, res; chord)
        v = [mean(r -> speed(r, Δt), rs) for Δt in INTERVALS]
        split = split_frames(rs)
        ok = any(x -> abs(x / FIG5A[8] - 1) <= 0.3, v)
        (; chord, split, speed = v, speed_ok = ok, survives = ok && split <= 0.01)
    end
end

# The distance of x from the range (lo, hi). Without data (NaN) it is Inf, so a path length
# that no run of some rod length reaches cannot be the best fit
band(x, (lo, hi)) = isnan(x) ? Inf : x < lo ? lo - x : x > hi ? x - hi : 0.0

# S-S2 with S-S4: per neighborhood, the mean of the normalized squared errors on Fig 2,
# Fig 5a and Fig 5b at its best Δt and path length. Lowest score wins if it beats the
# runner-up by 20 %
function shell_table(js, res)
    rows = map(("n12", "n6", "n18")) do shell
        relax = select(js, res; shell, kind = :relax)
        energy_at(r, t) = r["E"][findfirst(==(t), r["t"])]
        E = Dict(t => mean(r -> energy_at(r, t), relax) for t in keys(FIG2))
        fig2 = mean(((E[t] - e) / tol)^2 for (t, (e, tol)) in FIG2)
        tracks = Dict(
            s => select(js, res; shell, kind = :track, segments = s) for s in SEGMENTS
        )
        # tolerances: V4 (10 % of the value) and V5 (the published SD, about 0.15)
        fa(Δt) = mean(
            ((mean(r -> speed(r, Δt), tracks[s]) - v) / (0.1v))^2 for (s, v) in FIG5A
        )
        function fb(Lp)
            e = [
                band(mean(filter(!isnan, [efficiency(r, Lp) for r in tracks[s]])), b) / 0.15
                    for (s, b) in FIG5B
            ]
            return mean(abs2, e)
        end
        Δt, Lp = argmin(fa, INTERVALS), argmin(fb, PATHS)
        split = split_frames(reduce(vcat, values(tracks)))
        (;
            shell, fig2, fig5a = fa(Δt), fig5b = fb(Lp), Δt, Lp,
            score = (fig2 + fa(Δt) + fb(Lp)) / 3, split, connected = split <= 0.01, E,
        )
    end
    return rows
end
function shell_winner(rows)
    ok = sort([r for r in rows if r.connected]; by = r -> r.score)
    isempty(ok) && return "none (every candidate fails the connectivity rule)"
    length(ok) == 1 && return ok[1].shell
    return ok[1].score <= 0.8 * ok[2].score ? ok[1].shell :
        "n12 (no clear winner; ask Q-S2)"
end

# S-S5: the head stays within D of its start, and the rod folds (end-to-end distance below
# half its length) by MCS 1500, in at least 4 of 5 runs
function pin_table(js, res)
    return [
        begin
            rs = select(js, res; pin, segments = s)
            drift = [maximum(p -> hypot((p .- r["head"][1])...), r["head"]) for r in rs]
            folds = [any(<(0.5), r["fold"][r["t"] .<= 1500]) for r in rs]
            good = count((drift .<= sqrt(12)) .& folds)
            (; pin, s, drift = maximum(drift), folds = count(folds), good, pass = good >= 4)
        end for pin in ("frozen", "tether", "passive") for s in (12, 16)
    ]
end

# V2: the mean bending energy over the last 1000 MCS of the relaxation, cold and at the
# paper's temperature (`warm`, the runs of S-S2 with the same neighborhood); it passes when
# the cold one is higher by more than 2 standard errors. The control: without propulsion the
# speed over 1000 MCS is below a third of that with it (`driven`)
function control_table(js, res, warm, driven)
    late(r) = mean(r["E"][r["t"] .> RELAX_MCS - 1000])
    cold = [late(r) for r in select(js, res; kind = :relax)]
    hot = late.(warm)
    se = sqrt(std(cold)^2 / length(cold) + std(hot)^2 / length(hot))
    off = [speed(r, 1000) for r in select(js, res; kind = :track)]
    on = [speed(r, 1000) for r in driven]
    return [
        (;
            check = "V2", value = mean(cold), sd = std(cold), reference = mean(hot),
            reference_sd = std(hot), pass = mean(cold) - mean(hot) > 2se,
        ),
        (;
            check = "no propulsion", value = mean(off), sd = std(off), reference = mean(on),
            reference_sd = std(on), pass = mean(off) < mean(on) / 3,
        ),
    ]
end

# Ψ̄ of one run after the warm-up, and whether its halves agree within 0.05
function psi(r)
    v = r["psi"][r["t"] .> get(r, "warmup", WARMUP)]
    h = length(v) ÷ 2
    return (; mean = mean(v), steady = abs(mean(v[1:h]) - mean(v[(h + 1):end])) <= 0.05)
end
# S-S3: every point of Fig 8 left, per convention, and the critical aspect ratio (V11)
function population_table(js, res; conventions = ("c2", "c1"))
    rows = [
        begin
            q = psi.(select(js, res; convention = c, density = ρ, segments = s))
            target = FIG8[ρ][i]
            m = mean(x -> x.mean, q)
            (;
                convention = c, density = ρ, segments = s, κ = κ(s), Ψ = m,
                sd = std([x.mean for x in q]), steady = count(x -> x.steady, q),
                target, pass = abs(m - target) <= FIG8_TOLERANCE[ρ],
            )
        end for c in conventions for ρ in (0.1, 0.2, 0.3) for (i, s) in enumerate(SEGMENTS)
    ]
    summary = map(conventions) do c
        mine = [r for r in rows if r.convention == c]
        κc = [
            steepest_rise([κ(s) for s in SEGMENTS], [r.Ψ for r in mine if r.density == ρ])
                for ρ in (0.1, 0.2, 0.3)
        ]
        (;
            convention = c, rms = sqrt(mean((r.Ψ - r.target)^2 for r in mine)),
            points = count(r -> r.pass, mine), κ_critical = κc,
            critical_ok = all(k -> 3.4 <= k <= 5.2, κc),
        )
    end
    return rows, summary
end
xi_table(js, res) = [
    begin
        q = psi.(select(js, res; density = ρ, segments = s, ξ = Float64(ξ)))
        m = mean(x -> x.mean, q)
        target = get(FIG8_XI, ξ, NaN)
        (;
            density = ρ, segments = s, ξ, Ψ = m, sd = std([x.mean for x in q]), target,
            pass = abs(m - target) <= 0.1,
        )
    end for (ρ, s) in ((0.2, 8), (0.3, 4), (0.3, 5)) for ξ in XI
]
end
