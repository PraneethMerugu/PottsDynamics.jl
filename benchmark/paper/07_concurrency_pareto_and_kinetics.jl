# Figure 5: what the concurrency of `CheckerboardCPM` does to the kinetics and to the
# equilibrium, against `SequentialCPM`.
#
#     julia -t 16 benchmark/paper/07_concurrency_pareto_and_kinetics.jl --backend rocm \
#         --require-gpu --seeds 64
#
# Panels:
#   relaxation   (5A) the time in which droplets of 3:1 become round, for `parts` and
#                `region` (D-437), in 2D and 3D
#   race         (5B) one stiff cell, many of whose copies fall in one phase: the bias of
#                its boundary and of its volume's spread against the time per MCS, for the
#                shipped sweep (`live`), `region = 3`, and two research prototypes that are
#                not in CorePotts, `split` and `claims` (race_variants.jl). The bias of
#                `live` needs a device: a CPU run with 8 threads showed none
#   control      (5B) pairs of runs with one seed that end equal, with a volume energy and
#                with contacts only. Contacts read no cell total, so there is no race
#   global       (5C) `Global(; window = W)` against the exact `Global()`, and the bias of
#                `Local()` in 3D
#
# The unit of replication is a run (a seed), never a cell: the cells of one run share its
# draws. Each arm has `--seeds` runs, and no two arms share a seed. A row holds the mean of
# an arm, or its ratio to `SequentialCPM`, with a 95 % percentile bootstrap interval over
# runs. `seq2`, SequentialCPM on other seeds, is the control: its interval should hold 1.
include("common.jl")
const RUN =
    PaperBench.start(ARGS; name = "07_concurrency_pareto_and_kinetics", pin = :none)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")
include("race_variants.jl")
using Random: MersenneTwister
using Statistics: mean, std
using PottsDynamics.CorePotts: EnsembleBatched
using PottsDynamics: Global, Local, Periodic, Simple

const SMOKE = RUN.smoke
const T = float_type(RUN)
const BOOT = 2000

# ---------------------------------------------------------------------------------------
# Statistics over runs

"""The 95 % percentile bootstrap interval of `f(xs…)`, each sample resampled on its own."""
function bootstrap(f::F, seed, xs::AbstractVector{<:Real}...) where {F}
    rng = MersenneTwister(seed)
    draws = [f(map(x -> rand(rng, x, length(x)), xs)...) for _ in 1:BOOT]
    filter!(isfinite, draws)
    isempty(draws) && return (NaN, NaN)
    return (PaperBench.quantile(draws, 0.025), PaperBench.quantile(draws, 0.975))
end
ratio(x, y) = mean(x) / mean(y)

# The rows of one observable of an arm: its mean, and its ratio to the reference. `n_blocks`
# is the number of runs with a value, `trajectories` that of all runs, and the note says how
# many were left out
function observable!(run, name, x, ref; unit = "1", note = "", cols...)
    keep(v) = filter(isfinite, v)
    lost = count(!isfinite, x)
    x = keep(x)
    add(note, n, who) = n == 0 ? note :
        join(filter(!isempty, [note, "$n $who without a value left out"]), "; ")
    note = add(note, lost, "runs")
    if isempty(x)
        row!(run; status = "failed", metric = name, note, cols...)
        return nothing
    end
    lo, hi = bootstrap(mean, run.seed, x)
    n_blocks = length(x)
    row!(
        run; metric = name, value = mean(x), value_lo = lo, value_hi = hi, unit, n_blocks,
        note, cols...
    )
    ref === nothing && return nothing
    r = keep(ref)
    isempty(r) && return nothing
    note = add(note, length(ref) - length(r), "reference runs")
    lo, hi = bootstrap(ratio, run.seed, x, r)
    row!(
        run; metric = "$(name)_ratio", value = ratio(x, r), value_lo = lo, value_hi = hi,
        unit = "1", n_blocks, note, cols...
    )
    return nothing
end

# `R` runs of `prob`, saved at `ts`: one value of `f(solution)` per run. The seeds of arm
# number `arm` start at `arm * 10^5`
function replicates(f::F, run, prob, alg, ts, R, arm::Int) where {F}
    host = on_host(run, alg)
    ens = host ? EnsembleThreads() : EnsembleBatched(; fallback = true)
    ep = EnsembleProblem(
        remake(prob; tspan = (0, last(ts)));
        prob_func = (p, ctx) -> remake(p; seed = run.seed + 100_000 * arm + ctx.sim_id),
        output_func = (s, _) -> begin
            Symbol(s.retcode) === :Success || error("a run ended with $(s.retcode)")
            (f(s), false)
        end
    )
    # a batch holds every saved state of its trajectories until it ends: at most 32 at once
    kw = host ? (;) : (; run.backend, batch_size = min(R, 32))
    return solve(
        ep, alg, ens; trajectories = R, saveat = ts, save_start = false, save_end = false,
        save_everystep = false, kw...
    ).u
end

# ---------------------------------------------------------------------------------------
# 5A: relaxation

@potts_model Droplets begin
    @structural_parameters lattice = (96, 96)
    @kinds medium cell
    @parameters begin
        J = 4.0
        λ = 1.0
        V₀ = 192.0
        T = 10.0
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = Moore(1))
    @energy begin
        cells(cell) => λ * (volume - V₀)^2
        contacts => J
    end
    @sweep Metropolis(; temperature = T)
end

# One box of `box` sites in the middle of each tile of `tile`
function droplets(dims, tile, box)
    σ = zeros(Int32, dims)
    n = dims .÷ tile
    lo = (tile .- box) .÷ 2
    for I in CartesianIndices(σ)
        x = Tuple(I) .- 1
        k = x .÷ tile
        inside = map((a, b, l, w) -> l <= a - b < l + w, x, k .* tile, lo, box)
        all(inside) && (σ[I] = 1 + sum(k .* (1, cumprod(n)[1:(end - 1)]...)))
    end
    return σ
end

# The elongation of a droplet: the long axis' variance over the mean of the others', less 1
# (0 when round). Each tile is measured on its own; a droplet stays in its tile.
function elongation(σ, tile)
    N = ndims(σ)
    ncell = maximum(σ)
    s0, s1 = zeros(ncell), zeros(ncell, N)
    s2 = zeros(ncell, N)
    for I in CartesianIndices(σ)
        c = σ[I]
        c == 0 && continue
        s0[c] += 1
        for d in 1:N
            x = mod(I[d] - 1, tile[d])
            s1[c, d] += x
            s2[c, d] += x^2
        end
    end
    return mean(
        begin
            v = [s2[c, d] / s0[c] - (s1[c, d] / s0[c])^2 for d in 1:N]
            v[1] / mean(v[2:end]) - 1
        end for c in 1:ncell if s0[c] > 0
    )
end

# The first time at which `e` falls to half of `e0`, between two samples by a line
function half_time(ts, e, e0)
    t1, y1 = 0.0, e0
    for (t, y) in zip(ts, e)
        y <= e0 / 2 && return t1 + (t - t1) * (y1 - e0 / 2) / (y1 - y)
        t1, y1 = float(t), y
    end
    return NaN
end

relaxation_arms() = [
    ("seq2", SequentialCPM(), 1),
    ("parts 8, region 1", CheckerboardCPM(; parts = 8, region = 1), 2),
    ("parts 10, region 1", CheckerboardCPM(; parts = 10, region = 1), 3),
    ("parts 8, region 2", CheckerboardCPM(; parts = 8, region = 2), 4),
    ("parts 8, region 3", CheckerboardCPM(; parts = 8, region = 3), 5),
    (
        "parts 8, region 2, switches 4",
        CheckerboardCPM(; parts = 8, region = 2, switches = 4), 6,
    ),
]
relaxation_arms_3d() = [
    ("seq2", SequentialCPM(), 1),
    ("parts 4, region 1", CheckerboardCPM(; parts = 4, region = 1), 2),
    ("parts 6, region 1", CheckerboardCPM(; parts = 6, region = 1), 3),
    ("parts 4, region 2", CheckerboardCPM(; parts = 4, region = 2), 4),
    (
        "parts 4, region 2, switches 8",
        CheckerboardCPM(; parts = 4, region = 2, switches = 8), 6,
    ),
]

function panel_relaxation(run)
    R = run.seeds
    cases = [
        (
            dims = SMOKE ? (48, 48) : (240, 240), tile = (48, 48), box = (24, 8),
            arms = relaxation_arms(), tend = SMOKE ? 40 : 150,
        ),
        (
            dims = SMOKE ? (24, 24, 24) : (72, 72, 72), tile = (24, 24, 24),
            box = (15, 5, 5),
            arms = relaxation_arms_3d(), tend = SMOKE ? 20 : 80,
        ),
    ]
    for c in cases
        name = "droplets_$(length(c.dims))D"
        wanted(run, name) || continue
        σ = droplets(c.dims, c.tile, c.box)
        sys = Droplets(; name = :drops, lattice = c.dims)
        prob = PottsProblem(
            sys, [ownership => σ, kind => fill(:cell, maximum(σ)), :V₀ => prod(c.box)],
            FOREVER; T, run.seed
        )
        # every MCS, for the droplets lose half of their elongation in about 13 to 35 MCS
        ts = 1:(c.tend)
        e0 = elongation(σ, c.tile)
        f(s) = half_time(ts, [elongation(Array(u.ownership), c.tile) for u in s.u], e0)
        cols = (;
            figure = "5A", panel = "relaxation", case = name, model = "Droplets",
            dims = c.dims, sites = prod(c.dims), cells = Int(maximum(σ)), trajectories = R,
            float_type = string(T), seed = run.seed,
        )
        ref = guarded(run; cols...) do
            x = replicates(f, run, prob, SequentialCPM(), ts, R, 0)
            relaxed!(
                run, x, nothing; cols..., variant = "seq",
                where_columns(run, SequentialCPM())...
            )
            return x
        end
        ref === nothing && continue
        for (variant, alg, k) in c.arms
            guarded(run; cols..., variant) do
                x = replicates(f, run, prob, alg, ts, R, k)
                relaxed!(run, x, ref; cols..., variant, where_columns(run, alg)...)
            end
        end
    end
    return nothing
end
# A smoke run is too short for a half time: its rows say so and hold no number
function relaxed!(run, x, ref; cols...)
    if SMOKE && !any(isfinite, x)
        row!(
            run; status = "not_available", metric = "half_time", unit = "MCS", cols...,
            note = "the smoke run ends before the half time"
        )
    else
        observable!(run, "half_time", x, ref; unit = "MCS", cols...)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# 5B: the race

@potts_model StiffCell begin
    @structural_parameters lattice = (96, 96)
    @kinds medium cell
    @parameters begin
        λ = 1.0
        V₀ = 2304.0
        J = 4.0
        T = 10.0
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = Moore(1))
    @energy begin
        cells(cell) => λ * (volume - V₀)^2
        contacts => J
    end
    @sweep Metropolis(; temperature = T)
end
# cells in contact, without a cell total in the energy
@potts_model ContactsOnly begin
    @structural_parameters lattice = (48, 48)
    @kinds medium cell
    @parameters begin
        J = 2.0
        T = 10.0
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = Moore(1))
    @energy contacts => J
    @sweep Metropolis(; temperature = T)
end

function stiff_cell(λ; seed, T)
    σ = zeros(Int32, 96, 96)
    σ[25:72, 25:72] .= 1
    sys = StiffCell(; name = :drop)
    return PottsProblem(sys, [ownership => σ, kind => [:cell], :λ => λ], FOREVER; T, seed)
end
# the pairs of face neighbors with two owners, on the periodic lattice
boundary(σ) = sum(count(σ .!= circshift(σ, ntuple(==(d), ndims(σ)))) for d in 1:ndims(σ))

# Step a run to each of `ts` and return the observables there
function trajectory(go!::F, integ, ts) where {F}
    b, v = Float64[], Float64[]
    for t in ts
        while integ.t < t
            go!()
        end
        why = run_failed(integ)
        why === nothing || error(why)
        σ = Array(integ.state.ownership)
        push!(b, boundary(σ))
        push!(v, count(!=(0), σ))
    end
    return (; boundary = mean(b), volume_sd = std(v), volume = mean(v))
end

const RACE_ARMS = [
    ("live", CheckerboardCPM(), nothing, 2),
    ("region 3", CheckerboardCPM(; region = 3), nothing, 3),
    ("split", CheckerboardCPM(), :split, 4), ("claims", CheckerboardCPM(), :claims, 5),
]
stepper(integ, ::Nothing) = () -> step!(integ)
function stepper(integ, mode::Symbol)
    r = RaceVariants.RaceStepper(integ, mode)
    return () -> RaceVariants.race_step!(r)
end
race_note(mode) = mode === nothing ? "" : "research prototype, not in CorePotts"
# the claims need atomics of 64 bits
refused(run, mode) = mode === :claims && run.backend_name == "metal"

function panel_race(run)
    R = run.seeds
    λs = SMOKE ? (1.0,) : (1.0, 10.0)
    ts = SMOKE ? (2:2:6) : (100:100:1000)
    kw = backend_kw(run)
    for λ in λs
        name = "stiff_cell_λ$(Int(λ))"
        wanted(run, name) || continue
        prob = stiff_cell(λ; run.seed, T)
        cols = (;
            figure = "5B", panel = "race", case = name, model = "StiffCell",
            dims = (96, 96), sites = 96^2, cells = 1, trajectories = R,
            float_type = string(T),
        )
        seq(arm) = replicates(run, prob, SequentialCPM(), ts, R, arm) do s
            σs = [Array(u.ownership) for u in s.u]
            v = [Float64(count(!=(0), σ)) for σ in σs]
            (; boundary = mean(boundary.(σs)), volume_sd = std(v), volume = mean(v))
        end
        write_arm(x, ref; c...) = for (o, unit) in
            ((:boundary, "bonds"), (:volume_sd, "sites"), (:volume, "sites"))
            observable!(
                run, String(o), getfield.(x, o),
                ref === nothing ? nothing : getfield.(ref, o);
                unit, c...
            )
        end
        ref = guarded(run; cols...) do
            x = seq(0)
            host = where_columns(run, SequentialCPM())
            write_arm(x, nothing; cols..., variant = "seq", host...)
            write_arm(seq(1), x; cols..., variant = "seq2", host...)
            return x
        end
        ref === nothing && continue
        for (variant, alg, mode, arm) in RACE_ARMS
            c = (; cols..., variant, algorithm = "CheckerboardCPM", note = race_note(mode))
            if refused(run, mode)
                row!(
                    run; status = "unsupported", c...,
                    note = "Metal has no 64-bit atomics"
                )
                continue
            end
            guarded(run; Base.structdiff(c, (; note = 0))...) do
                x = map(1:R) do r
                    p = remake(prob; seed = run.seed + 100_000 * arm + r)
                    integ = init(p, alg; NOSAVE..., kw...)
                    trajectory(stepper(integ, mode), integ, ts)
                end
                write_arm(x, ref; c...)
                race_time!(run, prob, alg, mode; c...)
            end
        end
    end
    return nothing
end

function race_time!(run, prob, alg, mode; cols...)
    integ = init(prob, alg; NOSAVE..., backend_kw(run)...)
    go! = stepper(integ, mode)
    t = time_blocks(run) do n
        for _ in 1:n
            go!()
        end
        KA.synchronize(run.backend)
    end
    why = run_failed(integ)
    why === nothing || error(why)
    row!(
        run; t.blocks, t.mcs, attempts = attempts_per_mcs(integ), cols...,
        run_columns(integ)..., trajectories = 1
    )
    return nothing
end

function panel_control(run)
    n = SMOKE ? 2 : 32
    nmcs = SMOKE ? 5 : 200
    σ = zeros(Int32, 144, 144)
    for I in CartesianIndices(σ)
        σ[I] = 1 + (I[1] - 1) ÷ 12 + 12 * ((I[2] - 1) ÷ 12)
    end
    start = [ownership => σ, kind => fill(:cell, 144)]
    problems = [
        (
            "contacts only", ContactsOnly(; name = :contacts, lattice = (144, 144)), start,
        ),
        (
            "volume and contacts", StiffCell(; name = :volume, lattice = (144, 144)),
            [start; :V₀ => 144.0; :J => 2.0],
        ),
    ]
    alg = CheckerboardCPM()
    for (case, sys, op) in problems, (variant, a, mode, _) in RACE_ARMS
        wanted(run, "control") || continue
        cols = (;
            figure = "5B", panel = "control", case, model = string(nameof(sys)), variant,
            algorithm = "CheckerboardCPM", dims = (144, 144), sites = 144^2, cells = 144,
            trajectories = n, float_type = string(T),
        )
        if refused(run, mode)
            row!(run; status = "unsupported", cols..., note = "Metal has no 64-bit atomics")
            continue
        end
        guarded(run; cols...) do
            prob = PottsProblem(sys, op, FOREVER; T, run.seed)
            function final(seed)
                integ = init(remake(prob; seed), a; NOSAVE..., backend_kw(run)...)
                go! = stepper(integ, mode)
                foreach(_ -> go!(), 1:nmcs)
                why = run_failed(integ)
                why === nothing || error(why)
                return Array(integ.state.ownership)
            end
            same = count(s -> final(run.seed + s) == final(run.seed + s), 1:n)
            row!(
                run; metric = "equal_pairs", value = same, unit = "of $n", cols...,
                note = join(
                    filter(!isempty, ["$n pairs, $nmcs MCS", race_note(mode)]), "; "
                )
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# 5C: connectivity

# (the rule is a structural parameter, `nothing` for no rule)
@potts_model Connected3D begin
    @structural_parameters begin
        lattice = (24, 24, 24)
        rule = Global()
    end
    @kinds medium cell
    @parameters begin
        J = 4.0
        λ = 1.0
        V₀ = 125.0
        T = 8.0
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = Moore(1))
    @energy begin
        cells(cell) => λ * (volume - V₀)^2
        contacts => J * (1 + (kind != neighbor_kind))
    end
    if rule !== nothing
        @constraint connectivity(cell; rule = rule)
    end
    @sweep Metropolis(; temperature = T)
end

# The share of the cells in more than one face piece, on the periodic lattice
function split_share(σ)
    dims = size(σ)
    seen = falses(dims)
    pieces = zeros(Int, maximum(σ))
    stack = CartesianIndex{ndims(σ)}[]
    units = [CartesianIndex(ntuple(==(d), ndims(σ))) for d in 1:ndims(σ)]
    wrap(I) = CartesianIndex(mod1.(Tuple(I), dims))
    for I in CartesianIndices(σ)
        (σ[I] == 0 || seen[I]) && continue
        pieces[σ[I]] += 1
        seen[I] = true
        push!(stack, I)
        while !isempty(stack)
            J = pop!(stack)
            for e in units, K in (wrap(J + e), wrap(J - e))
                (seen[K] || σ[K] != σ[I]) && continue
                seen[K] = true
                push!(stack, K)
            end
        end
    end
    alive = count(>(0), pieces)
    return count(>(1), pieces) / max(alive, 1)
end

function panel_global(run)
    wanted(run, "global") || return nothing
    R = run.seeds
    L, side = SMOKE ? (16, 4) : (48, 5)
    n = (L - 2) ÷ (side + 1)
    σ = zeros(Int32, L, L, L)
    for I in CartesianIndices(σ)            # cells one site apart, in medium
        x = Tuple(I) .- 2
        all(>=(0), x) || continue
        k = x .÷ (side + 1)
        all(<(n), k) && all(<(side), x .- k .* (side + 1)) || continue
        σ[I] = 1 + k[1] + n * (k[2] + n * k[3])
    end
    ts = SMOKE ? (2:2:4) : (100:50:500)
    windows = SMOKE ? (4,) : (4, 8, 12, 16)
    cb, seq = CheckerboardCPM(), SequentialCPM()
    arms = Any[
        ("Global() control", Global(), seq, 1), ("Global()", Global(), cb, 2),
        ("Local()", Local(), cb, 3), ("Local() sequential", Local(), seq, 4),
        ("Simple()", Simple(), cb, 5), ("no rule", nothing, cb, 6),
    ]
    for W in windows
        push!(arms, ("Global(window = $W)", Global(; window = W), cb, 6 + W))
    end
    cols = (;
        figure = "5C", panel = "global", case = "global_$L", model = "Connected3D",
        dims = (L, L, L), sites = L^3, cells = n^3, trajectories = R,
        float_type = string(T),
    )
    problem(rule) = PottsProblem(
        Connected3D(; name = :connected, lattice = (L, L, L), rule),
        [ownership => σ, kind => fill(:cell, n^3), :V₀ => Float64(side^3)],
        FOREVER; T, run.seed
    )
    measure(s) = begin
        σs = [Array(u.ownership) for u in s.u]
        v = mean(mean(filter(>(0), Array(u.cell.volume))) for u in s.u)
        (;
            volume = v, surface = mean(boundary.(σs)), split = split_share(last(σs)),
            accepted = s.stats.accepted / last(ts),
            # (`nothing` without a `Global` rule: then no copy is refused for its window)
            deferred = something(s.stats.connectivity_deferred, 0) / last(ts),
        )
    end
    obs = (
        (:volume, "sites"), (:surface, "bonds"), (:split, "1"), (:accepted, "1/MCS"),
        (:deferred, "1/MCS"),
    )
    write_arm(x, ref; c...) = for (o, unit) in obs
        y = Float64.(getfield.(x, o))
        # shares and counts that can be zero have no ratio
        r = ref === nothing || o in (:split, :deferred) ? nothing :
            Float64.(getfield.(ref, o))
        observable!(run, String(o), y, r; unit, c...)
    end
    ref = guarded(run; cols...) do
        x = replicates(measure, run, problem(Global()), seq, ts, R, 20)
        write_arm(x, nothing; cols..., variant = "reference", where_columns(run, seq)...)
        return x
    end
    ref === nothing && return nothing
    for (variant, rule, alg, k) in arms
        c = (; cols..., variant, where_columns(run, alg)...)
        guarded(run; c...) do
            prob = problem(rule)
            write_arm(replicates(measure, run, prob, alg, ts, R, 20 + k), ref; c...)
            alg isa CheckerboardCPM && bench_solo!(run, prob, alg; c...)
        end
    end
    return nothing
end

function main(run)
    run_panel(panel_relaxation, run, "relaxation"; figure = "5A")
    run_panel(panel_race, run, "race"; figure = "5B")
    run_panel(panel_control, run, "control"; figure = "5B")
    run_panel(panel_global, run, "global"; figure = "5C")
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
