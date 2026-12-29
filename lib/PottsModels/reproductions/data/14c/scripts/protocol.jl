# The protocol of the chemotaxis study (Dal-Castel et al. 2025, Physica A 666:130524) on
# `DalCastelChemotaxis`: the run set, seeds, recorder, analysis and every band, fixed before
# the runs. `run.jl` makes the tracks on a GPU, `analyze.jl` reduces them to the record and
# its verdicts, and test/reproductions/14c_dalcastel_protocol_tests.jl checks the rules on
# synthetic data.
#
# Run set (Figs 4-8): R = 10, φ_f ∈ {0.05, 0.10, 0.20} × λ_F ∈ {125, 150, 175} ×
# μ ∈ {0, 10⁶}.
#
# | Tier | MCS per run | Replicates | Sample every |
# |---|---|---|---|
# | `pilot` | 2 × 10⁴ | 12 | 10 MCS |
# | `full` | 10⁶ (p. 5) | 10 (p. 6) | 10 MCS |
# | `crr` | 6000, only φ_f = 0.10, λ_F = 125, μ = 0 (Fig 10) | 16 | 1 MCS |
#
# Rules:
# - Stationary part: t > 1000 MCS (the paper states no warm-up; Thomas et al. 2022
#   use 1000).
# - Tracked point: the nucleus centroid in xy, unwrapped, over R, as for Fortuna et al.
#   (2020). The paper does not name it. The combined cytoplasm-nucleus point is info.
# - Polarization: Eq 5, Π = r_CN − r_N, minimum image, over R.
# - V_d: ⟨V_∥⟩ at the smallest recorded δ (Eq 10), with the standard error over replicates.
# - V_T: the mean x velocity over the stationary part, with its standard error. It is the
#   long-time limit that the paper reads from B = V_T² (Eq 12), and it needs no fit. The
#   `full` tier also fits Eq 14. A pilot run is shorter than most taxis times (4 × 10³ to
#   10⁵ MCS), so the pilot fits nothing.
# - ε = V_T/V_d (Eq 13); its error is that of V_T over V_d.
#
# - `bias_y`, the mean of sin θ, is a control: nothing in the model favors a side, so it must
#   be 0. It was added on 2026-12-29, after `CheckerboardCPM` on the CPU was found to drift
#   to +y. It gives no verdict. The CPU runs use `SequentialCPM`, which does not drift.
#
# Verdicts (`pass`, `fail`, or `unresolved` when the error is too large to tell):
#
# | Row | Target | Band |
# |---|---|---|
# | `C1/flat` | μ = 0: flat θ (Fig 5) | |bias| ≤ 3 SE, every moving set |
# | `C1/peak` | μ = 10⁶: θ peaks at 0 (Fig 5) | bias > 3 SE, every moving set |
# | `C1/strong` | the sharpest peak, φ_f = 0.05, λ_F = 125 | bias > 0.3 |
# | `C2` | V_d does not depend on the gradient (Fig 4) | ratio in [0.8, 1.25] |
# | `C3` | ε of Fig 8 and Table S2 | within 0.1; unresolved if SE > 0.1 |
# | `C5`, `C6` | V_d of Tables S2 (μ = 10⁶) and S1 (μ = 0) | within 25 % |
# | `C7` | C_rr < 0 at the shortest lag, along and across Π (Fig 10) | sign, 3 SE |
# | `C7/long` | C_rr along Π > 0 at 100-1000 MCS (Fig 10) | sign, 3 SE |
# | `C8` | φ_f = 0.20, λ_F = 125 stays in place (Fig 6) | √MSD(10⁴ MCS) < 1 R |
module DalCastelProtocol

using PottsDynamics, PottsModels
using PottsDynamics: CorePotts
using PottsModels: Analysis
using Statistics: mean, std

const R = 10
const PHIS = (0.05, 0.1, 0.2)
const LAMBDAS = (125, 150, 175)
const MUS = (0.0, 1.0e6)
const SETS = [(φ, λ, μ) for φ in PHIS for λ in LAMBDAS for μ in MUS]
const WARMUP = 1000
const TIERS = (
    pilot = (; tmax = 20_000, reps = 12, every = 10),
    full = (; tmax = 1_000_000, reps = 10, every = 10),
    crr = (; tmax = 6000, reps = 16, every = 1),
)
const CRR_SET = (0.1, 125, 0.0)
const STILL = (0.2, 125)                                # no fit in the paper (Fig 6)
# The replicate numbers of the tiers do not overlap, so no two runs share a seed
seed(set, tier, k) = 1_430_000_000 + 10_000 * findfirst(==(set), SETS) +
    (full = 0, pilot = 100, crr = 200, sequential = 300)[tier] + k

# Tables S1 (μ = 0) and S2 (μ = 10⁶) of the supplement: V_d and V_T in R/MCS, ε
const PAPER_VD = Dict(
    (0.05, 125, 0.0) => 5.32e-4, (0.05, 150, 0.0) => 7.31e-4, (0.05, 175, 0.0) => 7.37e-4,
    (0.1, 125, 0.0) => 3.81e-4, (0.1, 150, 0.0) => 8.06e-4, (0.1, 175, 0.0) => 9.65e-4,
    (0.2, 150, 0.0) => 4.86e-4, (0.2, 175, 0.0) => 8.64e-4,
    (0.05, 125, 1.0e6) => 5.75e-4, (0.05, 150, 1.0e6) => 7.61e-4,
    (0.05, 175, 1.0e6) => 7.47e-4, (0.1, 125, 1.0e6) => 4.49e-4,
    (0.1, 150, 1.0e6) => 7.83e-4, (0.1, 175, 1.0e6) => 9.72e-4,
    (0.2, 150, 1.0e6) => 5.14e-4, (0.2, 175, 1.0e6) => 9.13e-4,
)
const PAPER_EPS = Dict(
    (0.05, 125) => 0.57, (0.05, 150) => 0.416, (0.05, 175) => 0.267, (0.1, 125) => 0.339,
    (0.1, 150) => 0.274, (0.1, 175) => 0.174, (0.2, 150) => 0.191, (0.2, 175) => 0.134,
)

# ------------------------------------------------------------------------------------------
# The recorded model: the centroids and volumes as cell variables of the cytoplasm, which a
# batch reads on the device

@potts_model Recorded begin
    @structural_parameters begin
        lattice = (59, 59, 21)
        drive = :extension_retraction
        gate = :per_site
    end
    @extend nucleus, lamellipodium = base = DalCastelChemotaxis(; lattice, drive, gate)
    @variables begin
        r_cx(cell) = 0.0
        r_cy(cell) = 0.0
        r_nx(cell) = 0.0
        r_ny(cell) = 0.0
        r_vn(cell) = 0.0
        r_vl(cell) = 0.0
    end
    @after_mcs begin
        r_cx ~ centroid(1)
        r_cy ~ centroid(2)
        r_nx ~ centroid(sibling(nucleus), 1)
        r_ny ~ centroid(sibling(nucleus), 2)
        r_vn ~ volume[sibling(nucleus)]
        r_vl ~ volume[sibling(lamellipodium)]
    end
end

# the value of cell 1, the cytoplasm
first_cell(f::F) where {F} = CorePotts.BatchObservable{Float32}(
    (st, p, ctx, key, mcs, c) -> c == 1 ? Float32(f(st.cell)[c]) : 0.0f0
)
const OBSERVE = (;
    cx = first_cell(c -> c.r_cx), cy = first_cell(c -> c.r_cy),
    nx = first_cell(c -> c.r_nx), ny = first_cell(c -> c.r_ny),
    vc = first_cell(c -> c.volume), vn = first_cell(c -> c.r_vn),
    vl = first_cell(c -> c.r_vl),
)

"""
The problem of the sets with fraction `φ` (they share a lattice). `kw` are `drive` and
`gate`, for the screens of `screens.jl`; the study uses the model's defaults.
"""
function problem(φ, tmax; T = Float32, kw...)
    sys = Recorded(; name = :dalcastel, lattice = dalcastel_dims(R, φ), kw...)
    op = [dalcastel_state(R, φ, sys); :R => Float64(R); :φ_l => φ]
    return PottsProblem(sys, op, (0, tmax); T)
end

# ------------------------------------------------------------------------------------------
# One run, one set

minimum_image(d, L) = d - L * round(d / L)

"""
    stationary(obs, φ) -> (; track, cn, Π)

The stationary part of one recorded run: the nucleus track, the cytoplasm-nucleus track and
the polarization, in units of R.
"""
function stationary(obs, φ)
    L = dalcastel_dims(R, φ)[1]
    w = findall(>(WARMUP), obs.t)
    isempty(w) && throw(ArgumentError("stationary: no sample after MCS $WARMUP"))
    x(s) = Float64.(getfield(obs, s)[w])
    f = x(:vc) ./ (x(:vc) .+ x(:vn))
    Π = collect(
        zip(
            f .* minimum_image.(x(:cx) .- x(:nx), L) ./ R,
            f .* minimum_image.(x(:cy) .- x(:ny), L) ./ R
        )
    )
    raw = Analysis.unwrap_track(collect(zip(x(:nx), x(:ny))), (L, L), true)
    track = [p ./ R for p in raw]
    return (; track, cn = [a .+ b for (a, b) in zip(track, Π)], Π)
end

se(v) = length(v) > 1 ? std(v) / sqrt(length(v)) : NaN
# lags on a logarithmic grid, in samples, up to a tenth of the run
lag_grid(n) = unique(round.(Int, exp10.(range(0, log10(max(1, n ÷ 10)); length = 41))))

"""
    analyze_set(runs, every; fit = false) -> (; row, headings, velocities, msd)

Reduce the replicates of one set (`stationary` outputs) to its numbers. Speeds are in
R/MCS. `fit = true` adds the fit of Eq 14.
"""
function analyze_set(runs, every; fit = false)
    N, Π = [r.track for r in runs], [r.Π for r in runs]
    speed(p, x) = Analysis.velocity_components(p, x, 1; dt = every).parallel
    vd, cn = map(speed, Π, N), [speed(r.Π, r.cn) for r in runs]
    vx = [(x[end][1] - x[1][1]) / ((length(x) - 1) * every) for x in N]
    b = [Analysis.heading_histogram(p).bias for p in Π]
    side = [Analysis.heading_histogram(p; direction = (0.0, 1.0)).bias for p in Π]
    lags = lag_grid(length(first(N)))
    msd = Analysis.mean_squared_displacement(N; lags)
    f = fit ? Analysis.directed_furth_fit(every .* lags, msd) :
        (; S = NaN, D = NaN, P = NaN, V_T = NaN, t_taxis = NaN)
    row = (;
        n = length(runs), V_d = mean(vd), V_d_se = se(vd), V_d_cn = mean(cn),
        V_T = mean(vx), V_T_se = se(vx), eps = mean(vx) / mean(vd),
        eps_se = se(vx) / mean(vd), bias = mean(b), bias_se = se(b), S = f.S, D = f.D,
        P = f.P, V_T_fit = f.V_T, t_taxis = f.t_taxis, bias_y = mean(side),
        bias_y_se = se(side),
    )
    velocities = map(lags) do l
        v = Analysis.velocity_components(Π, N, l; dt = every)
        (;
            delta = l * every, v.parallel, v.perpendicular, v.abs_parallel,
            v.abs_perpendicular,
        )
    end
    return (;
        row, headings = Analysis.heading_histogram(Π), velocities,
        msd = [(; delta = l * every, msd = m) for (l, m) in zip(lags, msd)],
    )
end

"""
    analyze_crr(runs, lags) -> rows of (; lag, parallel, parallel_se, perpendicular, …)

C_rr (Eq 9, Π as printed, not normalized) in R⁴, mean and standard error over replicates.
"""
function analyze_crr(runs, lags)
    cs = [Analysis.displacement_autocorrelation(r.Π, r.track, lags) for r in runs]
    return map(eachindex(lags)) do j
        a, b = [c.parallel[j] for c in cs], [c.perpendicular[j] for c in cs]
        (;
            lag = lags[j], parallel = mean(a), parallel_se = se(a),
            perpendicular = mean(b), perpendicular_se = se(b),
        )
    end
end
const CRR_LAGS = unique(round.(Int, exp10.(range(0, 3; length = 31))))

# ------------------------------------------------------------------------------------------
# Verdicts

within(x, ref, tol) = isfinite(x) && abs(x - ref) <= tol
word(ok) = ok ? "pass" : "fail"

"""
    verdicts(rows, msds, crr) -> Vector of (; id, value, error, paper, band, result)

The verdict rows of the table above. `rows` maps a set to its `row`, `msds` to its `msd`;
`crr` is the output of `analyze_crr`, or empty. Missing sets give no row.
"""
function verdicts(rows, msds, crr)
    V = NamedTuple[]
    add!(id, value, error, paper, band, result) =
        push!(V, (; id, value, error, paper, band, result))
    for φ in PHIS, λ in LAMBDAS
        id = "φ$φ/λ$λ"
        free, led = get(rows, (φ, λ, 0.0), nothing), get(rows, (φ, λ, 1.0e6), nothing)
        if (φ, λ) == STILL
            for μ in MUS
                m = get(msds, (φ, λ, μ), nothing)
                m === nothing && continue
                j = argmin([abs(log(r.delta / 1.0e4)) for r in m])
                d = sqrt(m[j].msd)
                band = "√MSD($(m[j].delta) MCS) < 1 R"
                add!("C8/$id/μ$μ", d, NaN, NaN, band, word(d < 1))
            end
            continue
        end
        for (r, μ, c) in ((free, 0.0, "C6"), (led, 1.0e6, "C5"))
            r === nothing && continue
            ref = PAPER_VD[(φ, λ, μ)]
            ok = within(r.V_d, ref, 0.25ref)
            add!("$c/$id", r.V_d, r.V_d_se, ref, "± 25 %", word(ok))
        end
        if free !== nothing
            ok = abs(free.bias) <= 3 * free.bias_se
            add!("C1/flat/$id", free.bias, free.bias_se, 0.0, "≤ 3 SE", word(ok))
        end
        led === nothing && continue
        ok = led.bias > 3 * led.bias_se
        add!("C1/peak/$id", led.bias, led.bias_se, NaN, "> 3 SE", word(ok))
        (φ, λ) == (0.05, 125) &&
            add!("C1/strong/$id", led.bias, led.bias_se, NaN, "> 0.3", word(led.bias > 0.3))
        ref = PAPER_EPS[(φ, λ)]
        res = led.eps_se > 0.1 ? "unresolved" : word(within(led.eps, ref, 0.1))
        add!("C3/$id", led.eps, led.eps_se, ref, "± 0.1", res)
        free === nothing && continue
        q = led.V_d / free.V_d
        q_se = q * hypot(led.V_d_se / led.V_d, free.V_d_se / free.V_d)
        add!("C2/$id", q, q_se, 1.0, "in [0.8, 1.25]", word(0.8 <= q <= 1.25))
    end
    if !isempty(crr)
        c = first(crr)
        for (n, x, s) in (
                ("parallel", c.parallel, c.parallel_se),
                ("perpendicular", c.perpendicular, c.perpendicular_se),
            )
            add!("C7/$n", x, s, NaN, "< −3 SE at $(c.lag) MCS", word(x < -3s))
        end
        late = [r for r in crr if 100 <= r.lag <= 1000]
        x, s = mean(r.parallel for r in late), mean(r.parallel_se for r in late)
        add!("C7/long", x, s, NaN, "> 3 SE at 100–1000 MCS", word(x > 3s))
    end
    return V
end

end
