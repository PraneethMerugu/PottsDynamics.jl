# The pre-registered protocol of the Model 07 record (Bauer, Jackson & Jiang 2007): the
# screens and their rule, the arms, the seeds and the targets with their tolerances. It was
# committed before the first run of the record. A tolerance changes only as a new row that
# gives the reason, and no parameter is fitted to a target.
#
# Exploratory runs came before it (the model tests, and 398 MCS runs with the seeds 1 and
# 901). They showed sprouts shorter and wider than in the paper. No parameter, target or
# tolerance was changed because of them, and the record uses none of those runs.
#
# The targets are those of docs/design/research/model-specs/07_bauer2007_sprouting.md §5.

const DAY = 24                          # MCS: 1 MCS = 1 h (p. 3112)
const T_LATE, T_EARLY = 398, 225        # 16.6 and 9.4 days (Figs. 3, 4, 6 and 7)
const PRINTED = [:γ_e => 1.0, :γ_t => 1.2]         # Table 1; Figs. 3 and 5 use 0.7 and 0.8
const BOUND = [:D_V => 0.0, :λ_V => 0.0]           # VEGF bound to the matrix, no source

struct Job
    arm::Symbol
    seed::Int
    mcs::Int
    state::NamedTuple                    # keywords of `bauer2007_state`
    model::NamedTuple                    # structural keywords of `Bauer2007`
    p::Vector{Pair{Symbol, Float64}}
end
key(j::Job) = string(j.arm, "_s", j.seed)

# ------------------------------------------------------------------------------------------
# Stage 1: the screens T1 (adhesion order) and T5 (Eq. 3) of spec §8b.3, on two stromas.
# A candidate passes when the mean diameter with fibers and tissue is 11 to 18 μm, the
# diameter ratio of plain fluid to fibers and tissue is 1.35 ± 0.15, and both mean speeds
# are within 15 % of Table 2. The one with the most passes wins, if it passes at least two
# of the four checks and more than order 2 with `:gain` does. Otherwise that default stays.
# ------------------------------------------------------------------------------------------
const CANDIDATES = [
    :order2_gain => (;), :order1_gain => (; adhesion = 1), :order3_gain => (; adhesion = 3),
    :order2_gain_or_loss => (; chemotaxis = :gain_or_loss),
]
function screens()
    return [
        Job(Symbol(c, :_, name), 2000 + 20i + 10k + s, T_LATE, state, model, [])
            for (i, (c, model)) in enumerate(CANDIDATES)
            for (k, (name, state)) in
            enumerate((:full => (;), :none => (; fibers = false, tissue = false)))
            for s in 1:3
    ]
end

# ------------------------------------------------------------------------------------------
# Stage 2: the sweep, with the winner of stage 1 as `base`. The stroma is the same in every
# arm but `stromas`, as in the paper; the seed drives the copies.
# ------------------------------------------------------------------------------------------
function sweep(base::NamedTuple)
    out = Job[]
    function arm!(name, k, n, mcs; state = (;), model = (;), p = [], each = s -> state)
        for s in 1:n
            push!(out, Job(name, 100k + s, mcs, each(s), merge(base, model), p))
        end
        return nothing
    end
    # H3, Table 2: the composition of the stroma
    arm!(:full, 1, 12, T_LATE)                      # also H2: d_p = 16 sites (8.9 μm)
    arm!(:fibers, 2, 12, T_LATE; state = (; tissue = false))
    arm!(:tissue, 3, 12, T_LATE; state = (; fibers = false))
    arm!(:none, 4, 12, T_LATE; state = (; fibers = false, tissue = false))
    # H2, Fig. 5: where cells proliferate
    arm!(:prolif_tip, 5, 12, T_LATE; p = [:d_p => 0.0])
    arm!(:prolif_48, 6, 12, T_LATE; p = [:d_p => 48.0])
    arm!(:prolif_base, 7, 12, T_LATE; p = [:d_p => 1.0e3])
    arm!(:prolif_and_migrate, 8, 12, T_LATE; p = [:d_p => 0.0, :both => 1.0])
    arm!(:no_degradation, 9, 12, T_LATE; p = [:k_deg => 0.0])
    # H1, Fig. 4: soluble and matrix-bound VEGF, with VEGF-dependent proliferation
    vegf = (; proliferation = :vegf)
    arm!(:shallow, 10, 12, T_EARLY; model = vegf, p = PRINTED)
    arm!(:steep, 11, 12, T_LATE; model = vegf, p = [PRINTED; BOUND])
    # H3, Fig. 7: five buds
    arm!(
        :five_buds, 12, 12, T_LATE; state = (; buds = 5),
        model = (; buds = 5, lattice = (300, 576)), p = PRINTED
    )
    # sensitivity (p. 3118)
    arm!(:stromas, 13, 12, T_LATE; each = s -> (; seed = s + 1))
    arm!(:mu_x10, 14, 6, T_LATE; p = [:μ => -1.5e6])
    # negative controls
    arm!(:no_chemotaxis, 15, 12, T_LATE; p = [:μ => 0.0])
    arm!(:no_vegf, 16, 3, T_LATE; p = [:S => 0.0])
    arm!(:drained, 17, 3, T_LATE; model = vegf, p = [PRINTED; :S => 0.0])
    # readings of the paper that the default does not take
    arm!(:strict_copies, 18, 6, T_LATE; p = [:refill => 0.0])
    arm!(:collective, 19, 6, T_LATE; p = [:γ_m => 0.4, :γ_f => 0.1])
    return out
end

# id, arm, quantity, statistic of the runs, paper, low, high, source
const TARGETS = [
    ("W1 diameter (μm)", :full, :diameter, 14.2, 11.0, 18.0, "p. 3113"),
    ("W2 speed, fibers and tissue (μm/day)", :full, :speed, 6.84, 5.81, 7.87, "Table 2"),
    ("W2 speed, fibers only", :fibers, :speed, 6.33, 5.38, 7.28, "Table 2"),
    ("W2 speed, tissue only", :tissue, :speed, 5.41, 4.6, 6.22, "Table 2"),
    ("W2 speed, plain fluid", :none, :speed, 5.33, 4.53, 6.13, "Table 2"),
    ("W3 diameter, fibers only (μm)", :fibers, :diameter, 14.41, 11.53, 17.29, "Table 2"),
    ("W3 diameter, tissue only", :tissue, :diameter, 19.08, 15.26, 22.9, "Table 2"),
    ("W3 diameter, plain fluid", :none, :diameter, 19.29, 15.43, 23.15, "Table 2"),
    ("W4 speed, proliferation at the tip", :prolif_tip, :speed, 5.64, 4.79, 6.49, "Fig. 5"),
    ("W4 speed, 26.6 μm behind it", :prolif_48, :speed, 7.17, 6.09, 8.25, "Fig. 5"),
    ("W4 speed, at the base", :prolif_base, :speed, 7.05, 5.99, 8.11, "Fig. 5"),
    ("W5 speed, both at the tip", :prolif_and_migrate, :speed, 7.7, 6.93, 8.47, "p. 3115"),
    ("W7 diameter, soluble VEGF (μm)", :shallow, :diameter, 60.0, 45.0, 75.0, "p. 3113"),
    ("W8 diameter, bound VEGF (μm)", :steep, :diameter, 20.0, 15.0, 26.0, "p. 3114"),
    ("W8 fraction of inactive cells", :steep, :inactive, "some", 0.01, 0.5, "p. 3114"),
    ("W7 onset of proliferation (h)", :shallow, :first_cycle, 48.0, 36.0, 60.0, "p. 3113"),
]

# comparisons of arms: id, paper, rule, a function of the per-run values `x(arm, quantity)`
# that returns (value, passes); `required` is the result that a control must show
const MEAN(v) = sum(v) / length(v)
ratio(x, a, b, q) = MEAN(x(a, q)) / MEAN(x(b, q))
within(lo, hi) = r -> (r, lo <= r <= hi)
const COMPARISONS = [
    (
        "W2 fibers raise the speed", "1.18 to 1.28", "1.10 to 1.40", "p. 3117", "",
        x -> within(1.1, 1.4)(ratio(x, :full, :none, :speed)),
    ),
    (
        "W3 plain fluid widens the sprout", "1.36", "1.20 to 1.50", "Table 2", "",
        x -> within(1.2, 1.5)(ratio(x, :none, :full, :diameter)),
    ),
    (
        "W4 tip proliferation slows the sprout", "0.79", "≤ 0.85 of the 26.6 μm speed",
        "Fig. 5", "", x -> within(0, 0.85)(ratio(x, :prolif_tip, :prolif_48, :speed)),
    ),
    (
        "W4 base and 26.6 μm alike", "0.98", "0.95 to 1.05", "Fig. 5", "",
        x -> within(0.95, 1.05)(ratio(x, :prolif_base, :prolif_48, :speed)),
    ),
    (
        "W6 degradation raises the speed", "1.05", "1.02 to 1.10", "p. 3112", "",
        x -> within(1.02, 1.1)(ratio(x, :full, :no_degradation, :speed)),
    ),
    (
        "W7 soluble VEGF: 9.4 days reach as far as 16.6 with bound VEGF", "≈ 1",
        "0.8 to 1.2", "Fig. 4", "",
        x -> within(0.8, 1.2)(ratio(x, :shallow, :steep, :reach)),
    ),
    (
        "W7 soluble VEGF makes the wider sprout", "3.0", "≥ 1.73", "Fig. 4", "",
        x -> within(1.73, Inf)(ratio(x, :shallow, :steep, :diameter)),
    ),
    (
        "W9 branches with fibers only", "some", "> 0 of 12 runs", "Fig. 6b", "",
        x -> (n = count(>(0), x(:fibers, :branches)); (n, n > 0)),
    ),
    (
        "W9 branches with tissue only", "some", "> 0 of 12 runs", "Fig. 6c", "",
        x -> (n = count(>(0), x(:tissue, :branches)); (n, n > 0)),
    ),
    (
        "W9 no branch in plain fluid", "none", "≤ 1 of 12 runs", "Fig. 6d", "",
        x -> (n = count(>(0), x(:none, :branches)); (n, n <= 1)),
    ),
    (
        "W10 neighboring sprouts fuse", "seen", "≥ 1 of 12 runs", "Fig. 7", "",
        x -> (n = count(>(0), x(:five_buds, :fused)); (n, n >= 1)),
    ),
    (
        "W11 μ × 10 speeds the sprout up", "rapid", "≥ 1.5", "p. 3118", "",
        x -> within(1.5, Inf)(ratio(x, :mu_x10, :full, :speed)),
    ),
    (
        "W12 other fiber patterns, speed", "alike", "0.85 to 1.15", "p. 3118", "",
        x -> within(0.85, 1.15)(ratio(x, :stromas, :full, :speed)),
    ),
    (
        "control: W2 speed without chemotaxis", "—", "5.81 to 7.87 μm/day", "p. 3118",
        "FAIL", x -> within(5.81, 7.87)(MEAN(x(:no_chemotaxis, :speed))),
    ),
    (
        "control: a sprout without VEGF", "—", "> 1 cell", "p. 3112", "FAIL",
        x -> (n = maximum(x(:no_vegf, :cells)); (n, n > 1)),
    ),
    (
        "control: W8 active cells when Eq. 1 runs without a source", "—",
        "0.01 to 0.5 inactive", "p. 3114", "FAIL",
        x -> within(0.01, 0.5)(MEAN(x(:drained, :inactive))),
    ),
]
const PARKED = [
    ("W2 whether tissue cells alone change the speed", "the paper reports no difference; \
        n = 12 cannot show equality"),
    ("W11 cell shape with γ_e, J_em, μ / 1000 and kT", "no measure of shape in the paper"),
]
