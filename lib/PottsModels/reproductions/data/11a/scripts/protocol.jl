# The pre-registered protocol of the Model 11a record (Jafari Nivlouei et al. 2021): the
# arms, the seeds, the run lengths and the targets with their tolerances. It was committed
# before the first pilot run. A tolerance changes only as a new row that gives the reason.
#
# The targets are those of docs/design/research/model-specs/11_multiscale.md §5A. "S1" is
# the paper's S1 Data workbook. A target that a tier does not test is PARKED, never PASS.

const DAY = 1440                       # MCS: 1 MCS = 1 min (p. 13)
const SITE_AREA = 16.0                 # μm² per site
const D_PRINTED = 3750.0               # 10³ μm²/s (Table 2)
# Calibrated once, in closed form, before any run: a round tumor of radius R = 25 sites in a
# vessel mesh of 115 × 100 sites reaches T_hyp at its center when
# β_P R² (1 + 2 ln(R_v/R)) / (4 D) = S_n − T_hyp, with π R_v² = 115 · 100. The paper puts
# the first hypoxic cells at a diameter of about 200 μm (p. 18). This gives D = 25.5.
const D_EFFECTIVE = 25.0

struct Job
    arm::Symbol
    seed::Int
    days::Float64
    p::Vector{Pair{Symbol, Float64}}
end
function jobs(tier)
    tier in (:pilot, :full) || error("the tier is pilot or full, got $tier")
    days, n = tier === :pilot ? (6.0, 3) : (15.0, 8)
    out = [Job(:effective, 1100 + s, days, [:D_n => D_EFFECTIVE]) for s in 1:n]
    # the printed constant: no cell becomes hypoxic, so nothing sprouts
    append!(
        out, [
            Job(:printed, 1200 + s, tier === :pilot ? 3.0 : days, [:D_n => D_PRINTED])
                for s in 1:(tier === :pilot ? 1 : n)
        ]
    )
    # RTK clamped off from day 3, 5 or 6 (p. 28); the run to that day repeats the
    # `effective` arm of the same seed
    if tier === :full
        for d in (3, 5, 6), s in 1:n
            push!(
                out, Job(
                    Symbol(:therapy, d), 1100 + s, d + 6.0,
                    [:D_n => D_EFFECTIVE, :therapy => Float64(d * DAY)]
                )
            )
        end
        # T_V out of reach: no endothelial cell activates (no angiogenesis)
        append!(
            out, [
                Job(:no_angio, 1300 + s, days, [:D_n => D_EFFECTIVE, :T_V => 1.0e9])
                    for s in 1:n
            ]
        )
        append!(
            out, [
                Job(:high_T_V, 1400 + s, 8.0, [:D_n => D_EFFECTIVE, :T_V => 1.5e-3])
                    for s in 1:n
            ]
        )
    else
        push!(
            out, Job(
                :therapy3, 1101, 4.0, [:D_n => D_EFFECTIVE, :therapy => 3.0 * DAY]
            )
        )
    end
    return out
end
key(j::Job) = string(j.arm, "_s", j.seed)

# id, quantity of analyze.jl, paper value, low, high, source
const TARGETS = [
    ("V11a-4 diameter day 2 (μm)", :diameter_2, 100.0, 80.0, 120.0, "Fig 6 caption"),
    ("V11a-4 diameter day 3 (μm)", :diameter_3, 142.0, 113.6, 170.4, "Fig 6 caption"),
    ("V11a-4 first necrotic cell (day)", :necrosis_day, 5.0, 4.0, 6.0, "Fig 6F"),
    ("V11a-5 radius 1.5 d (μm)", :radius_1_5, 43.2, 34.6, 51.8, "S1 Figure 5"),
    ("V11a-5 radius 2.5 d (μm)", :radius_2_5, 73.1, 58.5, 87.7, "S1 Figure 5"),
    ("V11a-5 radius 4.5 d (μm)", :radius_4_5, 113.6, 90.9, 136.3, "S1 Figure 5"),
    ("V11a-5 radius 6.0 d (μm)", :radius_6_0, 128.4, 102.7, 154.1, "S1 Figure 5"),
    ("V11a-6 doubling time days 0–4 (d)", :doubling, 1.03, 0.7725, 1.2875, "S1 Figure 9"),
    ("V11a-6 area day 1 (μm²)", :area_1, 3968.0, 2976.0, 4960.0, "S1 Figure 9"),
    ("V11a-6 area day 2 (μm²)", :area_2, 7888.0, 5916.0, 9860.0, "S1 Figure 9"),
    ("V11a-6 area day 3 (μm²)", :area_3, 15504.0, 11628.0, 19380.0, "S1 Figure 9"),
    ("V11a-6 area day 4 (μm²)", :area_4, 29952.0, 22464.0, 37440.0, "S1 Figure 9"),
    ("V11a-6 area day 5 (μm²)", :area_5, 45424.0, 29525.6, 61322.4, "S1 Figure 9"),
    ("V11a-6b viable cells day 1", :viable_1, 6.0, 4.5, 7.5, "S1 Figure 10"),
    ("V11a-6b viable cells day 2", :viable_2, 12.0, 9.0, 15.0, "S1 Figure 10"),
    ("V11a-6b viable cells day 3", :viable_3, 24.0, 18.0, 30.0, "S1 Figure 10"),
    ("V11a-6b viable cells day 4", :viable_4, 41.5, 31.125, 51.875, "S1 Figure 10"),
    ("V11a-2 sprout speed, first 2 h (μm/h)", :speed_2h, 25.1, 17.7, 32.5, "Table 3"),
    ("V11a-2 sprout speed, 10 h (μm/h)", :speed_10h, 12.6, 9.4, 15.8, "Table 3"),
]
const PARKED = [
    ("V11a-2b no-signaling ablation", "needs a rule for the model without signaling"),
    ("V11a-3 high T_V", "FULL tier only"),
    ("V11a-6 days 8–15 and ratio with/without angiogenesis", "FULL tier only"),
    (
        "V11a-7 avascular growth",
        "set-up not described in the paper; host cells have no parameters",
    ),
    ("V11a-8 vascular growth with host cells", "no parameters for host cells in the paper"),
    ("V11a-9 vascularization density", "the x axis of Fig 15 is not defined"),
    ("V11a-10 therapy plateau", "FULL tier only; the removal rule is not stated"),
    ("V11a-11 sensitivity boundaries", "FULL tier only"),
]
