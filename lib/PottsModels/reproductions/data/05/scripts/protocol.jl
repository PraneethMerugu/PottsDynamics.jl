# The pre-registered protocol of the Model 05 record (Bauer, Jackson & Jiang 2009): the
# screen of the unstated rules, the arms, the seeds, the run lengths and the targets with
# their tolerances. It was committed before the first registered run. A tolerance changes
# only as a new row that gives the reason.
#
# The targets are V1 to V18 of docs/design/research/model-specs/05_bauer2009_ecm.md §5, with
# the tolerances fixed there on 2026-10-13. A target that is not tested is PARKED.
#
# Seen before the protocol (exploratory, a few runs of 4 to 5 h of a prototype, not in the
# record):
# - with `chemotaxis = :gain` the rear of a cell stays on the wall and the tip advances less
#   than 4 μm in 5 h;
# - with `fluid_matrix = true` cells grow to 1.5 times their target area. The paper marks
#   J_fm "insensitive" and says that cells move on top of the matrix, so the default is
#   `false`;
# - with copies drawn from all neighbors, the tip was about half as fast as the paper's, and
#   just as fast on ρ = 0.975. The law of the 2007 parent paper (an unlike neighbor)
#   replaced them;
# - with that law and `detached = :contact`, one cell clung to the wall for 5 h as a thread
#   4 μm wide, and no cell was recruited. The rule `:center` of spec §8b.3 (S3) was added;
# - with `:center`, one run of 4 h: the tip at 78 μm, 19 cells.
# No parameter value was changed after these runs.

# Amendment of 2026-12-29, after a first screen and a first full tier, before the second:
# - Defect. `detached = :center` measured the distance of the base cell from the center of
#   the wall column and not from its face. The start (9.5 against the radius 9.03) counted
#   as detached while it touched the wall, so that a cell was recruited in the first MCS of
#   every run. It was found because a sprout without recruitment did not move at all. The
#   distance is now taken from the face.
# - Both tiers run again in full, with the same seeds, rules, targets and tolerances. The
#   first results are in `superseded-2026-12-29/`: they are not evidence for the model.
# - The first tier showed that some rows can pass without content: in every run at every ρ
#   the sprout had a branch at 14 h, and the tip had reached the far face, which caps the
#   speed at 11.1 μm/h. Some tip cells were lost there, and counted as a tip at the wall. A
#   lost tip now keeps its last distance. The rows V6c, V7c and V14b were added. No row was
#   removed or loosened. These changes were chosen with the first results known.

# Correction of 2026-12-29, after both tiers, without a new run: the amendment does not stop
# the recruitment in the first MCS. A start that rests is now attached, but by 0.03 sites
# only (9.00 against 9.03), and the first copies move its center farther than that. In 24 of
# 24 starts at ρ = 0.4 the vessel sends a cell in MCS 1, while 6 to 9 sites of the tip cell
# are next to the wall. `:center` is therefore not a literal detachment, in either tier.

const HOUR = 60                             # MCS: 1 MCS = 1 min (p. 5)
const PIXEL = 0.5538                        # μm per site
const RHOS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.975)
const MAIN = (;)                            # the structural defaults of `Bauer2009`

struct Job
    arm::String
    rep::Int
    seed::Int                               # of the run and of its matrix
    mcs::Int
    matrix::Tuple                           # (:random, ρ), (:aligned, ρ, angles), …
    p::Vector{Pair{Symbol, Any}}
    structure::NamedTuple
end
key(j::Job) = string(j.arm, "_r", lpad(j.rep, 2, '0'))

# The screen of the rules that the paper does not state (S1, S3 and S5 of spec §8b.3): the
# neighborhood of the contact energy, the copies that feel the gradient, and when a base
# cell has left the wall. Then one change at a time: 8-connected pieces, and J_fm.
# Those two ran from `EXTRA`, the defaults of `Bauer2009` at the time of the screen.
const EXTRA = (; adhesion = 3, chemotaxis = :gain_or_loss, detached = :center)
const SCREEN = [
    [
        (
            "order$(o)_$(c)_$d", 840, (:random, 0.4), [],
            (; adhesion = o, chemotaxis = c, detached = d),
        ) for o in (2, 1, 3) for c in (:gain_or_loss, :gain) for d in (:contact, :center)
    ];
    ("full_pieces", 840, (:random, 0.4), [], (; EXTRA..., continuity = :full));
    ("fluid_matrix", 840, (:random, 0.4), [], (; EXTRA..., fluid_matrix = true));
]
# (arm, MCS, matrix, parameters, structure); the seeds are 100 · (index of the arm) + rep
const ARMS = [
    # to 20 h: V1 to V5 at ρ = 0.4 (Fig. 1, Table 2), and the arrival at the far face
    ("baseline", 1200, (:random, 0.4), [], (;));
    [("rho_$ρ", 840, (:random, ρ), [], (;)) for ρ in RHOS if ρ != 0.4];
    [
        ("aligned$(name)_$ρ", 840, (:aligned, ρ, angles), [], (;))
            for ρ in (0.2, 0.4, 0.6) for (name, angles) in
            (("0", (0,)), ("90", (90,)), ("0_90", (0, 90)))
    ];
    [("cords_$c", 750, (:cords, c), [], (;)) for c in "ABCDE"];
    [
        ("degrade_$ρ", 840, (:random, ρ), [:degradation => 1.0], (;))
            for ρ in (0.2, 0.4, 0.7, 0.975)
    ];
    [
        ("chi_$x", 840, (:random, 0.4), [:χ => x], (;))
            for x in (1.0e4, 2.8e5, 5.5e5, 8.3e5, 1.4e6, 1.8e6)
    ];
    [("kT_$x", 840, (:random, 0.4), [:T => x], (;)) for x in (0.25, 11.0)];
    [("Jem_$x", 840, (:random, 0.4), [:J_em => x], (;)) for x in (46.0, 200.0)];
    ("random_clock", 840, (:random, 0.4), [:clock₀ => 1.0], (;));
    # negative controls: no chemotaxis, no VEGF at the tumor (so no activation), no
    # recruitment, and a matrix with the same ρ but no fibers
    ("control_no_chemotaxis", 840, (:random, 0.4), [:χ => 0.0], (;));
    ("control_no_vegf", 840, (:random, 0.4), [:S => 0.0, :V => 0.0], (;));
    ("control_no_recruitment", 840, (:random, 0.4), [:recruiting => 0.0], (;));
    ("control_scrambled", 840, (:scrambled, 0.4), [], (;));
]

function jobs(tier)
    tier in (:screen, :full) || error("the tier is screen or full, got $tier")
    arms, tier_offset, n = tier === :screen ? (SCREEN, 9000, 4) : (ARMS, 0, 10)
    return [
        Job(arm, r, tier_offset + 100a + r, mcs, matrix, Pair{Symbol, Any}[p...], s)
            for (a, (arm, mcs, matrix, p, s)) in enumerate(arms) for r in 1:n
    ]
end

# The rule of the screen, fixed before it ran. Each of the 12 combinations is judged by the
# targets below, as means over its 4 runs. The one with the fewest misses becomes the
# default of `Bauer2009` and is the model of every arm. Ties go to the first in SCREEN: its
# order puts the spec's provisional choices first. The last two candidates are reported and
# never chosen. No parameter is screened. The targets V1 to V4 of the record are therefore
# not independent of the screen; every other target is.
const SCREEN_TARGETS = [
    ("speed at 2 h (μm/h)", :speed_2, 11.2, 18.6),
    ("speed at 10 h (μm/h)", :speed_10, 7.8, 13.0),
    ("speed at 14 h (μm/h)", :speed_14, 7.5, 12.5),
    ("thickness at 7.8 h (μm)", :thickness_8, 12.0, 21.0),
    ("cell length at 7.8 h (μm)", :length_8, 10.0, 45.0),
    ("cells at 2 h", :cells_2, 2.0, 4.0),
    ("cells at 4 h", :cells_4, 4.0, 7.0),
    ("recruited by 14 h", :recruited_14, 12.0, 23.0),
]

# Rows on the mean over the runs of one arm: id, arm, quantity of analyze.jl, paper, low,
# high, source
const TARGETS = [
    ("V1a speed at 2 h (μm/h)", "baseline", :speed_2, 14.9, 11.2, 18.6, "Fig. 1A"),
    ("V1b speed at 10 h (μm/h)", "baseline", :speed_10, 10.4, 7.8, 13.0, "Table 2"),
    ("V1c speed at 14 h (μm/h)", "baseline", :speed_14, 10.0, 7.5, 12.5, "Fig. 1A"),
    ("V2 thickness at 8 h (μm)", "baseline", :thickness_8, 16.2, 12.0, 21.0, "Table 2"),
    ("V3a cells at 2 h", "baseline", :cells_2, 3.0, 2.0, 4.0, "p. 6"),
    ("V3b cells at 4 h", "baseline", :cells_4, 5.5, 4.0, 7.0, "p. 6"),
    ("V3c recruited by 14 h", "baseline", :recruited_14, 17.5, 12.0, 23.0, "p. 6"),
    ("V4 cell length at 8 h (μm)", "baseline", :length_8, 27.5, 10.0, 45.0, "Table 2"),
    ("V5 arrival at the far face (h)", "baseline", :arrival, 15.6, 12.0, 20.0, "p. 6"),
    ("V8a thickness, ρ = 0.1 (μm)", "rho_0.1", :thickness_14, 8.0, 0.0, 10.0, "p. 9"),
    ("V8b thickness, ρ = 0.25 (μm)", "rho_0.25", :thickness_14, 12.5, 8.75, 16.25, "p. 9"),
    ("V8c thickness, ρ = 0.7 (μm)", "rho_0.7", :thickness_14, 22.5, 15.75, 29.25, "p. 9"),
    ("V9 length, ρ = 0.975 (μm)", "rho_0.975", :advance_14, 0.0, -10.0, 10.0, "Fig. 3F"),
    ("V11a recruited, cords A", "cords_A", :recruited_12, 15.0, 9.0, 21.0, "Fig. 5A"),
    ("V11b recruited, cords B", "cords_B", :recruited_12, 11.0, 6.6, 15.4, "Fig. 5B"),
    ("V11c recruited, cords C", "cords_C", :recruited_12, 3.0, 1.8, 4.2, "Fig. 5C"),
    ("V11d recruited, cords D", "cords_D", :recruited_12, 19.0, 11.4, 26.6, "Fig. 5D"),
    ("V11e recruited, cords E", "cords_E", :recruited_12, 19.0, 11.4, 26.6, "Fig. 5E"),
    (
        "V13 length, ρ = 0.975 with degradation (μm)", "degrade_0.975", :advance_14, 85.0,
        40.0, Inf, "Fig. 7A",
    ),
]

# Rows that compare arms; analyze.jl computes each one by the rule given here
const COMPARISONS = [
    ("V1d speed falls from 2 h to 14 h", "every step down", "Fig. 1A"),
    ("V6a density of the fastest sprout", "0.3 to 0.4", "Fig. 2A"),
    ("V6b speed at ρ = 0.35 over ρ = 0.8", "> 1.3", "Fig. 2A"),
    ("V6c density of the fastest sprout at 5 h", "0.3 to 0.4", "Fig. 2A"),
    ("V7a density with the most branches", "0.15 to 0.3", "Fig. 2B"),
    ("V7b runs with a branch at ρ ≥ 0.4", "≤ 10 %", "p. 9"),
    ("V7c the peak of V7a is above every ρ ≥ 0.4", "a strict maximum", "Fig. 2B"),
    ("V10a 90° over 0°, ρ = 0.4", "0.4 to 0.75, p < 0.05", "Fig. 4"),
    ("V10b 90° below 0°, ρ = 0.6", "ratio < 1, p < 0.05", "Fig. 4"),
    ("V10c no effect of the angle, ρ = 0.2", "p > 0.05", "Fig. 4"),
    ("V11f order of the recruited cells", "C < B < A < D and E", "Fig. 5"),
    ("V12a degradation, ρ = 0.7", "speed +20 % to +55 %", "Fig. 6"),
    ("V12b degradation, ρ = 0.2", "speed falls", "Fig. 6"),
    ("V14 branches with degradation, ρ = 0.4", "in ≥ 1 run", "Fig. 7C"),
    ("V14b more runs with a branch than without", "more", "Fig. 7C"),
    ("V15 half of the full speed at χ", "7e5 to 1e6", "Fig. 8"),
    ("V16a speed rises with kT", "0.25 < 2.5 < 11", "p. 15"),
    ("V16b no migration at J_em = 200", "advance < 10 μm", "Table 3"),
    ("V18 random clocks change nothing", "p > 0.05: speed, cells", "p. 6"),
]
# each control must fail the check "the sprout advances at ≥ 7.5 μm/h at 14 h", or for
# `control_scrambled` the check "slower or faster than the fibers, p < 0.05" is reported
const CONTROLS = ["control_no_chemotaxis", "control_no_vegf"]
const PARKED = [
    ("V9 loops at ρ = 0.25 only", "the paper shows one example; counts are in runs.tsv"),
    ("V12 ratio at ρ = 0.975", "Figs. 6 and 3F disagree on the run without degradation"),
    ("V16 J_ee and γ_e", "not run: descriptions of shapes, without a measure"),
    ("V17 place of the largest VEGF gradient", "the uptake is too small to move it"),
]
