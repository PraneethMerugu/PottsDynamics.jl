# The pre-registered protocol of the Model 06 record (Jiang et al. 2005): the arms, the run
# lengths and the targets with their tolerances. It was committed before the first
# registered run. A tolerance changes only as a new row that gives the reason.
#
# The targets are those of docs/design/research/model-specs/06_jiang2005_tumor.md §5. Values
# "read from Fig n" were read by eye from the figure and are good to about 10 %. A target
# that the runs do not test is PARKED, never PASS.
#
# This is the second protocol. The first record drew copies from all neighbors, where the
# paper draws from the unlike neighbors (p. 3886). It is in `superseded/`.
#
# What was known before these runs, so that they are registered but not blind:
#
# - The whole first record: 8 of 23 printed rows passed. There was no necrotic core at
#   0.08/5.5 mM and one at 0.28/16.5 mM, a volume of 0.43 of the paper's on day 20, 42 %
#   of the cells in G1, and 99 % of the resting cells stopped by the volume check.
# - Exploratory runs of a reviewer with the unlike draw and the parameters of the first
#   record on this lattice: about 389000 cells at the end, and one run with `ε = 0.5`. On a
#   small lattice all of their 12 founders grew at `ε = 0.1`, and a volume check against the
#   birth volume left fewer cells at rest early on. We were told these results in words, and
#   have not seen the data.
# - No run of this size with the unlike draw and the values below had been made.
#
# `T_m = 5`, `γ = 1` and `ε = 0.3` come from cells.jl and cells.tsv, by rules on single
# cells and small colonies that were committed before their first run. The arm `stiff` has
# the reviewer's values with `ε = 0.1`. `F_LAC` is that of the first protocol: onset.jl does
# not depend on the draw. It lies outside the range of 1.8 to 3.2 of the specification (§8b
# A3).
#
# The targets and tolerances are those of the first protocol. T13 and T14 are new. They are
# statements of the paper about the resting cells (T13: arrest "is not caused by
# restrictions on volumetric expansion"), and the first record would fail T13.

const MCS_PER_DAY = 8                     # 1 MCS = 3 h (p. 3888)
const SPACING = 4.4                       # μm
const F_LAC = 3.4                         # `lactate_factor()` of onset.jl gives 3.43

struct Job
    arm::Symbol
    rep::Int                              # the replica number of the problem (its RNG key)
    days::Int
    p::Vector{Pair{Symbol, Float64}}
end
const RUN_KEY = 2005                      # the `seed` of every problem
const PREDICTION = [:oxy_M => 0.28, :glc_M => 16.5]
const STIFF = [:T_m => 10.0, :γ => 3.0, :ε => 0.1]
# The primary arms are the printed Table 1 at the paper's two conditions. The two arms with
# `f_lac` and the arm `stiff` are sensitivity tests, whose rows have the kind `info` and are
# not counted. The controls start from the calibration condition.
const ARMS = [
    (:printed, 22, Pair{Symbol, Float64}[], 3),
    (:printed_high, 22, PREDICTION, 3),
    (:lactate, 22, [:f_lac => F_LAC], 3),
    (:lactate_high, 22, [PREDICTION; :f_lac => F_LAC], 3),
    # the silent parameters that the review of the first record used with the unlike draw
    (:stiff, 22, STIFF, 3),
    # nothing to live on
    (:no_nutrient, 5, [:oxy_M => 0.0, :glc_M => 0.0], 3),
    # E2F always off: the factor level is 0 and below the threshold in every cell
    (:blocked, 5, [:α => 1.0e3, :θ => 2.0], 3),
    # the network always follows its rule, so E2F is always on
    (:no_arrest, 10, [:θ => -1.0e3], 3),
]
jobs() = [Job(arm, rep, days, p) for (arm, days, p, n) in ARMS for rep in 1:n]
key(j::Job) = string(j.arm, "_r", j.rep)

# id, quantity of analyze.jl, paper value, low, high, source. `day` in a quantity is the
# paper's day: analyze.jl shifts the clock of each run so that its cell number passes 26 at
# day 1.76, the first point of Fig 5a (spec §8b A10).
const CALIBRATION_TARGETS = [
    ("T1 first quiescent cell (day)", :quiescent_day, "before 10", 0.0, 10.0, "Fig 4"),
    ("T1 necrotic core (day)", :necrosis_day, "by 18", 0.0, 18.0, "Fig 4"),
    ("T1 diameter day 10 (μm)", :diameter_10, "430", 344.0, 516.0, "read from Fig 4"),
    ("T1 diameter day 18 (μm)", :diameter_18, "815", 652.0, 978.0, "read from Fig 4"),
    ("T2 end of exponential growth (day)", :slowing_day, "5 to 7", 3.0, 9.0, "p. 3889"),
    ("T3 Gompertz doubling time, cells (h)", :doubling, "8.6 to 9.5", 8.0, 10.5, "p. 3889"),
    ("T5 cells day 3.76", :cells_3_76, "220", 110.0, 330.0, "read from Fig 5a"),
    ("T5 cells day 5.85", :cells_5_85, "1200", 600.0, 1800.0, "read from Fig 5a"),
    ("T5 cells day 10", :cells_10, "1.4e4", 7.0e3, 2.1e4, "read from Fig 5a"),
    ("T5 cells day 15", :cells_15, "4.2e4", 2.1e4, 6.3e4, "read from Fig 5a"),
    ("T5 cells day 20", :cells_20, "8e4", 4.0e4, 1.2e5, "read from Fig 5a"),
    ("T5 volume day 20 (μm³)", :volume_20, "3.5e8", 1.75e8, 5.25e8, "read from Fig 5b"),
    ("T6 G1 fraction from day 15 (%)", :G1_late, "78", 65.0, 85.0, "Fig 6"),
    ("T6 S fraction from day 15 (%)", :S_late, "18", 12.0, 28.0, "Fig 6"),
    ("T7 diameter at necrosis onset (μm)", :onset_diameter, "555", 450.0, 700.0, "Fig 7"),
    ("T7 plateau of the viable rim (μm)", :rim, "145", 110.0, 180.0, "Fig 7"),
    (
        "T13 resting, stopped by volume, day 20 (%)", :arrest_volume_20, "a minority",
        0.0, 50.0, "p. 3892",
    ),
    ("T14 resting, in G1, day 20 (%)", :resting_G1_20, "above 85", 85.0, 100.0, "p. 3887"),
    ("T8 core growth per spheroid growth", :core_slope, "1", 0.8, 1.2, "p. 3890"),
]
const PREDICTION_TARGETS = [
    ("T9 cells day 6", :cells_6, "1.5e3", 750.0, 3000.0, "measured, Fig 8a"),
    ("T9 cells day 10", :cells_10, "1.5e4", 7.5e3, 3.0e4, "measured, Fig 8a"),
    ("T9 cells day 15", :cells_15, "8e4", 4.0e4, 1.6e5, "measured, Fig 8a"),
    ("T9 volume day 10 (μm³)", :volume_10, "5.7e7", 2.85e7, 1.14e8, "measured, Fig 8b"),
    ("T9 volume day 15 (μm³)", :volume_15, "3.3e8", 1.65e8, 6.6e8, "measured, Fig 8b"),
    ("T9 volume day 20 (μm³)", :volume_20, "7.2e8", 3.6e8, 1.44e9, "measured, Fig 8b"),
]
const TARGETS = [
    [(:printed, t) for t in CALIBRATION_TARGETS];
    [(:printed_high, t) for t in PREDICTION_TARGETS];
    [(:lactate, t) for t in CALIBRATION_TARGETS];
    [(:lactate_high, t) for t in PREDICTION_TARGETS];
    [(:stiff, t) for t in CALIBRATION_TARGETS]
]
const INFO_ARMS = (:lactate, :lactate_high, :stiff)
# `f_lac` was set from the onset diameter, so this row is a check of that estimate and not
# evidence for the arm
const FITTED = [(:lactate, :onset_diameter)]

# arm, quantity, low, high: what every replica of a control must show
const CONTROLS = [
    ("no nutrient: no division", :no_nutrient, :divisions, 0.0, 0.0),
    ("no nutrient: the founder dies", :no_nutrient, :dead_end, 1.0, 1.0),
    ("network blocked: no division", :blocked, :divisions, 0.0, 0.0),
    ("network always on: no arrest by proteins", :no_arrest, :arrest_protein, 0.0, 0.0),
    # the bound of onset.jl, with 1 % for the solver; no dead cell adds lactate here
    ("printed: lactate below the bound (mM)", :printed, :lactate_max, 0.0, 4.59),
]
const PARKED = [
    ("T2 saturation after 28 to 30 days", "the runs end on day 22"),
    ("T4 saturation size", "the runs end on day 22"),
    ("T10 diffusion constants of the factors", "needs a parameter sweep"),
    ("T11 one value for all contact energies", "no arm of this protocol has it"),
    ("T12 oxygen profiles", "the paper gives no numbers"),
]
