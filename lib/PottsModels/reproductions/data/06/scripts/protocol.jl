# The pre-registered protocol of the Model 06 record (Jiang et al. 2005): the arms, the run
# lengths and the targets with their tolerances. It was committed before the first
# registered run. A tolerance changes only as a new row that gives the reason.
#
# The targets are those of docs/design/research/model-specs/06_jiang2005_tumor.md §5. Values
# "read from Fig n" were read by eye from the figure and are good to about 10 %. A target
# that the runs do not test is PARKED, never PASS.
#
# What was known before the runs: `ε = 0.3` is the smallest of 0.1, 0.2 and 0.3 at which
# each of three founders grew for 3 days on 48³ sites (T_m of 10 and of 20 gave the same
# choice); `γ = 3` is the value of the paper's range 1 to 3 at which a free cell doubles its
# volume in about 4 MCS; and one timing run of the `printed` arm on the full lattice for 20
# days, with the seed 1, which no arm uses. That run was seen before this file was
# committed: 54056 viable cells, 45514 of them quiescent, a radius of 323 μm and no necrotic
# cell on day 20. So the rows of the `printed` arm are registered, but not blind. The
# targets and tolerances are those of the spec, which is older than the run, and no
# parameter changed after it.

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
# The primary arms are the printed Table 1 at the paper's two conditions. The two arms with
# `f_lac` are a sensitivity test. The controls start from the calibration condition.
const ARMS = [
    (:printed, 22, Pair{Symbol, Float64}[], 3),
    (:printed_high, 22, PREDICTION, 3),
    (:lactate, 22, [:f_lac => F_LAC], 3),
    (:lactate_high, 22, [PREDICTION; :f_lac => F_LAC], 3),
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
    [(:lactate_high, t) for t in PREDICTION_TARGETS]
]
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
