# # Cells that sort themselves into layers
#
# This is the script of the PottsDynamics.jl page <https://praneethmerugu.github.io/PottsDynamics.jl/dev/models/mulberry2020/>.
#
# - **Packages:** `PottsDynamics`, `PottsModels`, `CairoMakie`, `Statistics`. Install: <https://praneethmerugu.github.io/PottsDynamics.jl/dev/#Quickstart>.
# - **Run it:** `julia --project=. mulberry2020.jl`. Movies go to the folder `mulberry2020`. To
#   see the figures too, run it in an editor or a notebook.
# - **Open it as a notebook:** `slate mulberry2020.jl`, with KaimonSlate
#   (`pkg> app add KaimonSlate`).
#
# Cells can be engineered to answer a neighbor: when one cell touches another, a synthetic
# receptor turns on a gene. If that gene makes the cells sticky, a random mixture sorts
# itself into a core and a shell. Mulberry and Edelstein-Keshet (2020) modeled this with one
# signaling network in each cell and the cellular Potts model.
#
# **Paper:** Mulberry and Edelstein-Keshet, "Self-organized multicellular structures from
# simple cell signaling: a computational model", *Phys. Biol.* **17**, 066003 (2020),
# doi:[10.1088/1478-3975/abb2dc](https://doi.org/10.1088/1478-3975/abb2dc). **Constructor:**
# `Mulberry2020`. **Checked against the paper:** the parameters agree, and so do the
# equations, except that the model also counts the medium in the mean over the neighbors. 16
# runs per circuit stand beside the paper's core counts (below). This is not a full
# reproduction. The clock, the starting levels and the mean over the neighbors are those of
# the authors' Morpheus files [M2051](https://identifiers.org/morpheus/M2051),
# [M2052](https://identifiers.org/morpheus/M2052) and
# [M2053](https://identifiers.org/morpheus/M2053). We did not compare the kinetics with a
# Morpheus run.
#
# ## Quickstart
#
# The circuit with three layers, on a quarter of the lattice area of the files. Senders `A`
# turn on a cadherin in the receivers `B` that they touch. The `B` cells then turn on a
# weaker cadherin in the `A` cells next to them. The color is the cadherin level. We chose
# seed 4 because it sorts early: of the seeds 1 to 4, it is the only one with a covered core
# at this time.

using PottsDynamics, PottsModels, CairoMakie

lattice, circuit = (150, 150), :three_layer
@named layers = Mulberry2020(; circuit, lattice)
start = mulberry2020_state(; circuit, lattice, seed = 4)
prob = PottsProblem(
    layers, start, (0, 20_000); seed = 4, ode_solver = PottsDynamics.Rosenbrock23()
)
sol = solve(
    prob, SequentialCPM(; skip_interior = true); saveat = [2000, 20_000],
    save_start = false
)

fig = Figure(size = (760, 360))
for (j, k) in enumerate(eachindex(sol.t))
    ax = Axis(fig[1, j]; title = "MCS $(sol.t[k])", aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(
        ax, sol; index = k, color = :cad, colorrange = (0, 10), boundaries = false,
        medium_color = :white
    )
end
Colorbar(fig[1, 3]; limits = (0, 10), label = "cadherin")
fig

# ## The model at a glance
#
# | Mechanism | In the Morpheus files | In the model |
# |:--|:--|:--|
# | Signaling in each cell | `System`, `DiffEqn` | `@components cells(A, B) net = …` |
# | What the neighbors carry | `NeighborhoodReporter` | `mean(… for n in neighbors(id; …))` |
# | Contacts per unit length | `ShapeSurface scaling="norm"` | `contacts(; per_length = true) => …` |
# | Cadherin adhesion | `HomophilicAdhesion strength="-1.6"` | `HomophilicAdhesion(cad; strength = 1.6)` |
# | Cell area | `VolumeConstraint` | `cells(A, B) => λ * (volume - V_0)^2` |
# | 1 MCS is 0.001 h | `MCSDuration` | `mcs_duration = 0.001` |
# | The neighbors are read every 0.1 | `time-step` | `@after_mcs Every(signal_every)` |
#
# The sign of the adhesion differs: Morpheus adds `strength × min(E, E′)` to the energy, and
# PottsDynamics.jl subtracts it.
#
# ## Results
#
# **Few molecules, more noise.** Cells do not follow rate equations exactly: molecules are
# made and lost one at a time. `dynamics = :ssa` simulates the same ten reactions as such
# jumps in every cell. The simulation is exact between two readings of the neighbors, which
# are 100 MCS apart. The number `Ω` of molecules per unit sets the noise. This twin is ours,
# not the paper's.
#
# The figure has 16 runs of each kind on the lattice of the files, for their full
# 200 000 MCS. The *layer order* is the probability that a random core cell is closer to
# the center than a random other cell: 0.5 is a mixture and 1 a core inside a shell. The
# core is the `B` cells. The circuit with one genotype has none, and there the core is the
# cells with a cadherin level of at least 5. The bands are 95 % intervals of the mean.
#
# We corrected the layer measure after the first runs and reran three arms: the jumps with
# three layers, and the jumps with one genotype at `Ω = 0.1`. The last one also had a run
# that stopped early, because a cell had more neighbors than the model allowed. The figure
# has the reruns. After them, only the documentation of the model changed, and a comment in
# the script.

using Statistics: mean, std

record_dir = pkgdir(PottsModels, "reproductions", "data", "S1")
lines_of(file) = split.(readlines(joinpath(record_dir, file)), '\t')
table = lines_of("ensembles.tsv")
record = [Dict(zip(table[1], row)) for row in table[2:end]]
time_units = sort(unique(parse(Int, r["mcs"]) for r in record)) ./ 1000
## the values of one measure at each time, over the runs of one arm
function series(measure, circuit, arm)
    rows = [r for r in record if r["circuit"] == circuit && r["arm"] == arm]
    return map(time_units) do t
        values = [r[measure] for r in rows if parse(Int, r["mcs"]) == round(Int, 1000t)]
        [parse(Float64, v) for v in values if v != "missing"]
    end
end
arms = [
    "ode" => ("rate equations", :royalblue4),
    "ssa" => ("jumps, Ω = 1", :darkorange),
    "ssa_noisy" => ("jumps, Ω = 0.1", :firebrick),
    "no_adhesion" => ("control: s_E = 0", :gray50),
]
titles = [
    "two_layer" => "two layers", "three_layer" => "three layers",
    "single_genotype" => "one genotype",
]
fig = Figure(size = (900, 330))
for (j, (circuit, title)) in enumerate(titles)
    ax = Axis(
        fig[1, j]; title, xlabel = "time (1000 MCS)", limits = (nothing, (0, 1.02)),
        ylabel = j == 1 ? "layer order" : ""
    )
    hlines!(ax, 0.5; color = :gray70, linestyle = :dash)
    for (arm, (label, color)) in arms
        y = series("layer_order", circuit, arm)
        kept = findall(!isempty, y)
        isempty(kept) && continue
        m = mean.(y[kept])
        ## 95 % intervals; 2.13 is the t quantile of 16 runs
        e = [length(v) > 1 ? 2.13 * std(v) / sqrt(length(v)) : 0.0 for v in y[kept]]
        band!(ax, time_units[kept], m .- e, m .+ e; color = (color, 0.2))
        lines!(ax, time_units[kept], m; color, linewidth = 2, label)
    end
    j == 1 && Legend(fig[1, 4], ax)
end
fig

# **Adhesion makes the layers.** Without cadherin adhesion the signals still turn the
# cadherin on, but the order of the two- and three-layer circuits stays at 0.50 and 0.49.
# With it, the order at the end is 0.78 (two layers), 0.67 (three layers) and 0.73 (one
# genotype). Sorting is slow and differs between runs: 6 of 16 two-layer runs and 3 of 16
# three-layer runs reach 0.9.
#
# **No detectable change at one molecule per unit.** The jumps change the final order by
# −0.02 ± 0.11 (two layers), +0.09 ± 0.11 (three layers) and +0.02 ± 0.07 (one genotype).
# These are 95 % intervals of the mean difference between runs with the same start. They do
# not show that the two are equal: a difference of about 0.1 would go unseen.
#
# **A tenth of the molecules changes more than the noise.** At `Ω = 0.1`, the change against
# the rate equations is:
#
# | Circuit | Layer order | Core cells in one group |
# |:--|:--|:--|
# | two layers | −0.15 ± 0.15 | −0.16 ± 0.17 |
# | three layers | +0.03 ± 0.10 | −0.22 ± 0.12 |
# | one genotype | −0.05 ± 0.05 | −0.12 ± 0.13 |
#
# Only the core of the three-layer circuit is clearly less connected. The other drops are
# marginal or absent. With one genotype, noise in the cadherin also changes which cells
# count as core.
#
# This arm does not test noise alone, because it also weakens the mean adhesion. Two `B`
# cells touch with the energy `16 − 1.6 min(E, E′)` per unit length, and the smaller of two
# noisy levels is on average below their mean. *Computed*, for two independent cells with
# Poisson numbers of molecules and a mean level of 9.2, as in the three-layer circuit:
#
# | | Mean of `min(E, E′)` | Mean contact energy | Contacts with a negative energy |
# |:--|:--|:--|:--|
# | rate equations | 9.2 | 1.3 | 0 % |
# | jumps, `Ω = 1` | 7.5 | 4.0 | 10 % |
# | jumps, `Ω = 0.1` | 4.2 | 9.3 | 5.5 % |
#
# At `Ω = 0.1` one molecule is ten units of cadherin, so the mean of the minimum falls by
# about half. *Inferred*, not measured: this weaker adhesion probably contributes to the
# drops. These runs cannot separate it from the effect of the noise itself. That would
# need a run with rate equations and an adhesion that is weaker by the same amount.
#
# We chose these comparisons after the first runs, so read them as observations and not as
# tests. The record is
# [`reproductions/data/S1`](https://github.com/PraneethMerugu/PottsDynamics.jl/tree/main/lib/PottsModels/reproductions/data/S1).
#
# ## Beside the paper's numbers
#
# **Two clocks.** The paper's text has 1000 MCS per time step of the equations and 10 000
# MCS per hour (Sections 2.2 and A.5). The deposited files have 1000 MCS per hour. The model
# follows the files, and so does the record: its 200 000 MCS are the 200 h of the paper's
# figures.
#
# Fig. 5 fits the files' clock far better. It shows the two-layer mixture without cadherin,
# where the shape depends on the number of MCS only. So 8 short runs of ours tell the two
# clocks apart (`early.tsv` in the record, with `SequentialCPM`). The *roundness* is 1 for a
# disk:
#
# | Time in Fig. 5 | The figure | The model, at 1000 MCS per hour | The model, at 10 000 MCS per hour |
# |:--|:--|:--|:--|
# | 1 h | 0.80 | 0.63 to 0.79 | 0.92 to 0.99 |
# | 4 h | 0.93 | 0.82 to 0.96 | 0.99 to 1.00 |
# | 15 h | 0.99 | 0.96 to 0.99 | not run |
#
# We measured the figure's values on its picture, and it shows one run. Its value at 1 h
# lies just above all 8 of ours at 1000 MCS, and far below those at 10 000. *Inferred*, from
# Fig. 5 and the files: the figures were made at 1000 MCS per hour, and the rate in the text
# is a slip. The core times below argue against a clock that is ten times faster, but they
# do not fix the rate. We have not asked the authors. For the clock of the text, use
# `Mulberry2020(; mcs_duration = 1e-4, signal_every = 1000)`.
#
# **The medium as a neighbor.** Eq. 1 of the paper averages over the neighboring cells.
# Morpheus also counts the medium, with the value 0, and so does the model
# ([`neighborhood_reporter.cpp`](https://gitlab.com/morpheus.lab/morpheus/-/blob/6e0445fec965654638d8a139dab8cf2fbf01b271/morpheus/plugins/reporters/neighborhood_reporter.cpp),
# February 2020; the files do not set `noflux-cell-medium`). For a cell with `n` neighbors
# at the rim, the mean falls by the factor `n/(n + 1)`: by 19 to 21 % on average in one run
# of each circuit (`medium.tsv`). Cells away from the medium keep their mean. With two and
# three layers this is small in these runs: at fixed neighbors, the steady cadherin of a rim
# cell would rise by at most 0.3 of 10 without the medium. With one genotype it can decide
# the state of a cell, because the circuit is bistable. For 22 of 32 rim cells at MCS
# 40 000, the steady cadherin would rise by more than 1, and by up to 9. These are cells
# with fixed neighbors, not a tissue: we did not run the model with the mean of eq. 1.
#
# **The cores.** The paper calls a cell part of a core if it shares an interface with it,
# and counts the largest core over 10 runs (Figs. 3 and 7). We count the largest group of
# `B` cells that touch, at nearest-neighbor sites, in the 16 runs with rate equations. The
# paper says *activated* `B` cells for two layers. We count all of them, because the record
# does not have the level of each cell. The paper's cores of all 40 cells also contain cells
# that have lost their cadherin.
#
# | At 200 h, unless a time is given | Paper, 10 runs | Record, 16 runs |
# |:--|:--|:--|
# | Two layers: one core with every remaining `B` cell | 7 (35 to 93 %) | 8 (25 to 75 %) |
# | Two layers: one core of all 40 `B` cells | 7 (35 to 93 %) | 6 (15 to 65 %) |
# | Two layers: median time to a core of more than 30 | about 100 h | 110 h (60 to 160 h) |
# | Two layers: the median core passes 30 cells | about 72 h | 80 to 100 h |
# | Two layers: largest core, median (range) | 40 (23 to 40) | 37.5 (16 to 40) |
# | Three layers: one core of all 18 `B` cells | 5 (19 to 81 %) | 4 (7 to 52 %) |
# | Three layers: median time to a core of 15 or more | about 150 h | not reached in 200 h by 10 of 16 (above 120 h) |
# | Three layers: largest core, median (range) | 17.5 (12 to 18) | 13 (6 to 18) |
# | Three layers: runs with three or more cores | 0 (0 to 31 %) | at least 1 (0.2 to 30 %) |
# | One genotype: cells with cadherin below 1 | about 34 % | at most 50 % |
# | One genotype: cells with cadherin above 8 | about 6 % | at most 27 % |
#
# The percentages after the counts are exact 95 % intervals, and the times in parentheses
# are 95 % bootstrap intervals. The record has a state only every 20 h. The paper's core
# sizes, shares and the 72 h are read from its Figs. 3, 7 and 12. The last two rows are only
# bounds, since the record counts the cells below 5/3 and from 5 up. In 2 of the 8 runs a
# `B` cell disappeared by MCS 20 000.
#
# We chose these comparisons after the runs, and 10 and 16 runs decide little. The counts of
# single cores show no clear difference (Fisher's exact test: 0.43 for the remaining `B`
# cells, 0.23 for all 40, 0.23 for three layers), which does not show agreement. The
# three-layer cores may grow more slowly in the record: 5 of 16 runs end below 12 cells,
# against 0 of 10 (0.12, with a limit chosen after the data). The record used
# `CheckerboardCPM`, and Morpheus changes one site at a time, which can also change the
# speed.
#
# **Without adhesion** the paper sees no layers: the two- and three-layer circuits stay
# mixed (Figs. 5 and 9), and one genotype makes a checkerboard (Fig. 14). The record has no
# layers either: the orders at the end are 0.50, 0.49 and 0.53. It does not have a measure
# of a checkerboard.
#
# **Not compared,** because it needs new runs or data that the record does not have: the
# cadherin levels of Fig. 12 at its own limits, the single cells of Figs. 11 and 15, other
# numbers of cells (Figs. 4, 8 and 13), other starting levels, blocked Notch signaling (Fig.
# 9), chemotaxis (Fig. 16) and 3D (Fig. 17).
#
# ## Explore
#
# **Remove the adhesion.** `remake(prob; p = [:s_E => 0.0])` keeps the signals and the
# cadherin, but the cells no longer sort.
#
# **Add noise.** `Ω` also sets the numbers of molecules at the start, so give it there:

@named noisy = Mulberry2020(; circuit, lattice, dynamics = :ssa)
start = mulberry2020_state(; circuit, lattice, seed = 4, Ω = 0.1)
sol = solve(
    PottsProblem(noisy, start, (0, 2000); seed = 4),
    SequentialCPM(; skip_interior = true); save_everystep = false
)
mulberry2020_observables(sol.u[end]).cells

# ## Reference
#
# Docstrings, in the REPL: `?Mulberry2020`, `?mulberry2020_state`, `?mulberry2020_observables`.
