# # [Cells that sort themselves into layers](@id model-mulberry2020)
#
# Cells can be engineered to answer a neighbor: when one cell touches another, a synthetic
# receptor turns on a gene. If that gene makes the cells sticky, a random mixture sorts
# itself into a core and a shell. Mulberry and Edelstein-Keshet (2020) modeled this with one
# signaling network in each cell and the cellular Potts model.
#
# **Paper:** Mulberry and Edelstein-Keshet, "Self-organized multicellular structures from
# simple cell signaling: a computational model", *Phys. Biol.* **17**, 066003 (2020),
# doi:[10.1088/1478-3975/abb2dc](https://doi.org/10.1088/1478-3975/abb2dc).
# **Constructor:** `Mulberry2020`. **Checked against the paper:** not yet. The model follows
# the authors' Morpheus files [M2051](https://identifiers.org/morpheus/M2051),
# [M2052](https://identifiers.org/morpheus/M2052) and
# [M2053](https://identifiers.org/morpheus/M2053), and the tests compare it with their
# equations.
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
# | 1 MCS is 0.001 time units | `MCSDuration` | `mcs_duration = 0.001` |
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

# <<figure>>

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

# <<download>>
#
# ## Reference
#
# ```@docs
# Mulberry2020
# mulberry2020_state
# mulberry2020_observables
# ```
