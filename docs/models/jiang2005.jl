# # [Tumor spheroid](@id model-jiang2005)
#
# A small tumor without blood vessels grows as a ball of cells. The outer cells divide, the
# inner cells come to rest, and in real spheroids the center dies. Jiang and coworkers
# (2005) built this from rules for single cells: a Potts model for the cells, a Boolean
# protein network for the cell cycle, and five diffusing chemicals.
#
# **Paper:** Jiang, Pjesivac-Grbovic, Cantrell and Freyer, "A Multiscale Model for Avascular
# Tumor Growth", *Biophys. J.* **89**, 3884–3894 (2005),
# doi:[10.1529/biophysj.105.060640](https://doi.org/10.1529/biophysj.105.060640).
# **Constructor:** `Jiang2005`. **Checked against the paper:** provisional. With the printed
# parameters the center of our spheroid does not die.
#
# ## Quickstart
#
# One cell grows for four days in a box of 0.2 mm. The cells check their volume before they
# go on in the cycle. The second run has no volume check (`ε = 1`). The two runs take about
# 5 s after compilation, which itself takes up to 4 min (AMD Ryzen AI Max+ 395, one CPU
# thread):

using PottsDynamics, PottsModels, CairoMakie

lattice = (48, 48, 48)
@named spheroid = Jiang2005(; lattice)
prob = PottsProblem(
    spheroid, jiang_state(; lattice), (0, 32); seed = 1, capacity = 2000,
    field_solver = BackwardEuler(; lower_bound = 0.0)
)
checked = solve(prob, SequentialCPM(); saveat = 2)
unchecked = solve(remake(prob; p = [:ε => 1.0]), SequentialCPM(); saveat = 2)

fig = Figure(size = (640, 320))
for (j, (sol, title)) in enumerate(((checked, "volume check"), (unchecked, "no check")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(
        ax, sol; index = length(sol.t), slice = :z => 24, color = :kind,
        boundaries = false, medium_color = :white
    )
end
fig

# The picture is a cut through the middle. Proliferating cells are blue and quiescent cells
# are green. A cell in the middle is pressed by its neighbors, stays too small and comes to
# rest.
#
# ## The model at a glance
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Copies from another cell only | p. 3886 | `proposal = UnlikeNeighbor(…)` |
# | Contacts and cell volume | Eq. (1) | `contacts => …`, `cells => …` |
# | Oxygen, glucose, lactate, promoter, inhibitor | Appendix, Table 1 | `@fields` |
# | The cell cycle, in 16 stages of 45 min | Fig. 3 | `repeat(4, …)`, `stage` |
# | The proteins that end G1 | Fig. 2, Eq. (4) | `protein`, `level` |
# | Cells that rest, and cells that die | Fig. 3 | `@transition`, `@remove` |
#
# The five field equations:

# <<shipped jiang JiangFields.chemistry>>

# The complete model:

# <<shipped jiang Jiang2005 as Spheroid>>

# `Spheroid` is the source of `Jiang2005` under another name, so that you can edit it.
#
# ## Results
#
# The number of cells, and the share of them that rests:

fig = Figure(size = (640, 280))
ax = Axis(fig[1, 1]; xlabel = "hours", ylabel = "cells", yscale = log2)
ax2 = Axis(fig[1, 2]; xlabel = "hours", ylabel = "share at rest")
for (sol, label) in ((checked, "volume check"), (unchecked, "no check"))
    lines!(ax, 3 .* sol.t, sol[:n_viable]; label)
    lines!(ax2, 3 .* sol.t, sol[:n_quiescent] ./ sol[:n_viable])
end
axislegend(ax; position = :lt)
fig

# ## Explore
#
# **Take the food away.** Without oxygen and glucose the first cell dies:

starved = solve(
    remake(prob; p = [:oxy_M => 0.0, :glc_M => 0.0]), SequentialCPM(); saveat = 2
)
(alive = starved[:n_viable][end], dead = starved[:n_dead][end])

# **Grow the paper's spheroid.** Its lattice is `jiang_dims()`, 304³ sites, for 22 days, or
# 176 MCS. That takes about 1.5 min on a GPU, with `solve(prob, CheckerboardCPM();
# backend)`.
#
# <<download>>
#
# ## Reference
#
# ```@docs
# Jiang2005
# jiang_state
# jiang_dims
# ```
