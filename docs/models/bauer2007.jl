# # [Sprouting blood vessels](@id model-bauer2007)
#
# A tumor that needs oxygen sends out the signal VEGF. Cells of a nearby vessel follow it,
# and a new vessel sprouts. Bauer, Jackson and Jiang (2007) modeled the first days of a
# sprout, cell by cell, in a tissue of fibers, fluid and other cells.
#
# **Paper:** Bauer, Jackson and Jiang, "A Cell-Based Model Exhibiting Branching and
# Anastomosis during Tumor-Induced Angiogenesis", *Biophys. J.* **92**, 3105–3121 (2007),
# doi:[10.1529/biophysj.106.101501](https://doi.org/10.1529/biophysj.106.101501).
# **Constructor:** `Bauer2007`. **Checked against the paper:** provisional.
# Most checks fail: our sprouts are too short and too wide.
#
# ## Quickstart
#
# Five days of one sprout, with the paper's stroma and in plain fluid:

using PottsDynamics, PottsModels, CairoMakie
using PottsDynamics.LatticePDE: LatticePCG

@named sprout = Bauer2007()
function five_days(; stroma...)
    start = bauer2007_state(; stroma...)
    prob = PottsProblem(
        sprout, start, (0, 120); seed = 1, capacity = 64,
        field_solver = BackwardEuler(; linsolve = LatticePCG(; maxiters = 200))
    )
    return solve(prob, SequentialCPM(); save_everystep = false)
end
tissue = five_days()
fluid = five_days(; fibers = false, tissue = false)

fig = Figure(size = (840, 300))
for (j, (sol, title)) in enumerate(((tissue, "fibers and tissue"), (fluid, "plain fluid")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(ax, sol; color = :kind)
end
fig

# ## The model at a glance
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Adhesion and cell area | Eq. (2) | `contacts => …`, `cells(…) => γ * (volume - …)^2` |
# | The tip follows VEGF | Eq. (3) | `@drive copy => …` |
# | VEGF spreads, decays and is taken up | Eq. (1) | `@fields V = …` |
# | The leading cell is the tip | p. 3112 | `lead`, `@transition … => tip` |
# | One cell behind it divides | p. 3112, p. 3119 | `pick`, `@divide` |
# | The tip dissolves fibers | p. 3112 | `@convert_sites degradation` |
#
# VEGF is a ModelingToolkit `PDESystem`. Its input `ec` marks the endothelial sites:

# <<shipped bauer2007 Bauer2007Fields.vegf>>

# The complete model couples it:

# <<shipped bauer2007 Bauer2007 as Sprouts>>

# `Sprouts` is the source of `Bauer2007` under another name, so that you can edit it.
#
# ## Explore
#
# `bauer2007_observables` measures a sprout as the paper does:

bauer2007_observables(tissue.u[end]; mcs = 120)

# Other questions are one keyword away: `remake(prob; p = [:μ => 0.0])` turns chemotaxis
# off, and `Bauer2007(; proliferation = :vegf)` lets VEGF decide which cells divide.
#
# <<download>>
#
# ## Reference
#
# ```@docs
# Bauer2007
# bauer2007_dims
# bauer2007_state
# bauer2007_observables
# ```
