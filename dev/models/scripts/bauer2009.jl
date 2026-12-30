# # Sprouting on a fibrous matrix
#
# This is a short tour of the model on the PottsDynamics.jl page <https://praneethmerugu.github.io/PottsDynamics.jl/dev/published/05_bauer2009/>.
#
# - **Packages:** `PottsDynamics`, `PottsModels`, `CairoMakie`. Install: <https://praneethmerugu.github.io/PottsDynamics.jl/dev/#Quickstart>.
# - **Run it:** `julia --project=. bauer2009.jl`. Movies go to the folder `bauer2009`. To
#   see the figures too, run it in an editor or a notebook.
# - **Open it as a notebook:** `slate bauer2009.jl`, with KaimonSlate
#   (`pkg> app add KaimonSlate`).
#
# A tumor calls new blood vessels with VEGF. The vessel cells climb the VEGF gradient, and
# they pull themselves along the fibers of the tissue on the way. Bauer, Jackson and Jiang
# (2009) put one sprout on a layer of fibers and asked how the density and the direction of
# the fibers change its speed and its shape.
#
# **Paper:** Bauer, Jackson and Jiang, "Topography of Extracellular Matrix Mediates Vascular
# Morphogenesis and Migration Speeds in Angiogenesis", *PLoS Comput. Biol.* **5**, e1000445
# (2009), doi:[10.1371/journal.pcbi.1000445](https://doi.org/10.1371/journal.pcbi.1000445).
# **Constructor:** `Bauer2009`. **Checked against the paper:** provisional. 10 of 38 checks
# pass, and the matrix does not steer our sprout as it does in the paper.
#
# ## Quickstart
#
# One sprout climbs for four hours on a matrix that fills 40 % of the tissue. The second run
# switches chemotaxis off. The two runs take about 7 s after compilation (AMD Ryzen AI
# Max+ 395, one CPU thread):

using PottsDynamics, PottsModels, CairoMakie

@named sprout = Bauer2009()
start = bauer2009_state(; fibers = bauer2009_fibers(0.4; seed = 1))
solver = BackwardEuler(;
    linsolve = LatticeMultigrid(; cycle = (1, 1), cycles = 1),
    nlsolve = LatticeNewton(; max_iter = 1, check_div = false)
)
prob = PottsProblem(
    sprout, start, (0, 240); seed = 1, capacity = 256, field_solver = solver
)
alg = SequentialCPM(; skip_interior = true)
climbing = solve(prob, alg; saveat = 0:20:240)
blind = solve(remake(prob; p = [:χ => 0.0]), alg; saveat = 0:20:240)

fig = Figure(size = (760, 270))
for (j, (sol, title)) in enumerate(((climbing, "chemotaxis"), (blind, "no chemotaxis")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(
        ax, sol; index = 13, color = :kind, boundaries = false, medium_color = :white
    )
end
fig

# ## The model at a glance
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Contacts with cells, matrix and fluid | Eq. (1) | `contacts => …` with `fiber` |
# | Size of a cell | Eq. (1) | `cells(endothelial) => γ_e * (volume - V_target)^2` |
# | A cell stays in one piece | Eq. (1) | `cells(endothelial) => α * (pieces(…) > 1)` |
# | Chemotaxis | Eq. (1) | `@drive copy` |
# | VEGF | Eq. (2) | `@fields V = …` |
# | New cells from the vessel | p. 4–5 | `@transition cells(vessel) => stalk` |
#
# The complete model is `Bauer2009` in `lib/PottsModels/src/bauer2009.jl`.
#
# ## Results
#
# The distance of the tip cell from the vessel, in μm:

path(sol) = [PottsModels.bauer2009_observables(u).tip_x for u in sol.u]
fig = Figure(size = (560, 280))
ax = Axis(fig[1, 1]; xlabel = "time (h)", ylabel = "tip (μm)")
lines!(ax, climbing.t ./ 60, path(climbing); label = "chemotaxis")
lines!(ax, blind.t ./ 60, path(blind); label = "no chemotaxis")
axislegend(ax; position = :lt)
fig

# ## Explore
#
# **Turn the fibers.** `bauer2009_fibers(0.4; angles = (90,))` lays every fiber across the
# gradient, and `angles = (0,)` along it.
#
# **Draw cords.** `bauer2009_cords(:thin)` gives one of the paper's patterns.
#
# **Let the tip eat its way.** `remake(prob; p = [:degradation => 1.0])` degrades one matrix
# site per minute below the tip cell.
#
# ## Reference
#
# Docstrings, in the REPL: `?Bauer2009`, `?bauer2009_state`.
