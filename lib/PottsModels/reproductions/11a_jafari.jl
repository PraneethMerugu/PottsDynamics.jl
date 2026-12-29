# # [Tumor growth and angiogenesis across scales (Jafari Nivlouei et al., 2021)](@id model-jafari)
#
# A small tumor lives on what the nearby vessels supply. As it grows, its core starves. The
# starved cells stop dividing and send out VEGF, and VEGF makes the vessels sprout toward
# the tumor. Jafari Nivlouei and coworkers put this chain into one model: a Boolean
# signaling network decides what each cell does, a cellular Potts model moves the cells, and
# two reaction–diffusion fields carry the nutrient and VEGF. They found that tumor growth
# speeds up when new vessels close around the tumor, and that blocking a receptor shrinks
# it.
#
# > **Paper reproduction, provisional (pilot runs only)** · Jafari Nivlouei et al.,
# > *PLoS Comput. Biol.* **17**, e1009081 (2021),
# > doi:[10.1371/journal.pcbi.1009081](https://doi.org/10.1371/journal.pcbi.1009081) ·
# > shipped as [`JafariTumorAngiogenesis`](@ref) ·
# > 13 of 26 checks pass in a short pilot, 13 fail and 14 are parked; no full run yet
# > ([audit](@ref audit-jafari))
#
# ## The tumor at paper scale
#
# There is no full-length run yet, so this page has no video. The figure shows one pilot run
# on the paper's lattice, 1.2 mm on a side, for the first six days of the paper's fifteen.

using CairoMakie, Markdown, PottsModels, TOML #hide
using Statistics: mean, std #hide
CairoMakie.activate!(type = "png") #hide
const RECORD = joinpath(pkgdir(PottsModels), "reproductions", "data", "11a", "pilot-2026-12-29") #hide
function read_tsv(name) #hide
    rows = split.(filter(!isempty, readlines(joinpath(RECORD, name))), '\t') #hide
    return [Dict(zip(rows[1], r)) for r in rows[2:end]] #hide
end #hide
kind_map(day) = stack( #hide
    parse.(Int, collect(l)) for l in #hide
        eachline(joinpath(RECORD, "effective_s1101_day$day.kinds")) #hide
) #hide
const KIND_COLORS = [ #hide
    :white, "#c0392b", "#e67e22", "#27ae60", "#f5b78f", "#f0d9b5", "#8e6bbf", #hide
    "#4a5a7a", #hide
] #hide
const KIND_NAMES = [ #hide
    "vessel", "vessel, can sprout", "sprout", "migrating", "proliferating", #hide
    "quiescent", "necrotic", #hide
] #hide
fig = Figure(size = (900, 350)) #hide
for (j, day) in enumerate((2, 4, 6)) #hide
    ax = Axis(fig[1, j]; title = "day $day", aspect = DataAspect()) #hide
    hidedecorations!(ax) #hide
    heatmap!( #hide
        ax, kind_map(day); colormap = cgrad(KIND_COLORS, 8; categorical = true), #hide
        colorrange = (-0.5, 7.5) #hide
    ) #hide
end #hide
Legend( #hide
    fig[2, 1:3], [PolyElement(color = c) for c in KIND_COLORS[2:end]], KIND_NAMES; #hide
    orientation = :horizontal, framevisible = false #hide
) #hide
fig #hide

# The tumor starts in one mesh of a vessel grid and grows round until it meets the vessels.
# On day 5.3 its core first runs short of nutrient and makes VEGF. The vessel cells that can
# sprout then move to the tumor and pull vessel tissue along. By day 6 they touch it, and
# one piece of vessel has broken off. The start is read by eye from the paper's Figure 6A.
#
# ## Run this in 10 seconds
#
# Four tumor cells grow for eight hours inside a small mesh of vessels. The second run
# blocks the growth factor receptor (RTK) from the fourth hour on, as we read the paper's
# therapy. On an AMD Ryzen AI Max+ 395 (one CPU thread) the two solves take about 8 s after
# compilation.

using PottsDynamics, PottsModels, CairoMakie

lattice = jafari_dims(; side = 320.0)
@named tumor = JafariTumorAngiogenesis(; lattice, D_n = 25.0)
start = jafari_state(; lattice, center = (51, 40))
prob = PottsProblem(
    tumor, start, (0, 480); seed = 1, capacity = 256, field_solver = ExplicitEuler()
)
alg = SequentialCPM(; skip_interior = true)
grown = solve(prob, alg; save_everystep = false)
treated = solve(remake(prob; p = [:therapy => 240.0]), alg; save_everystep = false)

fig = Figure(size = (760, 380))
for (j, (sol, title)) in enumerate(((grown, "no therapy"), (treated, "RTK blocked at 4 h")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(ax, sol; color = :kind, boundaries = false)
end
fig

# The tumor is turquoise, the vessels are blue, and the vessel cells that can sprout are
# green. Without its receptor signal every living tumor cell undergoes apoptosis, and the
# vessels stay.
#
# ## The model at a glance
#
# The energy is the paper's Eq. (6), without the chemotaxis terms:
#
# ```math
# H = \sum_{\text{pairs}} J_{\tau\tau'} (1 - \delta_{\sigma\sigma'})
#   + \sum_\sigma \gamma_e (a_\sigma - A^T_\sigma)^2
#   + \sum_\sigma \alpha\, [\sigma \text{ is in more than one piece}]
# ```
#
# A migrating tumor cell gains energy ``\chi_n \Delta n`` by a copy up the nutrient, and an
# active endothelial cell ``\chi_V \Delta V`` by a copy up VEGF. The fields are Eqs. (7) and
# (8):
#
# ```math
# \partial_t n = D_n \nabla^2 n - \min(n, \beta), \quad n = S_n \text{ on vessels};
# \qquad
# \partial_t V = D_V \nabla^2 V - k V - \min(V, e)\,[\text{vessel}] + s_V\,[\text{hypoxic}]
# ```
#
# | What happens in the tissue | Paper | Statement in the model |
# |---|---|---|
# | Cells stick to each other and to the matrix | Eq. (1), Table 2 | `contacts => J[kind, neighbor_kind]` |
# | A cell keeps its size, and grows before it divides | Eq. (2), p. 9 | `cells => γ_e * (volume - V_target)^2` |
# | A cell stays in one piece | Eq. (3) | `cells => α * (pieces > 1)` |
# | Tumor cells move to nutrient, sprouts to VEGF | Eqs. (4), (5) | the two `@drive` lines |
# | Vessels supply, tumor cells consume | Eq. (7) | `@fields n = …` |
# | Starved cells send VEGF, vessels take it up | Eq. (8) | `@fields V = …` |
# | Receptors read the surroundings | p. 12–13 | `@before_mcs` |
# | The signaling network picks the phenotype | Fig. 3 | `grows`, `migrates` |
# | Starved cells rest, then die | p. 14, p. 18 | `@transition … quiescent`, `… necrotic` |
# | Cells without signal undergo apoptosis | p. 13–14 | `@remove` |
# | VEGF activates vessel cells | p. 13 | `@transition … active` |
# | Crowded vessel cells stop growing | p. 19 | `cad == 0` in the growth and division rules |
#
# The complete model, as it ships:
#
# ```julia
# @potts_model JafariTumorAngiogenesis begin
#     @structural_parameters begin
#         lattice = (300, 300)
#         integrin = :any_contact
#     end
#     @kinds begin
#         ecm
#         vascular
#         neovascular
#         active
#         migrating
#         proliferating
#         quiescent
#         necrotic
#         endothelial = (vascular, neovascular, active)
#         viable = (migrating, proliferating, quiescent)
#         cancer = (viable, necrotic)
#     end
#     @parameters begin
#         T_m = 10.0
#         γ_e = 8.0
#         α = 300.0
#         A_Q = 32.0
#         A_EC = 64.0
#         cycle = 1440.0
#         χ_n = 100.0
#         χ_V = 1.61e6
#         T_RTK = 4.48e-3
#         T_hyp = 2T_RTK
#         T_V = 9.5e-4
#         T_ITG = 0.3
#         T_cad = 0.3
#         T_Wnt = 0.15
#         therapy = 1.0e9
#         β_P = 0.0969375
#         β_Q = 0.0451875
#         J[kind, kind] = [
#             66 12 12 12 12 12 12 10
#             12 5 5 5 30 30 30 30
#             12 5 5 5 30 30 30 30
#             12 5 5 5 30 30 30 30
#             12 30 30 30 8 8 8 10
#             12 30 30 30 8 8 8 10
#             12 30 30 30 8 8 8 10
#             10 30 30 30 10 10 10 8
#         ]
#     end
#     @variables begin
#         V_target(cell) = ifelse(kind <= active, A_EC, A_Q)
#         n_cell(cell) = 0.0
#         V_cell(cell) = 0.0
#         itg(cell) = 1.0
#         rtk(cell) = 1.0
#         wnt(cell) = 1.0
#         cad(cell) = 0.0
#     end
#     @lattice Lattice(lattice; boundary = Periodic(), neighborhood = NeighborOrder(4))
#     @neighborhoods begin
#         proposal = VonNeumann(1)
#         faces = VonNeumann(1)
#     end
#     @fields n = JafariFields.nutrient(lattice) (
#         JafariFields.cap => ifelse(
#             (kind == migrating) | (kind == proliferating), β_P,
#             ifelse(kind == quiescent, β_Q, 0.0)
#         ),
#         JafariFields.vessel => ismember(kind, endothelial),
#     )
#     @fields V = JafariFields.vegf(lattice) (
#         JafariFields.ecs => ismember(kind, endothelial),
#         JafariFields.hypoxic => kind == quiescent,
#     )
#     @energy begin
#         contacts => J[kind, neighbor_kind]
#         cells => γ_e * (volume - V_target)^2
#         cells => α * (pieces > 1)
#     end
#     @drive copy => ifelse(
#         (kind[new] == migrating) | (kind[old] == migrating),
#         -χ_n * (n[target] - n[source]), 0.0
#     )
#     @drive copy => ifelse(
#         (kind[new] == active) | (kind[old] == active),
#         -χ_V * (V[target] - V[source]), 0.0
#     )
#     integrin in (:any_contact, :exempt_interior, :exempt_quiescent) || throw(
#         ArgumentError(
#             "JafariTumorAngiogenesis: `integrin` must be one of :any_contact, \
#             :exempt_interior, :exempt_quiescent, got $(repr(integrin))"
#         )
#     )
#     to_ecm = count(neighbor_kind == ecm for _ in contacts(faces))
#     to_any = count(true for _ in contacts(faces))
#     @before_mcs begin
#         n_cell ~ integral(n) / volume
#         V_cell ~ integral(V) / volume
#         rtk ~ ifelse(
#             kind ∈ endothelial, V_cell >= T_V, (n_cell >= T_RTK) & (mcs < therapy)
#         )
#         cad ~ (to_any - to_ecm) / volume >= T_cad
#         wnt ~ to_ecm / volume >= T_Wnt
#     end
#     if integrin === :any_contact
#         @before_mcs itg ~ ifelse(kind ∈ endothelial, to_ecm, to_any) / volume >= T_ITG
#     elseif integrin === :exempt_interior
#         @before_mcs itg ~ (to_ecm / volume >= T_ITG) | ((to_ecm == 0) & (kind ∈ cancer))
#     else
#         @before_mcs itg ~ (to_ecm / volume >= T_ITG) | (kind == quiescent)
#     end
#     grows = (itg > 0) & (rtk > 0)
#     migrates = (itg > 0) & ((wnt > 0) | (cad == 0))
#     @after_mcs V_target ~ Pre(V_target) + ifelse(
#         grows & ((kind == migrating) | (kind == proliferating)), A_Q / cycle,
#         ifelse(grows & (kind == active) & (cad == 0), A_EC / cycle, 0.0)
#     )
#     # the apoptosis output; a starved cell becomes quiescent instead
#     starved = (mcs < therapy) & (n_cell < T_hyp)
#     @remove cells(migrating, proliferating) when = !grows & !starved
#     @remove cells(quiescent) when = mcs >= therapy
#     @transition cells(quiescent) => necrotic when = n_cell < T_RTK
#     @transition cells(migrating, proliferating) => quiescent when = n_cell < T_hyp
#     @transition cells(proliferating, quiescent) => migrating when =
#         migrates & (n_cell >= T_hyp)
#     @transition cells(migrating, quiescent) => proliferating when =
#         !migrates & (n_cell >= T_hyp)
#     @transition cells(neovascular) => active when = V_cell >= T_V
#     @divide cells(migrating, proliferating) when = grows & (volume >= 2A_Q),
#         along = RandomPlane(), V_target => A_Q
#     @divide cells(active) when = grows & (cad == 0) & (volume >= 2A_EC),
#         along = RandomPlane(), V_target => A_EC
#     @observed begin
#         n_viable ~ count(true for c in cells(viable))
#         tumor_sites ~ sum(volume for c in cells(cancer))
#     end
#     @sweep Metropolis(; temperature = T_m)
# end
# ```
#
# The two fields are plain ModelingToolkit `PDESystem`s in the module `JafariFields`:
#
# ```julia
# module JafariFields
#     using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
#         @parameters, t_nounits as t
#     using PottsDynamics.LatticePDE: laplacian, masked, lattice_domain
#     const Dt = Differential(t)
#     @parameters x y
#     @variables n(..) V(..) cap(..) [input = true] vessel(..)::Bool [input = true]
#     @variables hypoxic(..)::Bool [input = true] ecs(..)::Bool [input = true]
#
#     # Eq 7: `∂n/∂t = D_n Δn − min(n, β)`, held at `S_n` on the endothelial sites. `cap` is
#     # β of the site's kind (0 off the tumor). `min(n, β) = n − max(n − β, 0)`.
#     function nutrient(lattice)
#         @parameters D_n = 3750.0 S_n = 1.655625 n₀ = 4.6
#         N, B = n(t, x, y), cap(t, x, y)
#         eq = Dt(N) ~ D_n * laplacian(N) - N + max(N - B, 0)
#         return PDESystem(
#             [eq], [n(0, x, y) ~ n₀, N ~ masked(vessel(t, x, y), S_n)],
#             lattice_domain(t, (x, y), lattice), [t, x, y],
#             [N, B, vessel(t, x, y)], [D_n, S_n, n₀]; name = :nutrient
#         )
#     end
#
#     # Eq 8: `∂V/∂t = D_V ΔV − k V − min(V, e) [endothelial] + s_V [hypoxic]`
#     function vegf(lattice)
#         @parameters D_V = 37.5 k_V = 0.015625 e_V = 3.125e-5 s_V = 0.035
#         W = V(t, x, y)
#         eq = Dt(W) ~ D_V * laplacian(W) - k_V * W - (W - max(W - e_V, 0)) * ecs(t, x, y) +
#             s_V * hypoxic(t, x, y)
#         return PDESystem(
#             [eq], [V(0, x, y) ~ 0.0], lattice_domain(t, (x, y), lattice), [t, x, y],
#             [W, ecs(t, x, y), hypoxic(t, x, y)], [D_V, k_V, e_V, s_V]; name = :vegf
#         )
#     end
# end
# ```

# ## Visual validation against the paper
#
# The pilot repeats the paper's growth experiment three times with one changed constant,
# once with the paper's own constant, and once with the therapy. Twenty targets and their
# tolerances were committed before the first run. Six more were added on 2026-12-29, after
# the pilot, because the first list had left them out.
#
# ### Tumor area over time
#
# Lines are our runs. Dots are the paper's values, from the data file it published with its
# Figure 9.

series = read_tsv("series.tsv") #hide
num(r, k) = parse(Float64, r[k]) #hide
paper_area = [0 => 2096, 1 => 3968, 2 => 7888, 3 => 15504, 4 => 29952, 5 => 45424] #hide
fig = Figure(size = (860, 340)) #hide
ax = Axis(fig[1, 1]; xlabel = "time (days)", ylabel = "tumor area (10³ μm²)") #hide
ax2 = Axis(fig[1, 2]; xlabel = "time (days)", ylabel = "tumor cells") #hide
styles = [ #hide
    ("effective", "#2166ac", "calibrated D_n"), ("printed", "#b2182b", "printed D_n"), #hide
    ("therapy3", "#4d9221", "RTK blocked on day 3"), #hide
] #hide
for (arm, color, label) in styles #hide
    rows = filter(r -> r["arm"] == arm, series) #hide
    for s in unique(r["seed"] for r in rows) #hide
        q = filter(r -> r["seed"] == s, rows) #hide
        t = num.(q, "mcs") ./ 1440 #hide
        lines!(ax, t, 16.0e-3 .* num.(q, "tumor_sites"); color, label) #hide
        viable = num.(q, "migrating") .+ num.(q, "proliferating") .+ num.(q, "quiescent") #hide
        lines!(ax2, t, viable; color) #hide
    end #hide
end #hide
scatter!(ax, first.(paper_area), 1.0e-3 .* last.(paper_area); color = :black, label = "paper") #hide
scatter!(ax2, 0:4, [4, 6, 12, 24, 41.5]; color = :black) #hide
axislegend(ax; position = :lt, unique = true, framevisible = false) #hide
fig #hide

# For the first four days the tumor area follows the paper. After that ours keeps doubling
# every day, while the paper's growth slows. Our tumor also has more and smaller cells:
# every cell divides once a day, so the count goes 4, 8, 16, 32, 64.
#
# With the paper's own diffusion constant growth is the same for the three days of that run,
# so its red line is hidden under the others. The nutrient hardly falls: on day 3 its lowest
# level is 0.3 % below the vessel level, against 37 % with the calibrated constant. That is
# why the paper's constant gives no starved core.
#
# ### Does it match?
#
# Partly: 13 checks pass and 13 fail. The early growth matches. The area on days 1 to 4, the
# doubling time and the diameters are in the paper's range (these rows describe one curve,
# so they are not independent).
#
# The later growth does not match. The tumor is too large from day 5 on, no cell is necrotic
# by day 6, and there are too many cells on every day: 128 against 53.5 on day 5. The
# starved core appears at a diameter of about 333 μm, where the paper has 200 μm. We set the
# diffusion constant by a simple formula to give 200 μm, and the formula missed. We have not
# adjusted it again, because a constant tuned until the curves agree would test nothing.
#
# The sprouts are mixed. Their speed over the first 2 h and over 10 h is in range, the
# second one barely (9.9 μm/h, where 9.4 is the lower limit). Between 4 and 10 h they are
# too slow. Their speed also rises from the first hour to the second before it falls, while
# the paper's falls throughout. All of this comes from three runs.
#
# Blocking the receptor removes the whole tumor within an hour. The paper's tumor shrinks to
# about a quarter and stays there. One therapy check passes only because it is one-sided,
# and the other, the size of the reduction after one day, fails. Every row is in the
# [audit](@ref audit-jafari).
#
# ## Explore and measure
#
# The model reads its signaling table from the paper's Figure 3. `jafari_phenotype` gives
# the answer of that table for one cell. The arguments are the four receptor inputs:
# integrin, RTK, Wnt and cadherin.

(
    seed_cell = jafari_phenotype(true, true, true, false),
    crowded_without_wnt = jafari_phenotype(true, true, false, true),
    receptor_blocked = jafari_phenotype(true, false, true, false),
)

# The state holds the counts that the paper plots. A solution gives them by name:

grown[:n_viable][end], treated[:n_viable][end]

# Other questions are one `remake` away:
#
# ```julia
# remake(prob; p = [:T_V => 1.5e-3])          # vessels that need more VEGF
# remake(prob; p = [:T_ITG => 0.4])           # cells that need more contact to survive
# remake(prob; p = [:D_n => 3750.0])          # the paper's diffusion constant
# ```
#
# ```@docs
# JafariTumorAngiogenesis
# jafari_dims
# jafari_state
# jafari_phenotype
# ```
#
# ## [Verification, provenance and parameter audit](@id audit-jafari)
#
# ```@raw html
# <details><summary>Deviations table, every verdict, parameter sources, seeds and provenance (click to open)</summary>
# ```
#
# ### The record
#
# The numbers on this page come from the pilot record
# `lib/PottsModels/reproductions/data/11a/pilot-2026-12-29/`. A pilot has three runs of six
# days where the full protocol has eight of fifteen. It can show that a target is missed by
# a wide margin. It cannot establish agreement, so the model stays provisional.
#
# ### Verdicts

let rows = read_tsv("verdicts.tsv") #hide
    cell(x) = replace(x, "|" => "\\|") #hide
    mark(r) = r == "FAIL" ? "**FAIL**" : r #hide
    n(k) = count(r -> r["result"] == k && isempty(r["required"]), rows) #hide
    Markdown.parse( #hide
        "**$(n("PASS")) PASS, $(n("FAIL")) FAIL, $(n("PARKED")) PARKED.** For a parked " * #hide
            "row the tolerance column gives the reason.\n\n" * #hide
            "| Target | Paper | Ours | Tolerance | Source | Result | Added |\n" * #hide
            "|---|---|---|---|---|---|---|\n" * join( #hide
            [ #hide
                "| " * join( #hide
                    cell.( #hide
                        [ #hide
                            r["target"], r["paper"], r["ours"], #hide
                            r["tolerance"], r["source"], mark(r["result"]), r["added"], #hide
                        ] #hide
                    ), " | " #hide
                ) * " |" #hide
                    for r in rows #hide
            ], "\n" #hide
        ) #hide
    ) #hide
end #hide

# A date in the last column marks a row that was added after the pilot. Its paper value and
# tolerance come from the specification, but the pilot's result was known when the row was
# written. V11a-1, the signaling table, is exact logic and is tested in the package's tests:
# 15 of the 16 cells agree (deviations table).
#
# The row "control" is a negative control: with the printed diffusion constant no cell
# should become hypoxic, and its FAIL is the expected outcome. In this pilot it proves
# little. That run ends on day 3, and the other runs have no hypoxic cell before day 5.3
# either. The full run is long enough.
#
# ### Deviations
#
# The paper has no published code, so each choice below is ours where the paper is silent.
# `D_n` was set once, before any run, from the paper's text. The integrin input was chosen
# by a short screen for a tumor that grows at all. No choice was adjusted to a target of the
# table above.
#
# The specification names another test for the integrin input, and **it was not applied**.
# The chosen reading must also give the paper's sensitivity to `T_ITG` (p. 26): small tumors
# below 0.2, growth from 0.2 to 0.3, and disrupted growth above 0.35. No run varied `T_ITG`,
# so the reading rests on the growth screen alone. A sweep of `T_ITG` belongs to V11a-11.
#
# | Item | Ours | Paper | Reason | Author question |
# |---|---|---|---|---|
# | V11a-5 radius on day 6 (**FAIL**) | 210 μm | 128 μm | growth does not slow: the core starves later than in the paper, and few cells are quiescent | not asked |
# | V11a-6 area on day 5 (**FAIL**) | 68 500 μm² | 45 424 μm² | as above | not asked |
# | V11a-4 first necrotic cell (**FAIL**) | none by day 6 | day 5 | a consequence of the late starved core (day 5.3) | not asked |
# | V11a-6b cell counts on days 1 to 6 (**FAIL**, 6 rows) | 8, 16, 32, 64, 128, 254 | 6, 12, 24, 41.5, 53.5, 59.5 | our seed cells all divide on day 1, and in step after that; the paper gives no division rule | not asked |
# | V11a-4 onset of the hypoxic core (**FAIL**) | diameter 330 to 335 μm | about 200 μm (p. 18) | the formula behind `D_n` = 25 assumes a centered tumor and an uptake that stays at `β` down to `T_hyp`; the tumor is nearer to one vessel, and below `β` the uptake is `n`, which is less | not asked |
# | V11a-10 therapy (**PASS**, one-sided) | no tumor cell left | on day 7, 3696 μm² is left: 23.6 % of the largest area (15 680 μm² on day 3.47), or 27 % of the area on day 3.2 (13 488 μm²) that the specification uses | every apoptotic cell is removed at once, and there are no necrotic cells yet on day 3 | not asked |
# | V11a-10b reduction after 1 day (**FAIL**) | 100 % | 73.8 % | as above; the paper does not define its reference area, but 100 % does not depend on it | not asked |
# | V11a-2 sprout speed over 2 h and 10 h (**PASS**) | net displacement of the farthest active vessel site over the time since the first active cell; 12, 11.2 and 6.4 μm/h over 10 h, a marginal pass | the 10 h value is the median of the plotted speeds from 0.2 to 10 h | our median of the same readings from 1 h on is 15.4 μm/h, also in range; in one run a piece of vessel with an active cell breaks off, so this is not always the speed of a connected sprout | not asked |
# | V11a-2 speed in progress, and its decrease (**FAIL**, 2 rows) | 6.7 μm/h between readings from 4 to 10 h; the speed rises by 2.7 μm/h from the first hour to the second | 11 ± 1.2 μm/h; the plotted speed falls | the paper records "the total sprout displacement with time" (p. 15) and does not define the speed at a time. As displacement over time, the first value is 13.1 and would pass, and the rise is 1.3 and would still fail. The stricter reading is scored, because it was chosen after the pilot | not asked |
# | VEGF uptake `e` | 0.001 / 32 pg per site and MCS, so 0.001 pg per cell and minute | 0.001 pg per cell and second (Table 2) | Bauer et al. (2007, 2009) give 0.06 pg per cell and hour, which is 0.001 per minute; we read the printed second as a minute (our inference: the paper cites a review for the value). With 60 times this value, a vessel site could take up 0.0019 pg per MCS, twice the activation threshold `T_V`. That value was not run | not asked |
# | Nutrient diffusion `D_n` | 3750 (printed) by default; 25 in the runs of this page | 10³ μm²/s (Table 2), which is 3750 sites² per MCS | with the printed value a tumor of 200 μm lowers the nutrient by about 1 %, so no cell starves; 25 follows once from the paper's hypoxic core at about 200 μm (p. 18) | not asked |
# | Uptake of quiescent cells `β_Q` | Table 2 | Table 4 prints `β_P / 2` | the two tables disagree | not asked |
# | Hypoxia threshold | `T_hyp = 2 T_RTK` | not stated | the group's 2022 paper (*Cell Prolif.* 55, e13187) puts the quiescence threshold at twice this `T_RTK` | not asked |
# | Necrosis | a quiescent cell below `T_RTK` | "continued deprivation" (p. 18), no rule | the same threshold as survival | not asked |
# | Starved cells | become quiescent, then necrotic | below `T_RTK` a cell is apoptotic (p. 13) | read with p. 14 and p. 18: a starved core rests and then dies in place | not asked |
# | Chemotaxis `χ_n`, `χ_V` | 100 and 1.61 × 10⁶ | not stated | `χ_V` from the 2022 paper; `χ_n` is a provisional value, since the 2022 value does not fit these units | not asked |
# | Integrin input, tumor cells | contact with anything, over area | "cell-ECM and cell-cell contact" (p. 12) | with ECM contact alone, a tumor stays at 2 to 4 cells, even when cells inside the tumor or quiescent cells are exempt (screen at 128², 2 days, seeds 1 and 2); with any contact it has 15 cells (seed 1). The screen is not in the record | not asked |
# | Wnt input | ECM contact over area ≥ 0.15 | threshold only | the four seed cells "are able to migrate" (p. 17), which needs Wnt or no cadherin | not asked |
# | Contact measure | first-order pairs over area | not stated | the counts of the CompuCell3D demo that the parameters come from (D-346) | not asked |
# | Contact inhibition | active vessel cells only | also blocks tumor growth at `T_cad` ≤ 0.2 (p. 26) | at the default `T_cad` = 0.3 it would stop the four seed cells at the start | not asked |
# | Figure 3, integrin only, no cadherin | apoptosis (0010) | 0011 printed | the rules of Table 1 give 0010; the cell dies in both | not asked |
# | Neighborhoods | fourth order for energy, first order for copies | not stated | the CompuCell3D demo and default | not asked |
# | Growth | the target area rises by one cell area per 24 h; division at twice the area | "double their size", 24 h (p. 9, p. 13) | the ramp and its shape are not stated | not asked |
# | Apoptosis | the cell is removed at once; vessel cells do not undergo it | not stated | simplest rule | not asked |
# | `γ_e` of necrotic cells | 8 | not in Table 2 | the value of every other kind | not asked |
# | Vessels | read from Figure 6A by eye; 2 of the inactive types, one can activate | figures only, "two types of inactive ECs" (p. 22) | no numbers in the paper | not asked |
# | Vessel source | the nutrient is held at `S_n` on vessel sites | both a source and a boundary value (Eq. 7) | the boundary value is used; it is below the initial nutrient, which first drains | not asked |
# | Host cells | left out | in Figures 11 and 13 | no parameters given | not asked |
# | Therapy | RTK off in tumor cells | "a receptor is deactivated" (p. 28) | which receptor is not stated | not asked |
#
# ### Paper and sources
#
# - M. Jafari Nivlouei, M. Soltani, J. Carvalho, R. Travasso, M. R. Salimpour, E. Shirani,
#   "Multiscale modeling of tumor growth and angiogenesis: Evaluation of tumor-targeted
#   therapy", *PLoS Comput. Biol.* **17**(6), e1009081 (2021), with its S1 Data workbook.
# - The paper links no model code.
#
# ### Protocol and the full run
#
# `scripts/protocol.jl` in the record's parent directory holds the arms, seeds and targets.
# The full tier has 56 runs. On 2026-12-29 its rows were written out: high `T_V` (V11a-3),
# days 8 to 15 with and without angiogenesis (V11a-5, V11a-6, V11a-6b), and the therapy
# plateau and reductions (V11a-10, V11a-10b), for which the therapy runs now last 10 days
# after the start. V11a-11 needs a parameter sweep that no tier has, so it stays parked.
# From the repository root:
#
# ```
# lib/PottsModels/reproductions/data/11a/scripts/run_full.sh <dir> 8
# ```
#
# A finished run is kept, so a rerun resumes.
#
# ### Provenance

let p = TOML.parsefile(joinpath(RECORD, "provenance.toml")) #hide
    esc(x) = replace(x, "_" => "\\_") #hide
    Markdown.parse( #hide
        "Commit `$(first(p["commit"], 9))` (" * #hide
            (p["dirty"] ? "tree with changes" : "clean tree") * "), Julia $(p["julia"]), " * #hide
            "$(p["cpu"]), CPU. $(esc(p["algorithm"])). Field solver: $(p["field_solver"]). Seeds: " * #hide
            esc(join(sort(collect(keys(p["seeds"]))), ", ")) * ". Threads per run: " * #hide
            "$(p["threads"]). Wall times, side by side: " * #hide
            esc(join(("$k $v s" for (k, v) in sort(collect(p["job_wall_s"]))), ", ")) * ". " * #hide
            get(p, "note", "") #hide
    ) #hide
end #hide

# | Date | Change | Reason |
# |---|---|---|
# | 2026-12-29 | First version, provisional | pilot record |
# | 2026-12-29 | Six targets and six parked rows added; the FULL tier's rows written out; no new run | review |
#
# ```@raw html
# </details>
# ```
