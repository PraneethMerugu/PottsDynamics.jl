# # [Sprouting blood vessels (Bauer, Jackson & Jiang, 2007)](@id model-bauer2007)
#
# A tumor that needs oxygen sends out the signal VEGF. Cells of a nearby vessel follow it,
# and a new vessel sprouts. Bauer, Jackson and Jiang modeled the first days of such a
# sprout, cell by cell, in a tissue of matrix fibers, fluid and other cells. In their
# simulations sprouts branch and fuse although no rule tells them to, and the fibers guide
# them.
#
# > **Paper reproduction, provisional** · Bauer, Jackson & Jiang,
# > *Biophys. J.* **92**, 3105–3121 (2007),
# > doi:[10.1529/biophysj.106.101501](https://doi.org/10.1529/biophysj.106.101501) ·
# > shipped as [`Bauer2007`](@ref) ·
# > provisional: 6 of 29 checks pass; the sprouts are too short and too wide, and the arms
# > with VEGF-driven division do not grow
# > ([audit](@ref audit-bauer))
#
# ## The sprout at paper scale
#
# Each panel is the last state of one run of the record: 166 μm from the vessel on the left
# to the tumor on the right, after 16.6 days (9.4 days for soluble VEGF).

using CairoMakie, Markdown, PottsModels, TOML #hide
CairoMakie.activate!(type = "png") #hide
const DATA = joinpath(pkgdir(PottsModels), "reproductions", "data", "07") #hide
const RECORD = joinpath(DATA, "sweep-2026-12-29") #hide
function read_tsv(name) #hide
    rows = split.(filter(!isempty, readlines(joinpath(RECORD, name))), '\t') #hide
    return [Dict(zip(rows[1], r)) for r in rows[2:end]] #hide
end #hide
function read_cells(name) #hide
    columns = map(eachline(joinpath(RECORD, name * ".cells"))) do line #hide
        runs = [parse.(Int, split(r, '*')) for r in split(line)] #hide
        reduce(vcat, [fill(c, n) for (c, n) in runs]) #hide
    end #hide
    return reduce(hcat, columns) #hide
end #hide
## the first stroma under the last endothelial cells; dark lines are cell edges #hide
function panel!(ax, name; state...) #hide
    cells = read_cells(name) #hide
    σ, kinds = last.(bauer2007_state(; state...)[1:2]) #hide
    code = Dict(:fluid => 1, :matrix => 2, :tissue => 3, :tip => 1) #hide
    image = [code[kinds[c]] for c in σ] #hide
    for i in CartesianIndices(cells) #hide
        c = cells[i] #hide
        c == 0 && continue #hide
        right, up = i + CartesianIndex(1, 0), i + CartesianIndex(0, 1) #hide
        edge = any(j -> checkbounds(Bool, cells, j) && cells[j] != c, (right, up)) #hide
        image[i] = edge ? 5 : 4 #hide
    end #hide
    colors = [:gray92, "#cbbf9a", "#4a5a7a", "#d9604c", "#7a2418"] #hide
    hidedecorations!(ax) #hide
    heatmap!( #hide
        ax, image; colorrange = (0.5, 5.5), #hide
        colormap = cgrad(colors, 5; categorical = true) #hide
    ) #hide
    return nothing #hide
end #hide
fig = Figure(size = (900, 640)) #hide
panels = [ #hide
    ("full_s101", "fibers and tissue cells", (;)), #hide
    ("fibers_s201", "fibers only", (; tissue = false)), #hide
    ("tissue_s301", "tissue cells only", (; fibers = false)), #hide
    ("none_s401", "plain fluid", (; fibers = false, tissue = false)), #hide
    ("shallow_s1001", "soluble VEGF, 9.4 days", (;)), #hide
    ("steep_s1101", "bound VEGF", (;)), #hide
] #hide
for (k, (name, title, state)) in enumerate(panels) #hide
    ax = Axis(fig[fldmod1(k, 2)...]; title, aspect = DataAspect()) #hide
    panel!(ax, name; state...) #hide
end #hide
save("07_bauer2007_sprouts.png", fig) #hide
fig #hide

# Endothelial cells are red, tissue cells blue, fibers tan and fluid gray.
#
# In the paper the first four are thin sprouts, about 14 μm wide with fibers and 19 μm
# without, that cross half to two thirds of the gap. Ours are broad fronts, 30 to 55 μm
# wide, that cover 15 to 30 % of it. In the last two panels one cell stays at the vessel and
# never divides.
#
# ## Run this in 10 seconds
#
# Five days of one sprout, with and without VEGF. On an AMD Ryzen AI Max+ 395 the two solves
# take about 10 s after compilation.

using PottsDynamics, PottsModels, CairoMakie
using PottsDynamics.LatticePDE: LatticePCG

@named sprout = Bauer2007()
start = bauer2007_state()
prob = PottsProblem(
    sprout, start, (0, 120); seed = 1, capacity = 64,
    field_solver = BackwardEuler(; linsolve = LatticePCG(; maxiters = 200))
)
with_vegf = solve(prob, SequentialCPM(); save_everystep = false)
no_vegf = solve(
    remake(prob; u0 = [start; :V => zeros(300, 192)], p = [:S => 0.0]), SequentialCPM();
    save_everystep = false
)

fig = Figure(size = (860, 300))
for (j, (sol, title)) in enumerate(((with_vegf, "VEGF"), (no_vegf, "no VEGF")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(ax, sol; color = :kind, boundaries = false)
end
fig

# Without VEGF the first cell stays inactive and nothing sprouts.
#
# ## The model at a glance
#
# The energy is the paper's Eq. (2), and VEGF follows its Eq. (1):
#
# ```math
# H = \sum_{\text{pairs}} J_{\tau\tau'} (1 - \delta_{\sigma\sigma'})
#   + \sum_\sigma \gamma_\tau (a_\sigma - A^T_\sigma)^2,
# \qquad
# \partial_t V = D \nabla^2 V - \lambda V - \min(V, \beta)\,[\text{endothelial}]
# ```
#
# A copy that the tip cell wins adds ``\mu\,\Delta V`` with ``\mu < 0``, so the tip gains
# energy by moving up the VEGF gradient (Eq. 3).
#
# | What happens in the tissue | Paper | Statement in the model |
# |---|---|---|
# | Cells stick to each other and to the fibers | Eq. (2), Table 1 | `contacts => J[kind, neighbor_kind]` |
# | A cell keeps its size, or doubles it to divide | Eq. (2), p. 3111 | `cells(endothelial) => γ_e * (…)^2` |
# | The tip follows VEGF | Eq. (3) | `@drive copy => …` |
# | Only endothelial cells invade | p. 3111 | the first `@constraint` |
# | VEGF spreads, decays and is taken up | Eq. (1) | `@fields V = …` |
# | A cell without enough VEGF is inert | p. 3112–3113 | `active`, `@transition … => inactive` |
# | The leading cell is the tip | p. 3112 | `lead`, `@transition … => tip` |
# | One cell behind the tip proliferates | p. 3112, p. 3119 | `zone`, `pick` |
# | A cell divides after 18 h, when it has doubled | p. 3112 | `done`, `@divide` |
# | The tip dissolves fibers | p. 3112 | `@convert_sites degradation` |
#
# The complete model, as it ships:
#
# ```julia
# @potts_model Bauer2007 begin
#     @structural_parameters begin
#         lattice = (300, 192)
#         buds = 1
#         proliferation = :region
#         adhesion = NeighborOrder(2)
#         chemotaxis = :gain
#     end
#     @kinds begin
#         medium
#         fluid
#         matrix
#         tissue
#         tip
#         stalk
#         proliferating
#         inactive
#         endothelial = (tip, stalk, proliferating, inactive)
#     end
#     @parameters begin
#         T = 0.01
#         A_e = 256.0
#         γ_e = 0.7
#         γ_t = 0.8
#         γ_m = 0.0
#         γ_f = 0.0
#         μ = -1.5e5
#         v_a = 1.0e-4
#         v_p = 5.0e-3
#         cycle = 18.0
#         doubled = 0.9
#         d_p = 16.0
#         both = 0.0
#         k_deg = 1.0
#         refill = 1.0
#         J[kind, kind] = [
#             0 0 0 0 0 0 0 0
#             0 35 35 32 32 32 32 32
#             0 35 5 30 16 16 16 16
#             0 32 30 2 31 31 31 31
#             0 32 16 31 1 1 1 1
#             0 32 16 31 1 1 1 1
#             0 32 16 31 1 1 1 1
#             0 32 16 31 1 1 1 1
#         ]
#     end
#     @variables begin
#         bud(cell) = 1.0
#         A_rest(cell)
#         clock(cell) = 0.0
#         x_c(cell) = 0.0
#         V_c(cell) = 0.0
#         active(cell) = 1.0
#         front(cell) = 0.0
#         lead(cell) = 0.0
#         zone(cell) = 0.0
#         pick(cell) = 0.0
#         pore(cell)::CellRef
#         rim(cell) = 0.0
#     end
#     @initialization_equations A_rest ~ volume
#     @lattice Lattice(lattice; boundary = (Closed(), Periodic()), neighborhood = adhesion)
#     @neighborhoods begin
#         proposal = UnlikeNeighbor(Moore(1))
#         ring = Moore(1)
#     end
#     @fields V = Bauer2007Fields.vegf(lattice) (
#         Bauer2007Fields.ec => ismember(kind, endothelial),
#     )
#     @energy begin
#         contacts => J[kind, neighbor_kind]
#         cells(endothelial) =>
#             γ_e * (volume - A_e * ifelse(kind == proliferating, 2, 1))^2
#         cells(tissue) => γ_t * (volume - A_rest)^2
#         cells(matrix) => γ_m * (volume - A_rest)^2
#         cells(fluid) => γ_f * (volume - A_rest)^2
#     end
#     wins = (kind[new] == tip) | ((kind[new] == proliferating) & (both > 0.5))
#     loses = (kind[old] == tip) | ((kind[old] == proliferating) & (both > 0.5))
#     chemotaxis in (:gain, :gain_or_loss) || throw(
#         ArgumentError(
#             "Bauer2007: `chemotaxis` must be :gain or :gain_or_loss, got \
#             $(repr(chemotaxis))"
#         )
#     )
#     counts = chemotaxis === :gain ? wins : wins | loses
#     @drive copy => ifelse(counts, μ * (V[target] - V[source]), 0.0)
#     @constraint (kind[new] ∈ endothelial) |
#         ((kind[new] == fluid) & (kind[old] ∈ endothelial) & (refill > 0.5))
#     @constraint (kind[new] != inactive) & (kind[old] != inactive)
#
#     proliferation in (:region, :vegf) || throw(
#         ArgumentError(
#             "Bauer2007: `proliferation` must be :region or :vegf, got \
#             $(repr(proliferation))"
#         )
#     )
#     far = 1.0e6
#     # over the cells of the same bud: the maximum of `x`, and whether this cell has it
#     highest(x) = sum(
#         ifelse(
#             bud == b, maximum(ifelse(bud == b, x, -far) for c in cells(endothelial)), 0.0
#         ) for b in 1:buds
#     )
#     is_highest(x) = sum(
#         ifelse(
#             (bud == b) & (x > -far),
#             id == argmax(ifelse(bud == b, x, -far) for c in cells(endothelial)), false
#         ) for b in 1:buds
#     )
#     in_bud(p) = sum(
#         ifelse(bud == b, count(p & (bud == b) for c in cells(endothelial)), 0)
#             for b in 1:buds
#     )
#     tip_grows = (proliferation === :region) & (d_p <= 0)
#     done = (active > 0) & (clock >= cycle) & (volume >= 2 * doubled * A_e)
#     @after_mcs begin
#         x_c ~ centroid(1)
#         V_c ~ integral(V) / volume
#         active ~ (kind ∈ endothelial) & (V_c >= v_a)
#         clock ~ ifelse(kind == proliferating, Pre(clock) + 1, 0.0)
#         # the leading active cell of each bud; a proliferating cell does not migrate
#         front ~ ifelse((active > 0) & ((kind != proliferating) | tip_grows), x_c, -far)
#         lead ~ is_highest(front)
#     end
#     if proliferation === :region
#         # one cell of each bud at a time: the one nearest to `d_p` behind the leading cell
#         @after_mcs begin
#             zone ~ ifelse(
#                 (active > 0) & (kind != proliferating),
#                 -abs(highest(front) - x_c - d_p) -
#                     ifelse((lead > 0) & (d_p > 0), far / 2, 0.0),
#                 -far
#             )
#             pick ~ is_highest(zone) & (in_bud(kind == proliferating) == 0)
#         end
#     else
#         # every active cell with enough VEGF, but not the leading one, unless it is alone
#         @after_mcs pick ~ (active > 0) & (kind != proliferating) & (V_c >= v_p) &
#             ((lead == 0) | (in_bud(active > 0) == 1))
#     end
#     @transition cells(tip, stalk, proliferating) => inactive when = active == 0,
#         clock => 0.0
#     @transition cells(proliferating) => stalk when = done, clock => 0.0
#     @transition cells(tip, stalk, inactive) => proliferating when = pick > 0, clock => 1.0
#     @transition cells(stalk, inactive) => tip when = lead > 0
#     @transition cells(tip) => stalk when = lead == 0
#     @transition cells(inactive) => stalk when = active > 0
#     @divide cells(proliferating) when = done, along = minor_axis()
#
#     # the tip turns matrix sites next to it into fluid, `k_deg` of them per MCS on average
#     touches_tip = any(kind[n] == tip for n in ring(site))
#     @after_mcs begin
#         pore ~ ifelse(kind == matrix, argmax(volume for c in cells(fluid)), 0)
#         rim ~ integral((kind == matrix) & touches_tip)
#     end
#     @convert_sites degradation cells(matrix) begin
#         to = pore
#         at = touches_tip
#         p = k_deg * count(kind == tip for c in cells(endothelial)) / max(rim[owner], 1)
#     end
#     @observed begin
#         n_cells ~ count(true for c in cells(endothelial))
#         sprout_sites ~ sum(volume for c in cells(endothelial))
#     end
#     @sweep Metropolis(; temperature = T)
# end
# ```
#
# VEGF is a plain ModelingToolkit `PDESystem`:
#
# ```julia
# module Bauer2007Fields
#     using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
#         @parameters, t_nounits as t
#     using PottsDynamics.LatticePDE: laplacian, lattice_domain
#     const Dt = Differential(t)
#     @parameters x y
#     @variables V(..) ec(..)::Bool [input = true]
#
#     # `∂V/∂t = D ΔV − λ V − B`, with `B = min(V, β) = V − max(V − β, 0)` on endothelial
#     # sites; `V = 0` at the parent vessel, `V = S` at the tumor, periodic in y
#     function vegf(lattice)
#         @parameters D_V = 117381.0 λ_V = 0.6498 β = 2.34375e-4 S = 0.035
#         dom = lattice_domain(t, (x, y), lattice)
#         Lx, Ly = maximum(dom[2].domain), maximum(dom[3].domain)
#         W = V(t, x, y)
#         eq = Dt(W) ~ D_V * laplacian(W) - λ_V * W - (W - max(W - β, 0)) * ec(t, x, y)
#         bcs = [
#             V(0, x, y) ~ 0.0, V(t, 0, y) ~ 0.0, V(t, Lx, y) ~ S, V(t, x, 0) ~ V(t, x, Ly),
#         ]
#         return PDESystem(
#             [eq], bcs, dom, [t, x, y], [W, ec(t, x, y)], [D_V, λ_V, β, S]; name = :vegf
#         )
#     end
# end
# ```

# ## Visual validation against the paper
#
# The record repeats the paper's experiments with its 12 runs per condition. The targets and
# tolerances, and the rule that chose between two open readings of the paper, were committed
# before the first of these runs. No parameter was fitted.
#
# ### Sprout length over time
#
# Lines are means of our runs, with bands of one standard deviation. Dots are the paper's
# speeds of Table 2 times 16.6 days.

series = read_tsv("series.tsv") #hide
num(r, k) = parse(Float64, r[k]) #hide
fig = Figure(size = (860, 340)) #hide
ax = Axis(fig[1, 1]; xlabel = "time (days)", ylabel = "sprout length (μm)") #hide
ax2 = Axis(fig[1, 2]; xlabel = "time (days)", ylabel = "endothelial cells") #hide
arms = [ #hide
    ("full", "#b2182b", "fibers and tissue", 6.84), #hide
    ("fibers", "#ef8a62", "fibers", 6.33), #hide
    ("tissue", "#67a9cf", "tissue", 5.41), ("none", "#2166ac", "plain fluid", 5.33), #hide
    ("no_chemotaxis", "gray50", "no chemotaxis", NaN), #hide
] #hide
for (arm, color, label, speed) in arms #hide
    rows = filter(r -> r["arm"] == arm, series) #hide
    t, m, s = num.(rows, "mcs") ./ 24, num.(rows, "length"), num.(rows, "length_sd") #hide
    band!(ax, t, m .- s, m .+ s; color = (color, 0.2)) #hide
    lines!(ax, t, m; color, label) #hide
    scatter!(ax, [16.6], [16.6 * speed]; color) #hide
    lines!(ax2, t, num.(rows, "cells"); color) #hide
end #hide
axislegend(ax; position = :lt, framevisible = false) #hide
fig #hide

# One cell divides every 18 hours, so each of these runs ends with 23. In the paper these
# cells line up. In ours they spread sideways. Fibers still help: the sprout with fibers
# only is twice as long as the one in plain fluid.
#
# Chemotaxis does little here. Without it (gray) the sprout reaches 2.2 μm/day, against 2.6
# with it, so growth pressure does most of the pushing.
#
# ### Five buds
#
# The paper's Figure 7: five buds on a vessel three times as long.

let name = "five_buds_s1201", fig = Figure(size = (430, 700)) #hide
    ax = Axis(fig[1, 1]; aspect = DataAspect()) #hide
    panel!(ax, name; buds = 5) #hide
    fig #hide
end #hide

# Neighboring sprouts touch in all 12 runs, as in the paper. This is weak evidence: sprouts
# this wide meet easily, and the protocol has no control for it.
#
# ### Does it match?
#
# Mostly not. Of 29 checks, 6 pass and 23 fail, and the three negative controls fail as they
# must (every verdict is in the [audit](@ref audit-bauer)).
#
# **What agrees.** Sprouts with cells dividing at the base and 27 μm behind the tip are
# equally fast. Neighboring sprouts fuse. A ten times stronger chemotaxis speeds the sprout
# up, and other fiber patterns do not change the mean speed. One of 12 sprouts branches with
# tissue cells, and none in plain fluid.
#
# **How strong this evidence is.** Two of these passes are weak. We set the branch detector
# up on the paper's Figure 6, and it also finds a branch in 5 of 12 runs without chemotaxis
# and in 6 of 12 with other fiber patterns. One branch in 12 runs can therefore be a bump of
# a broad front. The two places of division also hardly differ here. Our sprouts are so
# short that both rules often name the same cell: in 35 of 63 choices with division at the
# base, and in 47 of 63 with division 27 μm behind the tip (3 runs each).
#
# **What does not.**
#
# - All four speeds are 28 to 47 % of the paper's, and all four sprouts are 2.1 to 2.8 times
#   too wide.
# - Two effects have the wrong sign. Division at the tip makes our sprout faster, not
#   slower, and dissolving fibers makes it slower, not faster. The first arm also has almost
#   no degradation. With `d_p = 0` the leading cell is the dividing cell, and only a cell of
#   kind `tip` dissolves fibers. A `tip` exists in 1.4 % of the hours, when another cell
#   overtakes the dividing one. With `k_deg = 0` the final state is the same in 7 of 12
#   runs, and the mean speed is 3.73 in place of 3.76 μm/day. This does not explain the
#   wrong sign: an independent simulator, written to review this page, finds it with
#   degradation on too.
# - With VEGF-driven division the first cell never divides. It sits where VEGF is below the
#   division threshold, and it does not move up to where there is more. With VEGF bound to
#   the matrix it uses up what it covers and turns inactive in 11 of 12 runs. The paper's
#   comparison of steep and shallow gradients is therefore not tested.
#
# **A possible reason.** With the paper's Table 1, pushing one site out of a flat front
# costs 64 units of contact energy. The paper's chemotaxis term returns 17.5, and the
# temperature is 0.01. Such a copy is refused, so the tip advances only when growth pushes
# it. With ten times the chemotaxis our sprout is 13 μm wide and moves 8.1 μm/day, close to
# the paper's 14 μm and 6.8, but in 2 of 6 runs it leaves the vessel. This suggests that the
# scale of the drive, or of the contact energy, differs from what the paper prints. It does
# not prove it, and we did not tune.
#
# The paper's own text points the same way. It says that ``\mu`` was chosen so that
# chemotaxis adds, on average, as much energy as cell growth (p. 3112). With the printed
# values the two differ tenfold. A cell that grows from 256 to 512 sites releases about 180
# units per site on average (0.7 × 256), and Eq. (3) gives 17.5. Ten times the printed
# ``\mu`` would make them equal.
#
# The no-chemotaxis control misses the paper's speed, as it must. The full model misses it
# too, so this control does not show that chemotaxis is right in our model.
#
# ## Explore and measure
#
# `bauer2007_observables` measures a sprout as the paper does. We set it up on the paper's
# own four sprouts of Figure 6 before the record: it finds the branches that the text names,
# and the diameters of Table 2 within 6 %.

bauer2007_observables(with_vegf.u[end]; mcs = 120)

# Other questions are one `remake` away:
#
# ```julia
# remake(prob; p = [:μ => 0.0])                       # no chemotaxis
# remake(prob; p = [:d_p => 48.0])                    # cells divide farther behind the tip
# remake(prob; p = [:D_V => 0.0, :λ_V => 0.0])        # VEGF bound to the matrix
# ```
#
# ```@docs
# Bauer2007
# bauer2007_dims
# bauer2007_state
# bauer2007_observables
# ```
#
# ## [Verification, provenance and parameter audit](@id audit-bauer)
#
# ```@raw html
# <details><summary>Deviations table, every verdict, parameter sources, seeds and provenance (click to open)</summary>
# ```
#
# ### Verdicts

let rows = read_tsv("verdicts.tsv") #hide
    cell(x) = replace(x, "|" => "\\|", "_" => "\\_") #hide
    mark(r) = r == "FAIL" ? "**FAIL**" : r #hide
    n(k) = count(r -> r["result"] == k && isempty(r["required"]), rows) #hide
    Markdown.parse( #hide
        "**$(n("PASS")) PASS, $(n("FAIL")) FAIL, $(n("PARKED")) PARKED.** " * #hide
            "For a parked " * #hide
            "row the tolerance column gives the reason. " * #hide
            "A row \"control\" is a negative " * #hide
            "control, and FAIL is its expected result.\n\n" * #hide
            "| Target | Paper | Ours | Tolerance | Source | Result |\n" * #hide
            "|---|---|---|---|---|---|\n" * join( #hide
            [ #hide
                "| " * join( #hide
                    [ #hide
                        cell(r["target"]); cell(r["paper"]); cell(r["ours"]); #hide
                        cell(r["tolerance"]); cell(r["source"]); #hide
                        mark(r["result"]) #hide
                    ], " | " #hide
                ) * " |" for r in rows #hide
            ], "\n" #hide
        ) #hide
    ) #hide
end #hide

# ### The screens
#
# Two readings of the paper were open and could change the sprout: which neighbors count in
# the adhesion energy, and whether Eq. (3) also counts copies that the tip loses. Four
# candidates ran on two stromas with three seeds each. A candidate had to pass two of four
# checks, and more than the default, to replace it.

let lines = split.(readlines(joinpath(RECORD, "screens.tsv")), '\t') #hide
    rows = lines[2:(end - 1)] #hide
    Markdown.parse( #hide
        "| Candidate | Diameter (μm) | Diameter ratio | Speed (μm/day) | Speed, plain fluid | " * #hide
            "Passes of 4 |\n|---|---|---|---|---|---|\n" * #hide
            join(("| `" * r[1] * "` | " * join(r[2:end], " | ") * " |" for r in rows), "\n") * #hide
            "\n\nThe sweep used `$(lines[end][2])`." #hide
    ) #hide
end #hide

# ### Deviations
#
# | Topic | Paper | Here | Reason |
# |---|---|---|---|
# | Matrix and fluid elasticity | 0.4 and 0.1, no targets given | 0 and 0 | with the starting volumes as targets, growth stops at about 4 cells (arm `collective`) |
# | Fluid | only endothelial cells invade | fluid fills sites that a cell gives up | otherwise no cell can retract; the arm `strict_copies` gives the same speed within 12 % |
# | Chemotaxis | Eq. (3), copies not specified | copies that the tip wins | the screens found no better reading |
# | Contact neighbors | order not stated | 8 | the screens of orders 1 and 3 did no better |
# | Contact pairs | not stated | each pair counts once | the usual form of Eq. (2); not screened |
# | Division | "doubled in size" | 90 % of doubled | contact energy keeps a cell below its target |
# | Proliferating cell | one, behind the tip | the cell nearest to 16 sites (8.9 μm) behind it | Fig. 5 and p. 3119 |
# | Degradation | rate not given | 1 site per tip and hour | the smallest whole number |
# | VEGF uptake | 0.06 per cell and hour | divided over 256 sites | Eq. (1) is per site |
# | VEGF at the start | two statements: `V(x, y, 0) = 0` (p. 3110), and the steady profile as the initial condition (p. 3110, p. 3112) | the steady profile, without uptake | the second statement; the field settles in minutes |
# | Tissue and first cells | Fig. 2 | read off the figure, 27 tissue cells | no table |
#
# Exploratory runs with two seeds came before the protocol and showed the same broad fronts.
# They changed no parameter, target or tolerance, and the record does not use them.
#
# ### Paper and sources
#
# - A. L. Bauer, T. L. Jackson, Y. Jiang, "A Cell-Based Model Exhibiting Branching and
#   Anastomosis during Tumor-Induced Angiogenesis", *Biophys. J.* **92**(9), 3105–3121
#   (2007).
# - The paper links no model code.
#
# ### Protocol
#
# `lib/PottsModels/reproductions/data/07/scripts/protocol.jl` holds the arms, seeds and
# targets. From the repository root:
#
# ```
# run=lib/PottsModels/reproductions/data/07/scripts
# julia -t 8 --project=lib/PottsModels/test $run/run.jl --stage screens --out <dir>
# julia --project=lib/PottsModels/test $run/analyze.jl <dir> --screens
# for k in 1 2 3 4 5; do
#   julia -t 4 --project=lib/PottsModels/test $run/run.jl --stage sweep --out <dir> \
#       --part $k/5 &
# done; wait
# julia --project=lib/PottsModels/test $run/analyze.jl <dir>
# ```
#
# ### Provenance

let p = TOML.parsefile(joinpath(RECORD, "provenance.toml")) #hide
    esc(x) = replace(x, "_" => "\\_") #hide
    seeds = join( #hide
        ( #hide
            "$k $(first(v))–$(last(v))" #hide
                for (k, v) in sort(collect(p["seeds"]); by = last) #hide
        ), ", " #hide
    ) #hide
    Markdown.parse( #hide
        "Commit `$(first(p["commit"], 9))` (" * #hide
            (p["dirty"] ? "tree with changes" : "clean tree") * "), " * #hide
            "Julia $(p["julia"]), " * #hide
            "$(p["cpu"]), CPU, $(p["runs"]) runs. $(p["algorithm"]). Field solver: " * #hide
            "$(p["field_solver"]). Screens: " * #hide
            "$(p["execution"]["screens"]["processes"]) " * #hide
            "process with $(p["execution"]["screens"]["threads"]) threads. Sweep: " * #hide
            "$(p["execution"]["sweep"]["processes"]) processes with " * #hide
            "$(p["execution"]["sweep"]["threads"]) threads each, " * #hide
            "$(p["execution"]["sweep"]["wall_time"]) of wall time on a machine in " * #hide
            "shared use. Seeds: $(esc(seeds))." #hide
    ) #hide
end #hide

# | Date | Change | Reason |
# |---|---|---|
# | 2026-12-29 | First version, provisional | registered sweep |
#
# ```@raw html
# </details>
# ```
