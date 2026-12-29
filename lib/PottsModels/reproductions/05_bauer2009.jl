# # [Sprouting on a fibrous matrix (Bauer, Jackson & Jiang, 2009)](@id model-bauer2009)
#
# A tumor calls new blood vessels with VEGF. The cells of a nearby vessel climb the VEGF
# gradient, but they do not climb it in empty space: they pull themselves along the fibers
# of the tissue. Bauer, Jackson and Jiang put one sprout on a layer of fibers and changed
# only the fibers. They found that a sprout is fastest at a medium fiber density, that it
# branches where the matrix is loose, and that fibers across the gradient slow it down.
#
# > **Paper reproduction, provisional** · Bauer et al., *PLoS Comput. Biol.* **5**,
# > e1000445 (2009),
# > doi:[10.1371/journal.pcbi.1000445](https://doi.org/10.1371/journal.pcbi.1000445) ·
# > shipped as [`Bauer2009`](@ref) ·
# > 10 of 38 checks pass, 28 fail and 4 are parked; the matrix has at most a weak effect on
# > our sprout
# > ([audit](@ref audit-bauer))
#
# ## The sprout at paper scale
#
# The domain is 166 × 106 μm, with the parent vessel on the left and the tumor on the right.
# Each panel shows one run after 14 h on a random matrix of another density ρ, the share of
# the tissue that is matrix.

using CairoMakie, Markdown, PottsModels, TOML #hide
using Statistics: mean, std #hide
CairoMakie.activate!(type = "png") #hide
const RECORD = joinpath( #hide
    pkgdir(PottsModels), "reproductions", "data", "05", "record-2026-12-29" #hide
) #hide
function read_tsv(name) #hide
    rows = split.(readlines(joinpath(RECORD, name)), '\t') #hide
    return [Dict(zip(rows[1], r)) for r in rows[2:end]] #hide
end #hide
read_map(file) = stack(collect.(readlines(joinpath(RECORD, file)))) #hide
const COLORS = Makie.to_color.( #hide
    ["#f4f1ea", "#d9c9a3", "#c0392b", "#2166ac", "#4d9221"] #hide
) #hide
const EDGE = Makie.to_color(:black) #hide
## the map of one run, with the edges of the cells #hide
function draw!(ax, arm) #hide
    k, c = parse.(Int, read_map(arm * ".kinds")), read_map(arm * ".cells") #hide
    X, Y = size(c) #hide
    edge(x, y) = (x < X && c[x, y] != c[x + 1, y]) || c[x, y] != c[x, mod1(y + 1, Y)] #hide
    image!( #hide
        ax, (0, 166), (0, 106), #hide
        [edge(x, y) ? EDGE : COLORS[k[x, y] + 1] for x in 1:X, y in 1:Y]; #hide
        interpolate = false #hide
    ) #hide
    return hidedecorations!(ax) #hide
end #hide
function gallery(arms, titles; columns = 3) #hide
    rows = cld(length(arms), columns) #hide
    fig = Figure(size = (900, 205rows + 40)) #hide
    for (i, (arm, title)) in enumerate(zip(arms, titles)) #hide
        r, c = fldmod1(i, columns) #hide
        draw!(Axis(fig[r, c]; title, aspect = DataAspect()), arm) #hide
    end #hide
    Legend( #hide
        fig[rows + 1, 1:columns], [PolyElement(color = c) for c in COLORS], #hide
        ["fluid", "matrix", "tip cell", "stalk cell", "proliferating cell"]; #hide
        orientation = :horizontal, framevisible = false #hide
    ) #hide
    return fig #hide
end #hide
gallery( #hide
    ["rho_0.05", "rho_0.2", "rho_0.25", "rho_0.6", "rho_0.7", "rho_0.975"], #hide
    ["ρ = $r" for r in (0.05, 0.2, 0.25, 0.6, 0.7, 0.975)] #hide
) #hide

# The sprout crosses the domain at every density. In the paper it breaks up at ρ = 0.05,
# branches at 0.2, closes a loop at 0.25 and does not enter the tissue at 0.975. Here the
# density makes no clear difference. Two things look wrong at every density. The cells of
# the stalk are interlocked, and the black areas are their ragged borders, where the paper
# shows compact cells. And the sprout does not hold together: after 14 h it is in more
# than one part in 109 of the 130 runs, as here at ρ = 0.2.
#
# ## Run this in 10 seconds
#
# One sprout climbs for four hours. The second run switches chemotaxis off. On an AMD Ryzen
# AI Max+ 395 (one CPU thread) the two solves take about 10 s after compilation.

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
climbing = solve(prob, alg; save_everystep = false)
blind = solve(remake(prob; p = [:χ => 0.0]), alg; save_everystep = false)

fig = Figure(size = (760, 270))
for (j, (sol, title)) in enumerate(((climbing, "chemotaxis"), (blind, "no chemotaxis")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(ax, sol; color = :kind, boundaries = false, medium_color = :white)
end
fig

# The tip cell is green, the cells behind it turquoise and pink, and the vessel is the
# blue line. Without chemotaxis the cell stays where it is.
#
# ## The model at a glance
#
# The energy is the paper's Eq. (1). ``J`` depends on what meets: two cells, a cell and
# matrix, or a cell and fluid.
#
# ```math
# H = \sum_{\text{pairs}} J_{\tau\tau'} (1 - \delta_{\sigma\sigma'})
#   + \sum_\sigma \gamma_e (a_\sigma - A^T_\sigma)^2
#   + \sum_\sigma \alpha\, [\sigma \text{ is in more than one piece}]
# ```
#
# An activated cell gains energy ``\chi_\sigma \Delta V`` by a copy up the VEGF gradient.
# VEGF follows Eq. (2), with ``V = 0`` at the vessel and ``V = S`` at the tumor:
#
# ```math
# \partial_t V = D \nabla^2 V - \lambda V - B(x, y, V)
# ```
#
# | What happens in the tissue | Paper | Statement in the model |
# |---|---|---|
# | Cells stick to matrix a little better than to fluid | Eq. (1), Table 1 | `contacts => …` with `fiber` |
# | A cell keeps its size | Eq. (1) | `cells(endothelial) => γ_e * (volume - V_target)^2` |
# | A cell stays in one piece | Eq. (1), p. 3 | `cells(endothelial) => α * (pieces(…) > 1)` |
# | Cells climb the VEGF gradient | Eq. (1), Table 1 | `@drive copy` |
# | VEGF spreads, decays and is taken up | Eq. (2) | `@fields V = …` |
# | VEGF activates a cell | p. 5 | `@before_mcs active` |
# | The vessel sends a new cell when the last one has left | p. 4–5 | `@transition cells(vessel) => stalk` |
# | Cells behind the tip grow and divide in 18 h | p. 5 | `@transition cells(stalk) => proliferating`, `@divide` |
# | The tip cell can degrade the matrix | p. 11 | the rule for `fiber` |
#
# The complete model, as it ships:
#
# ```julia
# @potts_model Bauer2009 begin
#     @structural_parameters begin
#         lattice = (300, 192)
#         adhesion = NeighborOrder(2)
#         chemotaxis = :gain_or_loss
#         continuity = :face
#         fluid_matrix = false
#         detached = :center
#     end
#     @kinds begin
#         stroma
#         vessel[frozen]
#         tip
#         stalk
#         proliferating
#         endothelial = (tip, stalk, proliferating)
#     end
#     @parameters begin
#         T = 2.5
#         J_ee = 30.0
#         J_em = 66.0
#         J_ef = 76.0
#         J_fm = 85.0
#         γ_e = 0.8
#         α = 300.0
#         χ = 1.11e6
#         χ_kind[kind] = [0.0, 0.0, 1.45, 1.42, 1.4]
#         v_a = 1.0e-4
#         β = 1.0e-3
#         A_e = 256.0
#         cycle = 1080.0
#         clock₀ = 0.0
#         recruiting = 1.0
#         degradation = 0.0
#     end
#     @variables begin
#         fiber(site) = 0.0
#         V_target(cell) = ifelse(kind == vessel, 1.0, A_e)
#         active(cell) = 0.0
#         clock(cell) = 0.0
#         base(cell) = 0.0
#         x_c(cell) = 0.0
#         y_c(cell) = 0.0
#         fibers_below(cell) = 0.0
#         attached(model) = 1.0
#         root_y(model) = 96.5
#         recruit(model) = 0.0
#     end
#     @lattice Lattice(lattice; boundary = (Closed(), Periodic()), neighborhood = adhesion)
#     @neighborhoods begin
#         proposal = UnlikeNeighbor(Moore(1))
#         faces = VonNeumann(1)
#     end
#     @fields V = Bauer2009Fields.vegf(lattice) (
#         Bauer2009Fields.uptake =>
#             ifelse(ismember(kind, endothelial), β / volume[owner], 0.0),
#     )
#     # the wall of the vessel stands for the edge of the domain: its contacts cost nothing
#     @energy begin
#         contacts => ifelse(
#             (kind == vessel) | (neighbor_kind == vessel), 0.0,
#             ifelse(
#                 (owner != 0) & (neighbor_owner != 0), J_ee,
#                 ifelse(ifelse(owner == 0, fiber, neighbor(fiber)) > 0.5, J_em, J_ef)
#             )
#         )
#         cells(endothelial) => γ_e * (volume - V_target)^2
#         cells(endothelial) => α * (pieces(; adjacency = continuity) > 1)
#     end
#     if fluid_matrix
#         # J_fm on the pairs of a matrix and a fluid site that are both uncovered: half of
#         # the pairs of each uncovered site, less half of those with a covered neighbor
#         @energy begin
#             sites => ifelse(owner == 0, J_fm / 2, 0.0) *
#                 count(fiber[n] != fiber[site] for n in adhesion(site))
#             contacts => ifelse(
#                 ((owner == 0) | (neighbor_owner == 0)) & (fiber != neighbor(fiber)),
#                 -J_fm / 2, 0.0
#             )
#         end
#     end
#     chemotaxis in (:gain, :gain_or_loss) || throw(
#         ArgumentError(
#             "Bauer2009: `chemotaxis` must be :gain or :gain_or_loss, got \
#             $(repr(chemotaxis))"
#         )
#     )
#     if chemotaxis === :gain
#         @drive copy => -χ * ifelse(new != 0, active[new] * χ_kind[kind[new]], 0.0) *
#             (V[target] - V[source])
#     else
#         @drive copy => -χ * ifelse(
#             new != 0, active[new] * χ_kind[kind[new]], active[old] * χ_kind[kind[old]]
#         ) * (V[target] - V[source])
#     end
#
#     detached in (:contact, :center) || throw(
#         ArgumentError(
#             "Bauer2009: `detached` must be :contact or :center, got $(repr(detached))"
#         )
#     )
#     @before_mcs active ~ max(
#         Pre(active), (kind ∈ endothelial) & (integral(V) / volume >= v_a)
#     )
#     @after_mcs begin
#         clock ~ Pre(clock) + (kind == proliferating)
#         V_target ~ ifelse(
#             kind == proliferating, A_e * (1 + min(clock / cycle, 1.0)), Pre(V_target)
#         )
#         # each matrix site below the tip is lost with the same probability
#         fibers_below ~ integral(Pre(fiber))
#         fiber ~ ifelse(
#             (kind == tip) & (rand() * fibers_below[owner] < degradation), 0.0, Pre(fiber)
#         )
#         # the wall cell nearest to the row `root_y` follows a base cell that has left
#         recruit ~ ifelse(
#             (attached == 0) & (recruiting > 0),
#             argmax(-abs(y_c[c] - root_y) for c in cells(vessel)), 0
#         )
#     end
#     if detached === :contact
#         # the sites at the wall and their mean row, kept from the last contact
#         at_wall = position[1] < 2.5
#         @after_mcs begin
#             base ~ integral(at_wall)
#             y_c ~ integral(ifelse(at_wall, position[2], 0.0)) / max(base, 1.0)
#             attached ~ sum(base[c] for c in cells(endothelial))
#             root_y ~ ifelse(
#                 attached > 0,
#                 sum(base[c] * y_c[c] for c in cells(endothelial)) / max(attached, 1.0),
#                 Pre(root_y)
#             )
#         end
#     else
#         # the endothelial cell whose center is nearest to the wall, and its row
#         @after_mcs begin
#             x_c ~ centroid(1)
#             y_c ~ centroid(2)
#             base ~ id == argmax(-x_c[c] for c in cells(endothelial))
#             # from the face of the wall, x = 1.5: a resting disc at the wall is attached
#             attached ~ minimum(x_c[c] for c in cells(endothelial)) - 1.5 <= sqrt(A_e / π)
#             root_y ~ sum(base[c] * y_c[c] for c in cells(endothelial))
#         end
#     end
#     @transition cells(vessel) => stalk when = id == recruit, V_target => A_e,
#         clock => clock₀ * cycle * rand()
#     @transition cells(stalk) => proliferating when =
#         count(neighbor_kind == tip for _ in contacts(faces)) > 0
#     @divide cells(proliferating) when = (clock >= cycle) & (volume >= 2A_e),
#         along = minor_axis(), clock => 0.0, V_target => A_e
#     @observed begin
#         n_cells ~ count(true for c in cells(endothelial))
#         sprout_sites ~ sum(volume for c in cells(endothelial))
#     end
#     @sweep Metropolis(; temperature = T)
# end
# ```
#
# The VEGF field is a plain ModelingToolkit `PDESystem`:
#
# ```julia
# module Bauer2009Fields
#     using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
#         @parameters, t_nounits as t
#     using PottsDynamics.LatticePDE: laplacian, lattice_domain
#     const Dt = Differential(t)
#     @parameters x y
#     @variables V(..) uptake(..) [input = true]
#
#     # `∂V/∂t = D ΔV − λ V − min(V, B)`, with `B` the share of the uptake of a cell at a
#     # site (0 in the stroma) and `min(V, B) = V − max(V − B, 0)`; `V = 0` at the parent
#     # vessel, `V = S` at the tumor, periodic in y
#     function vegf(lattice)
#         @parameters D_V = 1956.35 λ_V = 0.01083 S = 0.035
#         dom = lattice_domain(t, (x, y), lattice)
#         Lx, Ly = maximum(dom[2].domain), maximum(dom[3].domain)
#         W, B = V(t, x, y), uptake(t, x, y)
#         eq = Dt(W) ~ D_V * laplacian(W) - λ_V * W - (W - max(W - B, 0))
#         bcs = [
#             V(0, x, y) ~ 0.0, V(t, 0, y) ~ 0.0, V(t, Lx, y) ~ S, V(t, x, 0) ~ V(t, x, Ly),
#         ]
#         return PDESystem(
#             [eq], bcs, dom, [t, x, y], [W, B], [D_V, λ_V, S]; name = :vegf
#         )
#     end
# end
# ```
#
# ## Visual validation against the paper
#
# The targets, their tolerances and the seeds were committed before the first registered
# run, and amended once ([audit](@ref audit-bauer)). Each condition has 10 runs, each on its
# own matrix. Bars show the standard deviation of the runs.
#
# ### Speed over time and over matrix density
#
# The speed is the paper's: the distance that the tip has moved, divided by the time. Black
# dots are read from the paper's Figure 1A.

const RUNS = read_tsv("full_runs.tsv") #hide
num(r, k) = parse(Float64, r[k]) #hide
values_of(arm, q) = [num(r, q) for r in RUNS if r["arm"] == arm] #hide
const RHOS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.975) #hide
arm_of(ρ) = ρ == 0.4 ? "baseline" : "rho_$ρ" #hide
function bars!(ax, x, arms, q; kw...) #hide
    v = [values_of(a, q) for a in arms] #hide
    errorbars!(ax, x, mean.(v), std.(v); color = (kw[:color], 0.5)) #hide
    return scatterlines!(ax, x, mean.(v); kw...) #hide
end #hide
fig = Figure(size = (900, 330)) #hide
ax = Axis( #hide
    fig[1, 1]; xlabel = "time (h)", ylabel = "mean speed (μm/h)", title = "ρ = 0.4" #hide
) #hide
hours = (2, 4, 6, 8, 10, 12, 14) #hide
speeds(arm, h) = values_of(arm, "speed_$h") #hide
v = [speeds("baseline", h) for h in hours] #hide
errorbars!(ax, collect(hours), mean.(v), std.(v); color = ("#2166ac", 0.5)) #hide
scatterlines!(ax, collect(hours), mean.(v); color = "#2166ac", label = "ours") #hide
paper = [14.9, 12.4, 11.0, 10.6, 10.5, 10.2, 10.0] #hide
scatter!(ax, collect(hours), paper; color = :black, label = "paper") #hide
axislegend(ax; framevisible = false) #hide
ylims!(ax, 0, nothing) #hide
ax2 = Axis( #hide
    fig[1, 2]; xlabel = "matrix density ρ", ylabel = "mean speed (μm/h)", #hide
    title = "random matrices" #hide
) #hide
for (h, color) in ((2, "#92c5de"), (5, "#4393c3"), (10, "#2166ac"), (14, "#053061")) #hide
    bars!(ax2, collect(RHOS), arm_of.(RHOS), "speed_$h"; color, label = "$h h") #hide
end #hide
axislegend(ax2; framevisible = false, orientation = :horizontal, position = :lb) #hide
ylims!(ax2, 0, nothing) #hide
fig #hide

# In the first two hours our sprout is as fast as the paper's. Then the paper's slows down
# and ours does not: it reaches the far face after 9.6 h, against 15.6 h. From then on the
# mean speed can only fall, and all curves for 14 h meet at 11.1 μm/h.
#
# The paper's speed has a maximum at ρ = 0.35 and falls by more than a third toward ρ =
# 0.8. Ours does not depend on the density at 2, 5 or 10 h beyond the scatter of the runs.
# A matrix with the same density but without fibers (`control_scrambled`) gives the same
# speed too.
#
# ### Direction of the fibers
#
# Fibers along the gradient (0°), across it (90°), or both.

fig = Figure(size = (900, 300)) #hide
for (j, ρ) in enumerate((0.2, 0.4, 0.6)) #hide
    ax = Axis( #hide
        fig[1, j]; title = "ρ = $ρ", xlabel = "time (h)", #hide
        ylabel = j == 1 ? "mean speed (μm/h)" : "" #hide
    ) #hide
    for (arm, label, color) in ( #hide
            ("aligned0_$ρ", "0°", "#2166ac"), #hide
            ("aligned0_90_$ρ", "0° and 90°", "#7b3294"), #hide
            (arm_of(ρ), "random", "#878787"), ("aligned90_$ρ", "90°", "#b2182b"), #hide
        ) #hide
        v = [mean(speeds(arm, h)) for h in hours] #hide
        lines!(ax, collect(hours), v; color, label) #hide
    end #hide
    ylims!(ax, 0, nothing) #hide
    j == 3 && axislegend(ax; framevisible = false, position = :lb) #hide
end #hide
fig #hide

# In the paper fibers across the gradient halve the speed at ρ = 0.4. Here they slow it
# down by 11 % at most. At 2, 5 and 10 h the sprout is slower on 90° than on 0° in eight
# of the nine comparisons, but only one of them (3 % at ρ = 0.2 and 10 h) is beyond the
# scatter. That is a hint of a weak effect, and not the paper's.
#
# ### Patterned cords
#
# The five patterns of the paper's Figure 5, after 12.5 h. The paper recruits 15, 11, 3, 19
# and 19 cells on them.

count_of(c) = round(mean(values_of("cords_$c", "recruited_12")); digits = 1) #hide
gallery( #hide
    ["cords_$c" for c in 'A':'E'], #hide
    ["$c: $(count_of(c)) cells recruited" for c in 'A':'E'] #hide
) #hide

# All five patterns recruit 43 to 45 cells. The paper finds a strong order, with 3 cells
# on the thin cords and 19 on the cords across the gradient.
#
# ### Does it match?
#
# No, not in what matters most. The sprout has the right width and early speed, it does
# not move without VEGF or without chemotaxis, and its speed rises steeply with the
# chemotactic sensitivity. But the paper's main result, that the matrix sets the speed and
# the shape, is absent.
#
# The energies of Table 1 say why ours ignores the matrix. A contact with matrix costs 66
# and one with fluid 76, while one step up the gradient gains about 190. When we raise the
# cost of matrix to 200 the sprout does slow down, from 13.8 to 8.7 μm/h over 5 h.
#
# What makes the paper's sprout feel the matrix is open. One candidate is the volume
# elasticity of matrix and fluid, which we leave out: a sprout would then pay for the
# matrix that it covers. This is a hypothesis, and we have not tested it.
#
# Our sprout also recruits about 48 cells where the paper has 15 to 20. The paper does not
# define when a cell has left the vessel, and this rule sets the number. Of two readings,
# one gives far too many cells and the other almost none. We did not tune a rule between
# them. The cell length passes too, but our cells are interlocked where the paper's are
# compact, so that row says little. Every row is in the [audit](@ref audit-bauer).
#
# ## Explore and measure
#
# `bauer2009_observables` gives the paper's measures for one state. Lengths are in μm.

bauer2009_observables(climbing.u[end])

# The matrix is plain data, so you can draw your own. Four patterns of the paper are ready:

fig = Figure(size = (900, 170))
for (j, pattern) in enumerate((:wide, :thin, :across, :crossed))
    ax = Axis(fig[1, j]; title = ":$pattern", aspect = DataAspect())
    hidedecorations!(ax)
    heatmap!(ax, bauer2009_cords(pattern); colormap = ["#f4f1ea", "#b59f69"])
end
fig

# Other questions are one `remake` away:
#
# ```julia
# remake(prob; p = [:degradation => 1.0])     # a tip cell that eats its way
# remake(prob; p = [:J_em => 46.0])           # cells that stick better to the fibers
# remake(prob; p = [:recruiting => 0.0])      # a cell on its own
# ```
#
# ```@docs
# Bauer2009
# bauer2009_dims
# bauer2009_state
# bauer2009_fibers
# bauer2009_cords
# PottsModels.bauer2009_observables
# ```
#
# ## [Verification, provenance and parameter audit](@id audit-bauer)
#
# ```@raw html
# <details><summary>Deviations table, every verdict, the screen, parameter sources, seeds and provenance (click to open)</summary>
# ```
#
# ### The record
#
# Every number on this page comes from
# `lib/PottsModels/reproductions/data/05/record-2026-12-29/`: 46 conditions of 10 runs, with
# the rules that a screen of 56 runs chose. The protocol was committed before the first run.
#
# It was amended once, and both tiers ran again. In the first tiers our rule for "the cell
# has left the vessel" measured from the center of the wall column and not from its face.
# The starting cell counted as detached while it touched the wall, and each run recruited a
# cell in its first minute. The seeds, targets and tolerances stayed the same. A tip cell
# that is lost at the far face now keeps its last distance, and three stricter rows were
# added: V6c, V7c and V14b. These changes were made with the first results known. The first
# results are kept in `data/05/superseded-2026-12-29/`, and are not evidence for the model.
#
# ### Verdicts

let rows = read_tsv("verdicts.tsv") #hide
    cell(x) = replace(x, "|" => "\\|", "_" => "\\_") #hide
    mark(r) = r == "FAIL" ? "**FAIL**" : r #hide
    n(k) = count(r -> r["result"] == k && isempty(r["required"]), rows) #hide
    names = ("target", "paper", "ours", "tolerance", "source") #hide
    Markdown.parse( #hide
        "**$(n("PASS")) PASS, $(n("FAIL")) FAIL, $(n("PARKED")) PARKED.** " * #hide
            "For a parked row the tolerance column gives the reason.\n\n" * #hide
            "| Target | Paper | Ours | Tolerance | Source | Result |\n" * #hide
            "|---|---|---|---|---|---|\n" * join( #hide
            [ #hide
                "| " * join(cell.([r[k] for k in names]), " | ") * #hide
                    " | $(mark(r["result"])) |" #hide
                    for r in rows #hide
            ], "\n" #hide
        ) #hide
    ) #hide
end #hide

# The two rows `control_…` are negative controls that must fail. The last two controls are
# reported and not judged.
#
# ### The screen of the unstated rules
#
# The paper does not say which neighbors count as contacts, whether a cell that loses a site
# feels the gradient, and when a cell has left the vessel. Twelve combinations ran 4 times
# each, for 14 h at ρ = 0.4. The rule was fixed before: the combination with the fewest
# misses of eight targets becomes the model, and a tie goes to the first in the list. The
# choice was such a tie: second- and third-order contacts both miss 4. No parameter value
# was screened. The rows V1 to V4 are therefore not independent of this choice. The other
# rows were not used in it.

let rows = read_tsv("screen.tsv") #hide
    names = split(readline(joinpath(RECORD, "screen.tsv")), '\t') #hide
    Markdown.parse( #hide
        "| " * join(names, " | ") * " |\n" * "|---"^length(names) * "|\n" * join( #hide
            [ #hide
                "| " * join(replace.([r[k] for k in names], "_" => "\\_"), " | ") * #hide
                    " |" #hide
                    for r in rows #hide
            ], "\n" #hide
        ) #hide
    ) #hide
end #hide

# ### Deviations
#
# The paper links no code, so each choice below is ours where the paper is silent. No
# parameter was changed from its Table 1, and no choice was adjusted to a verdict of the
# full runs.
#
# | Item | Ours | Paper | Evidence and status | Author question |
# |---|---|---|---|---|
# | V6 to V12, matrix effects (**FAIL**) | at most a weak effect of the direction, none of density or pattern | the main result of the paper | a site of matrix is 10 energy units cheaper than fluid, and one step up the gradient gains about 190. The paper's stronger effect needs something that we do not have; see the text above | drafted, not sent |
# | V3, V11 number of cells (**FAIL**) | about 48 by 14 h | 15 to 20 | the rule for "detached" sets it, and the paper does not define it. With the rule "no contact" 0 to 1 cells come | drafted, not sent |
# | V5, V1b arrival and speed at 10 h (**FAIL**) | far face at 9.6 h | 15.6 h | new cells come too often and push | with the above |
# | Shape of the cells (not a target) | interlocked, with ragged borders | compact (Figs. 3 and 7) | seen on the maps after the runs. The runs of the first record with third-order contacts, the candidate that tied, show compact cells; the rule of the screen has no target for the shape | with the question on neighbors |
# | V4 cell length (**PASS**, weak) | the larger side of the box around a cell | "15 to 40 μm" (Table 2) | an interlocked cell has a large box | |
# | V1c, V10c, V18 (**PASS**, weak) | | | at 14 h every sprout has reached the far face, which caps the mean speed at 11.1 μm/h. An equal value there says little | |
# | V13, V14 (**PASS**, weak) | | | the sprout crosses ρ = 0.975 and has branches without degradation too (V9, V14b) | |
# | V12b (**PASS**, weak) | 5 % slower | "slightly" slower | smaller than the scatter of the runs (t = 0.7) | |
# | Lost tip cells | in 202 of 460 runs the tip cell disappears after the sprout has reached the far face | not reported | at the closed face a cell can lose its sites one by one; a lost tip keeps its last distance in the speeds | |
# | V15 half speed (**FAIL**) | χ = 4.8 × 10⁵ | 8 to 9 × 10⁵ | the rise is as steep as the paper's, but starts earlier | |
# | V16b (**FAIL**) | at `J_em` = 200 the sprout is slower at 5 h (8.7 against 13.8 μm/h), but moves | immobile | the reading at 14 h is 133 μm | |
# | Size of a site | 0.5538 μm, 300 × 192 sites | not stated | five independent readings of the figures agree | drafted, not sent |
# | Matrix below the cells | a site variable that a cell covers and uncovers | "cells move on top of the 2D ECM" (p. 5), and Fig. 7B shows it | the matrix and the fluid have no volume terms, as "the total mass is conserved" (p. 13) | drafted, not sent |
# | `J_fm` | left out by default (`fluid_matrix`) | 85, "insensitive" (Table 1) | with it a cell gains energy by covering a fiber edge | drafted, not sent |
# | Contact neighbors | second order | not stated | the screen; a tie with third order | drafted, not sent |
# | Copy attempts | from a random unlike neighbor of the 8 | not stated | the text of the group's 2007 paper | drafted, not sent |
# | Chemotaxis when a cell loses a site to the stroma | counts | not stated | the screen. Without it the misses are 5 of 8 | drafted, not sent |
# | A cell has left the vessel | the center is more than a cell radius from the wall | "detaches from the parent vessel wall" (p. 4) | the screen | drafted, not sent |
# | A new cell | starts as one site at the wall and grows to 256 | not stated | the lattice has one frozen cell per wall site, without contact energy | drafted, not sent |
# | Proliferating cells | stalk cells that have touched the tip | "located behind the sprout tip" (p. 5) | they do not divide within 14 h, in the paper or here | drafted, not sent |
# | Uptake | `β` per cell, shared by its sites | per cell, per hour (Table 1) | spec reading of Fig. 1C | drafted, not sent |
# | Degradation | each matrix site below the tip is lost with the same chance, one per minute on average | "∼(0.55 μm)² each minute" (p. 11) | the speckled tunnel of Fig. 7B | drafted, not sent |
# | Bundle length | 6 sites | not stated | the median of the straight bundles in Fig. 3A | drafted, not sent |
# | Field solver | one multigrid cycle per minute | not stated | differs from a tight solve by 5 × 10⁻⁹ pg after 20 min, which changes an energy by less than 0.02 | |
#
# ### Paper and sources
#
# - A. L. Bauer, T. L. Jackson, Y. Jiang, "Topography of Extracellular Matrix Mediates
#   Vascular Morphogenesis and Migration Speeds in Angiogenesis", *PLoS Comput. Biol.*
#   **5**(7), e1000445 (2009). Its parameters differ from those of the group's 2007 paper,
#   and the two sets are not mixed here.
# - The paper links no model code.
#
# ### Run it again
#
# `scripts/protocol.jl` holds the conditions, seeds and targets. From the repository root,
# once per tier and shard:
#
# ```
# julia -t 1 --project=lib/PottsModels/test \
#     lib/PottsModels/reproductions/data/05/scripts/run.jl \
#     --tier full --shard 1/13 --out <dir>
# ```
#
# A run takes about a minute, and a finished run is kept. `analyze.jl <dir> <record>` then
# writes the tables.
#
# ### Provenance

let p = TOML.parsefile(joinpath(RECORD, "provenance.toml")) #hide
    n(tier) = length(p["seeds"][tier]) #hide
    Markdown.parse( #hide
        "Commit `$(first(p["commit"], 9))` (" * #hide
            (p["dirty"] ? "tree with changes" : "clean tree") * #hide
            "), Julia $(p["julia"]), $(p["cpu"]), CPU. $(p["algorithm"]). " * #hide
            "Field solver: $(p["field_solver"]). $(n("full")) runs, and " * #hide
            "$(n("screen")) runs of the screen; `provenance.toml` " * #hide
            "lists the seed of each run and the SHA-256 of each file." #hide
    ) #hide
end #hide

# | Date | Change | Reason |
# |---|---|---|
# | 2026-12-29 | First version, provisional | registered record |
#
# ```@raw html
# </details>
# ```
