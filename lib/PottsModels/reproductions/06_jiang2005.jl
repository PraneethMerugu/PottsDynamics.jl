# # [A tumor spheroid that starves from inside (Jiang et al., 2005)](@id model-jiang2005)
#
# A small tumor without blood vessels lives on what diffuses in from its surface. One cell
# becomes a ball of cells. In the ball the inner cells stop dividing, and later the center
# dies, so a spheroid has a growing rim, a resting layer and a dead core. Jiang and
# coworkers built a model in which this structure comes out of rules for single cells: a
# Potts model for the cells, a Boolean protein network for the decision to divide, and five
# diffusing chemicals. They found the growth curves and the layers of real EMT6/Ro
# spheroids.
#
# > **Paper reproduction, provisional** · Jiang, Pjesivac-Grbovic, Cantrell and Freyer,
# > *Biophys. J.* **89**, 3884–3894 (2005),
# > doi:[10.1529/biophysj.105.060640](https://doi.org/10.1529/biophysj.105.060640) · shipped
# > as [`Jiang2005`](@ref) · with the printed parameters 8 of 25 checks pass and 17 fail:
# > the early growth matches, but the spheroid stays too small and its center does not die
# > at the paper's main condition ([audit](@ref audit-jiang))
#
# ## The spheroid at paper scale
#
# There is no video of this model yet. The figure shows the middle plane of one run at the
# paper's size, a box of 1.3 mm, from one cell. The upper row has the paper's printed
# parameters. In the lower row the cells make 3.4 times more lactate, which is not a value
# of the paper (see below).

using CairoMakie, Markdown, PottsModels, TOML #hide
using Statistics: mean #hide
CairoMakie.activate!(type = "png") #hide
const RECORD = joinpath(pkgdir(PottsModels), "reproductions", "data", "06", "record-2026-12-30") #hide
function read_tsv(name) #hide
    rows = split.(readlines(joinpath(RECORD, name)), '\t') #hide
    return [Dict(zip(rows[1], r)) for r in rows[2:end]] #hide
end #hide
plane(arm, day) = stack( #hide
    parse.(Int, collect(l)) for l in #hide
        eachline(joinpath(RECORD, "$(arm)_r1_day$day.plane")) #hide
) #hide
const KIND_COLORS = [:white, "#e08214", "#80a7d8", "#4d4d4d"] #hide
fig = Figure(size = (900, 560)) #hide
for (i, (arm, name)) in enumerate((("printed", "as printed"), ("lactate", "3.4 × lactate"))) #hide
    for (j, day) in enumerate((2, 10, 18, 22)) #hide
        ax = Axis(fig[i, j]; title = "$name, day $day", aspect = DataAspect()) #hide
        hidedecorations!(ax) #hide
        heatmap!( #hide
            ax, plane(arm, day); colormap = cgrad(KIND_COLORS, 4; categorical = true), #hide
            colorrange = (-0.5, 3.5) #hide
        ) #hide
    end #hide
end #hide
Legend( #hide
    fig[3, 1:4], [PolyElement(color = c) for c in KIND_COLORS[2:end]], #hide
    ["proliferating", "quiescent", "necrotic"]; #hide
    orientation = :horizontal, framevisible = false #hide
) #hide
fig #hide

# With the printed parameters the ball has a growing rim and a resting inside, and no dead
# core. With 3.4 times the lactate, the center dies on day 16 and the core grows from there.
# Our ball is also smaller than the paper's: 590 μm wide on day 18, where the paper's Fig. 4
# shows about 815 μm. The panels count the days from the first cell. In the text a day is
# the paper's day, which is 1.2 less in these two runs.
#
# ## Run this in 10 seconds
#
# One cell grows into a colony for four days. Before a cell goes on in its cycle, it must
# have grown enough for its age. The second run has no such check (`ε = 1`). On an AMD Ryzen
# AI Max+ 395 (one CPU thread) the two solves take about 5 s after compilation. The first
# run of a session also compiles the model, for up to 4 min.

using PottsDynamics, PottsModels, CairoMakie

lattice = (48, 48, 48)
@named spheroid = Jiang2005(; lattice)
prob = PottsProblem(
    spheroid, jiang_state(; lattice), (0, 32); seed = 1, capacity = 2000,
    field_solver = BackwardEuler(; lower_bound = 0.0)
)
grown = solve(prob, SequentialCPM(); save_everystep = false)
unchecked = solve(remake(prob; p = [:ε => 1.0]), SequentialCPM(); save_everystep = false)

fig = Figure(size = (760, 380))
for (j, (sol, title)) in enumerate(((grown, "volume check"), (unchecked, "no check")))
    ax = Axis(fig[1, j]; title, xlabel = "μm", aspect = DataAspect())
    pottsplot!(
        ax, sol; slice = :z => 24, color = :kind, boundaries = false, medium_color = :white
    )
end
fig

# The picture is a cut through the middle. Proliferating cells are blue and quiescent cells
# are green. A cell in the middle is pressed by its neighbors, stays too small and comes to
# rest. Without the check every cell divides on time, and there are 256 cells, 2⁸, instead
# of 168. The proteins stop no cell in either run.
#
# ## The model at a glance
#
# The energy is the paper's Eq. (1), and a copy is accepted by Eq. (2):
#
# ```math
# H = \sum_{\text{pairs}} J_{\tau\tau'} (1 - \delta_{\sigma\sigma'})
#   + \sum_\sigma \gamma_\tau (v_\sigma - V^T_\sigma)^2
# ```
#
# Oxygen ``u`` and glucose ``g`` are taken up above their thresholds, and lactate ``w`` is
# made in proportion to both (the Appendix). ``f`` is 1 in the paper:
#
# ```math
# a = a_\tau \frac{u - u_T}{u_O - u_T}, \qquad b = b_\tau \frac{g - g_T}{g_O - g_T}, \qquad
# \partial_t w = D_w \nabla^2 w + f\, \frac{c_\tau}{2} \Big(\frac{a}{a_\tau} +
#   \frac{b}{b_\tau}\Big)
# ```
#
# The growth promoter ``F`` and the inhibitor ``I`` set the factor level of a cell (Eq. 4),
# which decides if its proteins follow their rules:
#
# ```math
# \ell = \frac{1}{1 + e^{-\alpha (F - I - \theta)}}
# ```
#
# | What happens in the spheroid | Paper | Statement in the model |
# |---|---|---|
# | Cells stick to each other and to the medium | Eq. (1), p. 3889 | `contacts => J[kind, neighbor_kind]` |
# | A cell copies its ID onto a neighbor of another ID | p. 3886 | `proposal = UnlikeNeighbor(…)` |
# | A cell grows to twice its volume; a resting cell is stiffer | Eq. (1), p. 3889 | `cells => … * (volume - V_target)^2` |
# | Oxygen, glucose, lactate, promoter and inhibitor diffuse | Appendix, Table 1 | `@fields … = JiangFields.chemistry(…)` |
# | A cycle has 16 stages of 45 min | p. 3887 | `repeat(4, …)`, `stage` |
# | Eleven proteins decide at the end of G1 | Fig. 2, Eq. (4) | `protein`, `level` |
# | A cell that may not go on rests | Fig. 3, p. 3887 | `arrest`, `@transition … quiescent` |
# | Resting cells die in hostile chemistry and join the core | p. 3886–3887 | `@remove … sites => core`, `@transition … necrotic` |
# | Cells divide after 16 stages | p. 3887 | `@divide` |
# | A spheroid sheds cells from its surface | p. 3887 | `@remove … p_shed` |
#
# The complete model, as it ships:
#
# ```julia
# @potts_model Jiang2005 begin
#     @structural_parameters begin
#         lattice = (304, 304, 304)
#         spacing = 4.4
#         order = 1
#     end
#     @kinds begin
#         medium
#         proliferating
#         quiescent
#         necrotic
#         viable = (proliferating, quiescent)
#     end
#     @parameters begin
#         T_m = 5.0
#         γ = 1.0
#         γ_N = 1000.0
#         V₀ = 32.0
#         J[kind, kind] = [
#             0 16 14 12
#             16 28 28 24
#             14 28 28 22
#             12 24 22 0
#         ]
#         α = 10.0
#         θ = 0.5
#         ε = 0.3
#         oxy_N = 0.02
#         glc_N = 0.06
#         lac_N = 8.0
#         R_shed = 300.0
#         p_shed = 0.2
#     end
#     @variables begin
#         V_target(cell) = 2V₀
#         stage(cell) = 0.0                  # stages completed: G1 6, S 6, G2/M 4
#         arrest(cell) = 0.0                 # 1 protein network, 2 chemistry, 3 volume
#         doomed(cell) = 0.0
#         deaths(cell) = 0.0                 # the cells that the core has taken
#         level(cell) = 1.0                  # the factor level, Eq 4
#         # GSK3β, TGFβ, SCF, SMAD, p15, p27, p21, CycD·CDK4, CycE·CDK2, Rb, E2F
#         protein(cell)[1:11] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
#         core(cell)::CellRef
#         radius(model) = 0.0                # of a ball of the spheroid's volume, in μm
#         dead_hours(site) = 0.0
#     end
#     @lattice Lattice(
#         lattice; boundary = Closed(), neighborhood = NeighborOrder(order), spacing = (
#             spacing, spacing, spacing,
#         )
#     )
#     # "the value of one of its unlike neighbors' ID" (p. 3886)
#     @neighborhoods proposal = UnlikeNeighbor(NeighborOrder(order))
#     @fields oxygen, glucose, lactate, growth, inhibitor = JiangFields.chemistry(
#         lattice, spacing
#     ) (
#         JiangFields.P => kind == proliferating, JiangFields.Q => kind == quiescent,
#         JiangFields.dying => (kind == necrotic) & (dead_hours <= 24.0),
#         JiangFields.medium => kind == medium,
#     )
#     @energy begin
#         contacts => J[kind, neighbor_kind]
#         cells => ifelse(
#             kind == proliferating, γ, ifelse(kind == quiescent, 4γ, γ_N)
#         ) * (volume - V_target)^2
#     end
#     @before_mcs dead_hours ~ ifelse(kind == necrotic, Pre(dead_hours) + 3.0, 0.0)
#
#     cycling = (kind == proliferating) & (Pre(arrest) == 0)
#     s = Pre(stage)
#     on(i) = Pre(protein)[i] > 0
#     # protein i, of the tier read in stage k + 1: its rule above θ, random below. `f` is the
#     # factor level and `above` is `f > θ`
#     update(i, k, rule, f, above) = ifelse(
#         cycling & (s == k), ifelse(above, rule, rand() < f), on(i)
#     )
#     checkpoint = (s == 5) | (s == 11) | (s == 15)
#     small = volume < (1 - ε) * V₀ * (1 + stage / 16)
#     above = level > θ
#     hostile = (integral(oxygen) / volume < oxy_N) | (integral(glucose) / volume < glc_N) |
#         (integral(lactate) / volume > lac_N)
#     @after_mcs begin
#         level ~ 1 / (1 + exp(-α * (integral(growth - inhibitor) / volume - θ)))
#         protein ~ [
#             update(1, 0, true, level, above), update(2, 0, true, level, above),
#             update(3, 0, true, level, above),
#             update(4, 1, on(2), level, above),
#             update(5, 2, on(4), level, above),
#             update(6, 2, on(4) & on(3), level, above), update(7, 2, on(3), level, above),
#             update(8, 3, !on(1) & !on(5) & !on(6), level, above),
#             update(9, 3, !on(6) & !on(7), level, above),
#             update(10, 4, !on(8) & !on(9), level, above),
#             update(11, 5, on(10), level, above),
#         ]
#         stage ~ s + ifelse(cycling & (s < 16), 1.0, 0.0)
#         arrest ~ ifelse(
#             cycling,
#             ifelse(
#                 (s == 5) & (protein[11] == 0), 1.0,
#                 ifelse(hostile, 2.0, ifelse(checkpoint & small, 3.0, 0.0))
#             ),
#             Pre(arrest)
#         )
#         doomed ~ (kind == quiescent) & hostile
#         # the core, or the first dying cell when there is none
#         core ~ argmax(ifelse(kind == necrotic, 2.0, doomed) for c in cells)
#         radius ~ spacing * cbrt(3 * sum(volume for c in cells) / (4π))
#     end
#     ready = (arrest == 0) & (stage >= 16) & (volume >= (1 - ε) * V_target)
#     at_surface = count(neighbor_kind == medium for _ in contacts) > 0
#     @remove cells(proliferating) when = ready & at_surface & (radius > R_shed) &
#         (rand() < p_shed)
#     @remove cells(quiescent) when = (doomed > 0) & (core != id), sites => core,
#         V_target[core] += volume, deaths[core] += 1
#     @transition cells(quiescent) => necrotic when = (doomed > 0) & (core == id),
#         V_target => volume, deaths => deaths + 1
#     @transition cells(proliferating) => quiescent when = arrest > 0, V_target => volume
#     @divide cells(proliferating) when = ready, along = RandomPlane(), stage => 0.0
#     # an arrested cell counts in the phase of its last stage
#     phase = stage - (arrest > 0)
#     @observed begin
#         n_viable ~ count(true for c in cells(viable))
#         n_quiescent ~ count(true for c in cells(quiescent))
#         n_dead ~ sum(deaths for c in cells(necrotic))
#         n_G1 ~ count(phase < 6 for c in cells(viable))
#         n_S ~ count((phase >= 6) & (phase < 12) for c in cells(viable))
#         tumor_sites ~ sum(volume for c in cells)
#         core_sites ~ sum(volume for c in cells(necrotic))
#     end
#     @schedule repeat(4, sweep(fraction = 1 // 4), fields, after_mcs)
#     @sweep Metropolis(; temperature = T_m, mcs_duration = 3.0)
# end
# ```
#
# The five fields are a plain ModelingToolkit `PDESystem` in the module `JiangFields`:
#
# ```julia
# module JiangFields
#     using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
#         @parameters, t_nounits as t
#     using PottsDynamics.LatticePDE: Coarse, laplacian, lattice_domain, masked
#     const Dt = Differential(t)
#     @parameters x y z
#     @variables oxygen(..) [lattice_level = Coarse(4)] glucose(..) [
#         lattice_level = Coarse(4),
#     ]
#     @variables lactate(..) [lattice_level = Coarse(4)] growth(..) [
#         lattice_level = Coarse(4),
#     ]
#     @variables inhibitor(..) [lattice_level = Coarse(4)]
#     @variables P(..)::Bool [input = true] Q(..)::Bool [input = true]
#     @variables dying(..)::Bool [input = true] medium(..)::Bool [input = true]
#
#     # The Appendix. Oxygen and glucose are taken up at `a₀ (u − u_T)/(u_O − u_T)`, 0 below
#     # `u_T`. Lactate is made at `C₀ (a/a₀ + b/b₀)/2`. The medium holds its values.
#     function chemistry(lattice, spacing)
#         @parameters D_oxy = 5.94e6 D_glc = 1.52e5 D_lac = 2.124e5 D_gf = 100.0 D_if = 100.0
#         @parameters a_P = 108.0 a_Q = 50.0 b_P = 216.0 b_Q = 80.0
#         @parameters c_P = 240.0 c_Q = 110.0 c_N = 10.0 f_lac = 1.0
#         @parameters d_P = 0.01 d_Q = 0.005 e_Q = 0.01 e_N = 0.02
#         @parameters oxy_T = 0.02 oxy_O = 0.28 glc_T = 0.06 glc_O = 5.5
#         @parameters oxy_M = 0.08 glc_M = 5.5
#         at = (t, x, y, z)
#         O, G, L, F, I = oxygen(at...), glucose(at...), lactate(at...), growth(at...),
#             inhibitor(at...)
#         p, q, n, m = P(at...), Q(at...), dying(at...), medium(at...)
#         a = max(O - oxy_T, 0) / (oxy_O - oxy_T)
#         b = max(G - glc_T, 0) / (glc_O - glc_T)
#         eqs = [
#             Dt(O) ~ D_oxy * laplacian(O) - (a_P * p + a_Q * q) * a,
#             Dt(G) ~ D_glc * laplacian(G) - (b_P * p + b_Q * q) * b,
#             Dt(L) ~ D_lac * laplacian(L) + f_lac * (c_P * p + c_Q * q) * (a + b) / 2 +
#                 f_lac * c_N * n,
#             Dt(F) ~ D_gf * laplacian(F) - (d_P * p + d_Q * q),
#             Dt(I) ~ D_if * laplacian(I) + e_Q * q + e_N * n,
#         ]
#         start = [
#             u(0, x, y, z) ~ 0.0 for u in (oxygen, glucose, lactate, growth, inhibitor)
#         ]
#         interface = [
#             O ~ masked(m, oxy_M), G ~ masked(m, glc_M), L ~ masked(m, 0.0),
#             F ~ masked(m, 1.0), I ~ masked(m, 0.0),
#         ]
#         return PDESystem(
#             eqs, [start; interface], lattice_domain(t, (x, y, z), lattice; spacing),
#             [t, x, y, z], [O, G, L, F, I, p, q, n, m],
#             [
#                 D_oxy, D_glc, D_lac, D_gf, D_if, a_P, a_Q, b_P, b_Q, c_P, c_Q, c_N, f_lac,
#                 d_P, d_Q, e_Q, e_N, oxy_T, oxy_O, glc_T, glc_O, oxy_M, glc_M,
#             ]; name = :chemistry
#         )
#     end
# end
# ```
#
# ## Visual validation against the paper
#
# Every arm has three runs of 22 days. The targets, their tolerances and the analysis were
# committed before these runs.
#
# ### Growth
#
# Lines are our runs. Dots are the paper's simulation of Fig. 5 in the left and middle
# panels, read by eye. The green runs have stiffer cells and a stricter volume check (`T_m =
# 10`, `γ = 3`, `ε = 0.1`), three values that the paper does not fix. The right panel has
# the rich medium of 0.28 mM oxygen and 16.5 mM glucose, and its dots are the measured
# spheroids of Fig. 8.

series = read_tsv("series.tsv") #hide
num(r, k) = parse(Float64, r[k]) #hide
const SHIFT = Dict( #hide
    (r["arm"], r["replica"]) => num(r, "value") #hide
        for r in read_tsv("runs.tsv") if r["quantity"] == "clock_shift" #hide
) #hide
const STYLE = ( #hide
    printed = ("#2166ac", "printed"), lactate = ("#b2182b", "3.4 × lactate"), #hide
    stiff = ("#4d9221", "stiffer cells"), #hide
    printed_high = ("#2166ac", "printed"), lactate_high = ("#b2182b", "3.4 × lactate"), #hide
) #hide
"Call `draw(day, rows, color, label)` for each run of the arms." #hide
function each_run(draw, arms) #hide
    for arm in arms, rep in ("1", "2", "3") #hide
        q = filter(r -> r["arm"] == string(arm) && r["replica"] == rep, series) #hide
        day = num.(q, "mcs") ./ 8 .- SHIFT[(string(arm), rep)] #hide
        draw(day, q, STYLE[arm]...) #hide
    end #hide
    return nothing #hide
end #hide
fig = Figure(size = (960, 330)) #hide
log_axis(k, title, ylabel) = Axis( #hide
    fig[1, k]; title, xlabel = "time (days)", ylabel, yscale = log10, #hide
    limits = (0, 22, nothing, nothing) #hide
) #hide
ax = log_axis(1, "0.08/5.5 mM", "viable cells") #hide
ax2 = log_axis(2, "0.08/5.5 mM", "volume (μm³)") #hide
ax3 = log_axis(3, "0.28/16.5 mM", "viable cells") #hide
each_run((:printed, :lactate, :stiff)) do day, q, color, label #hide
    lines!(ax, day, num.(q, "viable"); color, label) #hide
    lines!(ax2, day, 4.4^3 .* num.(q, "tumor_sites"); color) #hide
end #hide
each_run((:printed_high, :lactate_high)) do day, q, color, label #hide
    lines!(ax3, day, num.(q, "viable"); color) #hide
end #hide
days5 = [1.76, 3.76, 5.85, 10, 15, 20] #hide
scatter!(ax, days5, [26, 220, 1200, 1.4e4, 4.2e4, 8.0e4]; color = :black, label = "paper") #hide
scatter!(ax2, [20], [3.5e8]; color = :black) #hide
scatter!(ax3, [6, 10, 15], [1.5e3, 1.5e4, 8.0e4]; color = :black) #hide
axislegend(ax; position = :rb, unique = true, framevisible = false) #hide
fig #hide

# For six days the cell number follows the paper. Then growth slows too much: on day 10 we
# have 5900 cells, where the paper has about 14 000. On days 15 and 20 the number is back in
# range, at 53 and 64 % of the paper's. The volume is 0.4 of the paper's on day 20.
#
# The runs with stiffer cells come close to the paper from day 10 on: 91 700 cells and 3.9 ×
# 10⁸ μm³ on day 20, against 80 000 and 3.5 × 10⁸. They start too fast, with 2000 cells on
# day 5.85 against 1200. So the late size depends on values that the paper does not give. We
# keep the values that our rules on small colonies gave, because a choice by this curve
# would be a fit.
#
# In the rich medium our cells do no better, and the measured spheroids do. In our model
# oxygen and glucose do not limit growth in either medium.
#
# ### Layers
#
# The left panel has the thickness of the living rim against the diameter. The line at 145
# μm is the paper's plateau (Fig. 7). The right panel has the share of the viable cells in
# the G1 and S phases, with the paper's late values as dashed lines (Fig. 6). Our cells
# divide in step, so the shares swing with the cycle, and the panel shows the mean over one
# cycle.

fig = Figure(size = (900, 330)) #hide
ax = Axis(fig[1, 1]; xlabel = "diameter (μm)", ylabel = "viable rim (μm)") #hide
radius(sites) = cbrt(3 * 4.4^3 * sites / 4π) #hide
each_run((:printed, :lactate)) do day, q, color, label #hide
    R = radius.(num.(q, "tumor_sites")) #hide
    lines!(ax, 2 .* R, R .- radius.(num.(q, "core_sites")); color, label) #hide
end #hide
hlines!(ax, [145]; color = :black, linestyle = :dash, label = "paper") #hide
axislegend(ax; position = :lt, unique = true, framevisible = false) #hide
ax2 = Axis(fig[1, 2]; xlabel = "time (days)", ylabel = "share of the viable cells (%)") #hide
cycle_mean(y) = [mean(y[i:(i + 3)]) for i in 1:(length(y) - 3)] #hide
each_run((:printed,)) do day, q, color, label #hide
    for (phase, c) in (("G1", "#2166ac"), ("S", "#e08214")) #hide
        share = 100 .* num.(q, phase) ./ num.(q, "viable") #hide
        lines!(ax2, cycle_mean(day), cycle_mean(share); color = c, label = phase) #hide
    end #hide
end #hide
hlines!(ax2, [78]; color = "#2166ac", linestyle = :dash) #hide
hlines!(ax2, [18]; color = "#e08214", linestyle = :dash) #hide
axislegend(ax2; position = :rt, unique = true, framevisible = false) #hide
fig #hide

# With the printed parameters the whole ball stays alive, so its rim is its radius. With
# more lactate the first cell dies at a diameter of 528 μm. This agreement with the paper's
# 555 μm is no evidence, because the factor 3.4 was computed from that number. The rim is
# then about 182 μm wide on average, just outside the tolerance of 110 to 180 μm, and it is
# still getting thinner when the runs end.
#
# ### Why the cells rest
#
# The paper says that the arrest of its cells "is not caused by restrictions on volumetric
# expansion" (p. 3892). In our runs it is. On day 20 of the printed runs 99.98 % of the
# resting cells were stopped by a volume check and 0.02 % by the protein network. With
# stiffer cells it is 94.8 % and 5.2 %. We do not know what the paper's program does
# differently. This is the largest difference in mechanism between the paper and our model.
#
# It shows in the phases. A volume check can stop a cell in any phase, and the protein
# network only in G1. Of our resting cells 43 % are in G1, and the paper cites experiments
# with more than 85 %. Stiffer cells make this worse: 12 %.
#
# ### Why the center does not die
#
# The paper names three ways to die: oxygen below 0.02 mM, glucose below 0.06 mM, or lactate
# above 8 mM. In the paper's equations uptake stops at just these oxygen and glucose levels,
# so diffusion cannot take them lower. Lactate is made from what the cells take up, and what
# can diffuse in is limited. In a ball of any size, with no dead cell yet, the steady
# lactate stays below 4.6 mM at 0.08 mM oxygen and 5.5 mM glucose. The highest value in the
# printed runs is 3.0 mM.
#
# In the rich medium the same limit is 16.2 mM, and there the center of our ball does die,
# on day 16, with the printed parameters. So at the main condition a constant or a rule of
# the paper's program must differ from the printed text, or from our reading of it. We do
# not know which one. The factor of 3.4 on the lactate rates is only the simplest change
# that gives a core.
#
# ### Does it match?
#
# In part. With the printed parameters 8 checks pass and 17 fail.
#
# - **What matches:** the cell number up to day 6 and on days 15 and 20, the day on which
#   growth slows (5.3), and the initial doubling time (10.2 h).
# - **What does not:** there is no dead core at the main condition. Volume checks and not
#   proteins bring the cells to rest. The spheroid has less than half of the paper's volume,
#   partly because its cells are smaller, 32 sites on average on day 20 where the paper's
#   curves give about 51. Too few cells are in G1. In the rich medium only the first of six
#   checks passes.
# - **The sensitivity tests**, which are not counted: 3.4 times the lactate gives a core on
#   day 16.3 and passes 9 of 24 checks, with one more that was fitted. It makes the cell
#   number in the rich medium worse. The stiffer cells pass 10 of 19, among them both
#   diameters and the volume, and have no core.
#
# The paper does not say how strict the volume checks are, how soft the cells are or how
# strongly they fluctuate. We fixed these values with single cells and small colonies, and
# did not adjust them to these curves. Every row is in the [audit](@ref audit-jiang).
#
# ## Explore and measure
#
# The model counts what the paper plots. A solution gives the counts by name:

(
    cells = grown[:n_viable][end], resting = grown[:n_quiescent][end],
    in_G1 = grown[:n_G1][end], in_S = grown[:n_S][end], radius_μm = grown[:radius][end],
)

# `arrest` says why a cell rests: 1 for the protein network, 2 for the chemistry and 3 for
# its volume. Other questions are one `remake` away:
#
# ```julia
# remake(prob; p = [:oxy_M => 0.0, :glc_M => 0.0])      # nothing to live on: the cell dies
# remake(prob; p = [:oxy_M => 0.28, :glc_M => 16.5])    # the paper's rich medium (Fig. 8)
# remake(prob; p = [:θ => -1.0e3])                      # the proteins never stop a cell
# remake(prob; p = [:ε => 0.2])                         # stricter volume checks
# ```
#
# A spheroid of the paper's size needs the full lattice, `jiang_dims()`, and a GPU:
# `solve(prob, CheckerboardCPM(); backend)`.
#
# ```@docs
# Jiang2005
# jiang_dims
# jiang_state
# ```
#
# ## [Verification, provenance and parameter audit](@id audit-jiang)
#
# ```@raw html
# <details><summary>Deviations table, every verdict, parameter sources, protocol and provenance (click to open)</summary>
# ```
#
# ### The record
#
# The numbers on this page come from
# `lib/PottsModels/reproductions/data/06/record-2026-12-30/`: 24 runs on the full lattice of
# 304³ sites, three of each arm, in Float32 on a ROCm device. `scripts/protocol.jl` in the
# parent directory has the arms, the run lengths and the targets. It was committed before
# the first of these runs, together with the model source of this page. No script and no
# line of the model changed after the runs.
#
# | Arm | Days | What differs from the printed Table 1 |
# |---|---|---|
# | `printed` | 22 | nothing: 0.08 mM oxygen and 5.5 mM glucose, the condition of Figs. 4 to 7 |
# | `printed_high` | 22 | 0.28 mM and 16.5 mM, the condition of Fig. 8 |
# | `lactate` | 22 | `f_lac = 3.4` |
# | `lactate_high` | 22 | `f_lac = 3.4`, 0.28 mM and 16.5 mM |
# | `stiff` | 22 | `T_m = 10`, `γ = 3`, `ε = 0.1` |
# | `no_nutrient` | 5 | control: no oxygen and no glucose |
# | `blocked` | 5 | control: E2F is off in every cell |
# | `no_arrest` | 10 | control: E2F is always on |
#
# The two `printed` arms are the reproduction. The two `lactate` arms and the arm
# `stiff` are sensitivity tests, and their rows are not counted.
#
# **The rows are registered, but not blind.** This is the second record. The first one drew
# the copies from all neighbors, where the paper draws from unlike neighbors only (p. 3886).
# It is in `superseded/`, and it passed 8 of 23 printed rows. The README there says how its
# scripts and model source differ from the current ones. When the second protocol was
# committed we knew all results of the first record, and in words some results of a
# reviewer's own runs. The head of `protocol.jl` lists them. The targets and tolerances are
# the old ones. T13 and T14, on the resting cells, are new.
#
# **Correction.** `protocol.jl` misreports two of the reviewer's results. The run with `ε =
# 0.5` and the test of a volume check against the birth volume both drew the copies from all
# neighbors, and not from unlike neighbors. The protocol is part of the record and was not
# edited.
#
# `T_m`, `γ` and `ε` were chosen again for the unlike draw, by two rules on single cells and
# on colonies of 64³ sites. The rules were committed before their first run, and no spheroid
# was used. `scripts/cells.jl` has the rules and `cells.tsv` the results. After the first
# run the script was corrected: it had wrong time labels, and ran the colonies at `T_m =
# 10`, `γ = 3` only. The rules did not change.
#
# **The chosen values lie on edges of the tested grids.** `T_m = 5` is the lowest of 5, 10,
# 20 and 40, `γ = 1` is the lowest of 1, 2 and 3, and `ε = 0.3` is the highest of the five
# values. The pair also depends on the spacing of the grid, because the rule takes the
# nearest pair to `T_m = 10`, `γ = 3` that meets it. In a reviewer's own code `T_m = 7.5`,
# `γ = 1`, which is not on our grid, also meets the rule (3.12 MCS) and is nearer. So the
# rules give usable values and not unique ones.
#
# ### Verdicts

let rows = read_tsv("verdicts.tsv") #hide
    names = Dict( #hide
        "printed" => "Printed parameters, 0.08/5.5 mM", #hide
        "printed_high" => "Printed parameters, 0.28/16.5 mM", #hide
        "lactate" => "Sensitivity, `f_lac = 3.4`, 0.08/5.5 mM", #hide
        "lactate_high" => "Sensitivity, `f_lac = 3.4`, 0.28/16.5 mM", #hide
        "stiff" => "Sensitivity, `T_m = 10`, `γ = 3`, `ε = 0.1`, 0.08/5.5 mM", #hide
        "control" => "Controls (every replica must pass)", "" => "Parked", #hide
    ) #hide
    mark(r) = r == "FAIL" ? "**FAIL**" : r #hide
    out = String[] #hide
    for arm in ("printed", "printed_high", "lactate", "lactate_high", "stiff", "control", "") #hide
        mine = filter(r -> r["arm"] == arm, rows) #hide
        push!(out, "**$(names[arm])**\n") #hide
        if isempty(arm) #hide
            push!(out, "| Target | Reason |\n|---|---|") #hide
            append!(out, ["| $(r["target"]) | $(r["source"]) |" for r in mine]) #hide
        else #hide
            push!(out, "| Target | Paper | Ours, mean (range) | Tolerance | Source | Result |") #hide
            push!(out, "|---|---|---|---|---|---|") #hide
            for r in mine #hide
                ours = "$(r["value"]) ($(r["min"]) to $(r["max"]))" #hide
                tol = "$(r["low"]) to $(r["high"])" #hide
                cells = (r["target"], r["paper"], ours, tol, r["source"], mark(r["result"])) #hide
                push!(out, "| " * join(cells, " | ") * " |") #hide
            end #hide
        end #hide
        push!(out, "") #hide
    end #hide
    Markdown.parse(join(out, "\n")) #hide
end #hide

# `NaN` means that at least one run has no such event, for example no necrotic core, and it
# counts as a FAIL. FITTED marks the one row that `f_lac` was set from. A day is the paper's
# day: the clock of each run is shifted so that it has 26 cells on day 1.76, the first point
# of Fig. 5a. The shift is 0.7 days in most runs and 1.1 to 1.2 days in one run of each
# 22-day arm.
#
# ### Deviations
#
# The paper has no published code. A choice is ours where the paper is silent, and none was
# adjusted to a target of the table above, except `f_lac` in its own arms.
#
# | Item | Ours | Paper | Suspected cause | Author question |
# |---|---|---|---|---|
# | Cause of the arrest (**FAIL**, T13) | 99.98 % of the resting cells on day 20 were stopped by a volume check and 0.02 % by the protein network; 94.8 % and 5.2 % in the arm `stiff` | arrest "is not caused by restrictions on volumetric expansion" (p. 3892); we test this as at most 50 % | a volume check that is more lenient, or measured from the volume at birth; softer pressure in the paper's ball; or a protein network that stops cells earlier. Not tested | on our open question list |
# | No necrotic core at 0.08/5.5 mM (**FAIL**, T1, T7 and T8, 4 rows) | none in 22 days; the highest lactate is 3.0 mM | by day 18, at a diameter of 555 μm | oxygen and glucose cannot fall below their thresholds, and the steady lactate cannot pass 4.6 mM (`onset.jl`, and a test); a constant or a rule differs from the printed text | on our open question list |
# | Diameter on days 10 and 18 (**FAIL**, T1, 2 rows) | 313 and 587 μm | 430 and 815 μm | cells stop at the volume checks and are small; both rows pass in the arm `stiff`, which changes three parameters at once | on our open question list |
# | Cells on day 10 (**FAIL**, T5) | 5900 | 1.4 × 10⁴ | as above | on our open question list |
# | Volume on day 20 (**FAIL**, T5) | 1.4 × 10⁸ μm³ | 3.5 × 10⁸ μm³ | as above: fewer cells, and 32 sites per cell against about 51 | on our open question list |
# | Cell cycle phases (**FAIL**, T6 and T14, 3 rows) | 46 % in G1, 30 % in S; 43 % of the resting cells in G1 | 78 % and 18 %; more than 85 % | the volume checks also stop cells in S and G2/M | on our open question list |
# | Rich medium (**FAIL**, T9, 5 of 6 rows) | 6000 cells on day 10, 2.3 × 10⁴ on day 15 | 1.5 × 10⁴, 8 × 10⁴ (measured) | growth is not limited by nutrients in our model, so the medium changes little; the core that forms on day 16 removes cells | on our open question list |
# | Sensitivity arms (**FAIL**, 24 rows, not counted) | with `f_lac = 3.4` mostly the same growth rows, a rim of 182 μm (limit 180) and a core that grows 1.4 times as fast as the radius; `stiff` has too many cells early, no core and 19 % in G1 | see the verdicts | `f_lac` changes the core and not the volume checks; `stiff` changes the growth and not the lactate | not an author question |
# | Lactate production `f_lac` | 1 (printed); 3.4 in the sensitivity arms | 1 | 3.4 is 8 mM over the center value of a ball of 555 μm by `onset.jl` (3.43), before any spheroid run. It lies outside the range of 1.8 to 3.2 that our specification expected (§8b A3). That estimate holds the mean uptake at 0.37 of its maximum; `onset.jl` solves for the uptake profile | on our open question list |
# | Glucose uptake `b_P` | 216 mM/h | 162 in the paper, 216 in the erratum | the erratum; it does not say which one the runs used | on our open question list |
# | Rb → E2F | an activation, as drawn | drawn as an activation | biology has the opposite sign, but with the paper's start only the drawn sign turns E2F on | on our open question list |
# | Hostile chemistry | a proliferating cell rests, a resting cell dies | the text (p. 3887) says so, Fig. 3 the reverse | the labels of the figure look exchanged | on our open question list |
# | Necrosis thresholds | any one of three, as means over the cell | not stated | the simplest reading | on our open question list |
# | Below the threshold | a protein is on with probability ``\ell`` | "probability that a protein will be turned on or off" | one of three readings | on our open question list |
# | `α`, `θ` | 10, 0.5 | not stated | at `θ` = ½ the two readings "``\ell`` above the threshold" and "``F - I`` above it" are the same | on our open question list |
# | `ε`, the volume tolerance | 0.3, also for the division | "not grown proportional to the time" (p. 3887); no tolerance is given | the smallest of 0, 0.05, 0.1, 0.2 and 0.3 at which each of 12 founders had 8 cells or more after 24 MCS on 64³ sites; it is the highest value tested | on our open question list |
# | `T_m` | 5 | not stated | with `γ = 1`, a free cell doubles in 3.7 MCS on average (2 to 7); 5 is the lowest value tested | on our open question list |
# | `γ` | 1 | "between 1 and 3" (p. 3889) | "typically double their volume in four Monte Carlo steps" (p. 3887): of 12 pairs of `T_m` and `γ` only this one is within 3 to 5 MCS. A finer grid can give another pair | on our open question list |
# | Reference of the volume check | `V₀` = 32 sites, for every cell | "increase its volume proportional to the time" (p. 3887), so from the volume at birth | a daughter that is born small can fail although it grew in proportion. A reviewer found, with copies drawn from all neighbors, that a check against the birth volume leaves fewer cells at rest early on. The same reviewer later ran a small colony without fields with the unlike draw and our values, in their own code: 36 cells rest at MCS 40, against 140 with our check. No run of the record tests it | on our open question list |
# | `γ_N` | 1000 | "large" | the core is rigid | on our open question list |
# | Two resting cells | contact energy 28 | not stated | as two proliferating cells | on our open question list |
# | Copies | the new ID is that of an unlike neighbor | the same (p. 3886) | an earlier version of this model drew from all neighbors; its record is in `superseded/` | not an author question |
# | Neighborhood | first order, for contacts and copies | not stated | the shortest reach | on our open question list |
# | Size of a site | 4.4 μm, 304³ sites | "4 × 4 × 4 voxels = 1.2 × 10³ μm³" (p. 3888), so 2.66 μm; the number of sites is not stated | Figs. 4, 5 and 7 need about 4.4 μm: the spheroid has about 3800 μm³ per cell, and a cell has 38 to 48 sites; Fig. 4 has a box of 1330 μm. The paper mentions a correction for the extracellular matrix | on our open question list |
# | Promoter and inhibitor | constant rates per hour, promoter not below 0 | "%/h/cm³" | the unit is not consistent; read as a fraction per hour | on our open question list |
# | Lactate from dead cells `c_N` | 10 mM/h for 24 h | 10 mM/h in the Appendix (p. 3893), 0 in Table 1 | the sources disagree; the Appendix is used | on our open question list |
# | Necrotic inhibitor | 2 % per hour for 24 h after death | also "0.1 ml/h" (Appendix) | the units disagree; Table 1 is used | on our open question list |
# | Shedding | at division, in a cell that touches the medium, above a radius of 300 μm | Fig. 3; "at the surface" (p. 3887) | the flow chart | on our open question list |
# | First cell | 27 sites, with the first stage done | 27 sites, the first proteins on | the proteins of the first stage would be drawn again before the promoter has reached the cell | not asked |
# | Field grid | coarsened by 4; a coarse node takes the mean of its 64 sites | "a few grid points inside each cell" (p. 3893) | the paper's coarse grid is not specified | not asked |
# | Kind changes | once per MCS | each quarter of an MCS | all changes of cells apply at the end of an MCS | not asked |
# | Algorithm | checkerboard, Float32 | sequential | for speed; no run of this size with the sequential algorithm was made | not asked |
#
# ### Papers and sources
#
# - Y. Jiang, J. Pjesivac-Grbovic, C. Cantrell and J. P. Freyer, "A Multiscale Model for
#   Avascular Tumor Growth", *Biophys. J.* **89**(6), 3884–3894 (2005).
# - The erratum, *Biophys. J.* **91**(2), 775 (2006): 216 in place of 162, and mM/h as the
#   unit.
# - The paper links no code or data. Values "read from" a figure were read by eye and are
#   good to about 10 %.
# - Specification: `docs/design/research/model-specs/06_jiang2005_tumor.md`.
#
# **Reproducibility grade: C.** The mechanisms and the metabolic rates are given. The
# temperature, the threshold rule, the lattice and several rules are not, and the printed
# rates do not give the paper's core.
#
# ### Parameters
#
# | Symbol | Value | Meaning | Source | Status |
# |---|---|---|---|---|
# | `mcs_duration` | 3 h | one MCS | p. 3888 | stated |
# | `V₀` | 32 sites | volume of a new cell; the target is 64 | p. 3886 | derived |
# | `J` | 28, 28, 24, 16, 22, 14, 12 | contacts PP, PQ, PN, PM, QN, QM, NM | p. 3889 | stated |
# | `D_oxy`, `D_glc`, `D_lac` | 5.94 × 10⁶, 1.52 × 10⁵, 2.124 × 10⁵ μm²/h | diffusion of oxygen, glucose, lactate | Table 1 | stated |
# | `D_gf`, `D_if` | 100 μm²/h | diffusion of the promoter and the inhibitor | Table 1 (p. 3891 has 10⁻⁷ for one of them) | stated |
# | `a_P`, `a_Q` | 108, 50 mM/h | oxygen uptake | Table 1 | stated |
# | `b_P`, `b_Q` | 216, 80 mM/h | glucose uptake | erratum, Table 1 | stated |
# | `c_P`, `c_Q` | 240, 110 mM/h | lactate production | Table 1 | stated |
# | `c_N` | 10 mM/h | lactate from dead cells, for 24 h | Appendix, p. 3893 (Table 1 has 0) | stated, sources disagree |
# | `d_P`, `d_Q` | 0.01, 0.005 per h | promoter uptake | Table 1 | stated, unit read |
# | `e_Q`, `e_N` | 0.01, 0.02 per h | inhibitor production | Table 1 | stated, unit read |
# | `oxy_O`, `glc_O` | 0.28, 5.5 mM | optimal oxygen and glucose | Appendix, p. 3892 | stated |
# | `oxy_T`, `glc_T` | 0.02, 0.06 mM | thresholds of the uptake | our reading: the Appendix says "determined iteratively" and points to the necrosis thresholds of p. 3889 | our reading |
# | `oxy_N`, `glc_N`, `lac_N` | 0.02, 0.06, 8 mM | necrosis thresholds | p. 3889 | stated |
# | `R_shed`, `p_shed` | 300 μm, 0.2 | shedding | p. 3888 | stated |
# | `f_lac` | 1 | factor of the lactate rates | ours | 1 is the paper |
# | `T_m`, `γ`, `γ_N`, `α`, `θ`, `ε`, `spacing`, `order` | see the deviations | | | our choice |
#
# ### Independent checks
#
# The package's tests compare the model with calculations in plain Julia: the energy change
# of every tried copy with nested loops over the lattice, the five equations with a dense
# solve, and all 2048 states of the network at each stage of G1 with a table of rules typed
# from Fig. 2, in `Float64` and `Float32`. `lib/PottsModels/test/jiang_model_tests.jl` has
# them.
#
# ### Provenance

let p = TOML.parsefile(joinpath(RECORD, "provenance.toml")) #hide
    esc(x) = replace(string(x), "_" => "\\_") #hide
    m = p["machine"] #hide
    wall = sort(collect(p["job_wall_s"])) #hide
    Markdown.parse( #hide
        "Commit `$(first(p["commit"], 9))` (clean tree), Julia $(p["julia"]), $(m["cpu"]), " * #hide
            "$(m["backend"]) (`$(m["device"])`). $(esc(p["algorithm"])). Field solver: " * #hide
            "`$(p["field_solver"])`. $(p["processes"]) processes with $(p["threads"]) " * #hide
            "threads each, from $(p["started"]) to $(p["finished"]) UTC, " * #hide
            "$(round(p["wall_s"] / 60; digits = 1)) min in all. The seed of every " * #hide
            "problem is $(p["random_key"]); the replica number separates the runs. Wall " * #hide
            "times: " * esc(join(("$k $v s" for (k, v) in wall), ", ")) * "." #hide
    ) #hide
end #hide

# To repeat the record from the repository root, once for each part, at the same time:
#
# ```
# julia -t 4 --project=lib/PottsModels/test \
#     lib/PottsModels/reproductions/data/06/scripts/run.jl --out <dir> --part 1/2
# ```
#
# Then `analyze.jl <dir> --processes 2 --elapsed <seconds>` makes the tables. Device runs of
# this model are not repeatable copy by copy (D-370), so a repeat agrees in law only.
#
# This is an independent reimplementation; it has not been reviewed or endorsed by the
# authors.
#
# | Date | Change | Reason |
# |---|---|---|
# | 2026-12-29 | First version, not released | record of 21 runs with the draw from all neighbors |
# | 2026-12-30 | Copies from unlike neighbors; `T_m`, `γ` chosen again; second record | a review found the rule on p. 3886 |
#
# ```@raw html
# </details>
# ```
