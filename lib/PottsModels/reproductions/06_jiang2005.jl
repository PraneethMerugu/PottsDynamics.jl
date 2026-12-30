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
# > as [`Jiang2005`](@ref) · with the printed parameters 8 of 23 checks pass and 15 fail:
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
const RECORD = joinpath(pkgdir(PottsModels), "reproductions", "data", "06", "record-2026-12-29") #hide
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
# Our ball is also smaller than the paper's: 600 μm wide on day 18, where the paper's Fig. 4
# shows about 815 μm. The panels count the days from the first cell. In the text a day is
# the paper's day, which is 0.7 less.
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
# of 191. The proteins stop no cell in either run.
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
#         T_m = 10.0
#         γ = 3.0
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
#     @neighborhoods proposal = NeighborOrder(order)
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
# panels, read by eye. The right panel has the rich medium of 0.28 mM oxygen and 16.5 mM
# glucose, and its dots are the measured spheroids of Fig. 8.

series = read_tsv("series.tsv") #hide
num(r, k) = parse(Float64, r[k]) #hide
const SHIFT = Dict( #hide
    (r["arm"], r["replica"]) => num(r, "value") #hide
        for r in read_tsv("runs.tsv") if r["quantity"] == "clock_shift" #hide
) #hide
const STYLE = ( #hide
    printed = ("#2166ac", "printed"), lactate = ("#b2182b", "3.4 × lactate"), #hide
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
each_run((:printed, :lactate)) do day, q, color, label #hide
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

# For six days the cell number follows the paper. Then growth slows too soon: on day 10 we
# have 6600 cells, where the paper has about 14 000. On days 15 and 20 the number is back in
# range, at 60 to 70 % of the paper's. The volume is 0.4 of the paper's on day 20.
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
# more lactate the first cell dies at a diameter of 518 μm. This agreement with the paper's
# 555 μm is no evidence, because the factor 3.4 was computed from that number. The rim is
# then about 178 μm wide on average, just inside the tolerance of 110 to 180 μm, and it is
# still getting thinner when the runs end.
#
# Too many of our cells rest in the S phase. At the end of a printed run 99 % of the resting
# cells were stopped by a volume check and 1 % by the protein network. The paper cites
# experiments in which more than 85 % of the resting cells are in G1.
#
# ### Why the center does not die
#
# The paper names three ways to die: oxygen below 0.02 mM, glucose below 0.06 mM, or lactate
# above 8 mM. In the paper's equations uptake stops at just these oxygen and glucose levels,
# so diffusion cannot take them lower. Lactate is made from what the cells take up, and what
# can diffuse in is limited. In a ball of any size, with no dead cell yet, the steady
# lactate stays below 4.6 mM at 0.08 mM oxygen and 5.5 mM glucose. The highest value in the
# printed runs is 3.1 mM.
#
# In the rich medium the same limit is 16.2 mM, and there the center of our ball does die,
# on day 16, with the printed parameters. So at the main condition a constant or a rule of
# the paper's program must differ from the printed text, or from our reading of it. We do
# not know which one. The factor of 3.4 on the lactate rates is only the simplest change
# that gives a core.
#
# ### Does it match?
#
# In part. With the printed parameters 8 checks pass and 15 fail.
#
# - **What matches:** the cell number up to day 6 and on days 15 and 20, the day on which
#   growth slows (5.3), and the initial doubling time (9.7 h).
# - **What does not:** there is no dead core at the main condition. The spheroid has less
#   than half of the paper's volume, partly because its cells are smaller, 31 sites on
#   average on day 20 where the paper's curves give about 51. Too few cells are in G1. In
#   the rich medium only the first of six checks passes.
# - **The sensitivity test** with 3.4 times the lactate gives a core on day 15.6 and passes
#   10 of 23 checks, with one more that does not count because it was fitted. It makes the
#   cell number in the rich medium worse.
#
# The likely cause of the misses in size, number and phase is the volume check, which stops
# pressed cells. We have not tested this with a further run. The paper does not say how
# strict they are, how soft the cells are or how strongly they fluctuate. We fixed these
# values with single cells and small colonies, and did not adjust them to these curves.
# Every row is in the [audit](@ref audit-jiang).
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
# `lib/PottsModels/reproductions/data/06/record-2026-12-29/`: 21 runs on the full lattice of
# 304³ sites, three of each arm, in Float32 on a ROCm device. `scripts/protocol.jl` in the
# parent directory has the arms, the run lengths and the targets. It was committed before
# the first of these runs. After the runs only the layout of the tables changed (two columns
# and the machine entry), and no value, target or tolerance.
#
# | Arm | Days | What differs from the printed Table 1 |
# |---|---|---|
# | `printed` | 22 | nothing: 0.08 mM oxygen and 5.5 mM glucose, the condition of Figs. 4 to 7 |
# | `printed_high` | 22 | 0.28 mM and 16.5 mM, the condition of Fig. 8 |
# | `lactate` | 22 | `f_lac = 3.4` |
# | `lactate_high` | 22 | `f_lac = 3.4`, 0.28 mM and 16.5 mM |
# | `no_nutrient` | 5 | control: no oxygen and no glucose |
# | `blocked` | 5 | control: E2F is off in every cell |
# | `no_arrest` | 10 | control: E2F is always on |
#
# The two `printed` arms are the reproduction. The two `lactate` arms are a sensitivity
# test.
#
# **The `printed` rows are registered, but not blind.** One timing run of this arm, with a
# seed that no arm uses, had been seen when the protocol was committed. The targets and
# tolerances come from the specification, which is older than that run.
#
# ### Verdicts

let rows = read_tsv("verdicts.tsv") #hide
    names = Dict( #hide
        "printed" => "Printed parameters, 0.08/5.5 mM", #hide
        "printed_high" => "Printed parameters, 0.28/16.5 mM", #hide
        "lactate" => "Sensitivity, `f_lac = 3.4`, 0.08/5.5 mM", #hide
        "lactate_high" => "Sensitivity, `f_lac = 3.4`, 0.28/16.5 mM", #hide
        "control" => "Controls (every replica must pass)", "" => "Parked", #hide
    ) #hide
    mark(r) = r == "FAIL" ? "**FAIL**" : r #hide
    out = String[] #hide
    for arm in ("printed", "printed_high", "lactate", "lactate_high", "control", "") #hide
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
# of Fig. 5a. The shift is 0.7 days in every run.
#
# ### Deviations
#
# The paper has no published code. A choice is ours where the paper is silent, and none was
# adjusted to a target of the table above, except `f_lac` in its own arms.
#
# | Item | Ours | Paper | Suspected cause | Author question |
# |---|---|---|---|---|
# | No necrotic core at 0.08/5.5 mM (**FAIL**, T1, T7 and T8, 4 rows) | none in 22 days; the highest lactate is 3.1 mM | by day 18, at a diameter of 555 μm | oxygen and glucose cannot fall below their thresholds, and the steady lactate cannot pass 4.6 mM (`onset.jl`, and a test); a constant or a rule differs from the printed text | on our open question list |
# | Diameter on days 10 and 18 (**FAIL**, T1, 2 rows) | 322 and 604 μm | 430 and 815 μm | cells stop at the volume checks and are small; not tested further | on our open question list |
# | Cells on day 10 (**FAIL**, T5) | 6600 | 1.4 × 10⁴ | as above | on our open question list |
# | Volume on day 20 (**FAIL**, T5) | 1.5 × 10⁸ μm³ | 3.5 × 10⁸ μm³ | as above: fewer cells, and 31 sites per cell against about 51 | on our open question list |
# | Cell cycle phases (**FAIL**, T6, 2 rows) | 42 % in G1, 46 % in S | 78 % and 18 % | 99 % of the resting cells were stopped by a volume check, many at the end of S; the protein network stops 1 % | on our open question list |
# | Rich medium (**FAIL**, T9, 5 of 6 rows) | 6600 cells on day 10, 2.5 × 10⁴ on day 15 | 1.5 × 10⁴, 8 × 10⁴ (measured) | growth is not limited by nutrients in our model, so the medium changes little; the core that forms on day 16 removes cells | on our open question list |
# | Sensitivity arms (**FAIL**, 12 rows) | the same growth rows, and a core that grows 1.3 times as fast as the radius | 1 | `f_lac` changes the core and not the volume checks | not an author question |
# | Rim with `f_lac = 3.4` (**PASS**, narrow) | 178 μm, limit 180; seen over diameters from 618 to about 695 μm only | 145 μm | the runs end on day 22 | not an author question |
# | Lactate production `f_lac` | 1 (printed); 3.4 in the sensitivity arms | 1 | 8 mM over the center value of a ball of 555 μm by `onset.jl` (3.43), before any spheroid run | on our open question list |
# | Glucose uptake `b_P` | 216 mM/h | 162 in the paper, 216 in the erratum | the erratum; it does not say which one the runs used | on our open question list |
# | Rb → E2F | an activation, as drawn | drawn as an activation | biology has the opposite sign, but with the paper's start only the drawn sign turns E2F on | on our open question list |
# | Hostile chemistry | a proliferating cell rests, a resting cell dies | the text (p. 3887) says so, Fig. 3 the reverse | the labels of the figure look exchanged | on our open question list |
# | Necrosis thresholds | any one of three, as means over the cell | not stated | the simplest reading | on our open question list |
# | Below the threshold | a protein is on with probability ``\ell`` | "probability that a protein will be turned on or off" | one of three readings | on our open question list |
# | `α`, `θ` | 10, 0.5 | not stated | at `θ` = ½ the two readings "``\ell`` above the threshold" and "``F - I`` above it" are the same | on our open question list |
# | `ε`, the volume tolerance | 0.3, also for the division | "not grown proportional to the time" (p. 3887) | the smallest of 0.1, 0.2 and 0.3 at which all of three founders grew on 48³ sites | on our open question list |
# | `T_m` | 10 | not stated | results of a free cell were alike from 5 to 40 | on our open question list |
# | `γ` | 3 | "between 1 and 3" (p. 3889) | the value at which a free cell doubles in about 4 MCS (p. 3887) | on our open question list |
# | `γ_N` | 1000 | "large" | the core is rigid | on our open question list |
# | Two resting cells | contact energy 28 | not stated | as two proliferating cells | on our open question list |
# | Neighborhood | first order, for contacts and copies | not stated | the shortest reach | on our open question list |
# | Size of a site | 4.4 μm, 304³ sites | not stated | a cell volume of 32 to 64 sites in the paper's cell and volume curves; the box of Fig. 4 | on our open question list |
# | Promoter and inhibitor | constant rates per hour, promoter not below 0 | "%/h/cm³" | the unit is not consistent; read as a fraction per hour | on our open question list |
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
# | `c_P`, `c_Q`, `c_N` | 240, 110, 10 mM/h | lactate production | Table 1 | stated |
# | `d_P`, `d_Q` | 0.01, 0.005 per h | promoter uptake | Table 1 | stated, unit read |
# | `e_Q`, `e_N` | 0.01, 0.02 per h | inhibitor production | Table 1 | stated, unit read |
# | `oxy_T`, `oxy_O` | 0.02, 0.28 mM | threshold and optimum of oxygen | Table 1 | stated |
# | `glc_T`, `glc_O` | 0.06, 5.5 mM | threshold and optimum of glucose | Table 1 | stated |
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
# | 2026-12-29 | First version, provisional | record of 21 runs |
#
# ```@raw html
# </details>
# ```
