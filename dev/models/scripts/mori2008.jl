# # Wave pinning in one cell
#
# This is the script of the PottsDynamics.jl page <https://praneethmerugu.github.io/PottsDynamics.jl/dev/models/mori2008/>.
#
# - **Packages:** `PottsDynamics`, `PottsModels`, `CairoMakie`. Install: <https://praneethmerugu.github.io/PottsDynamics.jl/dev/#Quickstart>.
# - **Run it:** `julia --project=. mori2008.jl`. Movies go to the folder `mori2008`. To
#   see the figures too, run it in an editor or a notebook.
# - **Open it as a notebook:** `slate mori2008.jl`, with KaimonSlate
#   (`pkg> app add KaimonSlate`).
#
# A cell that starts to move has to choose a front. Proteins of the Rho family mark it:
# their active form sits on the membrane on one side of the cell and hardly diffuses, and
# their inactive form fills the rest of the cell. Mori, Jilkine and Edelstein-Keshet (2008)
# showed how little this needs. The active form spreads as a wave, uses up the shared
# inactive form, and stops partway.
#
# **Paper:** Mori, Jilkine & Edelstein-Keshet, "Wave-pinning and cell polarity from a bistable
# reaction-diffusion system", *Biophys. J.* **94**, 3684–3697 (2008),
# doi:[10.1529/biophysj.107.120824](https://doi.org/10.1529/biophysj.107.120824).
# **Constructor:** `MoriWavePinning`. **Checked against the paper:** short runs, against the
# paper's formula for the position of the front. This is not a reproduction of its figures.
#
# ## Quickstart
#
# The cell is a disc of radius 5 μm that does not move. The active form `active` starts high
# on the right. In the upper row the inactive form is what is left of a fixed total. In the
# lower row, the control, it is held at 2:

using PottsDynamics, PottsModels, CairoMakie

@named polarity = MoriWavePinning()
@named held = MoriWavePinning(; conserved = false)
solver = ExplicitEuler(; substeps = 100)              # 0.05 s per substep, 5 s per MCS
function pin(sys, seconds; every = seconds, D_a = 0.1, kw...)
    start = [mori_state(sys; kw...); :D_a => D_a]
    prob = PottsProblem(sys, start, (0, seconds ÷ 5); field_solver = solver, seed = 1)
    return solve(prob, SequentialCPM(); saveat = every ÷ 5)
end
pooled, control = pin(polarity, 300; every = 10), pin(held, 300; every = 10)

## the field in the cell only, so that the medium stays white
inside(sol, k) = ifelse.(ownership(sol.u[k]) .== 1, sol[:active][k], NaN)

fig = Figure(size = (840, 430))
for (i, (sol, label)) in enumerate(((pooled, "shared pool"), (control, "b held at 2")))
    for (j, seconds) in enumerate((0, 10, 60, 300))
        ax = Axis(fig[i, j]; title = "$label, $seconds s", aspect = DataAspect())
        hidedecorations!(ax)
        heatmap!(ax, inside(sol, seconds ÷ 10 + 1); colorrange = (0, 1.6))
    end
end
Colorbar(fig[:, 5]; colorrange = (0, 1.6), label = "active form a")
fig

# With the shared pool the front stops. With `b` held at 2 it crosses the whole cell.
#
# ## The model at a glance
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Kinetics $b\,(k_0 + \gamma a^2 / (K^2 + a^2)) - \delta a$ | Eq. (3) | the `PDESystem` of `@fields active` |
# | Slow diffusion of $a$ | Eq. (5a) | `DivKGrad(:harmonic)(D, A)` |
# | No flux at the ends | Eq. (6) | `Da => ifelse(owner != 0, D_a, 0.0)` |
# | Fast diffusion of $b$ | the average of Eq. (5b) | one value for the cell, `inactive[owner]` |
# | Conserved total | Eq. (7) | `inactive ~ (amount - integral(active)) / volume` |
#
# The PDE is an ordinary ModelingToolkit system:

module MoriFields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: DivKGrad, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables active(..) pool(..) [input = true] Da(..) [input = true]

    function active_form(lattice, spacing)
        @parameters k₀ = 0.067 γ = 1.0 K = 1.0 δ = 1.0
        A, B, D = active(t, x, y), pool(t, x, y), Da(t, x, y)
        eq = Dt(A) ~ DivKGrad(:harmonic)(D, A) + B * (k₀ + γ * A^2 / (K^2 + A^2)) - δ * A
        dom = lattice_domain(t, (x, y), lattice; spacing)
        return PDESystem(
            [eq], [active(0, x, y) ~ 0.0], dom, [t, x, y], [A, B, D], [k₀, γ, K, δ];
            name = :active_form
        )
    end
end

# The complete model couples it to the cell:

@potts_model WavePinning begin
    @structural_parameters begin
        lattice = (56, 56)
        spacing = 0.25                             # μm
        duration = 5.0                             # s per MCS
        conserved = true
    end
    @kinds medium disc[frozen] cell
    @parameters begin
        D_a = 0.1                                  # μm²/s
        b_fixed = 2.0
        V₀ = 1257.0
        λ = 1.0
        J = 4.0
        T = 8.0
    end
    @variables begin
        amount(cell) = 0.0                         # both forms, over the sites (Eq 7)
        inactive(cell)                             # b
    end
    @lattice Lattice(lattice; spacing = (spacing, spacing), neighborhood = Moore(1))
    @neighborhoods proposal = VonNeumann(1)
    @fields active = MoriFields.active_form(lattice, spacing) ( # Eqs 3 and 5a
        pool => inactive[owner], Da => ifelse(owner != 0, D_a, 0.0),
    )
    @equations inactive ~ conserved ? (amount - integral(active)) / volume : b_fixed
    @energy begin
        cells(cell) => λ * (volume - V₀)^2
        contacts => J * (kind != neighbor_kind)
    end
    @constraint connectivity(cell)
    @on_copy active[target] ~ ifelse(new != 0, active[source], 0.0)
    @sweep Metropolis(; temperature = T, mcs_duration = duration)
end

# `WavePinning` is the source of `MoriWavePinning` under another name, so that you can edit
# it. Its energy, constraint and `@on_copy` rule are for a cell that moves,
# [below](https://praneethmerugu.github.io/PottsDynamics.jl/dev/models/mori2008/#A-cell-that-moves).
#
# ## Where the front stops
#
# A straight front rests at one value $b_c$ of the inactive form, where the two halves of
# the kinetics balance (Eq. 11). The total then fixes how much of the cell is active (Eq.
# 12):
#
# $$
# \varphi = \frac{C/L - b_c - a_-}{a_+ - a_-}, \qquad b_c = 1.8016,\quad a_- = 0.1732,\quad a_+ = 1.1349.
# $$
#
# We count a site as active above $a_T(b_c) = 0.61425$, the unstable value between the two
# resting ones. We fixed this threshold before the runs. The value of `b` at rest is a
# second measure that needs no threshold.
#
# Eq. 12 is for a straight and sharp front. In a disc two corrections follow from the same
# equations, with no fitted parameter. `mori_front` returns all three predictions:
#
# - **Arc.** A front in a disc is an arc that meets the edge at a right angle. An arc of
#   curvature $\kappa$ rests at $b = b_c + D_a \kappa / c'(b_c)$, with $c(b)$ the
#   speed of a front (Eq. 10). We solve this together with the total.
# - **Arc and width.** The front is 2.5 μm wide and not symmetric. It holds less of the
#   active form than a step does, so conservation places it further on.

totals = (2.15, 2.2, 2.2683312, 2.35, 2.45, 2.55, 2.65, 2.7)
fraction(a, σ) = count(>(mori_front(2.0).threshold), a[σ .== 1]) / count(==(1), σ)
found = map(Iterators.product(totals, (-1.0, 1.0))) do (total, front)
    sol = pin(polarity, 600; total, front)
    (φ = fraction(sol[:active][end], ownership(sol.u[end])), b = sol[:inactive][end][1])
end

fig = Figure(size = (840, 340))
ax = Axis(fig[1, 1]; xlabel = "mean total C / L", ylabel = "active fraction φ")
bx = Axis(fig[1, 2]; xlabel = "mean total C / L", ylabel = "inactive form b")
xs = 2.1:0.005:2.74
theory = mori_front.(xs)
lines!(ax, xs, [p.sharp for p in theory]; color = :black, label = "Eq. 12")
dashed = (; color = :orangered, linestyle = :dash)
lines!(ax, xs, [p.arc for p in theory]; dashed..., label = "arc")
lines!(ax, xs, [p.wide for p in theory]; color = :orangered, label = "arc and width")
lines!(bx, xs, [p.b_c for p in theory]; color = :black)
lines!(bx, xs, [p.b_arc for p in theory]; dashed...)
starts = (
    (; marker = :circle, color = :transparent, strokewidth = 1.5, markersize = 13),
    (; marker = :xcross, color = :black, markersize = 7),
)
labels = ("front starts at −1 μm", "front starts at 1 μm")
for (k, style) in enumerate(starts)
    scatter!(ax, collect(totals), [r.φ for r in found[:, k]]; style..., label = labels[k])
    scatter!(bx, collect(totals), [r.b for r in found[:, k]]; style...)
end
axislegend(ax; position = :lt)
fig

# The scan at `h = 0.25` μm after 600 s, from the record below. Both starts end in the same
# state. φ is the same after 300 s, and `b` too to 0.00001, but for 0.0001 at a total of
# 2.70:
#
# | $C/L$ | φ, model | Eq. 12 | arc | arc and width | `b`, model | `b`, arc |
# |--:|--:|--:|--:|--:|--:|--:|
# | 2.15 | 0.152 | 0.182 | 0.151 | 0.168 | 1.8239 | 1.8202 |
# | 2.20 | 0.219 | 0.234 | 0.210 | 0.227 | 1.8154 | 1.8151 |
# | 2.268 | 0.304 | 0.305 | 0.287 | 0.307 | 1.8103 | 1.8104 |
# | 2.35 | 0.401 | 0.390 | 0.380 | 0.400 | 1.8053 | 1.8062 |
# | 2.45 | 0.516 | 0.494 | 0.493 | 0.515 | 1.8015 | 1.8019 |
# | 2.55 | 0.636 | 0.598 | 0.611 | 0.632 | 1.7967 | 1.7974 |
# | 2.65 | 0.753 | 0.702 | 0.736 | 0.758 | 1.7920 | 1.7916 |
# | 2.70 | 0.835 | 0.754 | 0.808 | 0.832 | 1.7856 | 1.7868 |
#
# - **Eq. 12** has an error that changes with the total: the model lies 0.03 below it at 2.15,
#   on it at 2.268, and 0.08 above it at 2.70. In Eq. 12 `b` is one constant, and here it
#   falls from 1.824 to 1.786.
# - **The arc explains that trend.** It predicts the shift of `b` to 0.0012 from 2.20 on
#   (0.004 at 2.15). Its φ is still too low, by 0.001 to 0.026.
# - **The width.** From 2.268 on, the width accounts for most of the rest, and φ is within
#   0.005. At 2.20 it only changes the sign of the error, and at 2.15 the arc alone is
#   closer.
#
# On a grid of 0.125 μm φ changes by up to 0.008 and `b` by up to 0.0012 (2.15 to 2.70). So
# agreement below about 0.01 in φ, or 0.001 in `b`, is not meaningful.
#
# Both corrections are of first order in the front width over the cell radius, so the arc
# alone is incomplete.
#
# We knew the results of a standalone solver of the same equations before we wrote these
# predictions, and we added the width because the arc left an offset. So this is an
# explanation without a fitted value, and not a blind test. The tolerances of our tests
# were also set after those results.
#
# ### Where no front survives
#
# Eq. 12 allows a front for totals from 1.975 to 2.937. In this disc fronts survive from
# 2.15 to 2.70 from both starts, and are lost at 2.10 and 2.75. At 2.12 the result depends
# on the start: one front stays at φ = 0.108, and the other dies out. The arc has no
# solution above 2.735, which agrees with the upper limit. It still has one at 2.10, where
# the runs have none: the active region is then smaller than the front is wide.
#
# ### Does the lattice hold the front?
#
# A front on a coarse lattice can stop because of the lattice. That would look like wave
# pinning. To test it we hold `b` at 1.82, just above $b_c$. A real front must then cross
# the cell:
#
# | `D_a` (μm²/s) | Spacing (μm) | Sites across the front | φ after 300 s | after 2400 s |
# |--:|--:|--:|--:|--:|
# | 0.1 | 0.25 | 10 | 1 | 1 |
# | 0.1 | 0.5 | 5 | 1 | 1 |
# | 0.01 | 0.25 | 3.2 | 0.600 | 1 |
# | 0.01 | 0.5 | 1.6 | 0.347 | 0.347 |
#
# The last row is the positive control: there the lattice does hold the front. The runs of
# this page use the first row. At a spacing of 0.5 μm φ differs by up to 0.018 from the
# values in the table of the scan, and half the time step changes no digit of it.
#
# This test has a limit. It excludes only a lattice that holds a front against more than
# 0.018 in `b`, the distance from 1.82 to $b_c$, which is about 0.019 in φ. The scan is
# stronger evidence. At the totals 2.35 and 2.45 the final φ lies between those of the two
# starts, 0.36 and 0.61, so the fronts come from opposite sides. They reach the same `b`
# within $10^{-7}$.
#
# ### The printed diffusivity and Fig. 2
#
# The paper prints $D_a = 0.1$ μm²/s, and this is the default. We digitized the curves of
# its Fig. 2 and solved Eq. 5 for them. The front in Fig. 2a is about three times as steep
# as this value gives, and `D_a = 0.01` fits the figure. The levels of $a$ agree. This is
# what we find from digitized curves. We do not know what the authors' code used, and a
# different length of the cell would have the same effect.
#
# `MoriWavePinning(; D_a = 0.01)` runs that case. The front is then 0.79 μm wide and closer
# to the sharp limit: φ differs from Eq. 12 by at most 0.032, from 2.20 to 2.80. At 2.15 the
# front that starts at −1 μm is lost, and the other one stays. The front has only 3.2 sites
# here. At a total of 2.45 the two starts end 0.002 apart, which we attribute to the
# lattice.
#
# ## A cell that moves
#
# The same model runs in a cell that moves by copies. A site that the cell gains takes the
# value of `active` from the source site of the copy, and a site that it loses gives its
# share back to the pool:

seconds = 600
walk = pin(polarity, seconds; every = 10, moving = true)
sites = [count(==(1), ownership(u)) for u in walk.u]
φ = [fraction(a, ownership(u)) for (a, u) in zip(walk[:active], walk.u)]
total = [sum(a) + n * b[1] for (a, n, b) in zip(walk[:active], sites, walk[:inactive])]

fig = Figure(size = (840, 300))
for (j, k) in enumerate((1, length(walk.t)))
    ax = Axis(fig[1, j]; title = "$(round(Int, 5walk.t[k])) s", aspect = DataAspect())
    hidedecorations!(ax)
    heatmap!(ax, inside(walk, k); colorrange = (0, 1.6))
end
ax = Axis(
    fig[1, 3]; xlabel = "time (s)", ylabel = "active fraction φ",
    limits = (nothing, (0, 1))
)
lines!(ax, 5 .* walk.t, φ; color = :black, label = "model")
## the total per site changes with the volume of the cell
lines!(
    ax, 5 .* walk.t, [mori_front(total[1] / n).sharp for n in sites]; color = :orangered,
    label = "Eq. 12"
)
axislegend(ax)
fig

# The active region keeps its size while the edge of the cell moves. Its direction can
# drift: in this run it turns by about 50° in 600 s, the largest turn of the 12 seeds
# (median 7°). No rule of the model sets the direction. We did not test whether the lattice
# does.
#
# The total of both forms is constant to rounding, because `inactive` is defined from it.
# Three sets of 12 runs, with the same seeds and so the same copies, each run averaged from
# 330 to 600 s (mean ± standard deviation between runs):
#
# | Run | φ, front from 1 μm (n = 6) | φ, from −1 μm (n = 6) | `b` (n = 12) |
# |:--|--:|--:|--:|
# | shared pool | 0.298 ± 0.009 | 0.304 ± 0.006 | 1.8102 ± 0.0034 |
# | control: `b` held at 2 | 1 | 1 | 2 |
# | control: `D_a = 0` | 0.370 ± 0.016 | 0.605 ± 0.041 | 1.773 ± 0.008 |
#
# With the shared pool both starts give the φ of the fixed disc, 0.304, within one standard
# deviation. Without diffusion the front does not find that place, and the two starts stay
# apart.
#
# ## Limits of the comparison
#
# - This page tests the paper's argument in a new geometry. It does not reproduce a figure
#   of the paper: the runs start from a step and not from a stimulus, in a disc and not on a
#   segment.
# - The inactive form is uniform, the paper's limit of fast diffusion. We did not run the
#   model with the printed `D_b = 10` μm²/s.
# - The copies are not from the paper. In the model the active form does not push the edge,
#   so the cell has a front but does not migrate.
# - Copies also mix the active form near the edge. From about 50 accepted copies per MCS we
#   estimate the added diffusivity at 5 % of `D_a`. We did not measure it. It is inversely
#   proportional to `duration`, so an MCS of 1 s would mix five times as much.
#
# The script `figure3.jl` in `lib/PottsModels/reproductions/data/S2/scripts` makes the
# numbers of this page, and `figure3-2026-12-30` beside it holds every run.
#
# ## Reference
#
# Docstrings, in the REPL: `?MoriWavePinning`, `?mori_dims`, `?mori_state`, `?mori_front`.
