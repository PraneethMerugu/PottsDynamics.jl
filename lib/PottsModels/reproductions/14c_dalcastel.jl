# # [Chemotaxis of a crawling cell (Dal-Castel et al. 2025)](@id model-dal-castel)
#
# A crawling cell pushes out a thin sheet of actin, the lamellipodium, and follows it. Put
# the cell in a chemical gradient and it drifts up the gradient. Does the gradient pull the
# cell, or does it only steer it? Dal-Castel and coworkers built a 3D cell whose only sense
# of the chemical is where it makes new lamellipodium: on the side with more of it. In
# their simulations the cell crawls equally fast along its own axis with and without a
# gradient. The gradient turns that axis, and the result is chemotaxis.
#
# > **Paper reproduction, provisional** · P.C. Dal-Castel, G.L. Thomas, G.C. Perrone, R.M.C.
# > de Almeida, "CompuCell3D model of cell migration reproduces chemotaxis", *Physica A*
# > **666**, 130524 (2025),
# > doi:[10.1016/j.physa.2025.130524](https://doi.org/10.1016/j.physa.2025.130524) · shipped
# > as [`DalCastelChemotaxis`](@ref) · checked with a pilot of 1/50 of the paper's run
# > length: the cells crawl within 20 % of the paper's speeds and climb the gradient, but
# > the pilot is too short to show the climb in half of the parameter sets, one efficiency
# > is above the paper's, and the short-time recoil of the nucleus is not confirmed. Our GPU
# > solver makes the cells about 10 % too slow. The rule for new lamellipodium is our
# > reading of the paper ([audit](@ref audit-dal-castel))
#
# ## A cell in a gradient at paper scale
#
# ```@raw html
# <figure><video src="gradient.mp4" controls autoplay loop muted playsinline width="480"></video>
# <figcaption>One cell seen from below, on the paper's lattice size. The concentration rises to the right. The lamellipodium (orange) leads, and the nucleus (dark blue) follows.</figcaption></figure>
# ```
#
# This page records the video when it is built: 3000 Monte Carlo steps (MCS) of one cell.
# The paper's runs have 10⁶ MCS. We have not made runs of that length, so there is no video
# of one.
#
# ## Run this in 10 seconds
#
# One cell runs for 500 MCS. `remake` then switches off the push of F-actin (`λ_F = 0`).
# With the push, the lamellipodium spreads out in front of the cell and the nucleus trails.
# Without it, the cell stays round. A run this short does not show the response to the
# gradient: that needs many cells and the longer runs below. The two solves take about
# 10 s after compilation on one thread of an AMD Ryzen AI MAX+ 395 (`SequentialCPM`).

using PottsDynamics, PottsModels, CairoMakie

R, φ_l = 10, 0.05                  # radius in sites, lamellipodium share of the volume
@named cell = DalCastelChemotaxis(; lattice = dalcastel_dims(R, φ_l))
start = [
    dalcastel_state(R, φ_l, cell); :R => 10.0; :φ_l => φ_l; :λ_F => 175.0; :μ => 1.0e6
]
prob = PottsProblem(cell, start, (0, 500); seed = 1)
sol = solve(prob, SequentialCPM(); save_everystep = false)
off = solve(remake(prob; p = [:λ_F => 0.0]), SequentialCPM(); save_everystep = false)

## the cell seen from below: 1 medium, 2 cytoplasm, 3 lamellipodium, 4 nucleus (its outline,
## drawn over the cytoplasm)
function from_below(u)
    σ = Array(ownership(u))[:, :, 2:end]
    shade = Dict(0 => 1, 1 => 2, 2 => 4, 3 => 3)
    base = [get(shade, σ[i, j, 1], 1) for i in axes(σ, 1), j in axes(σ, 2)]
    nucleus = [any(==(2), view(σ, i, j, :)) for i in axes(σ, 1), j in axes(σ, 2)]
    return [n && b != 3 ? 4 : b for (b, n) in zip(base, nucleus)]
end
const SHADES = cgrad([:white, :lightskyblue, :darkorange, :navy], 4; categorical = true)
fig_demo = Figure(size = (720, 340))
for (j, (s, title)) in enumerate(((sol, "F-actin pushes"), (off, "no push (λ_F = 0)")))
    ax = Axis(fig_demo[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    heatmap!(ax, from_below(s.u[end]); colormap = SHADES, colorrange = (0.5, 4.5))
end
fig_demo

# Blue is the cytoplasm on the substrate, orange the lamellipodium, and dark blue the
# outline of the nucleus above.
#
# ## The model at a glance
#
# The cell is the one of [`FortunaMigration`](@ref): three compartments with contact
# energies over 32 neighbors and a volume constraint each, on a frozen substrate. Three
# parts are new: F-actin without a diffusion equation, the sense of the chemical ``Q``, and
# a memory.
#
# ```math
# H = \sum_{\langle i,j \rangle} J(\tau_i, \tau_j)\,(1 - \delta_{\sigma_i \sigma_j})
#   + \lambda \sum_\sigma (V_\sigma - V_\sigma^\text{target})^2 ,
# \qquad
# \Delta H_F = \lambda_F \big(F(\text{target}) - F(\text{source})\big) ,
# ```
# ```math
# P = \rho \left[ \tanh\!\left( \mu\, \frac{Q - \langle Q \rangle}{\sigma_Q} \right) + 1 \right]
#   \quad \text{while } \phi_f < \langle \phi_f \rangle_{100\ \text{MCS}} .
# ```
#
# | Biological mechanism | Paper | Statement in the model |
# |:---|:---|:---|
# | Cytoplasm, nucleus and lamellipodium keep their volumes | supplement § I; Fortuna et al. Eq. (5) | `cells(cytoplasm, lamellipodium, nucleus) => λ * (volume - V_target)^2` |
# | Adhesion between the compartments, the substrate and the medium | supplement § I; Fortuna et al. Table 1 | `contacts => J[kind, neighbor_kind]` |
# | F-actin sits where the lamellipodium touches the substrate | p. 3 | `F ~ ifelse(on_base & (kind == lamellipodium), 1.0, 0.0)` |
# | F-actin pushes the lamellipodium into the medium | Eq. (1) | `@drive copy => … λ_F * (F[target] - F[source])` |
# | New lamellipodium forms where the chemical is more concentrated | Eq. (2) | `@convert_sites nucleation clusters(cytoplasm)` |
# | The cell remembers its lamellipodium's share over 100 MCS | Eq. (2) | `φ_mean ~ ifelse(mcs < 100, φ_l, window_mean(φ, 100))` |
# | A cell without a lamellipodium has stopped | authors' code | `@terminate when = …` |
#
# `μ = 0` is a cell in no gradient: every site of the base has the same chance ``\rho``.
# The paper's gradient runs have `μ = 10⁶`, and then only sites above the mean concentration
# convert. The chemical adds no term to the energy.
#
# This is the complete model, with the defaults of [`DalCastelChemotaxis`](@ref):

@potts_model ChemotacticCell begin
    @structural_parameters begin
        lattice = (59, 59, 21)                     # R = 10, φ_l = 0.05
    end
    @kinds medium substrate[frozen] lid[frozen] cytoplasm lamellipodium nucleus
    @parameters begin
        R = 10.0                                   # cell radius (sites)
        φ_n = 0.15                                 # nucleus volume fraction
        φ_l = 0.05                                 # lamellipodium volume fraction
        T = 100.0                                  # temperature
        λ = 10.0                                   # volume constraint, every compartment
        λ_F = 150.0                                # protrusion (Eq 1)
        μ = 0.0                                    # response to the gradient (Eq 2)
        ρ = 0.5                                    # nucleation probability at the mean of Q
        ## Table 1 of Fortuna et al. (2020)
        J[kind, kind] = 0.0                        # every pair not listed
        J[medium, substrate] = 20
        J[medium, cytoplasm] = 20
        J[medium, lamellipodium] = 40 / 3
        J[medium, nucleus] = 100
        J[substrate, cytoplasm] = 20
        J[substrate, lamellipodium] = 20 / 3
        J[substrate, nucleus] = 100
        J[cytoplasm, lamellipodium] = 10           # the authors' code (Table 1 has 20)
        J[cytoplasm, nucleus] = 20
        J[lamellipodium, nucleus] = 40
        ## the lid row, from the authors' code
        J[medium, lid] = -20
        J[lid, cytoplasm] = 20
        J[lid, lamellipodium] = 40 / 3
        J[lid, nucleus] = 100
    end
    @variables begin
        V_target(cell) = ifelse(
            kind == nucleus, φ_n,
            ifelse(
                kind == lamellipodium, φ_l,
                ifelse(kind == cytoplasm, 1 - φ_n - φ_l, 0.0)
            )
        ) * (4 / 3 * 3.141592653589793 * R^3)
        F(site) = 0.0                              # F-actin
        φ(cell) = 0.0                              # the lamellipodium's share of the volume
        φ_mean(cell) = φ_l                         # its mean over the last 100 MCS
        Q_mean(cell) = 0.0                         # mean and SD of Q over the base
        Q_sd(cell) = 0.0
        share(cell) = 1.0                          # missing sites over ΣP
        lam_births(model) = 0.0                    # re-creations of the lamellipodium
    end
    @lattice Lattice(
        lattice; boundary = (Periodic(), Periodic(), Closed()),
        neighborhood = NeighborOrder(4)
    )
    @neighborhoods proposal = VonNeumann(1)

    ## the base: the cell's sites on the substrate
    on_base = position[3] == 2
    sensing = on_base & ((kind == cytoplasm) | (kind == lamellipodium))
    ## the chemical at a site, from the centroid of the site's cytoplasm
    Q = minimum_image(position[1] - centroid(sibling(owner, cytoplasm), 1), 1)
    V_cell = volume + volume[sibling(lamellipodium)] + volume[sibling(nucleus)]
    over_sensing(x) = integral(sensing * x; over = cluster) /
        integral(sensing; over = cluster)
    @after_mcs begin
        F ~ ifelse(on_base & (kind == lamellipodium), 1.0, 0.0)
        φ ~ ifelse(kind == cytoplasm, volume[sibling(lamellipodium)] / V_cell, 0.0)
        φ_mean ~ ifelse(mcs < 100, φ_l, window_mean(φ, 100))
        Q_mean ~ ifelse(kind == cytoplasm, over_sensing(Q), 0.0)
        Q_sd ~ ifelse(kind == cytoplasm, sqrt(over_sensing(Q^2) - Q_mean^2), 0.0)
    end
    ## Eq 2 without the switch
    directed = ρ * (tanh(μ * (Q - Q_mean[owner]) / Q_sd[owner]) + 1)
    ## the sites missing from the mean, over the expected number of conversions
    @after_mcs share ~ ifelse(
        kind == cytoplasm,
        min(1.0, ceil(max(0.0, φ_mean - φ) * V_cell) / integral(on_base * directed)), 1.0
    )
    @energy begin
        cells(cytoplasm, lamellipodium, nucleus) => λ * (volume - V_target)^2
        contacts => J[kind, neighbor_kind]
    end
    ## Eq 1, when the lamellipodium extends into the medium or retracts from it
    @drive copy => ifelse(
        ((kind[new] == lamellipodium) & (old == 0)) |
            ((kind[old] == lamellipodium) & (new == 0)),
        λ_F * (F[target] - F[source]), 0.0
    )
    ## Eq 2; p is NaN, which converts nothing, when all base sites share one x
    @convert_sites nucleation clusters(cytoplasm) begin
        to = sibling(lamellipodium)
        at = on_base
        p = ifelse(φ[owner] < φ_mean[owner], share[owner] * directed, 0.0)
        lam_births += created
    end
    @terminate when = (lam_births > 0) | (count(true for c in cells(lamellipodium)) == 0)
    @observed begin
        nx(cell) ~ centroid(sibling(nucleus), 1)
        ny(cell) ~ centroid(sibling(nucleus), 2)
        Πx(cell) ~ volume * minimum_image(centroid(1) - centroid(sibling(nucleus), 1), 1) /
            (volume + volume[sibling(nucleus)])
        Πy(cell) ~ volume * minimum_image(centroid(2) - centroid(sibling(nucleus), 2), 2) /
            (volume + volume[sibling(nucleus)])
        lam_cyto(cell) ~ integral(
            (kind == lamellipodium) *
                (count(true for n in VonNeumann(1)(site) if kind[n] == cytoplasm) > 0);
            over = cluster
        )
    end
    @sweep Metropolis(; temperature = T)
end
nothing #hide

# The model follows the text of the paper where the paper and the released code differ, with
# one exception, the memory switch. Read literally, Eq. (2) tests the switch once per MCS.
# Half of the base then converts at once, and the cell crawls *down* the gradient. The
# default makes only as many sites as are missing from the mean, as the released code does.
# The [audit](@ref audit-dal-castel) has the comparison.
#
# ## Visual validation against the paper
#
# Color is our pilot: 12 cells per point, 2 × 10⁴ MCS each. Black markers are the values of
# the paper's supplement, from 10 cells of 10⁶ MCS. This page reads the committed results and
# does not rerun them. Error bars are standard errors over cells; the paper gives none for
# these values.
#
# ```@raw html
# <details><summary>Code: load the record and draw the figures</summary>
# ```

using Markdown
using TOML: TOML

rec_dir = joinpath(pkgdir(PottsModels), "reproductions", "data", "14c", "pilot-2026-12-29")
function rec_rows(file)
    l = split.(readlines(joinpath(rec_dir, file)), '\t')
    return [Dict(zip(l[1], r)) for r in l[2:end]]
end
num(r, key) = parse(Float64, r[key])
sets, headings = rec_rows("sets.tsv"), rec_rows("headings.tsv")
paths, crr, verdicts = rec_rows("paths.tsv"), rec_rows("crr.tsv"), rec_rows("verdicts.tsv")
provenance = TOML.parsefile(joinpath(rec_dir, "provenance.toml"))
of(rows, φ, λ, μ) = filter(
    r -> num(r, "phi") == φ && num(r, "lambda") == λ && num(r, "mu") == μ, rows
)
const PHIS, LAMBDAS = (0.05, 0.1, 0.2), (125, 150, 175)
colors = Makie.wong_colors()
## Tables S1 (no gradient) and S2 (gradient) of the supplement: V_d in 10⁻⁴ R/MCS, and ε
paper_vd = Dict(
    0.0 => Dict(
        0.05 => [5.32, 7.31, 7.37], 0.1 => [3.81, 8.06, 9.65], 0.2 => [NaN, 4.86, 8.64]
    ),
    1.0e6 => Dict(
        0.05 => [5.75, 7.61, 7.47], 0.1 => [4.49, 7.83, 9.72], 0.2 => [NaN, 5.14, 9.13]
    )
)
paper_eps = Dict(
    0.05 => [0.57, 0.416, 0.267], 0.1 => [0.339, 0.274, 0.174], 0.2 => [NaN, 0.191, 0.134]
)
conditions = ((0.0, "no gradient", colors[1]), (1.0e6, "gradient", colors[2]))

share_name(φ) = "lamellipodium $(round(Int, 100φ)) %"

fig_paths = Figure(size = (820, 330))
for (j, (μ, name, _)) in enumerate(conditions)
    ax = Axis(
        fig_paths[1, j]; title = name, xlabel = "x / R (gradient)", ylabel = "y / R",
        aspect = DataAspect()
    )
    rows = of(paths, 0.05, 125, μ)
    for k in unique(r["rep"] for r in rows)
        p = [Point2f(num(r, "x"), num(r, "y")) for r in rows if r["rep"] == k]
        lines!(ax, p; color = colors[mod1(parse(Int, k), 7)])
        scatter!(ax, p[end]; color = colors[mod1(parse(Int, k), 7)], markersize = 7)
    end
    scatter!(ax, Point2f(0, 0); color = :black, marker = :cross, markersize = 12)
end
linkaxes!(contents(fig_paths.layout)...)

fig_heading = Figure(size = (820, 620))
for (i, φ) in enumerate(PHIS), (j, λ) in enumerate(LAMBDAS)
    ax = Axis(
        fig_heading[i, j]; title = "lamellipodium $(round(Int, 100φ)) %, push $λ",
        xticks = ([-π, 0, π], ["−π", "0", "π"]),
        xlabel = i == 3 ? "polarization angle θ" : "", ylabel = j == 1 ? "density" : ""
    )
    for (μ, name, color) in conditions
        rows = of(headings, φ, λ, μ)
        stairs!(
            ax, num.(rows, "theta"), num.(rows, "density"); step = :center, color,
            linewidth = 2, label = name
        )
    end
    hlines!(ax, 1 / 2π; color = :gray, linestyle = :dash)
    xlims!(ax, -3.3, 3.3)
    ylims!(ax, 0, 0.75)
end
Legend(fig_heading[4, 1:3], contents(fig_heading[1, 1])[1]; orientation = :horizontal)

fig_speed = Figure(size = (820, 330))
for (j, φ) in enumerate(PHIS)
    ax = Axis(
        fig_speed[1, j]; title = share_name(φ), xticks = collect(LAMBDAS),
        xlabel = "F-actin push λ_F", ylabel = j == 1 ? "drift speed (10⁻⁴ R/MCS)" : ""
    )
    for (k, (μ, name, color)) in enumerate(conditions)
        x = collect(LAMBDAS) .+ (2k - 3) * 2
        rows = [only(of(sets, φ, λ, μ)) for λ in LAMBDAS]
        v, e = 1.0e4 .* num.(rows, "V_d"), 1.0e4 .* num.(rows, "V_d_se")
        errorbars!(ax, x, v, e; color, whiskerwidth = 6)
        scatter!(ax, x, v; color, markersize = 10, label = "ours, $name")
        scatter!(
            ax, x, paper_vd[μ][φ]; color = :black, marker = (:utriangle, :diamond)[k],
            markersize = 9, label = "paper, $name"
        )
    end
    ylims!(ax, 0, 11)
end
Legend(fig_speed[2, 1:3], contents(fig_speed[1, 1])[1]; orientation = :horizontal)

fig_eps = Figure(size = (820, 330))
for (j, φ) in enumerate(PHIS)
    ax = Axis(
        fig_eps[1, j]; title = share_name(φ), xticks = collect(LAMBDAS),
        xlabel = "F-actin push λ_F", ylabel = j == 1 ? "chemotactic efficiency" : ""
    )
    ks = φ == 0.2 ? (2:3) : (1:3)                 # the paper fits no value at 20 %, 125
    rows = [only(of(sets, φ, LAMBDAS[k], 1.0e6)) for k in ks]
    x = [LAMBDAS[k] for k in ks]
    ε, ε_se = num.(rows, "eps"), num.(rows, "eps_se")
    errorbars!(ax, x, ε, ε_se; color = colors[2], whiskerwidth = 6)
    scatter!(ax, x, ε; color = colors[2], markersize = 10, label = "ours")
    scatter!(
        ax, collect(LAMBDAS), paper_eps[φ]; color = :black, marker = :diamond, markersize = 9,
        label = "paper"
    )
    hlines!(ax, 0; color = :gray, linestyle = :dash)
    ylims!(ax, -0.4, 1)
    xlims!(ax, 115, 185)
end
Legend(fig_eps[2, 1:3], contents(fig_eps[1, 1])[1]; orientation = :horizontal)

fig_crr = Figure(size = (620, 330))
ax_crr = Axis(
    fig_crr[1, 1]; xscale = log10, xlabel = "delay (MCS)", ylabel = "C_rr (10⁻⁹ R⁴)",
    title = "no gradient, lamellipodium 10 %, push 125"
)
for (key, name, color) in
    (("parallel", "along the axis", colors[3]), ("perpendicular", "across it", colors[4]))
    x, y, e = num.(crr, "lag"), 1.0e9 .* num.(crr, key), 1.0e9 .* num.(crr, key * "_se")
    band!(ax_crr, x, y .- e, y .+ e; color = (color, 0.25))
    lines!(ax_crr, x, y; color, label = name)
end
hlines!(ax_crr, 0; color = :gray, linestyle = :dash)
axislegend(ax_crr; position = :rb, framevisible = false)

tally(result) = count(r -> r["result"] == result, verdicts)
group(prefix) = filter(r -> startswith(r["id"], prefix), verdicts)
function passed(prefix)
    n = count(r -> r["result"] == "pass", group(prefix))
    return "$n of $(length(group(prefix)))"
end
nothing #hide
# ```@raw html
# </details>
# ```
#
# ### Cells drift up the gradient
#
# The path of the nucleus of 12 cells from a common start, for a lamellipodium share of 5 %
# and a push of 125. The concentration rises to the right.

fig_paths #hide

# ### The gradient turns the cell
#
# The angle of the cell's axis against the gradient (the paper's Fig. 5). Without a gradient
# every direction is as likely, which is the dashed line. With one, the axis points up the
# gradient, most clearly in the slow cells with a small lamellipodium.

fig_heading #hide

# ### The gradient hardly changes the speed
#
# The speed along the cell's own axis, with and without the gradient (Fig. 4 and Tables S1
# and S2). It grows with the push of F-actin. The cells at 5 % and 10 % ran with another
# solver than those at 20 %, and they are slower than the paper's
# ([the solver](@ref solver-dal-castel)).

fig_speed #hide

# ### Chemotactic efficiency
#
# The speed up the gradient over the speed along the axis (Fig. 8 and Table S2). It is 1 for
# a cell that always points up the gradient, and 0 for one that ignores it. Faster cells turn
# less often and follow the gradient less well.

fig_eps #hide

# ### The jitter of the nucleus
#
# The autocorrelation of the displacements along and across the axis over one MCS (Fig. 10).
# In the paper both turn negative at short delays, because each step partly undoes the one
# before, and the one along the axis stays positive at long delays, which is the steady
# crawl. Ours has the same shape, but is too noisy to confirm it: this sample has about 1 %
# of the paper's length, and its error (the band) is as large as the paper's long-delay
# value, about 4 × 10⁻⁹ R⁴.

fig_crr #hide

# ### Does it match?

let s(φ, λ, μ) = only(of(sets, φ, λ, μ)), #hide
        pm(x, e) = "$(round(x; digits = 2)) ± $(round(e; digits = 2))", #hide
        slow = s(0.05, 125, 1.0e6), mid = s(0.05, 150, 1.0e6) #hide

    ratio_of(which) = [ #hide
        1.0e4 * num(s(φ, λ, μ), "V_d") / paper_vd[μ][φ][j] #hide
            for (μ, _, _) in conditions for φ in PHIS if which(φ) #hide
            for (j, λ) in enumerate(LAMBDAS) if !isnan(paper_vd[μ][φ][j]) #hide
    ] #hide
    ratio = ratio_of(φ -> true) #hide
    mean(v) = sum(v) / length(v) #hide
    two(x) = string(round(x; digits = 2)) #hide
    pairs = [ #hide
        (num(a, "V_d"), num(a, "V_d_se"), num(b, "V_d"), num(b, "V_d_se")) #hide
            for φ in PHIS for λ in LAMBDAS if (φ, λ) != (0.2, 125) #hide
            for (a, b) in ((s(φ, λ, 0.0), s(φ, λ, 1.0e6)),) #hide
    ] #hide
    gains = [(b / a, b / a * hypot(ea / a, eb / b)) for (a, ea, b, eb) in pairs] #hide
    w = [1 / e^2 for (_, e) in gains] #hide
    pooled, pooled_se = sum(w .* first.(gains)) / sum(w), 1 / sqrt(sum(w)) #hide
    three(x) = string(round(x; digits = 3)) #hide
    q(k) = "$(three(gains[k][1])) ± $(three(gains[k][2]))" #hide
    Markdown.parse( #hide
        "**The pilot agrees with the paper on the main result.** $(tally("pass")) of " * #hide
            "$(length(verdicts)) checks pass, $(tally("fail")) fail and " * #hide
            "$(tally("unresolved")) are unresolved, because the runs are too few and too " * #hide
            "short to tell.\n\n" * #hide
            "- **The gradient steers the cell and speeds it up by at most " * #hide
            "about 10 %.** " * #hide
            "The drift speeds with and without it agree within our band for " * #hide
            "$(passed("C2")) pairs. Their ratio is $(q(1)) and $(q(2)) " * #hide
            "at a share of 5 % " * #hide
            "and a push of 125 and 150. Over all pairs it is $(three(pooled)) ± " * #hide
            "$(three(pooled_se)) (inverse-variance mean), a small but clear " * #hide
            "excess. The " * #hide
            "paper's tables have $(three(5.75 / 5.32)) and " * #hide
            "$(three(7.61 / 7.31)) for the " * #hide
            "same two pairs.\n" * #hide
            "- **The drift speeds match.** $(passed("C5/")) with a gradient and " * #hide
            "$(passed("C6/")) without are within 25 % of the paper. Ours are " * #hide
            "$(round(minimum(ratio); digits = 2)) to $(round(maximum(ratio); digits = 2)) " * #hide
            "times the paper's. All 12 sets of the GPU solver are below the " * #hide
            "paper, on " * #hide
            "average $(two(mean(ratio_of(φ -> φ < 0.15)))) times its speed; " * #hide
            "the 4 of the " * #hide
            "sequential solver average $(two(mean(ratio_of(φ -> φ > 0.15)))).\n" * #hide
            "- **Cells turn up the gradient.** The mean axis is up the gradient in " * #hide
            "$(count(r -> num(r, "value") > 0, group("C1/peak"))) of 8 sets. In " * #hide
            "$(count(r -> r["result"] == "pass", group("C1/peak"))) sets the excess is above " * #hide
            "3 standard errors. The other $(count(r -> r["result"] == "fail", group("C1/peak"))) " * #hide
            "count as failures. These cells turn slowly, so 12 short runs scatter widely.\n" * #hide
            "- **The efficiency** is $(pm(num(slow, "eps"), num(slow, "eps_se"))) for the " * #hide
            "slowest cells at 5 % (paper 0.57). At 5 % and a push of 150 it is " * #hide
            "$(pm(num(mid, "eps"), num(mid, "eps_se"))), above the paper's 0.42.\n" * #hide
            "- **The recoil of the nucleus** is not confirmed: the autocorrelation has the " * #hide
            "paper's shape, but none of its three checks reaches 3 standard errors.\n" * #hide
            "- **Not tested:** the paper's run length of 10⁶ MCS, its persistence times and " * #hide
            "its mean-square displacement fits." #hide
    ) #hide
end #hide

# The [audit](@ref audit-dal-castel) gives every check and the suspected causes.
#
# ## Explore and measure
#
# The observables `nx` and `ny` are the centroid of the nucleus, and `Πx` and `Πy` the
# polarization: the vector from the nucleus to the center of mass of cytoplasm and nucleus
# together (Eq. 5). `PottsModels.Analysis` has the paper's measures. This block follows one
# cell for 3000 MCS and records the video at the top of the page:

using PottsModels.Analysis: heading_histogram, unwrap_track, velocity_components

long_prob = remake(prob; tspan = (0, 3000), p = [:λ_F => 125.0])
long = solve(long_prob, SequentialCPM(); saveat = 0:20:3000)
value(name, u) = observe(prob, name, u)[1]
L = dalcastel_dims(R, φ_l)[1]
track = unwrap_track([(value(:nx, u), value(:ny, u)) for u in long.u], (L, L), true)
Π = [(value(:Πx, u), value(:Πy, u)) for u in long.u]
late = long.t .> 1000                      # the paper names no warm-up; we use 1000 MCS
(;
    drift_speed = velocity_components(Π[late], track[late], 1; dt = 20).parallel / R,
    bias = heading_histogram(Π[late]).bias,
)

# These are the numbers of one short run of one cell, so they scatter widely about the
# values in the figures above.

mkpath("14c_dalcastel") #hide
frame = Observable(1)
fig_video = Figure(size = (480, 480))
ax_video = Axis(fig_video[1, 1]; aspect = DataAspect(), title = "higher concentration →")
hidedecorations!(ax_video)
heatmap!(
    ax_video, @lift(from_below(long.u[$frame])); colormap = SHADES, colorrange = (0.5, 4.5)
)
record(
    i -> frame[] = i, fig_video, "14c_dalcastel/gradient.mp4", eachindex(long.t); framerate = 15
)
nothing #hide

# Three changes to try:
#
# - `remake(prob; p = [:μ => 0.0])` removes the gradient. The cell crawls about as fast, in
#   any direction.
# - `DalCastelChemotaxis(; name = :cell, gate = :per_mcs)` reads Eq. (2) literally, and the
#   cell crawls down the gradient.
# - `dalcastel_dims(R, φ_l)` and `dalcastel_state(R, φ_l, cell)` give another radius or
#   lamellipodium share. Pass `:R` and `:φ_l` too, as in the block above.
#
# ```@docs
# DalCastelChemotaxis
# dalcastel_dims
# dalcastel_state
# ```
#
# ## [Verification, provenance and parameter audit](@id audit-dal-castel)
#
# ```@raw html
# <details><summary>Deviations table, every verdict, protocol, parameter sources, seeds and provenance (click to open)</summary>
# ```
#
# ### The record
#
# The record `reproductions/data/14c/pilot-2026-12-29/` holds the pilot: 18 sets of 12 cells
# with 2 × 10⁴ MCS, and one set of 16 cells with 6000 MCS, sampled every MCS, for the
# displacement autocorrelation. **It is a pilot, 1/50 of the paper's run length, and not the
# full comparison.** Its verdicts are those of the pilot. The runner for the paper's length
# is `reproductions/data/14c/scripts/run.jl --tier full` (10 cells of 10⁶ MCS for each set).

let rows = provenance["batch"] #hide
    Markdown.parse( #hide
        "The protocol and its bands were committed before the first run, in " * #hide
            "`$(first(rows)["commit"][1:9])`. Later commits change the runner and add " * #hide
            "the sideways control below, and no band. Julia $(first(rows)["julia"]).\n\n" * #hide
            "| Batch | Share | Runs | MCS per run | Commit | Solver | Device | Wall time |\n" * #hide
            "|---|---|---|---|---|---|---|---|\n" * #hide
            join( #hide
            ( #hide
                "| $(r["tier"]) | $(r["phi"]) | $(r["runs"]) | $(r["mcs"]) | " * #hide
                    "`$(r["commit"][1:9])` | " * #hide
                    "$(get(r, "solver", "CheckerboardCPM, Float32")) | " * #hide
                    "$(get(r, "gpu", get(r, "device", ""))) | " * #hide
                    "$(round(r["wall_s"] / 60; digits = 1)) min |" for r in rows #hide
            ), "\n" #hide
        ) * #hide
            "\n\n$(Int(sum(num.(sets, "ended_early")))) of $(18 * 12) pilot " * #hide
            "runs ended " * #hide
            "early because the cell lost its lamellipodium." #hide
    ) #hide
end #hide

# The first two batches ran on a GPU with the checkerboard solver. The GPU then stopped
# responding, so the other two ran on the CPU. We first ran those with the checkerboard too,
# and discarded them: on the CPU its cells drift sideways ("The solver" below). They were
# run again, with the same seeds, with the sequential solver, which the paper used. Other
# jobs shared the machine, so the wall times are not a benchmark.
#
# **The seeds of the GPU batches do not reproduce their runs bit for bit.** Work items on
# the GPU commit copies in an order that is not fixed. Two runs of the same seed differ
# within the first MCS or two, and only their statistics agree. The two CPU batches do
# repeat from their seeds. The file `provenance.toml` of the record has the SHA-256 of every
# table and of the `Manifest.toml` of the runs.
#
# | Name in the figures | Rows of the verdict table |
# |:---|:---|
# | polarization angle | C1 |
# | drift speed, with against without a gradient | C2 |
# | chemotactic efficiency | C3 |
# | drift speed against the paper | C5 (gradient), C6 (no gradient) |
# | displacement autocorrelation | C7 |
# | the cell that stays in place | C8 |
#
# ### Deviations
#
# The checks that do not pass come first, from the record:

let cause = Dict( #hide
        "C1/peak" => "too few and too short runs: these cells turn slowly, so the spread between cells is wide", #hide
        "C1/flat" => "too few and too short runs", #hide
        "C3" => "too few and too short runs; the paper gives no error for ε", #hide
        "C2" => "not known", "C5" => "not known", "C6" => "not known", #hide
        "C7" => "too short a run: 16 cells of 5000 MCS, against 10 cells of 10⁶ MCS", #hide
        "C8" => "not known", #hide
    ) #hide
    why(id) = cause[only(k for k in keys(cause) if startswith(id, k))] #hide
    three(x) = (v = parse(Float64, x); isnan(v) ? "—" : string(round(v; sigdigits = 3))) #hide
    word = Dict("fail" => "**FAIL**", "unresolved" => "unresolved") #hide
    Markdown.parse( #hide
        "| Item | Ours | Paper | Suspected cause | Author question |\n|---|---|---|---|---|\n" * #hide
            join( #hide
            ( #hide
                "| $(r["id"]) ($(word[r["result"]])) | $(three(r["value"])) ± " * #hide
                    "$(three(r["error"])), $(startswith(r["id"], "C7") ? 16 : 12) cells | $(three(r["paper"])) (rule: " * #hide
                    "$(r["band"])) | $(why(r["id"])) | not an author question |" #hide
                    for r in verdicts if r["result"] != "pass" #hide
            ), "\n" #hide
        ) #hide
    ) #hide
end #hide

# The choices and the differences from the paper and the released code:
#
# | Item | Ours | Paper | Suspected cause | Author question |
# |---|---|---|---|---|
# | Run length (**not reproduced yet**) | 2 × 10⁴ MCS, 12 cells; the runner has the full tier | 10⁶ MCS (p. 5), 10 cells (p. 6) | computing time: 18 sets of 10 cells take many hours | not an author question |
# | Persistence times, diffusion constants and the mean-square displacement fits (Tables S1, S2; Figs. 6, 7) (**not tested**) | — | Tables S1 and S2 | a pilot run is shorter than most of the times at which the terminal regime starts | not an author question |
# | When the memory switch closes | per site: each site of the base draws on its own, and the mean number of new sites is the number missing from the mean (`gate = :per_mcs` for the literal form) | Eq. (2) tests φ_f of the current MCS (p. 5); code: tests again after each new site (SS:162–172) | read literally, Eq. (2) converts half of the base at once and the cell crawls down the gradient, against the paper's result. Provisional | not asked (open question 1 below) |
# | J cytoplasm–lamellipodium | 10 | not printed; Fortuna et al. Table 1: 20; code: 10 (SC:120, 139) | with 20 the drift speed is about half of the paper's, and 16 cells show no clear response to the gradient (table below) | not asked (open question 3 below) |
# | The push on a retraction | acts on extension and retraction (`drive = :extension_only` for the other form) | supplement § I describes the extension; code: both, the default of CompuCell3D 4.2.3 (CP:40, 604–674; SC:147–149 sets no other) | the default of the code's chemotaxis plugin | not asked (on our open question list, README §5) |
# | Sign of Eq. (1) | the push favors extension | as printed, the term opposes extension for the positive λ_F of the paper; code: λ = −175 (SC:22) | a sign convention of CompuCell3D | not an author question |
# | Margin δ of the switch | none | none in the text; code: 0 (SC:47), its README suggests 0.01 | a parameter of the code only | not asked (open question 2 below) |
# | Equality in the switch | strict: φ_f below its mean | "falls below an average" (p. 5); code: ≤ (SS:162–172) | the paper's wording | not an author question |
# | Volume in φ_f | the current volumes of the three compartments | relative to the cell's volume (supplement § I); code: the cytoplasm's target volume (SS:107) | the paper's wording; the volumes stay near their targets | not an author question |
# | First 100 MCS of the memory | the mean is held at φ_l | not stated; code: the same (SS:41, 110–114) | — | not asked (on our open question list, README §5) |
# | Target volumes | φV, with V = 4πR³/3 | not stated; code: φ · 4.19 R³ + 0.5 (SC:14, 26–28) | rounding in the code, below 0.1 % of V | not an author question |
# | Tracked point | the nucleus; cytoplasm and nucleus together is column `V_d_cn` of the record | not stated | the convention of Fortuna et al. (2020) | not asked (open question 4 below) |
# | Terminal speed V_T | mean velocity up the gradient | square root of B in the fit of Eq. (12) | the same limit without a fit; pilot runs are too short to fit | not an author question |
# | Table S1, column S | not used | 0.81 to 0.95, against 0.003 to 0.10 in Table S2 | paper-internal: the two columns disagree for the same cells | not asked (open question 5 below) |
# | Caption of Fig. 8 | the set left out is 20 %, 125 | the caption names φ_f = 0.05, but the figure plots that set | paper-internal misprint; Fig. 6 and Table S2 leave out 0.20 | not asked (open question 6 below) |
# | Lattice size | 59, 67 and 80 sites square, 21 high | "we adjust the lattice to the cell" (p. 5) | the rule of the code (SC:32–33); the axes of Fig. 1c show the same 67 sites | not an author question |
# | Algorithm and precision (D-029) | shares of 5 % and 10 %: `CheckerboardCPM`, Float32; 20 % and the autocorrelation: `SequentialCPM`, Float64 | CompuCell3D, sequential, Float64 | speed of computation. See [the solver](@ref solver-dal-castel) | not an author question |
# | Drift speed of the GPU solver (**bias**) | about 7 to 15 % slower than `SequentialCPM` at 5 % and a push of 125; the 12 GPU sets average 0.91 of the paper's speeds, the 4 sequential sets 1.02 | Tables S1 and S2 | the checkerboard solver. The GPU ran 5 % and 10 % and the CPU 20 %, so the pilot cannot separate the solver from the share | not an author question |
#
# #### The memory switch, the adhesion and the retraction
#
# These three choices decide whether the cell follows the gradient. The authors' code has
# all three of our defaults. It tests the switch again after each new site (SS:162–172), so
# it converts only the sites that are missing from the mean. It sets J to 10 (SC:120, 139).
# It leaves the chemotaxis plugin at its default, and in CompuCell3D 4.2.3 that default
# applies the push when the lamellipodium gains a site and when it loses one (CP:604–674).
#
# We also compared the choices before the pilot, at a lamellipodium share of 5 % and a push
# of 125, in the gradient. The first six rows are 16 cells of 10⁴ MCS each on the GPU. The
# last two repeat the test of the switch with `SequentialCPM` in Float64, with 6 cells of
# 4000 MCS. ``v_x`` is the mean velocity up the gradient ± SE. The bias is the mean of
# ``\cos θ``. The paper has a drift speed of 5.75 and ``v_x = V_T = 3.28``. Speeds are in
# 10⁻⁴ R/MCS.

let dir = joinpath(dirname(rec_dir), "screens-2026-12-29") #hide
    rows = [ #hide
        (r..., "solver" => solver) for (file, solver) in #hide
            (("screen.tsv", "GPU"), ("sequential.tsv", "sequential")) #hide
            for r in rec_rows(joinpath(dir, file)) #hide
            if num(r, "lambda") == 125 && num(r, "mu") > 0 #hide
    ] #hide
    rows = [Dict(r) for r in rows] #hide
    m(v) = sum(v) / length(v) #hide
    se(v) = sqrt(sum(abs2, v .- m(v)) / (length(v) - 1) / length(v)) #hide
    two(x) = replace(string(round(x; digits = 2)), "-" => "−") #hide
    gate = Dict("per_mcs" => "once per MCS", "per_site" => "per site") #hide
    push_on = Dict("extension_only" => "extensions", "extension_retraction" => "both") #hide
    function line(r1, solver) #hide
        q = filter( #hide
            r -> r["config"] == r1["config"] && r["solver"] == solver, rows #hide
        ) #hide
        vx = 1.0e4 .* num.(q, "V_T") #hide
        cells = [ #hide
            gate[r1["gate"]], r1["J"], push_on[r1["drive"]], solver, #hide
            two(1.0e4 * m(num.(q, "V_d"))), "$(two(m(vx))) ± $(two(se(vx)))", #hide
            two(m(num.(q, "bias"))), #hide
        ] #hide
        r1["config"] == "C" && (cells = "**" .* cells .* "**") #hide
        return "| " * join(cells, " | ") * " |" #hide
    end #hide
    keys_of = [("A", "GPU"), ("D", "GPU"), ("B", "GPU"), ("F", "GPU"), ("E", "GPU")] #hide
    append!(keys_of, [("C", "GPU"), ("A", "sequential"), ("B", "sequential")]) #hide
    first_of(c, z) = first(r for r in rows if r["config"] == c && r["solver"] == z) #hide
    Markdown.parse( #hide
        "| Switch in Eq. (2) | J (cytoplasm–lamellipodium) | Push acts on | " * #hide
            "Solver | Drift speed | ``v_x`` | Bias |\n" * #hide
            "|:---|---:|:---|:---|---:|---:|---:|\n" * #hide
            join((line(first_of(k...), k[2]) for k in keys_of), "\n") #hide
    ) #hide
end #hide

# The bold row is the default. The sequential solver also gives motion down the gradient for
# the switch once per MCS, so the checkerboard is not the cause. We chose the defaults with
# these runs in view. The results at a share of 5 % are therefore not an independent test of
# them; those at 10 % and 20 % are. The pilot has its own seeds.
#
# The rows of every cell and the seeds are in `reproductions/data/14c/screens-2026-12-29/`.
# The six GPU rows come from a prototype that was not committed. Its rules are those of the
# shipped model, but its conversion rule had another name, and the name selects the random
# numbers. With the name made equal, prototype and shipped model give the same lattice at
# every one of 400 MCS of `SequentialCPM`, from the same seed. `scripts/screens.jl` repeats
# both parts with the shipped model.
#
# #### [The solver](@id solver-dal-castel)
#
# The paper used a sequential solver. We compared it with our checkerboard solver on one
# set, a share of 5 % and a push of 125, over the same 6000 MCS, both on the CPU. The last
# column is the mean of ``\sin θ``. It must be 0, since nothing in the model favors a side:

solver_rows = [ #hide
    (; name, μ, rows = filter(r -> num(r, "mu") == μ, rec_rows("solver_$file.tsv"))) #hide
        for (file, name) in ( #hide
            ("sequential", "`SequentialCPM`, Float64"), #hide
            ("checkerboard", "`CheckerboardCPM`, Float32"), #hide
        ) for μ in (0.0, 1.0e6) #hide
] #hide
let #hide
    m(v) = sum(v) / length(v) #hide
    se(v) = sqrt(sum(abs2, v .- m(v)) / (length(v) - 1) / length(v)) #hide
    cell(v, digits) = "$(round(m(v); digits)) ± $(round(se(v); digits))" #hide
    Markdown.parse( #hide
        "| Solver | Gradient | Cells | Drift speed | Speed up the gradient | Bias | Sideways |\n" * #hide
            "|:---|:---|---:|---:|---:|---:|---:|\n" * join( #hide
            ( #hide
                "| $(q.name) | $(q.μ > 0 ? "yes" : "no") | $(length(q.rows)) | " * #hide
                    "$(cell(1.0e4 .* num.(q.rows, "V_d"), 2)) | " * #hide
                    "$(cell(1.0e4 .* num.(q.rows, "V_T"), 2)) | " * #hide
                    "$(cell(num.(q.rows, "bias"), 2)) | $(cell(num.(q.rows, "bias_y"), 2)) |" for q in solver_rows #hide
            ), "\n" #hide
        ) #hide
    ) #hide
end #hide

# The sequential cells crawl at the paper's speeds (5.32 without and 5.75 with the gradient)
# and favor no side. **On the CPU the checkerboard cells drift sideways, to +y.** This is an
# error of the solver, not of the model: it runs the blocks of a phase in a fixed order, and
# every block reads the volume that the blocks before it have changed. When we reversed the
# order, the drift changed sign (from 0.44 ± 0.11 to −0.62 ± 0.07; 12 cells of 3000 MCS at a
# share of 10 % and a push of 125, without a gradient). This last test is an exploratory
# diagnostic: it changed the solver in a scratch process, and its runs are not in the
# record. The error is being fixed separately, in the solver. The pilot has no run of this
# kind.
#
# **On the GPU the checkerboard cells do not drift, but they are too slow.** At a share of
# 5 % and a push of 125 the sequential cells above crawl at 5.31 without and 5.71 with the
# gradient. The GPU gives 4.74 and 5.25 in the pilot (12 cells of 2 × 10⁴ MCS), and 4.53
# and 5.30 in a separate check that is not in the record (96 cells of 5000 MCS). That is 11
# to 15 % slower without and 7 to 8 % slower with the gradient. The table below compares the
# pilot with the paper:

let gpu(q) = num(q, "phi") < 0.15 #hide
    m(v) = sum(v) / length(v) #hide
    show2(t) = "$(round(t[1]; digits = 3)) ± $(round(t[2]; digits = 3))" #hide
    function weighted(rows) #hide
        w = [1 / num(q, "bias_y_se")^2 for q in rows] #hide
        return (sum(w .* num.(rows, "bias_y")) / sum(w), 1 / sqrt(sum(w))) #hide
    end #hide
    function plain(rows) #hide
        e = num.(rows, "bias_y_se") #hide
        return (m(num.(rows, "bias_y")), sqrt(sum(abs2, e)) / length(e)) #hide
    end #hide
    function ratios(rows) #hide
        out = Float64[] #hide
        for q in rows #hide
            j = findfirst(==(num(q, "lambda")), LAMBDAS) #hide
            v = paper_vd[num(q, "mu")][num(q, "phi")][j] #hide
            isnan(v) || push!(out, 1.0e4 * num(q, "V_d") / v) #hide
        end #hide
        return out #hide
    end #hide
    function line(name, rows) #hide
        r = ratios(rows) #hide
        lo, hi = round.(extrema(r); digits = 2) #hide
        mid = round(m(r); digits = 2) #hide
        return "| $name | $mid ($lo to $hi; $(length(r)) sets) | " * #hide
            "$(show2(weighted(rows))) | $(show2(plain(rows))) |" #hide
    end #hide
    Markdown.parse( #hide
        "| Pilot batches | Drift speed over the paper's " * #hide
            "| Sideways, inverse-variance mean | Sideways, plain mean |\n" * #hide
            "|:---|---:|---:|---:|\n" * #hide
            line("GPU checkerboard, shares 5 % and 10 %", filter(gpu, sets)) * "\n" * #hide
            line("CPU sequential, share 20 %", filter(!gpu, sets)) #hide
    ) #hide
end #hide

# The errors of the sideways columns come from the errors of the single sets. The two means
# differ because the plain one gives full weight to the sets with the widest spread. One GPU
# set (5 %, 175, with the gradient) is at 2.9 SE by itself, 0.34 ± 0.12. The separate check
# ran that set again with 96 cells and new seeds and found 0.04 ± 0.06, so we read the 2.9
# SE as noise. It is one of 12 sets.
#
# **The solver and the share are confounded in the pilot.** The GPU ran 5 % and 10 %, and
# the sequential solver ran 20 %. The table alone cannot say how much of the gap is due to
# the solver. The runs at 5 % and 125 above, with equal parameters, say that the solver has
# a part in it. For the full tier this matters: a GPU run would carry this bias into every
# drift speed. `SequentialCPM` avoids it at a much higher cost in time, and at least one
# share below 20 % should run with both.
#
# ### Verdicts at a glance

let result = Dict("pass" => "PASS", "fail" => "**FAIL**", "unresolved" => "unresolved") #hide
    show3(x) = (v = parse(Float64, x); isnan(v) ? "–" : string(round(v; sigdigits = 3))) #hide
    Markdown.parse( #hide
        "| Row | Ours | SE | Paper | Rule | Result |\n|:---|---:|---:|---:|:---|:---|\n" * #hide
            join( #hide
            ( #hide
                "| $(r["id"]) | $(show3(r["value"])) | $(show3(r["error"])) | " * #hide
                    "$(show3(r["paper"])) | $(r["band"]) | $(result[r["result"]]) |" #hide
                    for r in verdicts #hide
            ), "\n" #hide
        ) #hide
    ) #hide
end #hide

# C8 asks for the displacement at 10⁴ MCS. The mean-square displacement of a pilot run ends at
# 1900 MCS, where the check says little: slow moving cells pass it too. The recorded paths
# reach 10⁴ MCS (this reading was added after the runs, and is not one of the checks):

let moved(φ, λ, μ) = begin #hide
        v = [num(q, "x")^2 + num(q, "y")^2 for q in of(paths, φ, λ, μ) if q["t"] == "10000"] #hide
        sqrt(sum(v) / length(v)) #hide
    end #hide
    two(x) = string(round(x; digits = 2)) #hide
    others = [moved(φ, λ, μ) for φ in PHIS for λ in LAMBDAS for (μ, _, _) in conditions if (φ, λ) != (0.2, 125)] #hide
    Markdown.parse( #hide
        "At a share of 20 % and a push of 125 the cells have moved $(two(moved(0.2, 125, 0.0))) R " * #hide
            "without and $(two(moved(0.2, 125, 1.0e6))) R with the gradient (root mean square). " * #hide
            "Those of the other sets have moved $(two(minimum(others))) to " * #hide
            "$(two(maximum(others))) R." #hide
    ) #hide
end #hide

# The video is recorded by this page: seed 1, 3000 MCS, `SequentialCPM`, one frame per
# 20 MCS.
#
# ### Papers and sources
#
# - P.C. Dal-Castel, G.L. Thomas, G.C. Perrone, R.M.C. de Almeida, "CompuCell3D model of
#   cell migration reproduces chemotaxis", *Physica A* **666**, 130524 (2025),
#   doi:[10.1016/j.physa.2025.130524](https://doi.org/10.1016/j.physa.2025.130524). We read
#   the published version and compared it with the preprint,
#   [arXiv:2312.00776v1](https://arxiv.org/abs/2312.00776v1). The published version wins. It
#   changes the run length from 10⁵ to 10⁶ MCS (p. 5), and it puts F-actin only where the
#   lamellipodium touches the substrate (p. 3). We know of no erratum.
# - The supplement, with Tables S1 and S2:
#   [CC3D-Chemotaxis-SuppMat](https://github.com/pdalcastel/CC3D-Chemotaxis-SuppMat) at
#   commit `21974b8cc47a4f8d9fcaa7cfdcfd4ba9598799b1`.
# - The released code (CompuCell3D 4.2.3), "the code" below:
#   [Single\_Cell\_Chemotaxis\_2.3](https://github.com/pdalcastel/Single_Cell_Chemotaxis_2.3)
#   at commit `c1353d35286ba3ef0362356fbc6b6f4c1f69a670`. `SC` is
#   `SCellSign_DISTRIBUTED/Simulation/SCellSign.py`, and `SS` is
#   `SCellSignSteppables.py` beside it.
# - The source of CompuCell3D 4.2.3, for the defaults that the code leaves open. `CP` is
#   [ChemotaxisPlugin.cpp](https://github.com/CompuCell3D/CompuCell3D/blob/4.2.3/CompuCell3D/core/CompuCell3D/plugins/Chemotaxis/ChemotaxisPlugin.cpp).
# - The base model: I. Fortuna et al., *Biophys. J.* **118**, 2801 (2020),
#   doi:[10.1016/j.bpj.2020.04.024](https://doi.org/10.1016/j.bpj.2020.04.024).
# - The specification: `docs/design/research/model-specs/14_nucleus_migration.md`, § 4, 5.2,
#   7 and 9.
# - **Reproducibility grade: A.** The code and the tables of results are public. The seeds and
#   the settings of the published runs are not stated.
#
# ### The model, term by term
#
# | Term | Source | Statement |
# |:---|:---|:---|
# | Volume | supplement § I; SC:91–93 | `λ * (volume - V_target)^2`, for three compartments |
# | Contacts, 32 neighbors | supplement § I; SC:103–125 | `contacts => J[kind, neighbor_kind]` |
# | F-actin, once per MCS | p. 3; SS:88–95 | `F ~ ifelse(on_base & (kind == lamellipodium), 1.0, 0.0)` |
# | Push | Eq. (1), with the sign of SC:22, 147–149 | `λ_F * (F[target] - F[source])` between lamellipodium and medium |
# | Chemical | p. 5; SS:137–145 | `Q`, the distance in x from the cytoplasm's center |
# | ``\langle Q \rangle``, ``\sigma_Q`` over the base | p. 5; supplement § I | `Q_mean`, `Q_sd` |
# | New lamellipodium | Eq. (2); SS:156–172 | `@convert_sites nucleation clusters(cytoplasm)` |
# | Memory | Eq. (2); SS:110–114 | `window_mean(φ, 100)`, with the current MCS |
# | End | SS:104–105, 122 (the code stops when the lamellipodium is gone) | `@terminate` |
# | Proposals, acceptance | supplement § I; SC:74–78 | 6 face neighbors, `Metropolis(; temperature = T)` |
#
# The listing above gives the same run as the shipped constructor:

twin_start = [dalcastel_state(R, φ_l, cell); :λ_F => 175.0; :μ => 1.0e6]
mktwin(f) = PottsProblem(f(; name = :twin), twin_start, (0, 50); seed = 3)
twins = [
    Array(ownership(solve(mktwin(f), SequentialCPM(); save_everystep = false).u[end]))
        for f in (ChemotacticCell, DalCastelChemotaxis)
]
@assert twins[1] == twins[2]
twins[1] == twins[2]

# ### The parameters
#
# One MCS is one copy attempt per lattice site on average. The paper gives lengths in cell
# radii R and times in MCS, and no physical units.

let p = prob.p #hide
    V = 4π / 3 * R^3 #hide
    rows = [ #hide
        ("R", p.R, "sites", "cell radius", "p. 5", "stated"), #hide
        ("φ_n", p.φ_n, "–", "nucleus share", "SC:28; Fortuna et al. Table 1", "base model"), #hide
        ("φ_l", "0.05, 0.1, 0.2", "–", "lamellipodium share", "Figs. 4–8", "stated"), #hide
        ("V", round(V; digits = 1), "sites", "cell volume 4πR³/3", "Fortuna et al. p. 2806", "derived"), #hide
        ("T", p.T, "energy", "temperature", "SC:20; Fortuna et al. Table 1", "base model"), #hide
        ("λ", p.λ, "energy/site²", "volume constraint", "SC:91–93; Fortuna et al. Table 1", "base model"), #hide
        ("λ_F", "125, 150, 175", "energy", "F-actin push", "Figs. 4–8", "stated"), #hide
        ("μ", "0, 10⁶", "–", "steepness of the response", "Figs. 4–8", "stated"), #hide
        ("ρ", p.ρ, "–", "chance at the mean of Q", "supplement § I; SC:45", "stated"), #hide
        ("memory", 100, "MCS", "window of the switch", "Eq. (2); SS:110–114", "stated"), #hide
        ("J medium–cytoplasm", p.J[1, 4], "energy", "adhesion", "Fortuna et al. Table 1; SC:104–125", "base model"), #hide
        ("J medium–lamellipodium", round(p.J[1, 5]; digits = 2), "energy", "", "same", "base model"), #hide
        ("J medium–nucleus", p.J[1, 6], "energy", "", "same", "base model"), #hide
        ("J substrate–cytoplasm", p.J[2, 4], "energy", "", "same", "base model"), #hide
        ("J substrate–lamellipodium", round(p.J[2, 5]; digits = 2), "energy", "", "same", "base model"), #hide
        ("J substrate–nucleus", p.J[2, 6], "energy", "", "same", "base model"), #hide
        ("J cytoplasm–lamellipodium", p.J[4, 5], "energy", "", "SC:120, 139", "code only"), #hide
        ("J cytoplasm–nucleus", p.J[4, 6], "energy", "", "Fortuna et al. Table 1; SC:128–144", "base model"), #hide
        ("J lamellipodium–nucleus", p.J[5, 6], "energy", "", "same", "base model"), #hide
        ("J of the lid", "−20, 20, 13.33, 100", "energy", "medium, cytoplasm, lamellipodium, nucleus", "SC:104–125", "code only"), #hide
        ("lattice", "59, 67 or 80 squared × 21", "sites", "for the three shares", "SC:32–33; Fig. 1c", "code only"), #hide
    ] #hide
    Markdown.parse( #hide
        "| Symbol | Value | Units | Meaning | Source | Class |\n|:---|---:|:---|:---|:---|:---|\n" * #hide
            join(("| " * join(replace.(string.(r), "_" => "\\_"), " | ") * " |" for r in rows), "\n") #hide
    ) #hide
end #hide

# ### Protocol
#
# The rules are in `reproductions/data/14c/scripts/protocol.jl`, committed before the pilot.
#
# - **Runs.** R = 10, all nine pairs of share and push, with and without the gradient. The
#   paper's plots use R = 10 as well.
# - **Seeds.** `1_430_000_000 + 10_000 s + 100 + k` for set `s` and cell `k` of the pilot,
#   and `+ 200` in place of `+ 100` for the autocorrelation set. No run shares a seed with
#   the screens above. The seeds repeat the CPU batches exactly, and the GPU batches only in
#   their statistics.
# - **Stationary part.** After 1000 MCS. The paper names no warm-up; Thomas et al. (2022) use
#   1000 for the same cell.
# - **Tracked point.** The nucleus, as in Fortuna et al. (2020). The paper does not say.
# - **Drift speed.** ``\langle V_\parallel \rangle`` (Eqs. 6 and 10) over 10 MCS, the
#   sampling interval.
# - **Terminal speed.** ``V_T`` is the mean velocity in x over the stationary part. The paper
#   reads it from a fit of the mean-square displacement (Eq. 12). Pilot runs are too short
#   for that fit.
# - **Efficiency.** ``ε = V_T / V_d`` (Eq. 13).
#
# ### Open questions for the authors
#
# 1. Did the published runs test the memory switch after each new site, as the released code
#    does, or once per MCS, as Eq. (2) reads?
# 2. Did they use `delta = 0.01`, which the README of the code suggests, or 0?
# 3. Did they use a cytoplasm–lamellipodium energy of 10 (the code) or 20 (Fortuna et al.
#    Table 1)?
# 4. Which point is tracked: the nucleus, or cytoplasm and nucleus together?
# 5. Is the S column of Table S1 (0.81 to 0.95) the same quantity as that of Table S2 (0.003
#    to 0.10)?
# 6. Is the set that the caption of Fig. 8 leaves out a share of 0.20, as Fig. 6 has it, and
#    not 0.05?
#
# ### How to cite
#
# Cite the paper for the model, and PottsDynamics.jl for this implementation.
#
# This is an independent reimplementation; it has not been reviewed or endorsed by the
# authors.
#
# ### Changelog
#
# | Date | Change | Reason |
# |:---|:---|:---|
# | 2026-12-29 | First version, with the pilot record | – |
#
# ```@raw html
# </details>
# ```
