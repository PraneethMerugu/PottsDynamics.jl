# # [Swarming rods (Starruß et al. 2007)](@id model-starruss)
#
# The soil bacterium *Myxococcus xanthus* is a flexible rod that glides along its long axis.
# On a surface thousands of cells move together in streams. Do they need a signal for that?
# Starruß and coworkers found that shape is enough: in their simulations stiff,
# self-propelled rods that only push each other aside line up and move as clusters, if the
# rods are at least four to five times longer than wide.
#
# > **Paper reproduction, provisional** · J. Starruß, T. Bley, L. Søgaard-Andersen,
# > A. Deutsch, "A New Mechanism for Collective Migration in *Myxococcus xanthus*",
# > *J. Stat. Phys.* **128**, 269–286 (2007),
# > doi:[10.1007/s10955-007-9298-9](https://doi.org/10.1007/s10955-007-9298-9) · shipped as
# > [`StarrussMyxobacteria`](@ref) · single rods glide too fast and too straight, and bent
# > rods straighten too soon; the clusters are checked in short pilot runs only
# > ([audit](@ref audit-starruss))
#
# ## Swarming rods at paper scale
#
# There is no video of a full run yet. These are short runs with the paper's number of rods
# (100) and its highest density (30 % of the surface). Each rod keeps one color.
#
# ```@raw html
# <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
#   <figure><video src="../13_starruss_long.mp4" controls loop muted playsinline width="100%"></video>
#   <figcaption><b>Long rods</b> (7 times longer than wide) turn each other at every collision and gather into streams.</figcaption></figure>
#   <figure><video src="../13_starruss_short.mp4" controls loop muted playsinline width="100%"></video>
#   <figcaption><b>Short rods</b> (2.6 times longer than wide) glide almost as fast.</figcaption></figure>
# </div>
# ```
#
# ## Run this in 10 seconds
#
# Forty rods start at random places and in random directions. The second run is the same
# without propulsion (`ω = 0`): the rods jiggle in place, and no stream forms. On an AMD
# Ryzen AI Max+ 395 (one CPU thread, other jobs running) the two solves took 12 s after
# compilation.

using PottsDynamics, PottsModels, CairoMakie

@named rods = StarrussMyxobacteria(; lattice = starruss_dims(8, 0.3; rods = 40))
prob = PottsProblem(rods, starruss_state(rods; rods = 40, seed = 1), (0, 2000); seed = 1)
gliding = solve(prob, SequentialCPM(); saveat = 0:50:2000)
still = solve(remake(prob; p = [:ω => 0.0]), SequentialCPM(); saveat = 0:50:2000)

fig = Figure(size = (840, 260))
for (j, (sol, index, title)) in enumerate(
        ((gliding, 1, "start"), (gliding, 41, "with propulsion"), (still, 41, "without"))
    )
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(ax, sol; index, color = :cluster, boundaries = false, medium_color = :white)
end
fig

# ## The model at a glance
#
# A rod is a chain of ``s`` small Potts cells, its segments, ordered from head to tail. The
# number of segments sets the aspect ratio, ``\kappa \approx 0.87\,s``. The energy (Eq. 5)
# has contacts, an area for each segment, a distance ``D`` between the centers ``S`` of
# neighboring segments, and a bending term with the radius ``R`` of the circle through three
# centers in a row:
#
# ```math
# H = \sum_\text{contacts} J + \lambda \sum_\nu (a_\nu - A)^2
#   + \zeta \sum_\nu \big(|S_\nu - S_{\nu+1}| - D\big)^2 + \xi \sum_\nu \frac{1}{R_\nu^2}
# ```
#
# Propulsion is not part of the energy. It adds work to each copy (Eq. 10), with ``d`` the
# step of the copy and ``\theta`` the direction from a segment's successor to its
# predecessor, that is, to the head:
#
# ```math
# \Delta D = -\omega\,(d \cdot \theta_\text{old} + d \cdot \theta_\text{new})
# ```
#
# | Mechanism | Source | Statement in the model |
# |:---|:---|:---|
# | Rods push each other aside | Eq. (6), p.274; Table I | `J[kind, neighbor_kind]` with ``J_{CC} = 3 J_{CM}`` |
# | Segments of a rod stick together | Eq. (6), p.274 | `J_SS` for neighbors in the chain |
# | A segment keeps its area | Eq. (5), p.274 | `cells(segment) => λ * (volume - A)^2` |
# | A rod keeps its length | Eq. (4), p.273 | `links(chain) => ζ * (distance - D₀)^2` |
# | A rod resists bending | Eqs. (2), (3), p.273 | `angles(chain) => ξ * curvature^2` |
# | Every segment pushes to the head | Eqs. (8)–(10), p.274–275 | `@drive copy => -ω * (…)` |
#
# This is the shipped `StarrussMyxobacteria`, without its docstring:

using Markdown #hide
let src = readlines(joinpath(pkgdir(PottsModels), "src", "starruss.jl")) #hide
    first_line = findfirst(==("@potts_model StarrussMyxobacteria begin"), src) #hide
    block = src[first_line:findnext(==("end"), src, first_line)] #hide
    Markdown.parse("```julia\n" * join(block, '\n') * "\n```") #hide
end #hide

# ## Visual validation against the paper
#
# The single rods below are the complete runs (15 a point). The clusters are a pilot: three
# runs a point instead of five, and 10 000 steps instead of 70 000 (three points also have
# runs of the full length). The paper's values were read from its figures by eye.
#
# ```@raw html
# <details><summary>Code: loading the record</summary>
# ```

using TOML
using Statistics: mean, std

rec_dir = joinpath(
    pkgdir(PottsModels), "reproductions", "data", "13", "record-2026-12-29"
)
function rec_rows(file)
    l = split.(readlines(joinpath(rec_dir, file)), '\t'; keepempty = true)
    return [Dict(zip(l[1], r)) for r in l[2:end]]
end
num(row, k) = parse(Float64, row[k])
tracks = rec_rows("tracks.tsv")
relaxation = rec_rows("relaxation.tsv")
population = rec_rows("population.tsv")
long_runs = rec_rows("population_long.tsv")
pieces = rec_rows("pieces.tsv")
verdicts = rec_rows("verdicts.tsv")
prov = TOML.parsefile(joinpath(rec_dir, "provenance.toml"))
segments = (3, 4, 5, 6, 8, 12, 16, 20)
aspect_ratio(s) = sqrt(3) / 2 * s
## the runs of one chord ("unit", "raw") and neighborhood ("n12", …) at s segments
of(chord, s; shell = "n12") = [
    r for r in tracks if r["stage"] == "shell" && r["chord"] == chord &&
        r["shell"] == shell && r["segments"] == string(s)
]
function values_of(chord, s, k)
    v = [num(r, k) for r in of(chord, s)]
    return filter(!isnan, v)
end
Ψ(ρ, s; ω = 0.5, rows = population) = [
    num(r, "psi") for r in rows
        if num(r, "density") == ρ && r["segments"] == string(s) && num(r, "ω") == ω
]
ms(v; d = 2) = "$(round(mean(v); digits = d)) ± $(round(std(v); digits = d))"
nothing #hide

# ```@raw html
# </details>
# ```
#
# ### Rods glide, but too fast and too straight
#
# In the paper a rod advances about 1.8 sites in 100 steps, a long one a little less, and its
# path wanders. Ours advances about 3.2 sites, whatever its length, on an almost straight
# path. The equation of the propulsion does not say whether the direction ``\theta`` has
# length 1. We use length 1. With the full chord (gray) the mean speed of rods 7 to 14 times
# longer than wide agrees with the paper. Their straightness is near it too, but the figure
# shows it only for the runs that glide 360 sites: 10, 11 and 8 of 15 runs at 8, 12 and 16
# segments, without the slower ones. Over 180 sites, which all 15 runs reach, it is 0.75,
# 0.80 and 0.79, a little above the paper's 0.68 to 0.73. Such rods also break apart, their
# runs differ widely, and a bent one does not straighten. So neither reading is the paper's
# model as we understand it, and the question is open.

C = Makie.wong_colors() #hide
let f = Figure(size = (900, 340)) #hide
    κs = [aspect_ratio(s) for s in segments] #hide
    ax = Axis( #hide
        f[1, 1]; xlabel = "length / width", ylabel = "sites per 100 steps", #hide
        title = "Speed of a single rod", subtitle = "2007 Fig. 5a" #hide
    ) #hide
    ax2 = Axis( #hide
        f[1, 2]; xlabel = "length / width", ylabel = "net distance / path length", #hide
        title = "Motion efficiency", subtitle = "2007 Fig. 5b" #hide
    ) #hide
    for (a, k) in ((ax, "speed1000"), (ax2, "efficiency360")) #hide
        for (chord, color, label) in (("unit", C[1], "ours"), ("raw", :gray60, "ours, full chord")) #hide
            m = [mean(values_of(chord, s, k)) for s in segments] #hide
            e = [std(values_of(chord, s, k)) for s in segments] #hide
            errorbars!(a, κs, m, e; color) #hide
            scatterlines!(a, κs, m; color, label) #hide
        end #hide
    end #hide
    ## read from the figures by the spec, V4 and V5 #hide
    scatterlines!(ax, aspect_ratio.([3, 4, 8, 16, 20]), [1.9, 1.91, 1.81, 1.74, 1.74]; color = :black, linestyle = :dash, label = "paper") #hide
    scatterlines!(ax2, κs, [0.36, 0.54, 0.61, 0.75, 0.705, 0.705, 0.705, 0.705]; color = :black, linestyle = :dash, label = "paper") #hide
    ylims!(ax, 0, 4) #hide
    ylims!(ax2, 0, 1.05) #hide
    Legend(f[2, 1:2], ax; orientation = :horizontal, framevisible = false) #hide
    f #hide
end #hide

# ### A bent rod straightens, but too soon
#
# A rod bent into a U straightens. The paper's rod needs thousands of steps for it, and ours
# has done most of it after 500.

let f = Figure(size = (620, 320)) #hide
    ax = Axis( #hide
        f[1, 1]; xlabel = "Monte Carlo steps", ylabel = "bending energy", #hide
        title = "Relaxation of a bent rod", subtitle = "2007 Fig. 2; mean of 10 runs" #hide
    ) #hide
    lines!(ax, num.(relaxation, "mcs"), num.(relaxation, "n12"); color = C[1], label = "ours") #hide
    lines!(ax, num.(relaxation, "mcs"), num.(relaxation, "cold"); color = C[2], label = "ours, colder") #hide
    errorbars!(ax, [500, 2000, 4000, 6000], [40, 18, 10, 3], [8, 6, 5, 3]; color = :black, whiskerwidth = 8) #hide
    scatter!(ax, [0, 500, 2000, 4000, 6000], [130, 40, 18, 10, 3]; color = :black, label = "paper, one run") #hide
    axislegend(ax; framevisible = false) #hide
    f #hide
end #hide

# ### Do long rods cluster more? (pilot)
#
# The measure is the paper's: the share of all rods that is in the largest cluster of close
# and parallel rods, averaged over time. The figure shows the short runs. The open squares
# are the runs of the full length that we made, at the highest density.

let f = Figure(size = (900, 320)) #hide
    ## Fig. 8 left, read by the spec (V8 to V10) #hide
    paper = Dict( #hide
        0.1 => [0.07, 0.09, 0.15, 0.21, 0.18, 0.24, 0.19, 0.21], #hide
        0.2 => [0.14, 0.21, 0.42, 0.61, 0.59, 0.6, 0.61, 0.53], #hide
        0.3 => [0.36, 0.5, 0.79, 0.9, 0.89, 0.86, 0.78, 0.66] #hide
    ) #hide
    κs = [aspect_ratio(s) for s in segments] #hide
    for (i, ρ) in enumerate((0.1, 0.2, 0.3)) #hide
        ax = Axis( #hide
            f[1, i]; xlabel = "length / width", ylabel = i == 1 ? "share in the largest cluster" : "", #hide
            title = "$(round(Int, 100ρ)) % of the surface", subtitle = "2007 Fig. 8" #hide
        ) #hide
        m = [mean(Ψ(ρ, s)) for s in segments] #hide
        errorbars!(ax, κs, m, [std(Ψ(ρ, s)) for s in segments]; color = C[1]) #hide
        scatterlines!(ax, κs, m; color = C[1], label = "ours, pilot") #hide
        scatterlines!(ax, κs, paper[ρ]; color = :black, linestyle = :dash, label = "paper") #hide
        if ρ == 0.3 #hide
            s = sort(unique(parse(Int, r["segments"]) for r in long_runs)) #hide
            scatter!(ax, aspect_ratio.(s), [mean(Ψ(ρ, n; rows = long_runs)) for n in s]; color = :transparent, strokecolor = C[1], strokewidth = 2, marker = :rect, markersize = 14, label = "ours, full length") #hide
            scatter!(ax, [aspect_ratio(8)], [mean(Ψ(ρ, 8; ω = 0.0))]; color = C[2], marker = :diamond, markersize = 13, label = "ours, no propulsion") #hide
            Legend(f[2, 1:3], ax; orientation = :horizontal, framevisible = false) #hide
        end #hide
        ylims!(ax, 0, 1) #hide
    end #hide
    f #hide
end #hide

# The trend is the paper's: longer rods cluster more than short ones, and at high density the
# longest a little less again. The values are lower, and the short runs are only a small part
# of the reason. Seven times longer runs raise the share at 5 segments, but not at 3 and 8,
# and all three stay below the paper. At 8 segments the clusters had not settled even after
# 70 000 steps.

let s = sort(unique(parse(Int, r["segments"]) for r in long_runs)) #hide
    head = "| Length / width (segments) | 10 000 steps | 70 000 steps | paper |\n|:---|:---|:---|:---|\n" #hide
    paper = Dict(3 => 0.36, 5 => 0.79, 8 => 0.89) #hide
    Markdown.parse( #hide
        head * join( #hide
            [ #hide
                "| $(round(aspect_ratio(n); digits = 1)) ($n) | $(ms(Ψ(0.3, n))) | " * #hide
                    "$(ms(Ψ(0.3, n; rows = long_runs))) | $(paper[n]) |" for n in s #hide
            ], "\n" #hide
        ) * "\n\nShare in the largest cluster at 30 % of the surface, mean ± SD of 3 runs. " * #hide
            "Without propulsion the short runs give $(ms(Ψ(0.3, 8; ω = 0.0))) at 8 segments." #hide
    ) #hide
end #hide
#
# ### Does it match?

pass(r) = r["result"] == "PASS" #hide
esc(x) = replace(x, "|" => "\\|") #hide
judged = [r for r in verdicts if isempty(r["required"]) && !startswith(r["result"], "info")] #hide
let n = count(pass, judged) #hide
    names = Dict( #hide
        "S-S1" => "One reading of the propulsion fits speed and connectivity", #hide
        "S-S2" => "One contact range fits the single-rod figures", #hide
        "V1" => "A bent rod straightens exponentially, down to a small rest", #hide
        "V2" => "A colder rod stays more bent", #hide
        "V4a" => "Speed of a single rod", "V4b" => "Longer rods are slower", #hide
        "V5a" => "Motion efficiency at each length", #hide
        "V5b" => "Motion efficiency rises up to a length of 5 widths", #hide
        "V14" => "Segments stay in one piece", #hide
        "S-S5" => "A rod with its head held folds like a snake", #hide
    ) #hide
    Markdown.parse( #hide
        "**Mostly not. $n of the $(length(judged)) single-rod checks pass and " * #hide
            "$(length(judged) - n) fail**, so this reproduction is provisional.\n\n" * #hide
            "| Result in the paper | Reproduced | Audit row |\n|:---|:---|:---|\n" * #hide
            join(["| $(names[r["id"]]) | $(pass(r) ? "yes" : "**no**") | $(r["id"]) |" for r in judged], "\n") #hide
    ) #hide
end #hide

# - **The mechanism runs.** Rods follow their heads, and without propulsion they stay in
#   place. A rod whose head is held folds like a snake, as in the paper's Fig. 3.
# - **The single rod is not the paper's.** It is about 1.5 to 1.9 times too fast, it does not
#   slow down with length, and it straightens several times too soon. One factor on the clock
#   does not repair all three: the bent rod is about 5 to 12.5 times too soon.
# - **Segments shed single sites.** Our rule asks that every segment is in one piece in 99 %
#   of the frames, and this fails. The rods themselves never broke in the 1200 frames that we
#   checked, which may be all that the paper's "always remain connected" means.
# - **The clusters are not judged yet.** In the pilot long rods cluster more than short ones, as
#   in the paper, but less than in the paper. The registered runs take hours and have not
#   been made.
#
# The [audit](@ref audit-starruss) gives every rule, value and suspected cause.
#
# ## Explore and measure
#
# `PottsModels.Analysis` has the paper's measures. For the two runs of the quickstart, the
# share of the rods in the largest cluster over time:

using PottsModels.Analysis: rod_segments, rod_centroids, aligned_clusters,
    largest_cluster_fraction

cells = rod_segments(repeat(1:40; inner = 8), repeat(1:8, 40))      # 40 rods, head first
function largest(sol)
    return map(sol.u) do u
        centers = rod_centroids(Array(ownership(u)), prob.lattice, cells)
        largest_cluster_fraction(aligned_clusters(centers, prob.lattice))
    end
end
fig = Figure(size = (560, 280))
ax = Axis(fig[1, 1]; xlabel = "Monte Carlo steps", ylabel = "share in the largest cluster")
lines!(ax, gliding.t, largest(gliding); label = "with propulsion")
lines!(ax, still.t, largest(still); label = "without")
axislegend(ax; position = :lt, framevisible = false)
fig

# Other things to try:
#
# ```julia
# remake(prob; p = [:ξ => 50.0])                            # floppy rods
# starruss_state(rods; rods = 100, segments = 4, seed = 1)  # short rods
# starruss_rod_state(rods; segments = 12, shape = :bent)    # one bent rod
# StarrussMyxobacteria(; name = :raw, chord = :raw)         # the other reading of Eq. 9
# ```
#
# The lattice follows from the number of rods and the density: `starruss_dims(4, 0.2)`. On a
# GPU, many runs at once go through `CheckerboardCPM()` with a `backend`.
#
# ```@docs
# StarrussMyxobacteria
# starruss_state
# starruss_rod_state
# starruss_dims
# ```
#
# !!! tip "Take this model with you"
#     **[Download the script `starruss.jl`](../models/scripts/starruss.jl)**: a short tour of
#     this model in one plain Julia file. Run it in a project that has the packages
#     ([Installation](../index.md#Quickstart)): `julia --project=. starruss.jl`.
#
# ## [Verification, provenance and parameter audit](@id audit-starruss)
#
# ```@raw html
# <details><summary>Deviations table, every verdict, protocol, parameter sources, seeds and provenance (click to open)</summary>
# ```
#
# ### The record

let st = prov["stage"], short(c) = "`$(first(c, 9))`" #hide
    row(k, what) = "| $what | $(st[k]["runs"]) | $(short(st[k]["commit"])) | $(st[k]["wall_summed_h"]) |" #hide
    Markdown.parse( #hide
        "`lib/PottsModels/reproductions/data/13/record-2026-12-29/`: $(prov["runs"]) runs with " * #hide
            "`SequentialCPM`, one thread a run, on an AMD Ryzen AI Max+ 395 CPU, Julia " * #hide
            "$(st["shell"]["julia"]), clean trees. Other jobs shared the machine.\n\n" * #hide
            "| Runs | Number | Commit | Hours, summed |\n|---|---|---|---|\n" * #hide
            join( #hide
            [ #hide
                row("theta", "**Complete:** the two readings of the direction (S-S1)"), #hide
                row("shell", "**Complete:** contact ranges, speed, efficiency, relaxation (S-S2, S-S4)"), #hide
                row("pin", "**Complete:** held heads (S-S5)"), #hide
                row("control", "**Complete:** low temperature and no propulsion"), #hide
                row("shell_raw", "**Extra**, after S-S1: the same as the second row with the full chord"), #hide
                row("population", "**Pilot:** clusters, 3 runs a point, 5000 + 5000 MCS"), #hide
                row("still", "**Pilot:** clusters without propulsion"), #hide
                row("population_long", "**Part:** clusters at 30 %, registered length, 3 runs a point"), #hide
            ], "\n" #hide
        ) #hide
    ) #hide
end #hide

# Not run: the registered cluster runs (S-S3, 240 runs of 70 000 MCS under two conventions
# for the lattice) and the scan of the stiffness (Fig. 8 right, 105 runs). The commands are
# under "Protocol".
#
# ### Deviations
#
# One row per failed target, then one per difference from the paper or choice where the
# paper is silent. "Not asked" means that the question is on our open question list. The
# suspected causes are hypotheses unless the row says that they were tested.

kinetics = rec_rows("kinetics_cpu.tsv") #hide
function checker(metric) #hide
    r = only(r for r in kinetics if r["arm"] == "cb_cpu" && r["metric"] == metric) #hide
    f(k) = round(num(r, k); digits = 2) #hide
    return "$(f("ratio")) (95 % interval $(f("lo")) to $(f("hi")))" #hide
end #hide
NA(q) = "not asked (on our open question list: spec 13 §8b.3 $q; README §5)" #hide
let causes = Dict( #hide
        "S-S1" => ("the rule counts a segment that sheds one site as split. Tested: with length 1 the rod was never in pieces, and 0.2 % of its sites were loose; with the full chord it was in pieces in 94 % of the frames, although its mean speed agrees with the paper at 8 to 16 segments. Its efficiency over 360 sites is 0.69, 0.68 and 0.68 there, but only 10, 11 and 8 of 15 runs glide that far, and the slower runs are left out; over 180 sites all 15 runs count, and it is 0.75, 0.80 and 0.79 (paper: 0.68 to 0.73)", NA("Q-S8")), #hide
        "S-S2" => ("as S-S1. The second shell alone splits segments in 97 % of the frames; shells 1 to 3 do no better on the speed than shells 1 and 2", NA("Q-S2")), #hide
        "V1" => ("two time scales: the corners open within some hundred MCS and the rest is slow, so one exponential does not fit. The rest at 6000 MCS is small, as required", "not asked (the start is not described; spec 13 §7 item 8)"), #hide
        "V2" => ("the paper gives no temperature; 0.2 is ours. Our cold rod does relax more slowly ($(round(num(relaxation[201], "n12"); digits = 1)) at 0.8 against $(round(num(relaxation[201], "cold"); digits = 1)) at 0.2, after 2000 MCS), but it is straight before the end, and then it fluctuates less", "not asked (spec 13 §7 item 8)"), #hide
        "V4a" => ("not known. The interval of the measurement was tested (10, 100, 1000 MCS) and does not explain it. Open: the length of θ, the clock, the lattice units", NA("Q-S8")), #hide
        "V4b" => ("the drive and the resistance both grow with the number of segments", NA("Q-S8")), #hide
        "V5a" => ("our rods turn less. Path lengths of 90, 180 and 360 sites were tested; the paper's sampling is not stated", NA("Q-S8")), #hide
        "V14" => ("as S-S1; the share grows with the number of segments", NA("Q-S8")), #hide
    ) #hide
    Markdown.parse( #hide
        join( #hide
            [ #hide
                "| Item | Ours | Paper | Suspected cause | Author question |", "|---|---|---|---|---|", #hide
                ( #hide
                    "| $(r["id"]): $(esc(r["target"])) (**FAIL**) | $(esc(r["value"])) | " * #hide
                        "$(r["source"]); rule: $(esc(r["rule"])) | $(causes[r["id"]][1]) | $(causes[r["id"]][2]) |" #hide
                        for r in judged if !pass(r) #hide
                )..., #hide
                "| Clusters (V8 to V13) | below the paper; a pilot, no verdict | Fig. 8, p.282 | the full-length runs at 30 % are below the paper as well, so the length of the runs explains little; the single rod, which is too fast and too straight, may explain more | $(NA("Q-S3, Q-S8")) |", #hide
                "| Direction θ | length 1 (`chord = :unit`); `:raw` keeps the chord | printed as a norm, ‖S(ν−1) − S(ν+1)‖ (Eq. 9, p.275) | a norm has no direction. Both readings fail S-S1; length 1 keeps the rods whole | $(NA("Q-S8")) |", #hide
                "| Range of the contacts | shells 1 and 2, 12 sites (`contact_shell`) | \"second-nearest neighbours\" (p.275) | the usual reading; the registered fallback when no candidate wins | $(NA("Q-S2")) |", #hide
                "| Segments per rod in Fig. 2 | 12 | Table I gives 8, and the pictures show about 12 | the paper's figures and table differ | $(NA("Q-S1")) |", #hide
                "| Bending energy at the start | $(round(num(relaxation[1], "n12"); digits = 1)) | ≈ 130, falling to ≈ 105 within 50 MCS (Fig. 2, p.277) | the bent shape is shown only as a picture; ours is a U with two right angles | not asked (spec 13 §7 item 8) |", #hide
                "| Settings of the stiffness scan (Fig. 8 right) | not run; both readings are registered | not stated | the curve fits 20 % at a length of 5 widths or more, and also 30 % at about 4 | $(NA("Q-S1, Q-S6")) |", #hide
                "| Lattice of the cluster runs | 100 rods, and the lattice follows from the density | 100 rods in Fig. 6 (p.280); sizes not stated | the other convention, a fixed lattice, is registered and not run | $(NA("Q-S3")) |", #hide
                "| Metropolis rule | exp(−ΔH/kT) | printed without the minus sign (Eq. 7, p.274) | a misprint: the other sign accepts every copy | not an author question |", #hide
                "| Segments of one rod that are not neighbors | pay the contact energy of two rods | the \"else\" of Eq. (6), p.274 | followed as printed | $(NA("Q-S5")) |", #hide
                "| Time | 1 MCS is one attempt per lattice site | not stated | the usual definition | not an author question |", #hide
                "| Losing a segment | forbidden (`no_extinction`) | the number of segments is fixed (p.272) | a segment without sites would shorten the rod | not an author question |", #hide
                "| Random start | rods that would overlap are drawn again | \"chosen at random\" (p.276) | overlap is not described | not asked (spec 13 §7 item 8) |", #hide
                "| Solver | `SequentialCPM` in the record | random single copies (p.274) | none. `CheckerboardCPM` on the CPU moves the rods at $(checker("speed")) of the speed of `SequentialCPM` (24 runs each, 100 rods); the cluster share is undecided, $(checker("psi")). On an AMD GPU the speed is 0.99 and the cluster share is undecided too (see the protocol below) | not an author question |", #hide
            ], "\n" #hide
        ) #hide
    ) #hide
end #hide

# ### Verdicts at a glance
#
# The candidates and rules are those of the spec, fixed on 2026-10-13. V2 had no
# temperature there: we fixed it, and the control C1, before their runs. Rows marked
# "info: pilot" are not verdicts: they say whether the short runs lie inside the registered
# rule.

Markdown.parse( #hide
    "| Row | Target | Rule | Values | Result |\n|---|---|---|---|---|\n" * #hide
        join( #hide
        [ #hide
            "| $(r["id"]) | $(esc(r["target"])) ($(r["source"])) | $(esc(r["rule"])) | $(esc(r["value"])) | " * #hide
                "$(isempty(r["required"]) ? "" : "control, must fail: ")$(r["result"]) |" for r in verdicts #hide
        ], "\n" #hide
    ) #hide
) #hide

# Numbers in brackets are the paper's.
#
# ### The videos
#
# The two videos are made when this page is built: 100 rods, 3000 MCS, `SequentialCPM`, seed
# 1, one frame every 50 MCS.

function swarm(file, s) #hide
    @named swarm = StarrussMyxobacteria(; lattice = starruss_dims(s, 0.3)) #hide
    p = PottsProblem(swarm, starruss_state(swarm; segments = s, seed = 1), (0, 3000); seed = 1) #hide
    sol = solve(p, SequentialCPM(); saveat = 0:50:3000) #hide
    f, _, plt = pottsplot( #hide
        sol; index = 1, color = :cluster, boundaries = false, medium_color = :white, #hide
        figure = (; size = (420, 400)), axis = (; aspect = DataAspect()) #hide
    ) #hide
    hidedecorations!(content(f[1, 1])) #hide
    record(f, file, eachindex(sol.t); framerate = 12) do i #hide
        plt.index = i #hide
    end #hide
    return nothing #hide
end #hide
swarm("13_starruss_long.mp4", 8) #hide
swarm("13_starruss_short.mp4", 3) #hide

# ### Papers and sources
#
# - J. Starruß, T. Bley, L. Søgaard-Andersen, A. Deutsch, *J. Stat. Phys.* **128**, 269–286
#   (2007), doi:[10.1007/s10955-007-9298-9](https://doi.org/10.1007/s10955-007-9298-9).
#   Erratum status: not checked.
# - Released code: none is cited in the paper.
# - Spec: `docs/design/research/model-specs/13_starruss_myxobacteria.md` (§2 mechanics, §5
#   targets, §7 ambiguities, §8b inferred values and rules). The paper's equations, quotes and
#   figure values on this page are taken from it.
# - Reproducibility grade: **B**. Table I gives every energy; the lattice size, the run
#   lengths and the length of θ are not stated.
#
# ### The model, term by term
#
# | Paper | Statement |
# |---|---|
# | Eq. (1), p.272: a rod of ordered segments | `cluster`, `ν(cell)` and `@relationship chain(cell, cell) ordered = true` |
# | Eq. (5), p.274: λ (a − A)² | `cells(segment) => λ * (volume - A)^2` |
# | Eq. (6), p.274: J_CM, J_SS, J_CC | `contacts => ifelse(…, J_SS, J[kind, neighbor_kind])` |
# | Eq. (4), p.273: ζ (distance − D)² | `links(chain) => ζ * (distance - D₀)^2` |
# | Eqs. (2) and (3), p.273: ξ / R² | `angles(chain) => ξ * curvature^2` |
# | Eqs. (8) to (10), p.274–275 | `@drive copy => -ω * (θ_dot(old, …) + θ_dot(new, …))` |
# | p.275, footnote 4: centers across the periodic edge | `separation`, `distance` and `curvature` take the nearest image |
# | p.274: copies from a nearest neighbor | `proposal = Hex(1)` |
# | Eq. (7), p.274 | `@sweep Metropolis(; temperature = kT)` |
#
# Tests compute the energy, the change of every copy and the propulsion from the ownership
# alone (`lib/PottsModels/test/starruss_tests.jl`).
#
# ### Parameters

let p(k) = getp(prob, k)(prob), J = getp(prob, :J)(prob) #hide
    Markdown.parse( #hide
        """ #hide
        | Symbol | Value | Units | Meaning | Source | Status | #hide
        |---|---|---|---|---|---| #hide
        | A | $(p(:A)) | sites | area of a segment | Table I, p.276 | stated | #hide
        | D (`D₀`) | $(round(p(:D₀); digits = 3)) | site spacings | distance of segment centers, √A | Table I | stated | #hide
        | λ | $(p(:λ)) | E | area strength | Table I | stated | #hide
        | ζ | $(p(:ζ)) | E | length strength | Table I | stated | #hide
        | ξ | $(p(:ξ)) | E | bending strength | Table I | stated | #hide
        | ω | $(p(:ω)) | E | propulsion | Table I | stated | #hide
        | kT | $(p(:kT)) | E | temperature | Table I | stated | #hide
        | J_CM | $(J[1, 2]) | E | rod–medium contact | Table I | stated | #hide
        | J_CC | $(J[2, 2]) | E | rod–rod contact | Table I | stated | #hide
        | J_SS | $(p(:J_SS)) | E | neighboring segments of a rod | Table I | stated | #hide
        | s | 8, and 3 to 20 | – | segments per rod | Table I; Fig. 5 caption | stated; the set is derived | #hide
        | κ | (√3/2) s | – | length over width | positions of the points in Figs. 5 and 8 (P-S3) | derived | #hide
        | cluster distance, angle | 8, π/4 | sites, rad | Eqs. (11), (12) | p.281 | stated | #hide
        | density | 0.1, 0.2, 0.3 | – | share of the surface | Fig. 8 caption | stated | #hide
        | rods | 100 | – | cluster runs | Fig. 6, p.280 | stated for Fig. 6 | #hide
        | lattice | √(12 · 100 s / density) a side, hexagonal, periodic | sites | domain | size not stated (P-S5) | derived | #hide
        """ #hide
    ) #hide
end #hide

# E is the paper's energy unit. The paper's Fig. 3 gives about 0.047 s for one MCS.
#
# ### Protocol, seeds and ensembles
#
# - **Seeds.** 1 to 15 for the tracks, 1 to 10 for the relaxation, 1 to 5 for the held heads,
#   1 to 3 for the pilot. Rod starts come from the seed 13 000 000 + 1000 × seed, and from the
#   next one when the rods do not fit.
# - **Tracks.** 20 000 MCS on a 120² lattice, the center of the rod every 10 MCS.
# - **Speed and efficiency.** By the registered rule the interval (10, 100 or 1000 MCS) and
#   the path length (90, 180 or 360 sites) are those that fit the paper best: 1000 MCS and
#   360 sites.
# - **Clusters.** Sampled every 500 MCS after the warm-up.
# - **Scripts**, in `lib/PottsModels/reproductions/data/13/scripts/`: `protocol.jl` (runs and
#   rules), `run.jl`, `evaluate.jl`, `pieces.jl` and `report.jl` (this record).
#
# The registered cluster runs, on 16 CPU threads or on an AMD GPU (each point of the figure is
# one batch), and the stiffness scan:
#
# ```
# julia -t 16 --project=lib/PottsModels/test \
#     lib/PottsModels/reproductions/data/13/scripts/run.jl population --out <dir>
# julia -t 8 --project=lib/PottsModels/test \
#     lib/PottsModels/reproductions/data/13/scripts/run.jl population --out <dir> --alg rocm
# julia -t 16 --project=lib/PottsModels/test \
#     lib/PottsModels/reproductions/data/13/scripts/run.jl xi --out <dir>
# ```
#
# Before a GPU sweep, `benchmark/kinetics/rods.jl` must show that `CheckerboardCPM` moves the
# rods there as `SequentialCPM` does. On the CPU the speed passes its rule (within 5 %), and a
# control with 20 % less propulsion fails it (`kinetics_cpu.tsv`).
#
# The review of this record made the ROCm run, 24 runs for each solver. `CheckerboardCPM`
# against `SequentialCPM`: speed 0.986, alignment 1.001, rod length 1.000, split segments
# 1.006. The share in the largest cluster is 0.990, but its 95 % interval, 0.859 to 1.141,
# is too wide to decide. More runs are needed before a GPU sweep can replace the CPU runs.
# The device tests passed (8 of 8), the device code has no Float64 and no runtime calls, and
# a warm `step!` allocates 0 bytes. The tables of that run are not in this record.
#
# ### Open questions for the authors
#
# From spec 13 §8b.3; none has been asked.
#
# - Q-S1, Q-S6: how many segments do the rods of Figs. 2, 4 and 6 have, and which density and
#   length has the stiffness scan of Fig. 8?
# - Q-S2: which neighbors count as "second-nearest"?
# - Q-S3: were there 100 cells at every density of Fig. 8?
# - Q-S4: is κ = (√3/2) s?
# - Q-S5: do segments of one rod that are not neighbors pay the energy of two rods?
# - Q-S7: how was the head of Fig. 3 held?
# - Q-S8: what were the warm-up, the sampling and the interval of the speed? After this record
#   also: has θ in Eq. 9 length 1?
#
# ### How to cite
#
# Cite the 2007 paper for the model, and PottsDynamics.jl for this implementation. This is an
# independent reimplementation; it has not been reviewed or endorsed by the authors.
#
# ### Changelog
#
# | Date | Change | Reason |
# |---|---|---|
# | 2026-12-29 | first record and page | – |
# | 2026-12-29 | efficiency: number of runs; ROCm; hashes and seeds | review |
#
# ```@raw html
# </details>
# ```
