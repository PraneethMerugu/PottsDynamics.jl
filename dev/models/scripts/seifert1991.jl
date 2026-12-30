# # Vesicle shapes and adhesion
#
# This is the script of the PottsDynamics.jl page <https://praneethmerugu.github.io/PottsDynamics.jl/dev/models/seifert1991/>.
#
# - **Packages:** `PottsDynamics`, `PottsModels`, `CairoMakie`. Install: <https://praneethmerugu.github.io/PottsDynamics.jl/dev/#Quickstart>.
# - **Run it:** `julia --project=. seifert1991.jl`. Movies go to the folder `seifert1991`. To
#   see the figures too, run it in an editor or a notebook.
# - **Open it as a notebook:** `slate seifert1991.jl`, with KaimonSlate
#   (`pkg> app add KaimonSlate`).
#
# A vesicle is a closed bag of membrane. The membrane resists bending, its length is fixed,
# and so is the area it encloses. These three facts alone make a deflated vesicle biconcave,
# as a red blood cell is, and set how it sits on a sticky wall. Seifert (1991) solved the
# problem in two dimensions, so a simulation can be compared with exact shapes.
#
# **Paper:** Seifert, "Adhesion of vesicles in two dimensions", *Phys. Rev. A* **43**,
# 6803–6814 (1991), doi:[10.1103/PhysRevA.43.6803](https://doi.org/10.1103/PhysRevA.43.6803).
# **Constructor:** `SeifertVesicle`. **Checked against the paper:** short runs of one lattice
# size, against numerical solutions of the paper's equations. This is not a full
# reproduction.
#
# ## Quickstart
#
# The reduced area $\nu = 4\pi A / L^2$ compares the area with that of a circle of the same
# contour length. A vesicle is deflated from $\nu = 0.95$ to 0.52, and the last run has no
# bending energy. Each run starts warm, so that the contour moves, and is then cooled:

using PottsDynamics, PottsModels, CairoMakie

@named vesicle = SeifertVesicle()
algorithm = SequentialCPM(; skip_interior = true)
function relax(sys, start; T, steps, replicate = 1, every = 250)
    prob = PottsProblem(sys, [start; :T => 4.5], (0, 3000); seed = replicate)
    warm = solve(prob, algorithm; save_everystep = false).u[end]
    cold = remake(prob; u0 = warm, p = [:T => T], tspan = (0, steps), seed = 100 + replicate)
    return solve(cold, algorithm; saveat = (steps ÷ 2):every:steps, save_start = false)
end
function free(ν, B; replicate = 1)
    start = [seifert_state(vesicle; ν); :B => B]
    return relax(vesicle, start; T = 0.8, steps = 40_000, replicate)
end
cases = [(0.95, 60.0), (0.78, 60.0), (0.52, 60.0), (0.52, 0.0)]
runs = [free(ν, B) for (ν, B) in cases]

fig = Figure(size = (840, 240))
for (j, (sol, (ν, B))) in enumerate(zip(runs, cases))
    ax = Axis(fig[1, j]; title = "ν = $ν, B = $(round(Int, B))", aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(
        ax, sol; index = length(sol.t), color = :kind, boundaries = false,
        medium_color = :white
    )
end
fig

# Each panel is the last state of one run, not a mean. The waist moves slowly, so single runs
# at $\nu = 0.52$ differ: see the means [below](https://praneethmerugu.github.io/PottsDynamics.jl/dev/models/seifert1991/#Free-shapes).
#
# ## The model at a glance
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Bending energy $\frac{\kappa}{2} \oint C^2 ds$ | Eq. (2.1) | `Bending(vesicle; modulus = B, reach = 6)`, with $\kappa = 2B$ |
# | Fixed area | Eq. (2.3) | `Volume(vesicle; …)` |
# | Fixed contour length | Sec. II A | `cells(vesicle) => λ_L * (surface(; per_length = true) - L₀)^2` |
# | Adhesion to a wall | Eq. (3.1) | `contacts(; per_length = true) => …`, with the kind `wall[frozen]` |
# | One piece, no holes | | `connectivity(vesicle; rule = Simple())` |
#
# The complete model:

@potts_model Vesicle begin
    @structural_parameters lattice = (100, 100)
    @kinds medium vesicle wall[frozen]
    @parameters begin
        A₀ = 1000.0                                # area
        L₀ = 126.9                                 # contour length: ν = 0.78
        λ_A = 0.2
        λ_L = 1.0
        B = 60.0                                   # κ = 2B (Eq 2.1)
        W = 0.0                                    # adhesion per unit length (Eq 3.1)
        T = 0.8
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = NeighborOrder(4))
    @neighborhoods proposal = NeighborOrder(1)
    @energy begin
        Volume(vesicle; target = A₀, strength = λ_A)
        cells(vesicle) => λ_L * (surface(; per_length = true) - L₀)^2
        PottsDynamics.Bending(vesicle; modulus = B, reach = 6)              # Eq 2.1
        contacts(; per_length = true) => ifelse(                            # Eq 3.1
            ((kind == vesicle) & (neighbor_kind == wall)) |
                ((kind == wall) & (neighbor_kind == vesicle)), -W, 0.0
        )
    end
    @constraint connectivity(vesicle; rule = Simple())
    @observed begin
        nx(site) ~ boundary_normal(site)[1]
        ny(site) ~ boundary_normal(site)[2]
    end
    @sweep Metropolis(; temperature = T)
end

# `Vesicle` is the source of `SeifertVesicle` under another name, so that you can edit it.
#
# ## Free shapes
#
# `seifert_shape` solves the paper's shape equations. The waist is the thickness in the
# middle, and the lobe the largest thickness. Each point is the average over the second half
# of one run, with four runs for each case:

average(f, sol) = sum(u -> f(seifert_observables(ownership(u))), sol.u) / length(sol.u)
νs = 0.46:0.02:0.96
exact = [(s = seifert_shape(ν); s.waist / s.lobe) for ν in νs]
fig = Figure(size = (560, 300))
ax = Axis(fig[1, 1]; xlabel = "reduced area ν", ylabel = "waist / lobe")
lines!(ax, νs, exact; label = "Seifert (1991)")
for (sol, (ν, B)) in zip(runs, cases)
    several = [r == 1 ? sol : free(ν, B; replicate = r) for r in 1:4]
    ratios = [average(o -> o.ratio, s) for s in several]
    style = B > 0 ? (; color = :black) : (; color = :orangered, marker = :xcross)
    scatter!(ax, fill(ν, 4), ratios; style..., label = "B = $(round(Int, B))")
end
axislegend(ax; position = :rb, unique = true)
fig

# The exact shape is flat on top at $\nu = 0.82$. Between 0.82 and 0.75 the waist is at
# most 2.4 % thinner than the lobes, so the vesicle looks like an ellipse. At $\nu = 0.52$
# the ratio is 0.67 ± 0.09, the mean ± standard deviation over 24 runs (12 seeds, two starts
# each). Single runs lie between 0.56 and 0.89, and the exact shape has 0.66. Without a
# bending energy the contour is rough and has no fixed shape.
#
# ## A vesicle on a wall
#
# Where the membrane leaves the wall, bending and adhesion balance (Eq. 3.6). The curvature
# there is $C = \sqrt{2W/\kappa}$, whatever the size of the vesicle. With $\kappa = 2B$ that is
# $\sqrt{W/B}$. `boundary_normal` gives the direction of the contour, and
# `seifert_contact_curvature` the curvature. That is a fit over the first 5 sites above the
# wall, so the exact contour is measured in the same way:

rows, area, ν = 8, 1571, 0.8
@named adhering = SeifertVesicle(; lattice = seifert_dims(area; ν, wall = rows))
adhesion = mtkcompile(adhering)
curvatures = [0.07, 0.1, 0.14, 0.17, 0.2]          # √(W/B)
bound = map(curvatures) do C
    start = seifert_state(adhering; area, ν, wall = rows)
    return relax(adhesion, [start; :W => 60 * C^2]; T = 1.0, steps = 40_000)
end
function contact_curvature(sol)
    nx, ny = sol[adhesion.nx], sol[adhesion.ny]
    contours = [
        seifert_contour(ownership(u), nx[i], ny[i]) for (i, u) in enumerate(sol.u)
    ]
    return seifert_contact_curvature(contours; base = rows + 0.5)
end

fig = Figure(size = (840, 300))
ax = Axis(fig[1, 1]; title = "√(W/B) = 0.14", aspect = DataAspect())
hidedecorations!(ax)
pottsplot!(
    ax, bound[3]; index = length(bound[3].t), color = :kind, boundaries = false,
    medium_color = :white
)
ax = Axis(fig[1, 2]; xlabel = "√(W/B)", ylabel = "contact curvature")
lines!(ax, [0.05, 0.21], [0.05, 0.21]; color = :gray, linestyle = :dash, label = "√(W/B)")
radius = sqrt(area / (π * ν))
estimates = map(curvatures) do C
    shape = seifert_shape(ν; w = 0.972 * C^2 * radius^2 / 2, radius)
    return seifert_contact_curvature([shape.contour]; base = 0)
end
lines!(ax, curvatures, estimates; label = "exact shape, same estimate")
scatter!(ax, curvatures, contact_curvature.(bound); color = :black, label = "model")
axislegend(ax; position = :rb)
fig

# ## Thermal fluctuations
#
# At a finite temperature the contour of a round vesicle fluctuates. A line tension $\tau$
# suppresses a mode of the wave number $q$ as $q^{-2}$, and bending as $q^{-4}$ (from Eq. 5.1).
# Bending wins above $q = \sqrt{\tau / 2B}$. With `L₀ = 0` the constraint on the length is a
# line tension:

R, τ, T, modes = 45, 1.0, 2.0, 5:14
@named round_vesicle = SeifertVesicle(; lattice = (120, 120))
disk = seifert_state(round_vesicle; area = π * R^2, ν = 1, stretch = 1)
fluctuating = [:A₀ => π * R^2, :L₀ => 0.0, :λ_L => τ / (4π * R), :T => T]
prob = PottsProblem(round_vesicle, [disk[1:2]; fluctuating], (0, 60_000); seed = 1)

fig = Figure(size = (560, 340))
ax = Axis(
    fig[1, 1]; xscale = log10, yscale = log10, xlabel = "wave number q = k / R",
    ylabel = "⟨a² + b²⟩", xticks = [0.1, 0.15, 0.2, 0.3]
)
for (B, color) in ((60.0, :black), (0.0, :orangered))
    sol = solve(
        remake(prob; p = [:B => B]), algorithm; saveat = 5000:50:60_000, save_start = false
    )
    spectrum = seifert_spectrum([ownership(u) for u in sol.u], modes; radius = R)
    theory = [seifert_fluctuations(k; radius = R, B, T, tension = τ) for k in modes]
    lines!(ax, modes ./ R, theory; color)
    scatter!(ax, modes ./ R, spectrum; color, label = "B = $(round(Int, B))")
end
axislegend(ax; position = :lb)
fig

# The lines have no fitted parameter. The exponents over the modes 5 to 14, without 8 and 12,
# are (mean ± standard deviation over 24 runs, one for each of 24 seeds, the same seeds for
# both values of `B`):
#
# | `B` | Exponent, model | Standard error | Exponent, theory |
# |--:|--:|--:|--:|
# | 0 | −2.22 ± 0.20 | 0.04 | −2.03 |
# | 60 | −3.27 ± 0.10 | 0.02 | −3.65 |
#
# Bending makes the spectrum much steeper, but neither exponent agrees with the theory: the
# differences are 4.6 and 19 standard errors. Without bending every mode lies above the
# theory, by 15 to 55 %. With it the modes 13 and 14 lie 30 and 36 % above. The mode 8, left out
# of the fit with the other multiples of 4, is 1.5 times the theory at `B = 60`. We have not
# isolated a cause of these differences. The theory itself has no pure $q^{-4}$ in this range.
#
# ## Limits of the comparison
#
# The means on this page come from more runs than it shows. The script `figure3.jl` in
# `lib/PottsModels/reproductions/data/S3/scripts` makes them, and `figure3-2026-12-30` beside
# it holds every run.
#
# - The paper minimizes the energy. The runs have a temperature, and the shapes match only
#   when the persistence length $2B/T$ is much larger than the vesicle. At `T = 4.5` the
#   waist of the vesicle of $\nu = 0.52$ is about 40 % too thick.
# - Weak adhesion bends the contour too much: the contact curvature is 12 % above the exact
#   one at $\sqrt{W/B} = 0.1$ and 25 % above at 0.07. The contact is 5 to 10 sites too long.
#   Possible causes, not isolated: the contact energy reaches two sites, so it is not a pure
#   contact potential, and the bending weights of reach 6 have a small tension that depends on
#   the direction of the contour.
# - The bending energy of one painted shape can be far off: for a disk of radius 15 to 30 the
#   standard deviation between its places on the lattice is about `0.1 B`. Averaged over 256 places of a disk
#   between the sites, it differs from $2\pi B / R$ by 0.2 % at $R = 15$, 1.8 % at 20 and 5 % at
#   30.
# - The fluctuation spectra are steeper (`B = 0`) and less steep (`B = 60`) than the theory.
#
# ## Reference
#
# Docstrings, in the REPL: `?SeifertVesicle`, `?seifert_dims`, `?seifert_state`, `?seifert_reduced_area`, `?seifert_shape`, `?seifert_observables`, `?seifert_contour`, `?seifert_contact_curvature`, `?seifert_spectrum`, `?seifert_fluctuations`.
