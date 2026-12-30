# # Swarming rods
#
# This is a short tour of the model on the PottsDynamics.jl page <https://praneethmerugu.github.io/PottsDynamics.jl/dev/published/13_starruss/>.
#
# - **Packages:** `PottsDynamics`, `PottsModels`, `CairoMakie`. Install: <https://praneethmerugu.github.io/PottsDynamics.jl/dev/#Quickstart>.
# - **Run it:** `julia --project=. starruss.jl`. Movies go to the folder `starruss`. To
#   see the figures too, run it in an editor or a notebook.
# - **Open it as a notebook:** `slate starruss.jl`, with KaimonSlate
#   (`pkg> app add KaimonSlate`).
#
# *Myxococcus xanthus* is a rod-shaped bacterium that glides along its long axis. Starruß and
# coworkers (2007) showed in simulations that such rods need no signal to move together: if
# they are stiff, long enough, and only push each other aside, they line up and swarm.
#
# **Paper:** Starruß, Bley, Søgaard-Andersen and Deutsch, "A New Mechanism for Collective
# Migration in *Myxococcus xanthus*", *J. Stat. Phys.* **128**, 269–286 (2007),
# doi:[10.1007/s10955-007-9298-9](https://doi.org/10.1007/s10955-007-9298-9).
# **Constructor:** `StarrussMyxobacteria`. **Checked against the paper:** provisional. Most
# checks of a single rod fail, since our rods are too fast and too straight, and the clusters
# are checked in short pilot runs only.
#
# ## Quickstart
#
# Forty rods of 8 segments cover 30 % of the surface. They run for 2000 MCS, with propulsion
# and without it (`ω = 0`). The two runs take about 12 s after compilation (AMD Ryzen AI Max+
# 395, one CPU thread):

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
# A rod is a chain of small Potts cells, its segments, ordered from head to tail.
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Contacts; rods push each other aside | Eq. (6) | `contacts => ifelse(…, J_SS, J[kind, neighbor_kind])` |
# | Area of a segment | Eq. (5) | `cells(segment) => λ * (volume - A)^2` |
# | Length of a rod | Eq. (4) | `links(chain) => ζ * (distance - D₀)^2` |
# | Stiffness of a rod | Eqs. (2) and (3) | `angles(chain) => ξ * curvature^2` |
# | Propulsion to the head | Eqs. (8) to (10) | `@drive copy => -ω * (…)` |
#
# The complete model:

@potts_model Rods begin
    @structural_parameters begin
        lattice = (220, 220)                       # 100 rods of 8 segments at 20 %
        contact_shell = NeighborOrder(2)           # shells 1 and 2, 12 sites
        chord = :unit                              # or :raw (Eq 9)
    end
    @kinds medium segment
    @parameters begin
        A = 12.0                                   # target area of a segment (Table I)
        D₀ = sqrt(A)                               # target centroid distance (Table I)
        λ = 0.7                                    # area strength
        ζ = 35.0                                   # length strength (Eq 4)
        ξ = 300.0                                  # bending strength (Eq 3)
        ω = 0.5                                    # propulsion (Eq 10)
        kT = 0.8                                   # temperature (Eq 7)
        J_SS = 0.3                                 # adjacent segments of one rod (Eq 6)
        J[kind, kind] = [0.0 1.0; 1.0 3.0]         # J_CM = 1, J_CC = 3
    end
    @variables ν(cell) = 0.0                       # position in the rod: 1 is the head
    @relationship chain(cell, cell) ordered = true
    @lattice Lattice(
        lattice; geometry = Hexagonal(), boundary = Periodic(),
        neighborhood = contact_shell
    )
    @neighborhoods proposal = Hex(1)

    @energy begin
        cells(segment) => λ * (volume - A)^2                                # Eq 5
        contacts => ifelse(                                                 # Eq 6
            (cluster[owner] == cluster[neighbor_owner]) &
                (abs(ν[owner] - ν[neighbor_owner]) == 1),
            J_SS, J[kind, neighbor_kind]
        )
        links(chain) => ζ * (distance - D₀)^2                               # Eq 4
        angles(chain) => ξ * curvature^2                                    # Eq 3
    end

    chord in (:unit, :raw) || throw(
        ArgumentError(
            "StarrussMyxobacteria: `chord` must be one of :unit, :raw, got $(repr(chord))"
        )
    )
    # Eq 9: the ends of the chord of segment c, its predecessor and its successor. The tail
    # takes the chord of the segment before it, the head that of the segment after it.
    ahead(c) = ifelse(
        alive(prev(chain, c)),
        ifelse(alive(next(chain, c)), prev(chain, c), prev(chain, prev(chain, c))), c
    )
    behind(c) = ifelse(
        alive(next(chain, c)),
        ifelse(alive(prev(chain, c)), next(chain, c), next(chain, next(chain, c))), c
    )
    along(s, x, y) = chord === :raw ? s[1] * x + s[2] * y :
        ifelse(
            s[1]^2 + s[2]^2 > 0,
            (s[1] * x + s[2] * y) / sqrt(max(s[1]^2 + s[2]^2, 1.0e-12)), 0.0
        )
    θ_dot(c, x, y) = along(separation(ahead(c), behind(c)), x, y)
    @drive copy => -ω * (                                                   # Eq 10
        θ_dot(old, direction[1], direction[2]) + θ_dot(new, direction[1], direction[2])
    )
    @constraint no_extinction
    @observed begin
        cx(cell) ~ centroid(1)
        cy(cell) ~ centroid(2)
        θx(cell) ~ θ_dot(id, 1.0, 0.0)
        θy(cell) ~ θ_dot(id, 0.0, 1.0)
    end
    @sweep Metropolis(; temperature = kT)
end

# `Rods` is the source of `StarrussMyxobacteria` under another name, so that you can edit it.
#
# ## Results
#
# The share of the rods in the largest cluster of close and parallel rods, the measure of the
# paper:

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
ax = Axis(fig[1, 1]; xlabel = "MCS", ylabel = "share in the largest cluster")
lines!(ax, gliding.t, largest(gliding); label = "with propulsion")
lines!(ax, still.t, largest(still); label = "without")
axislegend(ax; position = :lt)
fig

# ## Explore
#
# **Make the rods shorter.** The paper finds little collective motion below a length of four
# to five widths, about 5 segments. `starruss_dims` gives the lattice for a density:

@named short = StarrussMyxobacteria(; lattice = starruss_dims(3, 0.3; rods = 40))
start = starruss_state(short; rods = 40, segments = 3, seed = 1)
sol = solve(PottsProblem(short, start, (0, 2000); seed = 1), SequentialCPM(); saveat = 100)
fig, ax, plt = pottsplot(sol; index = 21, color = :cluster, boundaries = false)
fig

# **Make them floppy.** `remake(prob; p = [:ξ => 50.0])` lowers the stiffness from 300.
#
# ## Reference
#
# Docstrings, in the REPL: `?StarrussMyxobacteria`, `?starruss_state`.
