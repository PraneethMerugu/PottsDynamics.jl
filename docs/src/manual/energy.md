# [Energy: `@energy`](@id manual-energy)

`@energy` declares the terms of the Hamiltonian ``H``, each as `domain => expression`. PottsDynamics.jl
derives the energy change ``\Delta H`` of every copy from them:

```@example energy
using PottsDynamics
using PottsDynamics.Layouts

@potts_model AllTerms begin
    @kinds medium dark light
    @parameters begin
        λ = 1.0
        V₀ = 25.0
        λₛ = 0.05
        S₀ = 60.0
        λL = 0.5
        J[kind, kind] = [0 16 16; 16 2 11; 16 11 14]
        μ = 0.01
    end
    @variables cue(site) = 0.0
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @energy begin
        cells(dark, light) => λ * (volume - V₀)^2     # area
        cells(dark) => λₛ * (surface - S₀)^2          # perimeter, dark cells only
        cells(light) => λL * (major_length - 8.0)^2   # elongation of light cells
        # adhesion, modulated by a site cue
        contacts => J[kind, neighbor_kind] + 2.0 * (cue + neighbor(cue)) / 2
        sites => μ * position[1] * (kind == dark)     # an external potential on dark cells
    end
    @sweep Metropolis(; temperature = 10.0)
end

@named allterms = AllTerms()
op = layout(Tiling((5, 5); region = (11:30, 11:30), kinds = [:dark, :light]), allterms)
prob = PottsProblem(allterms, op, (0, 50); seed = 1)
sol = solve(prob, SequentialCPM(); save_everystep = false)
total_energy(prob), total_energy(prob, sol.u[end])
```

The domain fixes what is summed over, and which names the expression may use.

| Domain | Sum over | Names in scope |
|:---|:---|:---|
| `cells(k₁, k₂, …)`, `cells` | every live cell of those kinds (all kinds) | `volume`, `surface`, the shape names, `kind`, `id`, cell variables (`x`, or `x[c]`) |
| `contacts`, `contacts(rel)` | every pair of neighboring sites with different owners, once | `kind`, `neighbor_kind`, `owner`, `neighbor_owner`, `weight`; site variables as `x` and `neighbor(x)`; cell variables as `y[owner]`, `y[neighbor_owner]` |
| `sites` | every lattice site | `kind`, `owner`, `position`, site and field variables |
| `links(rel)` | every link of a relationship | `a`, `b`, `distance`, link variables; `volume[a]`, `surface[a]`, the shape names and cell variables of both cells |
| `angles(rel)` (experimental) | each member of an ordered relationship with both neighbors ([Relationships](@ref manual-relationships)) | `pivot`, `a`, `b`, `angle`, `curvature`, and the same quantities of the three cells |
| `interfaces(k₁, k₂)` (experimental) | every pair of touching cells of those kinds, once (2D) | `a`, `b`, `common_surface_area`, `axis_distance`, the shape names and cell variables ([below](#Pairs-of-touching-cells)) |
| `clusters(k…)` | every compartment cluster whose root cell is of kind `k` | `cluster_volume`, `cluster_surface` |

The **shape names** are `major_length`, `minor_length`, `eccentricity`, `orientation` and `polar_moment`.

- **Each contact pair counts once**, as in CompuCell3D. A contact expression that is not symmetric is
  averaged with its mirror (`kind ↔ neighbor_kind`, `x ↔ neighbor(x)`). A link term is averaged over the
  two orders of `a` and `b` too, but in an ordered relationship `a` is the predecessor.
- **The neighbor's side.** Write `neighbor(x)` for a site or field variable, and `y[neighbor_owner]` for a
  cell variable. `kind′`, `owner′` and `x′` are short for `neighbor_kind`, `neighbor_owner` and
  `neighbor(x)`.

## Library terms

Each library term expands to a term that you can also write by hand, and both generate the
same code.

| Term | Expands to |
|:---|:---|
| `HomophilicAdhesion(m; strength = s)` | `-s * min(m[owner], m[neighbor_owner])` |
| `HeterophilicAdhesion(m₁, m₂; strength = s)` | `-s * (min(m₁[owner], m₂[neighbor_owner]) + min(m₂[owner], m₁[neighbor_owner]))` |
| `AdditiveAdhesion(m; strength = s)` | `-s * (m[owner] + m[neighbor_owner]) / 2` |
| `Aspherity(kinds…; target = α, strength = λ)` | `cells(kinds…) => λ * (surface(; per_length = true) - α * S(volume))^2` |
| `Bending(k; modulus = B, reach = 5)` (experimental) | `contacts(bending_pair_5) => weight * (ifelse(kind == k, B, 0) + ifelse(neighbor_kind == k, B, 0))` ([below](@ref manual-bending)) |

- `Volume(kinds…; target, strength)`, `Surface(kinds…; target, strength)` and `Adhesion(J)` expand to
  the volume, surface and contact terms at the top of this page.
- The three adhesion molecule terms go inside a contact term, as in the example below. Their arguments
  are cell variables, and a positive `strength` lowers the energy of a contact. They are Morpheus's
  `HomophilicAdhesion`, `HeterophilicAdhesion` (both in full saturation) and `AddonAdhesion`. The signs
  differ: see [Adhesion molecules](@ref coming-from-morpheus-adhesion).
- `AdditiveAdhesion` acts on cell–medium contacts too, where the medium reads `m = 0`. For cell–cell
  contacts only, filter it:
  `ifelse((owner != 0) & (neighbor_owner != 0), AdditiveAdhesion(m; strength = s), 0.0)`.
- `Aspherity` is Morpheus's `SurfaceConstraint` with `mode = "aspherity"`. It is
  a complete term, like `Volume`. `S(V)` is the boundary of a disk of area `V` in 2D
  (`2√(πV)`) or the surface of a ball of volume `V` in 3D (`4π (3V / 4π)^(2/3)`), so
  `target = 1` asks for a round cell. Declare `@lattice` before the term.

```@example energy
@potts_model Cadherins begin
    @kinds medium cell
    @parameters J[kind, kind] = [0 16; 16 14]
    @variables cad(cell) = 1.0
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        Aspherity(cell; target = 1.1, strength = 0.2)
        contacts => J[kind, neighbor_kind] + HomophilicAdhesion(cad; strength = 6.0)
    end
    @sweep Metropolis(; temperature = 10.0)
end

@named cadherins = Cadherins()
op = layout(Tiling((5, 5); region = (11:30, 11:30), kinds = [:cell]), cadherins)
n = length(op[2].second)                       # the number of cells
cad = [isodd(c) ? 2.0 : 0.2 for c in 1:n]      # high and low expressers sort out
prob = PottsProblem(cadherins, [op; cadherins.cad => cad], (0, 50); seed = 1)
total_energy(prob)
```

## [Bending energy (2D)](@id manual-bending)

`Bending(kinds…; modulus = B, reach = 5)` is the energy ``B \oint \kappa^2\,ds`` of the boundary
of each cell of `kinds`, with ``\kappa`` the curvature. It smooths a cell's boundary without a target
length. It is experimental.

```@example energy
@potts_model Droplet begin
    @kinds medium cell
    @parameters begin
        B = 40.0
        T = 10.0
    end
    @lattice Lattice((60, 60); neighborhood = NeighborOrder(4))
    @energy begin
        Volume(cell; target = 340.0, strength = 1.0)
        contacts => 1.0
        Bending(cell; modulus = B, reach = 5)
    end
    @sweep Metropolis(; temperature = T)
end

@named droplet = Droplet()
σ = [((x - 30.5) / 18)^2 + ((y - 30.5) / 6)^2 <= 1 ? 1 : 0 for x in 1:60, y in 1:60]
prob = PottsProblem(droplet, [ownership => σ, kind => [:cell]], (0, 100); seed = 1)
bending = total_energy(prob) - total_energy(remake(prob; p = [:B => 0.0]))
```

The term is a weighted sum over pairs of sites. Its weights are the neighborhood
[`PottsDynamics.BendingPair`](@ref)`(reach)`, which the model lists as `bending_pair_<reach>`. The
tension that the weights give a flat wall is zero on average over the directions of the wall. A small
part that depends on the direction remains, at most 1.6 % of `B` per unit length (square, `reach = 5`),
0.9 % (square, `reach = 6`) and 1.3 % (hexagonal).

| Lattice | `reach` | Neighbors per copy |
|:---|:---|:---|
| square | 5 | 80 |
| square | 6 | 112 |
| hexagonal | 5 | 90 |

Other reaches, 3D lattices and a `spacing` that differs between the axes are errors.

- **A wall between two cells counts twice.** The energy is counted per cell, as `Volume` and `Surface`
  are. The modulus that a wall feels is therefore:

  | Wall | Modulus of the wall |
  |:---|:---|
  | cell–medium | `B` |
  | cell–cell, both kinds listed | `2B` |
  | cell–cell, one kind listed | `B` |

- **A large modulus freezes the boundary.** Above a limit, a cell stops relaxing on the time scale of the
  tension, or keeps a shape that is not round. In runs of single droplets at `T = 10`, the largest
  modulus that passed was:

  | Table | Largest modulus of a wall, divided by `T` | `B / T` for droplets | `B / T` in a tissue |
  |:---|:---|:---|:---|
  | square, `reach = 5` | 7.5 | 7.5 | 3.75 |
  | square, `reach = 6` | 15 | 15 | 7.5 |
  | hexagonal, `reach = 5` | 7.5 | 7.5 | 3.75 |

  The tissue column is half of the droplet column, because a wall between two cells feels `2B`.
  PottsDynamics does not check the limit, since `B` and `T` can change during a run.
- **The modulus** is a number, a parameter, `B[kind]` for a kind vector, or a cell variable for a value
  per cell. Each cell uses its own value on its side of a wall.
- **Units.** The weights are in lattice units. `B` has the unit of the other energies and stands for energy
  times site length. Divide a physical modulus in J·m by the length of a site.
- **`Closed()` boundaries.** Pairs that leave the lattice are dropped, so each end of a wall at the edge
  of the domain adds an energy. On a square lattice with `reach = 5` it is about `0.9 B` for a wall
  perpendicular to the edge, `1.4 B` for a wall at 45° to it, and `2.2 B` for a diagonal wall into a
  corner.
- **By hand.** With `@neighborhoods bend = BendingPair(5)`, the term `contacts(bend) => B * weight` counts
  every wall once. Always write `weight`: without it, the term is a plain contact energy.

## [Lags in energies](@id lag-in-energies)

An energy term can read a past value of its own cells and sites. `lag(x, k)` is the value of `x` at the
end of the MCS `k` before the current one, and `window_mean(x, n)` is the mean over the last `n` MCS:

```julia
@energy begin
    cells => λ * (volume - V₀)^2
    cells => μ * (volume - lag(volume, 1))^2     # resists a fast change of volume
end
```

`x` is a variable, `volume`, `surface` or a shape name: `lag(u[owner], 1)` in a contact term,
`lag(eccentricity[a], 2)` in a link term. A lag is constant during an MCS, so ``\Delta H`` stays exact.

- **New cells.** A cell made during the run reads its value at birth until its first MCS boundary.
- **Continuing from a saved state.** Start at its time:
  `remake(prob; u0 = sol.u[i], tspan = (sol.t[i], t_end))`. With the original `tspan[1]`, the clock is
  reset and the lags can read the values of other MCS.
- **Cost.** Each lagged quantity stores as many past values as its largest lag. `lag(surface, k)` turns on
  surface tracking. The shape names store one value per cell and MCS: the moment tensor is
  decomposed once per cell at the MCS boundary, not in each copy attempt. In 3D, a lagged shape
  name therefore costs much less in an energy than the current one.

## Compartments

Cells can form **clusters**, for example a nucleus and its cytoplasm. Give each cell a
cluster id in the operating point (`cluster => groups`, equal ids form one cluster). A
cluster is named by its lowest live member, the root. Contact terms can read
`cluster[owner] == cluster[neighbor_owner]`, and `clusters(k) => …` terms read the cluster's total
`cluster_volume` and `cluster_surface`:

```@example energy
@potts_model Compartments begin
    @kinds medium cytoplasm nucleus
    @parameters begin
        J[kind, kind] = [0 16 16; 16 14 30; 16 30 14]
        V₀[kind] = [0.0, 48.0, 16.0]
    end
    @lattice Lattice((30, 30); neighborhood = Moore(1))
    @energy begin
        cells => (volume - V₀[kind])^2
        contacts => ifelse(cluster[owner] == cluster[neighbor_owner], 2.0, J[kind, neighbor_kind])
        clusters(cytoplasm) => (cluster_volume - 64.0)^2
    end
    @sweep Metropolis(; temperature = 10.0)
end

σ = zeros(Int32, 30, 30)
σ[5:12, 5:12] .= 1; σ[7:10, 7:10] .= 3              # cell 1 with nucleus 3
σ[16:23, 16:23] .= 2; σ[18:21, 18:21] .= 4          # cell 2 with nucleus 4
@named comp = Compartments()
prob = PottsProblem(comp, [ownership => σ, kind => [:cytoplasm, :cytoplasm, :nucleus, :nucleus],
                           cluster => [1, 2, 1, 2]], (0, 50))
sol = solve(prob, SequentialCPM(); save_everystep = false)
sol[:cluster_volume][end]
```

`@divide clusters(k) …` divides a whole cluster; see [Lifecycle](@ref manual-lifecycle).

## Pairs of touching cells

`interfaces(k₁, k₂; max_neighbors = 16) => E` is experimental. It sums `E` over each pair of cells that
touch, on 2D lattices:

- `common_surface_area` is the number of neighboring site pairs between the two cells. So
  `interfaces(cell, cell) => common_surface_area * J` equals the cell–cell part of `contacts => J`.
- `axis_distance(a, interface_centroid)` is the distance of the mean contact point from the long axis of
  `a`.
- Reads of a cell are indexed: `eccentricity[a]`, `α[kind[a]]`.
- `interface_links`, a version per link, is a reserved name and not available yet.

This is the contact-geometry term of Zajac et al.:

```julia
interfaces(cell, cell) => -common_surface_area *
    (α[kind[a]] * eccentricity[a] * axis_distance(a, interface_centroid)) *
    (α[kind[b]] * eccentricity[b] * axis_distance(b, interface_centroid))
```

On a GPU, the energy change of this term is not exact by default. See
[Known issues](@ref known-issues) for the size of the error and the setting that avoids it.

## [Limits](@id energy-limits)

| Not allowed in an energy | Do this |
|:---|:---|
| `centroid`, `integral`, `rand()` | use a drive with `displacement(c, k)` for motility that depends on the centroid |
| a shape name in a contact or site term, such as `eccentricity[owner]` | read `lag(eccentricity[owner], 1)` (in 3D, see the tip below), or a fold over the cells |
| in a link or angle term, a cell variable that an `@on_copy` update writes | write it in `@after_mcs` |
| `lag` of another cell (`volume[partner]`, `volume[3]`), of `integral(…)`, `kind` or `centroid(…)` | store the value in a cell variable |
| a fold over a neighborhood that reads what a copy changes: `owner[n]`, `kind[n]`, `volume[owner[n]]` | use a `@drive` to react to the cells around a copy |

- **Folds over a neighborhood**, such as `volume * sum(q[n] for n in far(40))`, may read static site
  variables, parameters, `id`, and the cell's own quantities without an index (`volume`, not
  `volume[id]`). The site that the fold starts from must be static. Folds over `cells` and `sites` have no
  such limit.
  A `sites` term may hold such a fold too: `sites => J[kind] * sum(q[n] for n in Moore(1)(site))`.
- **Per-kind parameters** of a term's own cells, such as `α[kind[a]]` in a link, angle or `interfaces`
  term, are allowed: a copy does not change the kind of a cell.
- **`window_mean`** includes the current value, so it follows the rules of that value: a contact term
  refuses `window_mean(volume[owner], 2)` as it refuses `volume[owner]`.
- **`interfaces`** needs an unweighted `contact` neighborhood. A cell that touches more than
  `max_neighbors` cells in one MCS stops the run with a message that names the keyword. The count
  includes every cell that it touched during the MCS. In a round of events (`@divide`, `@remove`,
  `@create`, `@convert_sites`), it includes the neighbors from before and after the events. So choose
  `max_neighbors` larger than the number of neighbors at one time, with more margin in a tissue that
  divides or loses cells. On a GPU, a loop of `step!` reports it at the next read of the state or of
  `integ.stats` ([Running a problem](@ref manual-problems)).

!!! tip "3D: store a shape once per MCS"
    In 3D, `lag(eccentricity[owner], 1)` in a contact or site term computes the eigenvalues of a 3×3
    matrix at each read, for every neighbor of every copy attempt. If one value per MCS is enough, store
    it in a cell variable. The term then only reads a number, which is much faster:

    ```julia
    @variables ecc(cell) = 0.0
    @after_mcs ecc ~ eccentricity
    @energy contacts => J[kind, neighbor_kind] - κ * ecc[owner] * ecc[neighbor_owner]
    ```

    The first MCS reads the start value, so set `ecc` in the problem if it matters. By default the
    lifecycle rules run after `@after_mcs`: in the next MCS a daughter reads its mother's value, and a
    cell that gained or lost sites in an event reads its value from before the event.
