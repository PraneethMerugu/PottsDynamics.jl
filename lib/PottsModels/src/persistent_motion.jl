"""
    PersistentMotion(; name, lattice = (8, 8), persistence_strength = 40.0,
        persistence_memory = 0.8)

A base model that makes every cell keep its direction of motion. Add it to a model with
`@extend`:

```julia
@potts_model Walker begin
    @kinds medium cell
    @extend persistence_strength, polarity = persistence = PersistentMotion()
    @lattice Lattice((60, 60); boundary = Periodic(), neighborhood = Moore(1))
    @energy cells(cell) => (volume - 40.0)^2 + (surface - 40.0)^2
    @sweep Metropolis(; temperature = 10.0)
end
```

Each cell has a polarity `p`, a running mean of the change `Δx` of its centroid in one MCS.
After each MCS, `p ← m p + (1 - m) Δx`, with `m = persistence_memory`. The drive
`DirectedMotion(polarity; strength = persistence_strength)` then favors copies along `p`.
`Δx` is the minimum image on a periodic axis. A weight `m` holds for about `-1/log(m)` MCS
(4.5 MCS for 0.8); this is the memory of `p`, not a measured persistence time of the cell.

This is a building block, not a published model. It has no energy and no cell kind. Its
lattice and sweep are placeholders, because a model needs both: give the extension its own
`@lattice` and `@sweep`. The lattice must be square or cubic (`Square()`). Give the
extension an energy that keeps a cell in one piece, such as the surface term above: the
centroid of a cell in pieces does not follow its motion.

# Keywords
- `name::Symbol`: the system name (`@extend` and `@named` pass it).
- `lattice = (8, 8)`: the size of the placeholder lattice (structural). Its length sets the
  number of components of `polarity`: for a 3D model, pass three sizes. An extension whose
  lattice has another number of axes is refused.
- `persistence_strength = 40.0`: the strength of the drive, an energy per copy.
- `persistence_memory = 0.8`: the weight of the old polarity, from 0 to 1.

# Variables
- `polarity(cell)`: the polarity `p`, a vector in lattice units per MCS. An initial value
  sets the first direction.
- `centroid_before(cell)`: the centroid at the end of the last MCS.
- `centroid_known(cell)`: 1 when `centroid_before` holds a centroid of this cell, else 0. At
  0 the next MCS records the centroid and leaves `polarity` as it is.

A division moves the centroids of both daughters at once. Give each `@divide` rule
`centroid_known => 0.0`, so that this jump does not enter `polarity`. Both daughters then
keep the polarity of the parent; add `polarity => [0.0, 0.0]` to reset it.

Any other change of the sites of a cell also counts as motion. `@remove … sites => ref`
gives the sites of a removed cell to another cell, and `@create` can take sites from a cell;
the centroid of that cell jumps, and the jump enters its polarity.

# Returns
- `PottsSystem`: the base model.

# Examples
```jldoctest
julia> using PottsModels, PottsDynamics

julia> PersistentMotion(; name = :persistence) isa PottsSystem
true
```
"""
@potts_model PersistentMotion begin
    @structural_parameters begin
        lattice = (8, 8)
    end
    @kinds medium
    @parameters begin
        persistence_strength = 40.0
        persistence_memory = 0.8
    end
    @variables begin
        polarity(cell)[1:length(lattice)] = zeros(length(lattice))
        centroid_before(cell)[1:length(lattice)] = zeros(length(lattice))
        centroid_known(cell) = 0.0
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = Moore(1))
    @drive DirectedMotion(polarity; strength = persistence_strength)
    @after_mcs begin
        polarity ~ [
            ifelse(
                Pre(centroid_known) > 0,
                persistence_memory * Pre(polarity[k]) + (1 - persistence_memory) *
                    minimum_image(centroid(k) - Pre(centroid_before[k]), k),
                Pre(polarity[k])
            ) for k in 1:length(lattice)
        ]
        centroid_before ~ [centroid(k) for k in 1:length(lattice)]
        centroid_known ~ 1.0
    end
    @sweep Metropolis(; temperature = 1.0)
end
