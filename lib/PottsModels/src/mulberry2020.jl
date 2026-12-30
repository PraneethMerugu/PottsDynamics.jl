# The signaling network of Mulberry & Edelstein-Keshet (2020) as a ModelingToolkit
# component. One list of reactions gives the rate equations and the jump process.
module Mulberry2020Network
    using PottsDynamics.ModelingToolkitBase: JumpSystem, Pre, System, @parameters,
        @variables, t_nounits as t, D_nounits as D
    using PottsDynamics.ModelingToolkitBase.JumpProcesses: ConstantRateJump

    # `L` ligand, `R` receptor, `I` cleaved receptor and `E` cadherin of one cell, as
    # numbers of molecules: `Ω` molecules are one unit of the paper's equations. `L_nb` and
    # `R_nb` are the means over the neighbors, in units.
    function network(dynamics::Symbol)
        dynamics in (:ode, :ssa) || throw(
            ArgumentError(
                "Mulberry2020: `dynamics` must be :ode or :ssa, got $(repr(dynamics))"
            )
        )
        @variables L(t) = 0.0 R(t) = 0.0 I(t) = 0.0 E(t) = 0.0
        ps = @parameters begin
            Ω = 1.0
            L_nb = 0.0
            R_nb = 0.0
            l_0 = 0.0
            l_I = 0.0
            r_0 = 0.0
            K_c = 0.0
            K_t = 5.0e-5
            γ = 0.1
            γ_I = 0.5
            I_0 = 200.0
        end
        hill = I^2 / ((Ω * I_0)^2 + I^2)
        reactions = [
            Ω * (l_0 + l_I * hill) => [L => 1],
            Ω * r_0 * (1 + hill) => [R => 1],
            K_c * L * R / Ω => [L => -1, R => -1],       # cis-inhibition
            K_t * L * R_nb => [L => -1],                 # ligand bound by the neighbors
            K_t * R * L_nb => [R => -1, I => 1],         # receptor cleaved by their ligand
            γ * L => [L => -1],
            γ * R => [R => -1],
            γ_I * I => [I => -1],
            Ω * hill => [E => 1],
            γ * E => [E => -1],
        ]
        species = [L, R, I, E]
        if dynamics === :ssa
            jumps = [
                ConstantRateJump(rate, [x ~ Pre(x) + n for (x, n) in change])
                    for (rate, change) in reactions
            ]
            return JumpSystem(jumps, t, species, ps; name = :net)
        end
        eqs = map(species) do x
            D(x) ~ sum(
                n * rate for (rate, change) in reactions for (y, n) in change
                    if isequal(x, y)
            )
        end
        return System(eqs, t, species, ps; name = :net)
    end

    # What differs between the three circuits, for the kinds (medium, A, B). `L_i` and
    # `R_i` are the initial levels.
    function circuit(name::Symbol)
        opposite = [0.0 0.0 0.0; 0.0 0.0 1.0; 0.0 1.0 0.0]
        name === :two_layer && return (;
            binds = opposite, l_0 = [0.0, 1000.0, 0.0], l_I = [0.0, 0.0, 0.0],
            r_0 = [0.0, 0.0, 500.0], L_i = [0.0, 3000.0, 0.0], R_i = [0.0, 0.0, 1000.0],
            share = [0.0, 1.0, 1.0], K_c = 0.0,
        )
        name === :three_layer && return (;
            binds = opposite, l_0 = [0.0, 1000.0, 0.0], l_I = [0.0, 0.0, 1000.0],
            r_0 = [0.0, 500.0, 500.0], L_i = [0.0, 3000.0, 0.0], R_i = [0.0, 0.0, 1000.0],
            share = [0.0, 1 / 3, 1.0], K_c = 0.0,
        )
        name === :single_genotype && return (;
            binds = [0.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0], l_0 = [0.0, 1000.0, 0.0],
            l_I = [0.0, -1000.0, 0.0], r_0 = [0.0, 500.0, 0.0], L_i = [0.0, 3000.0, 0.0],
            R_i = [0.0, 1000.0, 0.0], share = [0.0, 1.0, 1.0], K_c = 5.0e-4,
        )
        throw(
            ArgumentError(
                "Mulberry2020: `circuit` must be :two_layer, :three_layer or \
                :single_genotype, got $(repr(name))"
            )
        )
    end
end

"""
    Mulberry2020(; name, circuit = :two_layer, dynamics = :ode, lattice = (300, 300), …)

Build the model of self-organized cell layers of Mulberry and Edelstein-Keshet (2020):
cells signal to the cells that they touch, the signal turns on a cadherin, and cells with
more cadherin adhere more strongly and move to the center.

The equations and the parameters are those of the paper (eqs. 1 to 6, Tables 1 and 2) and of
the authors' Morpheus files M2051, M2052 and M2053. The two differ in the mean over the
neighbors (below) and in the clock. The model follows the files, where one MCS is 0.001
hours. The paper's text has 10 000 MCS per hour, which is
`mcs_duration = 1e-4, signal_every = 1000`.

- **Signaling.** Each cell has a ligand `L`, a receptor `R`, the cleaved receptor `I` and
  cadherin `E`. With `h = I² / (I_0² + I²)` and `⟨·⟩` the mean over the neighbors, where
  a neighbor without the partner molecule counts as 0:
  - `dL/dt = l_0 + l_I h − K_c L R − K_t L ⟨R⟩ − γ L`
  - `dR/dt = r_0 (1 + h) − K_c L R − K_t R ⟨L⟩ − γ R`
  - `dI/dt = K_t R ⟨L⟩ − γ_I I`
  - `dE/dt = h − γ E`
- **Neighbors.** The mean counts every neighbor once and the medium as one more neighbor
  with the value 0, as the files do in Morpheus. Eq. 1 of the paper counts cells only. The
  mean is read again after every `signal_every` MCS, and it is held in between.
- **Energies.** `λ (volume − V_0)²`, and per unit of contact length
  `J − s_E min(cad, cad′)`, with `cad = share E`.

# Circuits
| `circuit` | File | Cells | Who signals |
|:--|:--|:--|:--|
| `:two_layer` | M2051 | senders `A`, receivers `B` | `A` turns on cadherin in `B` |
| `:three_layer` | M2052 | `A`, `B` | the same, and `B` turns on a third as much in `A` |
| `:single_genotype` | M2053 | `A` | every cell sends and receives, with cis-inhibition |

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `circuit = :two_layer`: the circuit (structural). It sets the defaults of the
  parameters per kind below. Throws an `ArgumentError` for any other value.
- `dynamics = :ode`: `:ode` integrates the equations. `:ssa` simulates the same reactions
  one by one, as jumps between whole numbers of molecules (structural). Throws an
  `ArgumentError` for any other value. The jumps are exact between two readings of the
  neighbors. The jump process is ours: neither the paper nor its files have it.
- `lattice = (300, 300)`: the lattice size (structural).
- `mcs_duration = 0.001`, `signal_every = 100`: the hours in one MCS, and the MCS between
  two readings of the neighbors (structural). Their product is the time step of the
  equations in the Morpheus files, 0.1.
- `Ω = 1.0`: the number of molecules in one unit of the equations. It has no effect with
  `:ode`. With `:ssa` a larger `Ω` means less noise. The initial numbers depend on it, so
  set it with `mulberry2020_state(; Ω)`.
- `T = 10.0`, `V_0 = 200.0`, `λ = 1.0`, `J`, `s_E = 1.6`: the Potts parameters.
- `l_0`, `l_I`, `r_0`, `K_c`: the production of ligand, its change with the signal, the
  production of receptor, and cis-inhibition.
- `binds`: which kind's ligand binds to which kind's receptor.
- `share`: the cadherin per `E`.
- `net₊K_t = 5.0e-5`, `net₊γ = 0.1`, `net₊γ_I = 0.5`, `net₊I_0 = 200.0`: trans-binding,
  the decay rates, and the signal at half activation.

!!! note "Sign of the adhesion"
    Morpheus's `HomophilicAdhesion` adds `strength × min(E, E′)` to the contact energy, so
    the files have `strength="-1.6"`. In PottsDynamics.jl a positive `strength` lowers
    the energy, so `s_E = 1.6`.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named layers = Mulberry2020()
prob = PottsProblem(layers, mulberry2020_state(), (0, 40_000); seed = 1,
    ode_solver = PottsDynamics.Rosenbrock23())
sol = solve(prob, SequentialCPM(; skip_interior = true); save_everystep = false)
mulberry2020_observables(sol.u[end]).layer_order
```

# References
- Mulberry & Edelstein-Keshet, Phys. Biol. 17, 066003 (2020), doi:10.1088/1478-3975/abb2dc.

See also [`mulberry2020_state`](@ref), [`mulberry2020_observables`](@ref).
"""
@potts_model Mulberry2020 begin
    @structural_parameters begin
        circuit = :two_layer
        dynamics = :ode
        lattice = (300, 300)
        mcs_duration = 0.001
        signal_every = 100
    end
    table = Mulberry2020Network.circuit(circuit)
    @kinds medium A B
    @parameters begin
        T = 10.0
        V_0 = 200.0
        λ = 1.0
        J[kind, kind] = [0 22 22; 22 16 16; 22 16 16]
        s_E = 1.6
        Ω = 1.0
        binds[kind, kind] = table.binds
        l_0[kind] = table.l_0
        l_I[kind] = table.l_I
        r_0[kind] = table.r_0
        share[kind] = table.share
        K_c = table.K_c
    end
    @variables begin
        L_nb(cell) = 0.0
        R_nb(cell) = 0.0
        cad(cell) = 0.0
    end
    @components cells(A, B) net = Mulberry2020Network.network(dynamics)
    @lattice Lattice(lattice; boundary = Closed(), neighborhood = NeighborOrder(6))
    @neighborhoods proposal = Moore(1)
    @energy begin
        cells(A, B) => λ * (volume - V_0)^2
        contacts(; per_length = true) =>
            J[kind, neighbor_kind] + HomophilicAdhesion(cad; strength = s_E)
    end
    @equations begin
        net.Ω ~ Ω
        net.L_nb ~ L_nb
        net.R_nb ~ R_nb
        net.l_0 ~ l_0[kind]
        net.l_I ~ l_I[kind]
        net.r_0 ~ r_0[kind]
        net.K_c ~ K_c
    end
    @after_mcs Every(signal_every) begin
        L_nb ~ mean(
            binds[kind, kind[n]] * net.L[n]
                for n in neighbors(id; medium = true, max_neighbors = 64)
        ) / Ω
        R_nb ~ mean(
            binds[kind, kind[n]] * net.R[n]
                for n in neighbors(id; medium = true, max_neighbors = 64)
        ) / Ω
    end
    @after_mcs cad ~ share[kind] * net.E / Ω
    @sweep Metropolis(; temperature = T, mcs_duration)
end

"""
    mulberry2020_state(; circuit = :two_layer, lattice = (300, 300), senders, receivers,
        seed = 1, Ω = 1.0) -> Vector{Pair}
    mulberry2020_state(σ, kinds; circuit = :two_layer, Ω = 1.0) -> Vector{Pair}

Return the start of [`Mulberry2020`](@ref): one-site cells at random places in a disk with
a third of the lattice's shorter side as its radius, as in the Morpheus files. The cells
grow to their target volume in about 20 MCS. A few cells next to another one can disappear
in the first MCS. The second form takes the cells `σ` and their kinds instead.

The cells start with the levels of the files: a ligand level of 3000 in `A`, and a receptor
level of 1000 in `B`. With `:single_genotype`, `A` has both.

# Keywords
- `circuit = :two_layer`: gives the numbers of cells, 60 `A` and 40 `B`. `:three_layer` has
  90 and 18, and `:single_genotype` 100 and 0.
- `lattice = (300, 300)`: the 2D lattice size. Another size scales the numbers of cells with
  the area of the disk.
- `senders`, `receivers`: the numbers of `A` and of `B` cells, in place of these.
- `seed = 1`: the seed of the places.
- `Ω = 1.0`: the molecules per unit. The numbers of molecules are rounded to whole numbers.

Throws an `ArgumentError` for an unknown circuit, for a lattice that is not 2D or has fewer
than 12 sites along an axis, and for numbers of cells that are negative, both 0, or more
than the disk has sites.

# Returns
- `Vector{Pair}`: the operating point, with `ownership`, `kind`, `:Ω`, `:net₊L` and
  `:net₊R`.

# Examples
```jldoctest
julia> using PottsModels

julia> σ, kinds = last.(mulberry2020_state(; circuit = :three_layer)[1:2]);

julia> size(σ), count(==(:A), kinds), count(==(:B), kinds)
((300, 300), 90, 18)
```

See also [`Mulberry2020`](@ref).
"""
function mulberry2020_state(;
        circuit::Symbol = :two_layer, lattice = (300, 300), senders = nothing,
        receivers = nothing, seed::Integer = 1, Ω::Real = 1.0
    )
    length(lattice) == 2 && minimum(lattice) >= 12 || throw(
        ArgumentError(
            "mulberry2020_state: the lattice must be 2D with at least 12 sites per axis, \
            got $lattice"
        )
    )
    Mulberry2020Network.circuit(circuit)              # an unknown circuit is an error
    published = (two_layer = (60, 40), three_layer = (90, 18), single_genotype = (100, 0))
    side = minimum(lattice)
    scaled = round.(Int, published[circuit] .* (side / 300)^2)
    n_A = something(senders, scaled[1])
    n_B = something(receivers, scaled[2])
    n_A >= 0 && n_B >= 0 && n_A + n_B >= 1 || throw(
        ArgumentError(
            "mulberry2020_state: `senders` and `receivers` must be non-negative and not \
            both 0, got $n_A and $n_B"
        )
    )
    disk = Circle(Point(((lattice .+ 1) ./ 2)...), side / 3)
    σ = zeros(Int32, lattice)
    for (c, x) in enumerate(points(RandomPoints(n_A + n_B; region = disk, seed), lattice))
        σ[round.(Int, Tuple(x))...] = c
    end
    return mulberry2020_state(σ, [fill(:A, n_A); fill(:B, n_B)]; circuit, Ω)
end

function mulberry2020_state(
        σ::AbstractMatrix{<:Integer}, kinds::AbstractVector{Symbol};
        circuit::Symbol = :two_layer, Ω::Real = 1.0
    )
    Ω > 0 || throw(ArgumentError("mulberry2020_state: `Ω` must be positive, got $Ω"))
    issubset(kinds, (:A, :B)) || throw(
        ArgumentError("mulberry2020_state: the kinds are :A and :B, got $(unique(kinds))")
    )
    table = Mulberry2020Network.circuit(circuit)
    level(x) = [round(Ω * x[k === :A ? 2 : 3]) for k in kinds]
    return [
        ownership => σ, kind => kinds, :Ω => Float64(Ω), :net₊L => level(table.L_i),
        :net₊R => level(table.R_i),
    ]
end

# the probability that a value of `x` is below one of `y`, with ties as 1/2
function _mulberry_below(x, y)
    (isempty(x) || isempty(y)) && return missing
    return sum((a < b) + (a == b) / 2 for a in x, b in y) / (length(x) * length(y))
end

"""
    mulberry2020_observables(u) -> NamedTuple
    mulberry2020_observables(σ, kinds, cadherin) -> NamedTuple

Return the layer measures of one state of [`Mulberry2020`](@ref).

Each cell is in one layer. The core has the `B` cells. Without `B` cells, as in the circuit
`:single_genotype`, it has the `A` cells with a cadherin level of at least 5. The middle has
the other `A` cells with at least 5/3, half of the level that a fully induced `A` cell of
the three-layer circuit reaches. The remaining `A` cells are the outer layer. Distances are
from the center of the largest aggregate.

- `layer_order`: the probability that a random core cell is closer to the center than a
  random other cell. It is 1 for a core inside a shell, 0.5 without order and 0 inside out.
- `middle_order`: the same for a middle cell against an outer cell.
- `core_joined`: the fraction of the core cells in their largest connected group. It is 1
  for an undivided core.
- `core_exposed`: the fraction of the boundary with the medium that belongs to core cells.
  It is 0 for a core that is covered.
- `roundness`: the second moment of a disk of the same area over that of the largest
  aggregate. It is 1 for a disk, and smaller for any other shape.
- `aggregates`: the number of separate groups of cells.
- `cells`, `core`, `middle`: the numbers of cells, and of core and middle cells.
- `cadherin_A`, `cadherin_B`: the mean cadherin level of each kind.

A measure without the cells that it needs is `missing`. The lattice must not be periodic.

# Arguments
- `u`: a saved state, or its ownership `σ` with the kind and the cadherin level of each
  cell.

Throws an `ArgumentError` when `σ` has no cell, and a `DimensionMismatch` when `kinds` and
`cadherin` have different lengths.

# Examples
```jldoctest
julia> using PottsModels

julia> σ = zeros(Int, 9, 9); σ[2:8, 2:8] .= 2; σ[4:6, 4:6] .= 1; σ[8, :] .= 3;

julia> o = mulberry2020_observables(σ, [:B, :A, :A], [9.0, 0.0, 0.0]);

julia> o.layer_order, o.core_exposed, o.aggregates
(1.0, 0.0, 1)
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function mulberry2020_observables(
        σ::AbstractMatrix{<:Integer}, kinds::AbstractVector{Symbol},
        cadherin::AbstractVector{<:Real}
    )
    ncells = length(kinds)
    length(cadherin) == ncells || throw(
        DimensionMismatch(
            "mulberry2020_observables: $ncells kinds and $(length(cadherin)) cadherin \
            levels"
        )
    )
    n = zeros(Int, ncells)
    x = zeros(ncells)
    y = zeros(ncells)
    for i in CartesianIndices(σ)
        c = σ[i]
        c > 0 || continue
        n[c] += 1
        x[c] += i[1]
        y[c] += i[2]
    end
    live = findall(>(0), n)
    isempty(live) && throw(ArgumentError("mulberry2020_observables: no cell in σ"))
    g = Analysis.cell_graph(σ)
    pieces = Analysis.contact_components(g, live)
    bulk = pieces[argmax(map(p -> sum(c -> n[c], p), pieces))]
    # the largest aggregate: its center, and its second moment against that of a disk
    N = sum(c -> n[c], bulk)
    x_0, y_0 = sum(c -> x[c], bulk) / N, sum(c -> y[c], bulk) / N
    in_bulk = falses(ncells)
    in_bulk[bulk] .= true
    moment = sum(
        (i[1] - x_0)^2 + (i[2] - y_0)^2 for i in CartesianIndices(σ)
            if σ[i] > 0 && in_bulk[σ[i]]
    )
    r = [hypot(x[c] / max(n[c], 1) - x_0, y[c] / max(n[c], 1) - y_0) for c in 1:ncells]
    # the layer of each cell, from its kind and its cadherin
    # with `B` cells the core is a genotype, which noise in the cadherin does not change
    has_B = any(c -> kinds[c] === :B, live)
    core = [c for c in live if has_B ? kinds[c] === :B : cadherin[c] >= 5]
    middle = [c for c in setdiff(live, core) if cadherin[c] >= 5 / 3]
    outer = [c for c in live if kinds[c] === :A && cadherin[c] < 5 / 3]
    is_core = falses(ncells)
    is_core[core] .= true
    # who faces the medium, over the site pairs of nearest neighbors
    rim = bare = 0
    for i in CartesianIndices(σ), o in ((1, 0), (-1, 0), (0, 1), (0, -1))
        j = i + CartesianIndex(o)
        σ[i] > 0 && checkbounds(Bool, σ, j) && σ[j] == 0 || continue
        rim += 1
        bare += is_core[σ[i]]
    end
    largest(cells) = isempty(cells) ? missing :
        maximum(length, Analysis.contact_components(g, cells)) / length(cells)
    level(cells) = isempty(cells) ? missing : sum(cadherin[cells]) / length(cells)
    return (;
        layer_order = _mulberry_below(r[core], r[[middle; outer]]),
        middle_order = _mulberry_below(r[middle], r[outer]),
        core_joined = largest(core),
        core_exposed = rim == 0 ? missing : bare / rim,
        roundness = N^2 / (2π * moment),
        aggregates = length(pieces),
        cells = length(live), core = length(core), middle = length(middle),
        cadherin_A = level([c for c in live if kinds[c] === :A]),
        cadherin_B = level([c for c in live if kinds[c] === :B]),
    )
end

function mulberry2020_observables(u)
    names = (:medium, :A, :B)
    return mulberry2020_observables(
        Array(u.ownership), [names[k + 1] for k in Array(u.cell.kind)], Array(u.cell.cad)
    )
end
