# The five fields of Jiang et al. (2005) as one MTK `PDESystem` on the lattice coarsened by
# 4, coupled into the model with `@fields`. Lengths are in μm and times in hours. The inputs
# are site predicates that the `@fields` line binds to the kinds.
module JiangFields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: Coarse, laplacian, lattice_domain, masked
    const Dt = Differential(t)
    @parameters x y z
    @variables oxygen(..) [lattice_level = Coarse(4)] glucose(..) [
        lattice_level = Coarse(4),
    ]
    @variables lactate(..) [lattice_level = Coarse(4)] growth(..) [
        lattice_level = Coarse(4),
    ]
    @variables inhibitor(..) [lattice_level = Coarse(4)]
    @variables P(..)::Bool [input = true] Q(..)::Bool [input = true]
    @variables dying(..)::Bool [input = true] medium(..)::Bool [input = true]

    # The Appendix. Oxygen and glucose are taken up at `a₀ (u − u_T)/(u_O − u_T)`, 0 below
    # `u_T`. Lactate is made at `C₀ (a/a₀ + b/b₀)/2`. The medium holds its values.
    function chemistry(lattice, spacing)
        @parameters D_oxy = 5.94e6 D_glc = 1.52e5 D_lac = 2.124e5 D_gf = 100.0 D_if = 100.0
        @parameters a_P = 108.0 a_Q = 50.0 b_P = 216.0 b_Q = 80.0
        @parameters c_P = 240.0 c_Q = 110.0 c_N = 10.0 f_lac = 1.0
        @parameters d_P = 0.01 d_Q = 0.005 e_Q = 0.01 e_N = 0.02
        @parameters oxy_T = 0.02 oxy_O = 0.28 glc_T = 0.06 glc_O = 5.5
        @parameters oxy_M = 0.08 glc_M = 5.5
        at = (t, x, y, z)
        O, G, L, F, I = oxygen(at...), glucose(at...), lactate(at...), growth(at...),
            inhibitor(at...)
        p, q, n, m = P(at...), Q(at...), dying(at...), medium(at...)
        a = max(O - oxy_T, 0) / (oxy_O - oxy_T)
        b = max(G - glc_T, 0) / (glc_O - glc_T)
        eqs = [
            Dt(O) ~ D_oxy * laplacian(O) - (a_P * p + a_Q * q) * a,
            Dt(G) ~ D_glc * laplacian(G) - (b_P * p + b_Q * q) * b,
            Dt(L) ~ D_lac * laplacian(L) + f_lac * (c_P * p + c_Q * q) * (a + b) / 2 +
                f_lac * c_N * n,
            Dt(F) ~ D_gf * laplacian(F) - (d_P * p + d_Q * q),
            Dt(I) ~ D_if * laplacian(I) + e_Q * q + e_N * n,
        ]
        start = [
            u(0, x, y, z) ~ 0.0 for u in (oxygen, glucose, lactate, growth, inhibitor)
        ]
        interface = [
            O ~ masked(m, oxy_M), G ~ masked(m, glc_M), L ~ masked(m, 0.0),
            F ~ masked(m, 1.0), I ~ masked(m, 0.0),
        ]
        return PDESystem(
            eqs, [start; interface], lattice_domain(t, (x, y, z), lattice; spacing),
            [t, x, y, z], [O, G, L, F, I, p, q, n, m],
            [
                D_oxy, D_glc, D_lac, D_gf, D_if, a_P, a_Q, b_P, b_Q, c_P, c_Q, c_N, f_lac,
                d_P, d_Q, e_Q, e_N, oxy_T, oxy_O, glc_T, glc_O, oxy_M, glc_M,
            ]; name = :chemistry
        )
    end
end

"""
    Jiang2005(; name, lattice = (304, 304, 304), spacing = 4.4, order = 1, …)

Build the 3D multiscale model of an avascular tumor spheroid (EMT6/Ro) of Jiang et al.
(2005). Cells grow and divide on the lattice, a Boolean protein network decides at the end
of G1 whether a cell goes on, and five fields carry oxygen, glucose, lactate, a growth
promoter and an inhibitor.

One MCS is 3 h and one site is `spacing` μm wide. An MCS has four passes, as in the paper's
Fig 3. Each pass makes a quarter of the copy attempts, solves the fields for 45 min and
moves every proliferating cell one stage on. Kind changes, divisions and removals apply at
the end of the MCS. A cycle has 16 stages (4 MCS), so a cell that meets no delay divides on
time. A copy takes the ID of an unlike neighbor (p. 3886).

- **Kinds.** `medium`, `proliferating`, `quiescent`, and `necrotic`: one cell, the core.
- **Energy.** Eq 1: the contacts `J`, and `γ (volume − V_target)²`. `γ` is four times larger
  in a quiescent cell, and `γ_N` in the core.
- **Fields.** The Appendix equations on a grid coarsened by 4, held at the medium's values
  on the medium. The rates are those of Table 1, with 216 mM/h for the glucose uptake of a
  proliferating cell (the erratum of 2006; the paper printed 162).
- **Protein network.** Fig 2: 11 proteins in six tiers, one tier per stage of G1. The factor
  level is Eq 4. Above `θ` a protein follows its rule. Below `θ` it is on with a probability
  equal to the factor level.
- **Arrest.** A proliferating cell becomes quiescent when E2F is off at the end of G1
  (`arrest = 1`), when its chemistry is hostile (2), or when it is too small at the end of
  G1, S or G2/M (3): below `(1 − ε) V₀ (1 + stage/16)`, with the same `V₀` for every cell.
  It does not start again.
- **Necrosis.** Oxygen below `oxy_N`, glucose below `glc_N` or lactate above `lac_N`, as
  means over the cell. The first dying cell becomes the core, and the core takes the sites
  of every later one. A dead site secretes for 24 h.
- **Division.** After 16 stages, at `(1 − ε)` of the target volume, by a random plane. At
  the surface of a spheroid of radius above `R_shed`, a cell due to divide is shed instead
  with probability `p_shed`.

!!! warning "Provisional: with the printed rates, no necrotic core forms at 0.08/5.5 mM"
    At 0.08 mM oxygen and 5.5 mM glucose: with the uptake law of the Appendix, oxygen and
    glucose stay above their necrosis thresholds, and the steady lactate stays below 4.6 mM
    at any size of the spheroid. The threshold is 8 mM. The paper shows a core. `f_lac`
    scales the lactate production and is 1 in the paper. `f_lac = 3.4` is the value that a
    steady-state estimate gives for the paper's onset at a diameter of 555 μm; it is a
    calibration to that number, not a value of the paper.

The paper leaves several values and rules open, and has no code. These are choices of this
model, and the reproduction page has the reason for each one:
- `T_m = 5.0`, `γ = 1.0` (the paper: 1 to 3), `order = 1`, `ε = 0.3`, `α = 10.0`,
  `θ = 0.5`, `γ_N = 1000.0`, and 28 for the contact of two quiescent cells;
- `spacing = 4.4`, from the volume per cell in the paper's figures;
- any one of the three hostile conditions is enough;
- promoter uptake and inhibitor production are constant rates, read as fractions per hour.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (304, 304, 304)`: the lattice size (structural), a multiple of 4 on each axis.
  See [`jiang_dims`](@ref).
- `spacing = 4.4`: the width of a site in μm (structural).
- `order = 1`: the neighbor order of the contacts and of the copies (structural). For copies
  from all neighbors, solve with `CheckerboardCPM(; proposal = NeighborOrder(1))`.
- `T_m`, `γ`, `γ_N`, `J`, `V₀ = 32.0`: the temperature, the elasticities, the contact
  energies and the volume of a new cell in sites. The target volume is `2V₀`.
- `α`, `θ`, `ε`: the slope and the threshold of the factor level, and the volume tolerance.
- `oxy_N = 0.02`, `glc_N = 0.06`, `lac_N = 8.0`: the necrosis thresholds, in mM.
- `R_shed = 300.0`, `p_shed = 0.2`: the shedding radius in μm and its probability.
- `oxy_M = 0.08`, `glc_M = 5.5`: the medium, in mM.
- `D_oxy = 5.94e6`, `D_glc = 1.52e5`, `D_lac = 2.124e5`, `D_gf = 100.0`, `D_if = 100.0`:
  the diffusion constants, in μm²/h.
- `a_P`, `a_Q`, `b_P`, `b_Q`, `c_P`, `c_Q`, `c_N`, `f_lac = 1.0`: the rates of oxygen,
  glucose and lactate, in mM/h, and the factor of the lactate rates.
- `d_P`, `d_Q`, `e_Q`, `e_N`: the rates of the promoter and of the inhibitor, per hour.
- `oxy_T`, `oxy_O`, `glc_T`, `glc_O`: the threshold and optimal concentrations of the
  uptake.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named spheroid = Jiang2005(; lattice = (48, 48, 48))
prob = PottsProblem(spheroid, jiang_state(; lattice = (48, 48, 48)), (0, 32); seed = 1,
    capacity = 2000, field_solver = BackwardEuler(; lower_bound = 0.0))
sol = solve(prob, SequentialCPM(); saveat = 8)
```

The promoter is taken up at a constant rate, so give the field solver `lower_bound = 0.0`.

# References
- Jiang, Pjesivac-Grbovic, Cantrell & Freyer, Biophys. J. 89, 3884 (2005), and its erratum,
  Biophys. J. 91, 775 (2006).

See also [`jiang_state`](@ref), [`jiang_dims`](@ref).
"""
@potts_model Jiang2005 begin
    @structural_parameters begin
        lattice = (304, 304, 304)
        spacing = 4.4
        order = 1
    end
    @kinds begin
        medium
        proliferating
        quiescent
        necrotic
        viable = (proliferating, quiescent)
    end
    @parameters begin
        T_m = 5.0
        γ = 1.0
        γ_N = 1000.0
        V₀ = 32.0
        J[kind, kind] = [
            0 16 14 12
            16 28 28 24
            14 28 28 22
            12 24 22 0
        ]
        α = 10.0
        θ = 0.5
        ε = 0.3
        oxy_N = 0.02
        glc_N = 0.06
        lac_N = 8.0
        R_shed = 300.0
        p_shed = 0.2
    end
    @variables begin
        V_target(cell) = 2V₀
        stage(cell) = 0.0                  # stages completed: G1 6, S 6, G2/M 4
        arrest(cell) = 0.0                 # 1 protein network, 2 chemistry, 3 volume
        doomed(cell) = 0.0
        deaths(cell) = 0.0                 # the cells that the core has taken
        level(cell) = 1.0                  # the factor level, Eq 4
        # GSK3β, TGFβ, SCF, SMAD, p15, p27, p21, CycD·CDK4, CycE·CDK2, Rb, E2F
        protein(cell)[1:11] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        core(cell)::CellRef
        radius(model) = 0.0                # of a ball of the spheroid's volume, in μm
        dead_hours(site) = 0.0
    end
    @lattice Lattice(
        lattice; boundary = Closed(), neighborhood = NeighborOrder(order), spacing = (
            spacing, spacing, spacing,
        )
    )
    # "the value of one of its unlike neighbors' ID" (p. 3886)
    @neighborhoods proposal = UnlikeNeighbor(NeighborOrder(order))
    @fields oxygen, glucose, lactate, growth, inhibitor = JiangFields.chemistry(
        lattice, spacing
    ) (
        JiangFields.P => kind == proliferating, JiangFields.Q => kind == quiescent,
        JiangFields.dying => (kind == necrotic) & (dead_hours <= 24.0),
        JiangFields.medium => kind == medium,
    )
    @energy begin
        contacts => J[kind, neighbor_kind]
        cells => ifelse(
            kind == proliferating, γ, ifelse(kind == quiescent, 4γ, γ_N)
        ) * (volume - V_target)^2
    end
    @before_mcs dead_hours ~ ifelse(kind == necrotic, Pre(dead_hours) + 3.0, 0.0)

    cycling = (kind == proliferating) & (Pre(arrest) == 0)
    s = Pre(stage)
    on(i) = Pre(protein)[i] > 0
    # protein i, of the tier read in stage k + 1: its rule above θ, random below. `f` is the
    # factor level and `above` is `f > θ`
    update(i, k, rule, f, above) = ifelse(
        cycling & (s == k), ifelse(above, rule, rand() < f), on(i)
    )
    checkpoint = (s == 5) | (s == 11) | (s == 15)
    small = volume < (1 - ε) * V₀ * (1 + stage / 16)
    above = level > θ
    hostile = (integral(oxygen) / volume < oxy_N) | (integral(glucose) / volume < glc_N) |
        (integral(lactate) / volume > lac_N)
    @after_mcs begin
        level ~ 1 / (1 + exp(-α * (integral(growth - inhibitor) / volume - θ)))
        protein ~ [
            update(1, 0, true, level, above), update(2, 0, true, level, above),
            update(3, 0, true, level, above),
            update(4, 1, on(2), level, above),
            update(5, 2, on(4), level, above),
            update(6, 2, on(4) & on(3), level, above), update(7, 2, on(3), level, above),
            update(8, 3, !on(1) & !on(5) & !on(6), level, above),
            update(9, 3, !on(6) & !on(7), level, above),
            update(10, 4, !on(8) & !on(9), level, above),
            update(11, 5, on(10), level, above),
        ]
        stage ~ s + ifelse(cycling & (s < 16), 1.0, 0.0)
        arrest ~ ifelse(
            cycling,
            ifelse(
                (s == 5) & (protein[11] == 0), 1.0,
                ifelse(hostile, 2.0, ifelse(checkpoint & small, 3.0, 0.0))
            ),
            Pre(arrest)
        )
        doomed ~ (kind == quiescent) & hostile
        # the core, or the first dying cell when there is none
        core ~ argmax(ifelse(kind == necrotic, 2.0, doomed) for c in cells)
        radius ~ spacing * cbrt(3 * sum(volume for c in cells) / (4π))
    end
    ready = (arrest == 0) & (stage >= 16) & (volume >= (1 - ε) * V_target)
    at_surface = count(neighbor_kind == medium for _ in contacts) > 0
    @remove cells(proliferating) when = ready & at_surface & (radius > R_shed) &
        (rand() < p_shed)
    @remove cells(quiescent) when = (doomed > 0) & (core != id), sites => core,
        V_target[core] += volume, deaths[core] += 1
    @transition cells(quiescent) => necrotic when = (doomed > 0) & (core == id),
        V_target => volume, deaths => deaths + 1
    @transition cells(proliferating) => quiescent when = arrest > 0, V_target => volume
    @divide cells(proliferating) when = ready, along = RandomPlane(), stage => 0.0
    # an arrested cell counts in the phase of its last stage
    phase = stage - (arrest > 0)
    @observed begin
        n_viable ~ count(true for c in cells(viable))
        n_quiescent ~ count(true for c in cells(quiescent))
        n_dead ~ sum(deaths for c in cells(necrotic))
        n_G1 ~ count(phase < 6 for c in cells(viable))
        n_S ~ count((phase >= 6) & (phase < 12) for c in cells(viable))
        tumor_sites ~ sum(volume for c in cells)
        core_sites ~ sum(volume for c in cells(necrotic))
    end
    @schedule repeat(4, sweep(fraction = 1 // 4), fields, after_mcs)
    @sweep Metropolis(; temperature = T_m, mcs_duration = 3.0)
end

"""
    jiang_dims(; side = 1330.0, spacing = 4.4) -> (L, L, L)

Return the lattice size of [`Jiang2005`](@ref) for a cube of `side` μm with sites of
`spacing` μm, rounded to the next multiple of 8. The defaults give the box of the paper's
Fig 4.

Throws an `ArgumentError` when `side` or `spacing` is not positive.

# Examples
```jldoctest
julia> using PottsModels

julia> jiang_dims()
(304, 304, 304)
```
"""
function jiang_dims(; side = 1330.0, spacing = 4.4)
    side > 0 && spacing > 0 || throw(
        ArgumentError("jiang_dims: side and spacing must be positive, got $side, $spacing")
    )
    L = 8 * ceil(Int, side / (8 * spacing))
    return (L, L, L)
end

"""
    jiang_state(; lattice = (304, 304, 304))
        -> [ownership => σ, kind => kinds, :stage => 1.0]

Return the start of [`Jiang2005`](@ref): one proliferating cell of 3 × 3 × 3 sites, the
paper's typical cell, at the center of the lattice.

The cell has its first set of proteins on, as in the paper. So it has completed the first
stage, in which these proteins are set.

Throws an `ArgumentError` for a lattice that is not 3D, has an axis below 8 sites, or an
axis that is not a multiple of 4 (the grid of the fields).

# Examples
```jldoctest
julia> using PottsModels

julia> σ = last(jiang_state(; lattice = (16, 16, 16))[1]);

julia> count(==(1), σ), σ[8, 8, 8]
(27, 1)
```
"""
function jiang_state(; lattice = (304, 304, 304))
    length(lattice) == 3 ||
        throw(ArgumentError("jiang_state: the lattice must be 3D, got $lattice"))
    all(n -> n >= 8 && n % 4 == 0, lattice) || throw(
        ArgumentError(
            "jiang_state: each axis must be a multiple of 4 and at least 8, got $lattice"
        )
    )
    σ = zeros(Int32, lattice)
    σ[map(n -> (n ÷ 2 - 1):(n ÷ 2 + 1), Tuple(lattice))...] .= 1
    return [ownership => σ, kind => [:proliferating], :stage => 1.0]
end
