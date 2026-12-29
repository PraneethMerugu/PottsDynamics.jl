# The chemotaxis variant of the Fortuna model (Dal-Castel et al. 2025, Physica A 666,
# 130524). It has the same three-compartment cell, with a binary F-actin field and a
# nucleation rule for the lamellipodium that senses a chemical gradient at the base of the
# cell.

"""
    DalCastelChemotaxis(; name, lattice = (59, 59, 21),
        drive = :extension_retraction, gate = :per_site, R = 10.0, φ_n = 0.15,
        φ_l = 0.05, T = 100.0, λ = 10.0, λ_F = 150.0, μ = 0.0, ρ = 0.5, J)

Build the crawling cell in a chemical gradient of Dal-Castel et al. (2025): the cell of
[`FortunaMigration`](@ref) (a cytoplasm, a nucleus and a lamellipodium on a flat
substrate), whose new lamellipodium sites appear preferentially where the chemical is more
concentrated. The gradient does not push the cell. It turns the cell's polarization.

- **Lattice, energies, kinds.** As in `FortunaMigration`: periodic in x and y, closed in z,
  a frozen `substrate` plane at `z = 1` and a frozen `lid` plane at `z = L_z`; the volume
  terms and the contact energies `J` of Fortuna et al. (2020, Table 1), except
  `J[cytoplasm, lamellipodium] = 10` (below). The base of the cell is its layer at `z = 2`,
  on the substrate. [`dalcastel_dims`](@ref) gives the lattice of a radius `R` and a
  fraction `φ_l`.
- **F-actin.** `F` is binary: 1 on the lamellipodium sites that touch the substrate, 0
  elsewhere (p. 3). It is a site variable, updated once per MCS after the sweep. There is no
  field equation, unlike in `FortunaMigration`.
- **Protrusion.** Eq. 1, between a base site of the lamellipodium and a neighbor in the
  medium: a copy of either over the other adds `λ_F (F(target) − F(source))` to ΔH. An
  extension out of the base is favored, and its retraction is opposed.
- **Chemical.** `Q = x`, constant in time. Only differences of `Q` enter, so it is measured
  from the centroid of the cytoplasm, across the periodic edge.
- **Nucleation.** Eq. 2: once per MCS, after the sweep, a cytoplasm site of the base can
  become a lamellipodium site while the lamellipodium's share `φ` of the cell volume is
  below `⟨φ⟩₁₀₀`, its mean over the last 100 MCS. The probability of a site is

      P = ρ (tanh(μ (Q − ⟨Q⟩)/σ_Q) + 1)

  with `⟨Q⟩` and `σ_Q` the mean and the standard deviation of `Q` over the base (cytoplasm
  and lamellipodium). `μ = 0` is the isotropic case: every site has `P = ρ`. The paper's
  gradient runs use `μ = 1.0e6`: only sites above the mean convert. Each new site raises
  `φ`, so only the sites that are missing from the mean convert: `P` is multiplied by their
  number over the sum of `P` over the base (at most 1), and each site draws on its own.
- **Solver.** On the CPU use `SequentialCPM`. `CheckerboardCPM` runs the blocks of a phase
  in a fixed order there, and this cell then drifts to +y without a cause in the model. Its
  runs on a GPU show no such drift, but the cell is slower: in the pilot record its drift
  speed was on average 0.91 of the paper's there, against 1.02 with `SequentialCPM`. The two
  ran at different `φ_l`, so part of the gap can come from `φ_l`.
- **End of a run.** The lamellipodium is made only at the start. If it is lost, the run ends
  with `ReturnCode.Terminated` (`lam_births` counts re-creations by the nucleation rule).
- **Observables**, read on the cytoplasm row (the cluster root): `nx`, `ny` (the nucleus
  centroid), `Πx`, `Πy` (the polarization `r_CN − r_N` of Eq. 5, minimum image), `lam_cyto`
  (lamellipodium sites with a cytoplasm face neighbor), and the cell variables `φ`,
  `φ_mean`, `Q_mean` (from the cytoplasm centroid) and `Q_sd`.

`PottsModels.Analysis` has the paper's measures: `velocity_components`, `heading_histogram`,
`directed_furth_fit`, `chemotactic_efficiency`, `velocity_autocorrelation`,
`displacement_autocorrelation` and `displacement_histogram`.

Differences from the paper, and choices where it is silent (the reproduction page has the
full table):
- sign of Eq. 1: as printed it opposes protrusion for the paper's positive `λ_F`; the text
  and the authors' code favor it, and so does this model;
- `J[cytoplasm, lamellipodium]`: 10, the value of the authors' code for this paper, which
  prints no contact energies. Table 1 of Fortuna et al. has 20, at which this cell is about
  half as fast and shows no clear response to the gradient;
- first 100 MCS: not stated; `⟨φ⟩₁₀₀` is `φ_l`, as in the authors' code;
- the switch (`gate`): the authors' code converts sites one by one and stops at the first
  that brings `φ` up to the mean. `gate = :per_site` has the same mean number of
  conversions, but draws the sites independently. With `gate = :per_mcs` every site reads
  the `φ` of the start of the pass, the literal reading of Eq. 2: half of the base converts
  at once, and the cell then moves *down* the gradient, against the paper's result;
- retractions: the term acts in both directions, as in CompuCell3D and the authors' code.
  The supplement describes it for an extension; `drive = :extension_only` is that form.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (59, 59, 21)`: the lattice size (structural); that of `R = 10`, `φ_l = 0.05`.
- `drive = :extension_retraction`: or `:extension_only` (structural). Throws an
  `ArgumentError` for any other value.
- `gate = :per_site`: or `:per_mcs` (structural). Throws an `ArgumentError` for any other
  value.
- `R = 10.0`: the cell radius in sites. Pass the radius of the lattice you use.
- `φ_n = 0.15`, `φ_l = 0.05`: the nucleus and lamellipodium volume fractions.
- `T = 100.0`, `λ = 10.0`: the temperature and the volume constraint strength.
- `λ_F = 150.0`: the protrusion strength (125, 150 and 175 in the paper).
- `μ = 0.0`: the steepness of the response to the gradient.
- `ρ = 0.5`: the largest probability is `2ρ`.
- `J`: the contact energies over the kinds.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
R, φ_l = 10, 0.05
sys = DalCastelChemotaxis(; name = :cell, lattice = dalcastel_dims(R, φ_l))
op = [dalcastel_state(R, φ_l, sys); :φ_l => φ_l; :λ_F => 125.0; :μ => 1.0e6]
prob = PottsProblem(sys, op, (0, 1000); seed = 1)
sol = solve(prob, SequentialCPM(); saveat = 50)
```

# References
- Dal-Castel, Thomas, Perrone & de Almeida, Physica A 666, 130524 (2025).
- Fortuna, Perrone, Krug, Susin, Belmonte, Thomas, Glazier & de Almeida, Biophys. J. 118,
  2801 (2020): the base model and its parameters.

See also [`dalcastel_dims`](@ref), [`dalcastel_state`](@ref), [`FortunaMigration`](@ref).
"""
@potts_model DalCastelChemotaxis begin
    @structural_parameters begin
        lattice = (59, 59, 21)                     # R = 10, φ_l = 0.05
        drive = :extension_retraction              # or :extension_only
        gate = :per_site                           # or :per_mcs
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
        # Table 1 of Fortuna et al. (2020)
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
        # the lid row, from the authors' code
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
    drive in (:extension_only, :extension_retraction) || throw(
        ArgumentError(
            "DalCastelChemotaxis: `drive` must be one of :extension_only, \
            :extension_retraction, got $(repr(drive))"
        )
    )
    gate in (:per_mcs, :per_site) || throw(
        ArgumentError(
            "DalCastelChemotaxis: `gate` must be one of :per_mcs, :per_site, got \
            $(repr(gate))"
        )
    )

    # the base: the cell's sites on the substrate
    on_base = position[3] == 2
    sensing = on_base & ((kind == cytoplasm) | (kind == lamellipodium))
    # the chemical at a site, from the centroid of the site's cytoplasm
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
    # Eq 2 without the switch
    directed = ρ * (tanh(μ * (Q - Q_mean[owner]) / Q_sd[owner]) + 1)
    if gate === :per_site
        # the sites missing from the mean, over the expected number of conversions
        @after_mcs share ~ ifelse(
            kind == cytoplasm,
            min(1.0, ceil(max(0.0, φ_mean - φ) * V_cell) / integral(on_base * directed)),
            1.0
        )
    end
    @energy begin
        cells(cytoplasm, lamellipodium, nucleus) => λ * (volume - V_target)^2
        contacts => J[kind, neighbor_kind]
    end
    # Eq 1 on an extension (a lamellipodium copied into the medium) and, by default, on a
    # retraction (the medium copied into a lamellipodium)
    if drive === :extension_only
        @drive copy => ifelse(
            (kind[new] == lamellipodium) & (old == 0), λ_F * (F[target] - F[source]), 0.0
        )
    else
        @drive copy => ifelse(
            ((kind[new] == lamellipodium) & (old == 0)) |
                ((kind[old] == lamellipodium) & (new == 0)),
            λ_F * (F[target] - F[source]), 0.0
        )
    end
    # Eq 2; p is NaN, which converts nothing, when all base sites share one x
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

# The radii of the start: the hemisphere of the cytoplasm and nucleus (volume (1 − φ_l)V),
# and the outer radius of the one-site ring that holds φ_l V
_dalcastel_radii(R, φ_l) = let r = cbrt(2 * (1 - φ_l)) * R
    (r, sqrt(4 / 3 * φ_l * R^3 + r^2))
end

"""
    dalcastel_dims(R, φ_l) -> (L, L, L_z)

Return the lattice size of [`DalCastelChemotaxis`](@ref) at cell radius `R` and
lamellipodium fraction `φ_l`.

The paper says only that the lattice is adjusted to the cell. This is the rule of the
authors' code: `L = int(4r)`, with `r` the outer radius of the lamellipodium at the start
([`dalcastel_state`](@ref)), and `L_z = int(2.1R)`; `int` truncates. It gives the 67 sites
that the axes of the paper's Fig. 1c show, at `R = 10` and `φ_l = 0.1`.

# Examples
```jldoctest
julia> using PottsModels

julia> dalcastel_dims(10, 0.1)
(67, 67, 21)
```
"""
function dalcastel_dims(R::Real, φ_l::Real)
    L = trunc(Int, 4 * _dalcastel_radii(R, φ_l)[2])
    return (L, L, trunc(Int, 2.1R))
end

"""
    dalcastel_state(R, φ_l, sys; φ_n = 0.15)
        -> [ownership => σ, kind => kinds, cluster => ids]

Return the start of [`DalCastelChemotaxis`](@ref) on the lattice of `sys`: "a symmetrical
semi-sphere over the flat substrate" (Fig. 1a) with a ring of lamellipodium around it.

The paper gives no sizes; these are those of the authors' code, with `V = (4π/3)R³`:

- the cytoplasm and the nucleus fill a half ball of volume `(1 − φ_l)V` that stands on the
  substrate, centered at `(L/2 + 1, L/2 + 1)` in x and y;
- the nucleus is a ball of volume `φ_n V`, centered at half the height of the half ball;
- the lamellipodium is a ring of one layer on the substrate, of volume `φ_l V`;
- the substrate plane is `z = 1` and the lid plane `z = L_z`.

Cells: 1 cytoplasm, 2 nucleus, 3 lamellipodium, 4 substrate, 5 lid; the first three share a
cluster. The operating point holds no parameter values: add `:φ_l => φ_l`, and `:R => R` for
another radius than 10.

# Keywords
- `φ_n = 0.15`: the nucleus volume fraction.

# Examples
```julia
sys = DalCastelChemotaxis(; name = :cell, lattice = dalcastel_dims(10, 0.1))
op = [dalcastel_state(10, 0.1, sys); :φ_l => 0.1; :μ => 1.0e6]
```
"""
function dalcastel_state(R::Real, φ_l::Real, sys; φ_n::Real = 0.15)
    dims = PottsDynamics.lattice(sys).dims
    L, _, Lz = dims
    r_cell, r_ring = _dalcastel_radii(R, φ_l)
    r_nucleus = cbrt(φ_n) * R
    m = L / 2 + 1
    σ = zeros(Int32, dims)
    for I in CartesianIndices(σ)
        x, y, z = Tuple(I)
        d, h = hypot(x - m, y - m), z - 2          # the base layer is z = 2
        σ[I] = if z == 1
            4
        elseif z == Lz
            5
        elseif hypot(d, h) < r_cell
            hypot(d, h + 1 - r_cell / 2) <= r_nucleus ? 2 : 1
        elseif h == 0 && d <= r_ring
            3
        else
            0
        end
    end
    return [
        ownership => σ,
        kind => [:cytoplasm, :nucleus, :lamellipodium, :substrate, :lid],
        cluster => [1, 1, 1, 4, 5],
    ]
end
