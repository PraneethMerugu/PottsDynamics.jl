# The two fields of Jafari Nivlouei et al. (2021) as plain MTK `PDESystem`s on the lattice,
# coupled into the model with `@fields`. Their inputs are site fields that the `@fields`
# lines bind to the kind of the site.
module JafariFields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: laplacian, masked, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables n(..) V(..) cap(..) [input = true] vessel(..)::Bool [input = true]
    @variables hypoxic(..)::Bool [input = true] ecs(..)::Bool [input = true]

    # Eq 7: `∂n/∂t = D_n Δn − min(n, β)`, held at `S_n` on the endothelial sites. `cap` is
    # β of the site's kind (0 off the tumor). `min(n, β) = n − max(n − β, 0)`.
    function nutrient(lattice)
        @parameters D_n = 3750.0 S_n = 1.655625 n₀ = 4.6
        N, B = n(t, x, y), cap(t, x, y)
        eq = Dt(N) ~ D_n * laplacian(N) - N + max(N - B, 0)
        return PDESystem(
            [eq], [n(0, x, y) ~ n₀, N ~ masked(vessel(t, x, y), S_n)],
            lattice_domain(t, (x, y), lattice), [t, x, y],
            [N, B, vessel(t, x, y)], [D_n, S_n, n₀]; name = :nutrient
        )
    end

    # Eq 8: `∂V/∂t = D_V ΔV − k V − min(V, e) [endothelial] + s_V [hypoxic]`
    function vegf(lattice)
        @parameters D_V = 37.5 k_V = 0.015625 e_V = 3.125e-5 s_V = 0.035
        W = V(t, x, y)
        eq = Dt(W) ~ D_V * laplacian(W) - k_V * W - (W - max(W - e_V, 0)) * ecs(t, x, y) +
            s_V * hypoxic(t, x, y)
        return PDESystem(
            [eq], [V(0, x, y) ~ 0.0], lattice_domain(t, (x, y), lattice), [t, x, y],
            [W, ecs(t, x, y), hypoxic(t, x, y)], [D_V, k_V, e_V, s_V]; name = :vegf
        )
    end
end

"""
    JafariTumorAngiogenesis(; name, lattice = (300, 300), integrin = :any_contact, …)

Build the 2D multiscale tumor and angiogenesis model of Jafari Nivlouei et al. (2021): tumor
cells whose phenotype follows from receptor inputs through a Boolean signaling network, a
nutrient field held up by the vessels, and a VEGF field that hypoxic cells make and that
activates endothelial cells.

One site is 4 μm and 1 MCS is 1 min. The lattice is periodic, with contacts to the fourth
neighbor shell (`NeighborOrder(4)`) and `VonNeumann(1)` copies.

- **Kinds.** `ecm` (the medium), `vascular`, `neovascular` and `active` (endothelial cells),
  `migrating`, `proliferating`, `quiescent` and `necrotic` (tumor cells).
- **Energies.** Eq 1: contacts `J` (Table 2). Eq 2: `γ_e (volume − V_target)²`. Eq 3:
  `α (pieces > 1)`, the continuity penalty.
- **Chemotaxis.** Eq 4: migrating cells climb the nutrient `n` with `χ_n`. Eq 5: active
  endothelial cells climb the VEGF `V` with `χ_V`. Both sides of a copy count once.
- **Nutrient.** Eq 7: `∂n/∂t = D_n Δn − min(n, β)`, held at `S_n` on endothelial sites.
- **VEGF.** Eq 8: `∂V/∂t = D_V ΔV − k_V V − min(V, e_V)` on endothelial sites, `+ s_V` on
  quiescent (hypoxic) sites.
- **Receptor inputs**, once per MCS before the sweep. RTK: the mean nutrient of a tumor cell
  is at least `T_RTK`, or the mean VEGF of an endothelial cell at least `T_V`. Integrin,
  cadherin and Wnt: first-order contact pairs over the cell's area, against `T_ITG`,
  `T_cad` and `T_Wnt`.
- **Phenotype.** The table of Fig 3 ([`jafari_phenotype`](@ref)). Growth raises `V_target`
  by one resting area per `cycle`. A cell divides at twice its resting area. A tumor cell
  with the apoptosis output is removed.
- **Hypoxia.** Below `T_hyp` a tumor cell is quiescent, outside the table. It re-enters the
  cycle above `T_hyp`, and becomes necrotic below `T_RTK`.
- **Endothelial cells.** A `neovascular` cell becomes `active` at `T_V`. An active cell
  grows while integrin and RTK are on and cadherin is off (contact inhibition).
- **Therapy.** From MCS `therapy` on, RTK is off in every tumor cell.

!!! warning "Provisional: the printed diffusion constant gives no hypoxia"
    With the printed `D_n = 10³ μm²/s` (3750 sites² per MCS), uptake lowers `n` by about 1 %
    in a tumor of 200 μm. No cell becomes hypoxic, so no VEGF is made and no vessel
    sprouts. The paper's figures need a slower field. `D_n = 25.0` puts the first hypoxic
    cells at a diameter of about 200 μm; that value is a calibration to the paper's text
    (p. 18), not a value of the paper.

The paper does not state several rules, and has no code. These are choices of this model;
the reproduction page has the evidence for each one:
- the cell-area normalization of the contacts, and the integrin input of tumor cells
  (`integrin`);
- `T_hyp = 2 T_RTK` and `χ_V`, from the same group's 2022 model (Cell Prolif. 55, e13187);
- `χ_n`, a provisional value;
- the per-site values of `β` and `S_n`: the value per cell and second, times 60 s, over 32
  sites. `n` is in fmol per site;
- the per-site value of `e_V`: `0.001 / 32` pg per MCS. Table 2 prints 0.001 pg per cell and
  second. It is read as per minute, because Bauer et al. (2007, 2009) give 0.06 pg per cell
  and hour, which is 0.001 pg per minute;
- contact inhibition of endothelial cells only, and activation of `neovascular` cells only.

Normal host cells are not in the model, because the paper gives no parameters for them.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (300, 300)`: the lattice size (structural), see [`jafari_dims`](@ref).
- `integrin = :any_contact`: the integrin input of tumor cells (structural).
  `:any_contact` counts all contacts. `:exempt_interior` counts contacts with the ECM, and
  is on in a cell without any. `:exempt_quiescent` counts contacts with the ECM, and
  exempts quiescent cells only. Throws an `ArgumentError` for any other value.
- `T_m = 10.0`, `γ_e = 8.0`, `α = 300.0`, `J`: the temperature, elasticity,
  continuity penalty and contact energies.
- `A_Q = 32.0`, `A_EC = 64.0`: the resting areas of tumor and endothelial cells, in sites.
- `cycle = 1440.0`: the MCS in which `V_target` grows by one resting area.
- `χ_n = 100.0`, `χ_V = 1.61e6`: the chemotaxis strengths.
- `T_RTK = 4.48e-3`, `T_hyp = 2T_RTK`, `T_V = 9.5e-4`, `T_ITG = 0.3`, `T_cad = 0.3`,
  `T_Wnt = 0.15`: the thresholds.
- `therapy = 1.0e9`: the MCS at which the therapy starts (the default: never).
- `D_n = 3750.0`, `S_n = 1.655625`, `n₀ = 4.6`, `β_P = 0.0969375`, `β_Q = 0.0451875`: the
  nutrient field.
- `D_V = 37.5`, `k_V = 0.015625`, `e_V = 3.125e-5`, `s_V = 0.035`: the VEGF field.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named tumor = JafariTumorAngiogenesis(; D_n = 25.0)
prob = PottsProblem(tumor, jafari_state(), (0, 1440); seed = 1, capacity = 2000,
    field_solver = BackwardEuler())
sol = solve(prob, SequentialCPM(; skip_interior = true); saveat = 144)
```

# References
- Jafari Nivlouei, Soltani, Carvalho, Travasso, Salimpour & Shirani, PLoS Comput. Biol. 17,
  e1009081 (2021).

See also [`jafari_state`](@ref), [`jafari_dims`](@ref), [`jafari_phenotype`](@ref).
"""
@potts_model JafariTumorAngiogenesis begin
    @structural_parameters begin
        lattice = (300, 300)
        integrin = :any_contact
    end
    @kinds begin
        ecm
        vascular
        neovascular
        active
        migrating
        proliferating
        quiescent
        necrotic
        endothelial = (vascular, neovascular, active)
        viable = (migrating, proliferating, quiescent)
        cancer = (viable, necrotic)
    end
    @parameters begin
        T_m = 10.0
        γ_e = 8.0
        α = 300.0
        A_Q = 32.0
        A_EC = 64.0
        cycle = 1440.0
        χ_n = 100.0
        χ_V = 1.61e6
        T_RTK = 4.48e-3
        T_hyp = 2T_RTK
        T_V = 9.5e-4
        T_ITG = 0.3
        T_cad = 0.3
        T_Wnt = 0.15
        therapy = 1.0e9
        β_P = 0.0969375
        β_Q = 0.0451875
        J[kind, kind] = [
            66 12 12 12 12 12 12 10
            12 5 5 5 30 30 30 30
            12 5 5 5 30 30 30 30
            12 5 5 5 30 30 30 30
            12 30 30 30 8 8 8 10
            12 30 30 30 8 8 8 10
            12 30 30 30 8 8 8 10
            10 30 30 30 10 10 10 8
        ]
    end
    @variables begin
        V_target(cell) = ifelse(kind <= active, A_EC, A_Q)
        n_cell(cell) = 0.0
        V_cell(cell) = 0.0
        itg(cell) = 1.0
        rtk(cell) = 1.0
        wnt(cell) = 1.0
        cad(cell) = 0.0
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = NeighborOrder(4))
    @neighborhoods begin
        proposal = VonNeumann(1)
        faces = VonNeumann(1)
    end
    @fields n = JafariFields.nutrient(lattice) (
        JafariFields.cap => ifelse(
            (kind == migrating) | (kind == proliferating), β_P,
            ifelse(kind == quiescent, β_Q, 0.0)
        ),
        JafariFields.vessel => ismember(kind, endothelial),
    )
    @fields V = JafariFields.vegf(lattice) (
        JafariFields.ecs => ismember(kind, endothelial),
        JafariFields.hypoxic => kind == quiescent,
    )
    @energy begin
        contacts => J[kind, neighbor_kind]
        cells => γ_e * (volume - V_target)^2
        cells => α * (pieces > 1)
    end
    @drive copy => ifelse(
        (kind[new] == migrating) | (kind[old] == migrating),
        -χ_n * (n[target] - n[source]), 0.0
    )
    @drive copy => ifelse(
        (kind[new] == active) | (kind[old] == active),
        -χ_V * (V[target] - V[source]), 0.0
    )
    integrin in (:any_contact, :exempt_interior, :exempt_quiescent) || throw(
        ArgumentError(
            "JafariTumorAngiogenesis: `integrin` must be one of :any_contact, \
            :exempt_interior, :exempt_quiescent, got $(repr(integrin))"
        )
    )
    to_ecm = count(neighbor_kind == ecm for _ in contacts(faces))
    to_any = count(true for _ in contacts(faces))
    @before_mcs begin
        n_cell ~ integral(n) / volume
        V_cell ~ integral(V) / volume
        rtk ~ ifelse(
            kind ∈ endothelial, V_cell >= T_V, (n_cell >= T_RTK) & (mcs < therapy)
        )
        cad ~ (to_any - to_ecm) / volume >= T_cad
        wnt ~ to_ecm / volume >= T_Wnt
    end
    if integrin === :any_contact
        @before_mcs itg ~ ifelse(kind ∈ endothelial, to_ecm, to_any) / volume >= T_ITG
    elseif integrin === :exempt_interior
        @before_mcs itg ~ (to_ecm / volume >= T_ITG) | ((to_ecm == 0) & (kind ∈ cancer))
    else
        @before_mcs itg ~ (to_ecm / volume >= T_ITG) | (kind == quiescent)
    end
    grows = (itg > 0) & (rtk > 0)
    migrates = (itg > 0) & ((wnt > 0) | (cad == 0))
    @after_mcs V_target ~ Pre(V_target) + ifelse(
        grows & ((kind == migrating) | (kind == proliferating)), A_Q / cycle,
        ifelse(grows & (kind == active) & (cad == 0), A_EC / cycle, 0.0)
    )
    # the apoptosis output; a starved cell becomes quiescent instead
    starved = (mcs < therapy) & (n_cell < T_hyp)
    @remove cells(migrating, proliferating) when = !grows & !starved
    @remove cells(quiescent) when = mcs >= therapy
    @transition cells(quiescent) => necrotic when = n_cell < T_RTK
    @transition cells(migrating, proliferating) => quiescent when = n_cell < T_hyp
    @transition cells(proliferating, quiescent) => migrating when =
        migrates & (n_cell >= T_hyp)
    @transition cells(migrating, quiescent) => proliferating when =
        !migrates & (n_cell >= T_hyp)
    @transition cells(neovascular) => active when = V_cell >= T_V
    @divide cells(migrating, proliferating) when = grows & (volume >= 2A_Q),
        along = RandomPlane(), V_target => A_Q
    @divide cells(active) when = grows & (cad == 0) & (volume >= 2A_EC),
        along = RandomPlane(), V_target => A_EC
    @observed begin
        n_viable ~ count(true for c in cells(viable))
        tumor_sites ~ sum(volume for c in cells(cancer))
    end
    @sweep Metropolis(; temperature = T_m)
end

"""
    jafari_dims(; side = 1200.0, spacing = 4.0) -> (L, L)

Return the lattice size of [`JafariTumorAngiogenesis`](@ref) for a square domain of `side`
μm with sites of `spacing` μm. The defaults give the paper's domain, 1.44 mm² on 300 × 300
sites.

The rates and areas of the model hold for sites of 4 μm. Another `spacing` needs
other values.

# Examples
```jldoctest
julia> using PottsModels

julia> jafari_dims()
(300, 300)
```
"""
function jafari_dims(; side = 1200.0, spacing = 4.0)
    side > 0 && spacing > 0 || throw(
        ArgumentError("jafari_dims: side and spacing must be positive, got $side, $spacing")
    )
    L = round(Int, side / spacing)
    return (L, L)
end

# The boxes of one vessel line on a periodic axis of `L` sites: an 8-site block at each
# junction, and between them cells of about 8 sites, as sites along the axis.
function _vessel_segments(L, junctions, width)
    segments = Vector{Int}[]
    for (k, a) in enumerate(junctions)
        next = k == length(junctions) ? junctions[1] + L : junctions[k + 1]
        first_site = a + width
        gap = next - first_site
        gap > 0 || continue
        m = max(1, round(Int, gap / width))
        cuts = [first_site + div(gap * i, m) for i in 0:m]
        append!(segments, [mod1.(cuts[i]:(cuts[i + 1] - 1), L) for i in 1:m])
    end
    return segments
end

"""
    jafari_state(; lattice = (300, 300), vessels = true, center = nothing)
        -> [ownership => σ, kind => kinds]

Return the start of [`JafariTumorAngiogenesis`](@ref): four migrating tumor cells between
the vessels of the paper's Fig 6A.

- **Tumor.** The four quadrants of a disc of 132 sites (the paper's data start at 131), at
  `(156, 126)` on the paper's lattice.
- **Vessels.** Three vertical and two horizontal lines, 8 sites wide, of cells of about 8 ×
  8 sites. Their positions are read by eye from Fig 6A; the paper gives no numbers. Six
  cells are `neovascular`, at the places of the orange cells of the figure.

On another lattice the positions scale with it, and the sizes of the cells do not.

# Keywords
- `lattice = (300, 300)`: the 2D lattice size.
- `vessels = true`: `false` leaves the vessels out. The nutrient then has no source.
- `center = nothing`: the center of the tumor in sites; `nothing` scales `(156, 126)`.

Throws an `ArgumentError` for a lattice that is not 2D or is too small, for vessels that
overlap, and for a tumor on a vessel.

# Examples
```jldoctest
julia> using PottsModels

julia> σ, kinds = last.(jafari_state());

julia> count(==(:migrating), kinds), count(==(:neovascular), kinds)
(4, 6)
```
"""
function jafari_state(; lattice = (300, 300), vessels::Bool = true, center = nothing)
    length(lattice) == 2 ||
        throw(ArgumentError("jafari_state: the lattice must be 2D, got $lattice"))
    X, Y = lattice
    width = 8
    minimum(lattice) >= 16 || throw(
        ArgumentError("jafari_state: each axis needs at least 16 sites, got $lattice")
    )
    # Fig 6A, read off the axes: lines centered at x = 35, 131, 246 and y = 99, 199 of 300
    at(L, c) = clamp(round(Int, L * c / 300) - 3, 1, L - width + 1)
    xs, ys = at.(X, (35, 131, 246)), at.(Y, (99, 199))
    cx, cy = center === nothing ? (X * 156 / 300, Y * 126 / 300) : center
    σ, kinds = zeros(Int32, lattice), Symbol[]
    function paint!(I, J, k)
        push!(kinds, k)
        σ[I, J] .= length(kinds)
        return nothing
    end
    if vessels
        all(>=(width), diff(collect(xs))) && all(>=(width), diff(collect(ys))) || throw(
            ArgumentError("jafari_state: the vessels overlap on the lattice $lattice")
        )
        for x in xs, y in ys
            paint!(x:(x + width - 1), y:(y + width - 1), :vascular)
        end
        for x in xs, J in _vessel_segments(Y, ys, width)
            paint!(x:(x + width - 1), J, :vascular)
        end
        for y in ys, I in _vessel_segments(X, xs, width)
            paint!(I, y:(y + width - 1), :vascular)
        end
        # the six cells of the second inactive type (orange in Fig 6A)
        for (px, py) in
            ((131, 222), (155, 199), (131, 155), (246, 155), (140, 99), (246, 108))
            i = clamp(round(Int, X * px / 300), 1, X)
            j = clamp(round(Int, Y * py / 300), 1, Y)
            c = σ[i, j]
            c > 0 && (kinds[c] = :neovascular)
        end
    end
    # four quadrants of a disc of radius 6.5 with two more sites at each pole: 132 sites
    x0, y0 = floor(Int, cx) + 0.5, floor(Int, cy) + 0.5
    for sx in (-1, 1), sy in (-1, 1)
        push!(kinds, :migrating)
        for i in 0:6, j in 0:6
            (i + 0.5)^2 + (j + 0.5)^2 <= 6.5^2 || (i, j) in ((6, 0), (0, 6)) || continue
            s = (mod1(Int(x0 + sx * (i + 0.5)), X), mod1(Int(y0 + sy * (j + 0.5)), Y))
            σ[s...] == 0 || throw(
                ArgumentError("jafari_state: the tumor touches a vessel on $lattice")
            )
            σ[s...] = length(kinds)
        end
    end
    return [ownership => σ, kind => kinds]
end

"""
    jafari_phenotype(integrin, rtk, wnt, cadherin)
        -> (; growth, proliferation, apoptosis, migration)

Return the phenotype of a cell of [`JafariTumorAngiogenesis`](@ref) from its four `Bool`
receptor inputs: the table of Fig 3 of Jafari Nivlouei et al. (2021), as printed.

The 16 printed cells are `growth = proliferation = integrin & rtk`, `apoptosis = !growth`
and `migration = integrin & (wnt | !cadherin)`. The network of the paper's Table 1 gives 15
of them. It has no migration at `(true, false, false, false)`, where the figure prints it.

# Examples
```jldoctest
julia> using PottsModels

julia> jafari_phenotype(true, true, false, true)
(growth = true, proliferation = true, apoptosis = false, migration = false)
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function jafari_phenotype(integrin::Bool, rtk::Bool, wnt::Bool, cadherin::Bool)
    alive = integrin && rtk
    return (;
        growth = alive, proliferation = alive, apoptosis = !alive,
        migration = integrin && (wnt || !cadherin),
    )
end
