# # Sprouting blood vessels
#
# This is a short tour of the model on the PottsDynamics.jl page <https://praneethmerugu.github.io/PottsDynamics.jl/dev/published/07_bauer2007/>.
#
# - **Packages:** `PottsDynamics`, `PottsModels`, `CairoMakie`. Install: <https://praneethmerugu.github.io/PottsDynamics.jl/dev/#Quickstart>.
# - **Run it:** `julia --project=. bauer2007.jl`. Movies go to the folder `bauer2007`. To
#   see the figures too, run it in an editor or a notebook.
# - **Open it as a notebook:** `slate bauer2007.jl`, with KaimonSlate
#   (`pkg> app add KaimonSlate`).
#
# A tumor that needs oxygen sends out the signal VEGF. Cells of a nearby vessel follow it,
# and a new vessel sprouts. Bauer, Jackson and Jiang (2007) modeled the first days of a
# sprout, cell by cell, in a tissue of fibers, fluid and other cells.
#
# **Paper:** Bauer, Jackson and Jiang, "A Cell-Based Model Exhibiting Branching and
# Anastomosis during Tumor-Induced Angiogenesis", *Biophys. J.* **92**, 3105–3121 (2007),
# doi:[10.1529/biophysj.106.101501](https://doi.org/10.1529/biophysj.106.101501).
# **Constructor:** `Bauer2007`. **Checked against the paper:** provisional.
# Most checks fail: our sprouts are too short and too wide.
#
# ## Quickstart
#
# Five days of one sprout, with the paper's stroma and in plain fluid:

using PottsDynamics, PottsModels, CairoMakie

@named sprout = Bauer2007()
function five_days(; stroma...)
    start = bauer2007_state(; stroma...)
    prob = PottsProblem(
        sprout, start, (0, 120); seed = 1, capacity = 64,
        field_solver = BackwardEuler(; linsolve = LatticePCG(; maxiters = 200))
    )
    return solve(prob, SequentialCPM(); save_everystep = false)
end
tissue = five_days()
fluid = five_days(; fibers = false, tissue = false)

fig = Figure(size = (840, 300))
for (j, (sol, title)) in enumerate(((tissue, "fibers and tissue"), (fluid, "plain fluid")))
    ax = Axis(fig[1, j]; title, aspect = DataAspect())
    hidedecorations!(ax)
    pottsplot!(ax, sol; color = :kind, boundaries = false)
end
fig

# ## The model at a glance
#
# | Mechanism | In the paper | In the model |
# |:--|:--|:--|
# | Adhesion and cell area | Eq. (2) | `contacts => …`, `cells(…) => γ * (volume - …)^2` |
# | The tip follows VEGF | Eq. (3) | `@drive copy => …` |
# | VEGF spreads, decays and is taken up | Eq. (1) | `@fields V = …` |
# | The leading cell is the tip | p. 3112 | `lead`, `@transition … => tip` |
# | One cell behind it divides | p. 3112, p. 3119 | `pick`, `@divide` |
# | The tip dissolves fibers | p. 3112 | `@convert_sites degradation` |
#
# VEGF is a ModelingToolkit `PDESystem`. Its input `ec` marks the endothelial sites:

module Bauer2007Fields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: laplacian, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables V(..) ec(..)::Bool [input = true]

    # `∂V/∂t = D ΔV − λ V − B`, with `B = min(V, β) = V − max(V − β, 0)` on endothelial
    # sites; `V = 0` at the parent vessel, `V = S` at the tumor, periodic in y
    function vegf(lattice)
        @parameters D_V = 117381.0 λ_V = 0.6498 β = 2.34375e-4 S = 0.035
        dom = lattice_domain(t, (x, y), lattice)
        Lx, Ly = maximum(dom[2].domain), maximum(dom[3].domain)
        W = V(t, x, y)
        eq = Dt(W) ~ D_V * laplacian(W) - λ_V * W - (W - max(W - β, 0)) * ec(t, x, y)
        bcs = [
            V(0, x, y) ~ 0.0, V(t, 0, y) ~ 0.0, V(t, Lx, y) ~ S, V(t, x, 0) ~ V(t, x, Ly),
        ]
        return PDESystem(
            [eq], bcs, dom, [t, x, y], [W, ec(t, x, y)], [D_V, λ_V, β, S]; name = :vegf
        )
    end
end

# The complete model couples it:

@potts_model Sprouts begin
    @structural_parameters begin
        lattice = (300, 192)
        buds = 1
        proliferation = :region
        adhesion = NeighborOrder(2)
        chemotaxis = :gain
    end
    @kinds begin
        medium
        fluid
        matrix
        tissue
        tip
        stalk
        proliferating
        inactive
        endothelial = (tip, stalk, proliferating, inactive)
    end
    @parameters begin
        T = 0.01
        A_e = 256.0
        γ_e = 0.7
        γ_t = 0.8
        γ_m = 0.0
        γ_f = 0.0
        μ = -1.5e5
        v_a = 1.0e-4
        v_p = 5.0e-3
        cycle = 18.0
        doubled = 0.9
        d_p = 16.0
        both = 0.0
        k_deg = 1.0
        refill = 1.0
        J[kind, kind] = [
            0 0 0 0 0 0 0 0
            0 35 35 32 32 32 32 32
            0 35 5 30 16 16 16 16
            0 32 30 2 31 31 31 31
            0 32 16 31 1 1 1 1
            0 32 16 31 1 1 1 1
            0 32 16 31 1 1 1 1
            0 32 16 31 1 1 1 1
        ]
    end
    @variables begin
        bud(cell) = 1.0
        A_rest(cell)
        clock(cell) = 0.0
        x_c(cell) = 0.0
        V_c(cell) = 0.0
        active(cell) = 1.0
        front(cell) = 0.0
        lead(cell) = 0.0
        zone(cell) = 0.0
        pick(cell) = 0.0
        pore(cell)::CellRef
        rim(cell) = 0.0
    end
    @initialization_equations A_rest ~ volume
    @lattice Lattice(lattice; boundary = (Closed(), Periodic()), neighborhood = adhesion)
    @neighborhoods begin
        proposal = UnlikeNeighbor(Moore(1))
        ring = Moore(1)
    end
    @fields V = Bauer2007Fields.vegf(lattice) (
        Bauer2007Fields.ec => ismember(kind, endothelial),
    )
    @energy begin
        contacts => J[kind, neighbor_kind]
        cells(endothelial) =>
            γ_e * (volume - A_e * ifelse(kind == proliferating, 2, 1))^2
        cells(tissue) => γ_t * (volume - A_rest)^2
        cells(matrix) => γ_m * (volume - A_rest)^2
        cells(fluid) => γ_f * (volume - A_rest)^2
    end
    wins = (kind[new] == tip) | ((kind[new] == proliferating) & (both > 0.5))
    loses = (kind[old] == tip) | ((kind[old] == proliferating) & (both > 0.5))
    chemotaxis in (:gain, :gain_or_loss) || throw(
        ArgumentError(
            "Bauer2007: `chemotaxis` must be :gain or :gain_or_loss, got \
            $(repr(chemotaxis))"
        )
    )
    counts = chemotaxis === :gain ? wins : wins | loses
    @drive copy => ifelse(counts, μ * (V[target] - V[source]), 0.0)
    @constraint (kind[new] ∈ endothelial) |
        ((kind[new] == fluid) & (kind[old] ∈ endothelial) & (refill > 0.5))
    @constraint (kind[new] != inactive) & (kind[old] != inactive)

    proliferation in (:region, :vegf) || throw(
        ArgumentError(
            "Bauer2007: `proliferation` must be :region or :vegf, got \
            $(repr(proliferation))"
        )
    )
    far = 1.0e6
    # over the cells of the same bud: the maximum of `x`, and whether this cell has it
    highest(x) = sum(
        ifelse(
            bud == b, maximum(ifelse(bud == b, x, -far) for c in cells(endothelial)), 0.0
        ) for b in 1:buds
    )
    is_highest(x) = sum(
        ifelse(
            (bud == b) & (x > -far),
            id == argmax(ifelse(bud == b, x, -far) for c in cells(endothelial)), false
        ) for b in 1:buds
    )
    in_bud(p) = sum(
        ifelse(bud == b, count(p & (bud == b) for c in cells(endothelial)), 0)
            for b in 1:buds
    )
    tip_grows = (proliferation === :region) & (d_p <= 0)
    done = (active > 0) & (clock >= cycle) & (volume >= 2 * doubled * A_e)
    @after_mcs begin
        x_c ~ centroid(1)
        V_c ~ integral(V) / volume
        active ~ (kind ∈ endothelial) & (V_c >= v_a)
        clock ~ ifelse(kind == proliferating, Pre(clock) + 1, 0.0)
        # the leading active cell of each bud; a proliferating cell does not migrate
        front ~ ifelse((active > 0) & ((kind != proliferating) | tip_grows), x_c, -far)
        lead ~ is_highest(front)
    end
    if proliferation === :region
        # one cell of each bud at a time: the one nearest to `d_p` behind the leading cell
        @after_mcs begin
            zone ~ ifelse(
                (active > 0) & (kind != proliferating),
                -abs(highest(front) - x_c - d_p) -
                    ifelse((lead > 0) & (d_p > 0), far / 2, 0.0),
                -far
            )
            pick ~ is_highest(zone) & (in_bud(kind == proliferating) == 0)
        end
    else
        # every active cell with enough VEGF, but not the leading one, unless it is alone
        @after_mcs pick ~ (active > 0) & (kind != proliferating) & (V_c >= v_p) &
            ((lead == 0) | (in_bud(active > 0) == 1))
    end
    @transition cells(tip, stalk, proliferating) => inactive when = active == 0,
        clock => 0.0
    @transition cells(proliferating) => stalk when = done, clock => 0.0
    @transition cells(tip, stalk, inactive) => proliferating when = pick > 0, clock => 1.0
    @transition cells(stalk, inactive) => tip when = lead > 0
    @transition cells(tip) => stalk when = lead == 0
    @transition cells(inactive) => stalk when = active > 0
    @divide cells(proliferating) when = done, along = minor_axis()

    # the tip turns matrix sites next to it into fluid, `k_deg` of them per MCS on average
    touches_tip = any(kind[n] == tip for n in ring(site))
    @after_mcs begin
        pore ~ ifelse(kind == matrix, argmax(volume for c in cells(fluid)), 0)
        rim ~ integral((kind == matrix) & touches_tip)
    end
    @convert_sites degradation cells(matrix) begin
        to = pore
        at = touches_tip
        p = k_deg * count(kind == tip for c in cells(endothelial)) / max(rim[owner], 1)
    end
    @observed begin
        n_cells ~ count(true for c in cells(endothelial))
        sprout_sites ~ sum(volume for c in cells(endothelial))
    end
    @sweep Metropolis(; temperature = T)
end

# `Sprouts` is the source of `Bauer2007` under another name, so that you can edit it.
#
# ## Explore
#
# `bauer2007_observables` measures a sprout as the paper does:

bauer2007_observables(tissue.u[end]; mcs = 120)

# Other questions are one keyword away: `remake(prob; p = [:μ => 0.0])` turns chemotaxis
# off, and `Bauer2007(; proliferation = :vegf)` lets VEGF decide which cells divide.
#
# ## Reference
#
# Docstrings, in the REPL: `?Bauer2007`, `?bauer2007_dims`, `?bauer2007_state`, `?bauer2007_observables`.
