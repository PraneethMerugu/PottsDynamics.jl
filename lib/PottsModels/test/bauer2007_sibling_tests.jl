# The sibling of `Bauer2007` (see siblings_tests.jl): a scout that eats its way through a
# gel on a small lattice, built from public primitives only. The cell nearest to the source
# leads, the leader dissolves the gel, and only cells and the liquid behind them copy. No
# buds, no cell cycle and no thresholds.

@testsetup module BauerSiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
module CueField
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: laplacian, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables Q(..)
    function cue(lattice)
        @parameters D_Q = 50.0 S_Q = 1.0
        dom = lattice_domain(t, (x, y), lattice)
        L = maximum(dom[2].domain)
        return PDESystem(
            [Dt(Q(t, x, y)) ~ D_Q * laplacian(Q(t, x, y))],
            [Q(0, x, y) ~ 0.0, Q(t, 0, y) ~ 0.0, Q(t, L, y) ~ S_Q], dom, [t, x, y],
            [Q(t, x, y)], [D_Q, S_Q]; name = :cue
        )
    end
end
@potts_model GelScouts begin
    @kinds medium liquid gel scout follower
    @parameters begin
        λ = 1.0
        T = 4.0
        χ = 400.0
        melt = 0.5
    end
    @variables begin
        q(cell) = 0.0
        sink(cell)::CellRef
    end
    @lattice Lattice((40, 30); boundary = (Closed(), Periodic()), neighborhood = Moore(1))
    @neighborhoods begin
        proposal = UnlikeNeighbor(Moore(1))
        near = VonNeumann(1)
    end
    @fields Q = CueField.cue((40, 30))
    @energy begin
        cells(scout, follower) => λ * (volume - 25.0)^2
        contacts => 6.0 * (kind != neighbor_kind)
    end
    @drive copy => ifelse(kind[new] == scout, -χ * (Q[target] - Q[source]), 0.0)
    @constraint (kind[new] == scout) | (kind[new] == follower) | (kind[new] == liquid)
    @constraint kind[old] != gel
    @after_mcs begin
        q ~ integral(Q) / volume
        sink ~ ifelse(kind == gel, only(cells(liquid)), 0)
    end
    leads = id == argmax(q for c in cells(scout, follower))
    @transition cells(follower) => scout when = leads
    @transition cells(scout) => follower when = !leads
    @convert_sites melting cells(gel) begin
        to = sink
        at = any(kind[n] == scout for n in near(site))
        p = melt
    end
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Bauer2007 sibling: scouts melt a gel" setup = [BauerSiblingSetup] tags = [
    :pottsmodels, :core,
] begin
    σ = ones(Int32, 40, 30)
    σ[16:40, :] .= 2
    σ[6:10, 8:12] .= 3
    σ[6:10, 13:17] .= 4
    kinds = [:liquid, :gel, :scout, :follower]
    prob = PottsProblem(
        GelScouts(; name = :g), [ownership => σ, kind => kinds], (0, 150);
        seed = 1, field_solver = BackwardEuler()
    )
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); saveat = 50)
    @test Symbol(sol.retcode) === :Success
    gel(s) = [count(==(2), u.ownership) for u in s.u]
    @test gel(sol)[1] == 750 && gel(sol)[end] < 740 && issorted(gel(sol); rev = true)
    # exactly one scout at a time, and the gel stays whole without the melting
    @test all(k -> count(==(3), k) == 1, sol[:kind])
    hard = solve(remake(prob; p = [:melt => 0.0]), SequentialCPM(); saveat = 50)
    @test all(==(750), gel(hard))
end
