# The sibling of `JafariTumorAngiogenesis` (see siblings_tests.jl): a sender and receivers
# on a small lattice, built from public primitives only. A starved sender makes a signal,
# the signal switches receivers to a chemotactic kind, and the continuity penalty reads
# `largest_piece`. No Boolean table, no clamp and no division.

@testsetup module JafariSiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
module SignalField
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: laplacian, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables S(..) on(..)::Bool [input = true]
    function signal(lattice)
        @parameters D_S = 0.5 k = 0.02
        X, O = S(t, x, y), on(t, x, y)
        return PDESystem(
            [Dt(X) ~ D_S * laplacian(X) - k * X + k * O], [S(0, x, y) ~ 0.0],
            lattice_domain(t, (x, y), lattice), [t, x, y], [X, O], [D_S, k];
            name = :signal
        )
    end
end
@potts_model StarvedSender begin
    @kinds medium sender resting moving
    @parameters begin
        λ = 2.0
        T = 8.0
        χ = 300.0
        S_on = 0.01
        J[kind, kind] = 12.0
    end
    @variables level(cell) = 0.0
    @lattice Lattice((36, 36); boundary = Periodic(), neighborhood = Moore(1))
    @fields S = SignalField.signal((36, 36)) (SignalField.on => kind == sender,)
    @energy begin
        cells => λ * (volume - 25.0)^2 + 100.0 * (largest_piece != volume)
        contacts => J[kind, neighbor_kind]
    end
    @drive copy => ifelse(kind[new] == moving, -χ * (S[target] - S[source]), 0.0)
    @before_mcs level ~ integral(S) / volume
    @transition cells(resting) => moving when = level >= S_on
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "JafariTumorAngiogenesis sibling: a starved sender recruits" setup = [
    JafariSiblingSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 36, 36)
    σ[16:20, 16:20] .= 1
    σ[24:28, 16:20] .= 2
    σ[1:5, 1:5] .= 3
    op = [ownership => σ, kind => [:sender, :resting, :resting]]
    prob = PottsProblem(StarvedSender(; name = :s), op, (0, 60); seed = 1)
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); saveat = 20)
    @test Symbol(sol.retcode) === :Success
    # the near receiver answers before the far one, and nothing changes without the signal
    @test sol[:kind][end][2] == 3 && sol[:kind][1] == [1, 2, 2]
    @test sol[:level][end][2] > sol[:level][end][3]
    off = remake(prob; p = [:S_on => 1.0e3])
    @test solve(off, SequentialCPM(); save_everystep = false)[:kind][end] == [1, 2, 2]
end
