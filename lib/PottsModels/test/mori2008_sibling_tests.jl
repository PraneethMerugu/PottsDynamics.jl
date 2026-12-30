# The sibling of `MoriWavePinning` (see siblings_tests.jl): two rectangular cells with the
# paper's cubic kinetics (Eq. 13), each with a total of its own. Its front has an exact
# position, Eq. 18. It is built from public primitives only.

@testsetup module MoriSiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
module CubicPDE
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.Fields: DivKGrad, lattice_domain
    @parameters x y
    @variables u(..) free(..) [input = true] D(..) [input = true]
    # a₋ = b/2, a_T = 1 and a₊ = 3b/2, so b_c = 1
    function cubic(dims)
        U, B, K = u(t, x, y), free(t, x, y), D(t, x, y)
        eq = Differential(t)(U) ~ DivKGrad(:harmonic)(K, U) -
            (U - B / 2) * (U - 1) * (U - 3B / 2)
        return PDESystem(
            [eq], [u(0, x, y) ~ 0.0], lattice_domain(t, (x, y), dims), [t, x, y],
            [U, B, K]; name = :cubic
        )
    end
end
@potts_model CubicPinning begin
    @kinds medium cell
    @variables begin
        total(cell) = 0.0
        free(cell)
    end
    @lattice Lattice((40, 30))
    @fields u = CubicPDE.cubic((40, 30)) (
        free => free[owner], D => ifelse(owner != 0, 0.5, 0.0),
    )
    @equations free ~ total - integral(u) / volume
    @energy cells => (volume - 300.0)^2
    @sweep Metropolis(; temperature = 1.0e-9)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "S2 Mori sibling: a cubic front in each of two cells" setup = [
    MoriSiblingSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 40, 30)
    σ[6:35, 4:13] .= 1
    σ[6:35, 17:26] .= 2
    u = [σ[i, j] == 0 ? 0.0 : i <= 20 ? 1.5 : 0.5 for i in 1:40, j in 1:30]
    prob = PottsProblem(
        CubicPinning(; name = :c),
        [ownership => σ, kind => [:cell, :cell], :u => u, :total => [1.8, 2.2]], (0, 800);
        field_solver = ExplicitEuler(; substeps = 20)
    )
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    @test ownership(sol.u[end]) == σ
    # Eq. 18: the fraction is C / L − 3/2, and b = 1
    for (c, φ) in ((1, 0.3), (2, 0.7))
        @test mean(>(1), sol[:u][end][σ .== c]) ≈ φ atol = 0.034       # one site of 30
        @test sol[:free][end][c] ≈ 1 atol = 0.01
    end
end
