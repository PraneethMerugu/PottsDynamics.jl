# The sibling of `Mulberry2020` (see siblings_tests.jl): lateral inhibition that drives
# sorting, on a hexagonal lattice, built from public primitives only. The neighbors' Delta,
# weighted by the shared boundary, lowers a cell's own Delta (Collier et al. 1996, as plain
# `@equations` and not a component), and the cells with little Delta make an adhesion
# molecule that acts with the arithmetic mean of the two cells.

@testsetup module MulberrySiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
@potts_model LateralInhibitionSorting begin
    @kinds medium cell
    @parameters begin
        T = 6.0
        J[kind, kind] = [0 14; 14 14]
        s = 8.0
        ν = 0.1
    end
    @variables begin
        delta(cell) = 0.9 + 0.1 * rand()
        notch(cell) = 0.0
        seen(cell) = 0.0
        glue(cell) = 0.0
    end
    @lattice Lattice((48, 48); geometry = Hexagonal(), neighborhood = Hex(2))
    @energy begin
        cells(cell) => (volume - 30.0)^2
        contacts => J[kind, neighbor_kind] + ifelse(
            (owner != 0) & (neighbor_owner != 0), AdditiveAdhesion(glue; strength = s), 0.0
        )
    end
    @equations begin
        D(notch) ~ seen^2 / (0.01 + seen^2) - notch
        D(delta) ~ ν * (1 / (1 + 100 * notch^2) - delta)
    end
    @after_mcs begin
        seen ~ sum(
            delta[n] * common_surface_area(id, n) for n in neighbors(id)
        ) / max(surface, 1)
        glue ~ ifelse(delta < 0.3, 1.0, 0.0)
    end
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Mulberry2020 sibling: lateral inhibition with weighted contacts" setup = [
    MulberrySiblingSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 48, 48)
    for c in 1:36
        i, j = fldmod(c - 1, 6)
        σ[(10 + 5i):(14 + 5i), (10 + 5j):(14 + 5j)] .= c
    end
    prob = PottsProblem(
        LateralInhibitionSorting(; name = :l), [ownership => σ, kind => fill(:cell, 36)],
        (0, 300); seed = 1, ode_solver = PottsDynamics.Rosenbrock23()
    )
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    @test Symbol(sol.retcode) === :Success
    delta = sol.u[end].cell.delta
    # a mixture of high and low cells out of a uniform start
    @test count(>(0.6), delta) >= 3 && count(<(0.3), delta) >= 12
    # control: without contacts between the cells every cell keeps its Delta
    lone = zeros(Int32, 48, 48)
    lone[8:12, 8:12] .= 1
    lone[30:34, 30:34] .= 2
    apart = remake(prob; u0 = [ownership => lone, kind => fill(:cell, 2)])
    u = solve(apart, SequentialCPM(); save_everystep = false).u[end]
    @test all(>(0.9), u.cell.delta[1:2])
end
