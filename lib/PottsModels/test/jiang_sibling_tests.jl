# The sibling of `Jiang2005` (see siblings_tests.jl): a 2D disc that starves from inside,
# built from public primitives only. One field on a grid coarsened by 2 is held on the
# medium and stepped twice per MCS, and starved cells join a scar that keeps their sites. No
# protein network, no cycle clock and no division.

@testsetup module JiangSiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
module FoodField
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: Coarse, laplacian, lattice_domain, masked
    const Dt = Differential(t)
    @parameters x y
    @variables food(..) [lattice_level = Coarse(2)]
    @variables eats(..)::Bool [input = true] bath(..)::Bool [input = true]
    function supply(lattice)
        @parameters D_f = 20.0 k_f = 0.5
        F, e, b = food(t, x, y), eats(t, x, y), bath(t, x, y)
        return PDESystem(
            [Dt(F) ~ D_f * laplacian(F) - k_f * e * F],
            [food(0, x, y) ~ 1.0, F ~ masked(b, 1.0)],
            lattice_domain(t, (x, y), lattice), [t, x, y], [F, e, b], [D_f, k_f];
            name = :supply
        )
    end
end
@potts_model StarvingDisc begin
    @kinds medium living scar
    @parameters begin
        λ = 2.0
        T = 8.0
        low = 0.3
        J[kind, kind] = [0 12 12; 12 8 8; 12 8 0]
    end
    @variables begin
        V_target(cell) = 16.0
        starved(cell) = 0.0
        heir(cell)::CellRef
    end
    @lattice Lattice((40, 40); boundary = Closed(), neighborhood = Moore(1))
    @fields food = FoodField.supply((40, 40)) (
        FoodField.eats => kind == living, FoodField.bath => kind == medium,
    )
    @energy begin
        cells => λ * (volume - V_target)^2
        contacts => J[kind, neighbor_kind]
    end
    @after_mcs begin
        starved ~ (kind == living) & (integral(food) / volume < low)
        heir ~ argmax(ifelse(kind == scar, 2.0, starved) for c in cells)
    end
    @remove cells(living) when = (starved > 0) & (heir != id), sites => heir,
        V_target[heir] += volume
    @transition cells(living) => scar when = (starved > 0) & (heir == id),
        V_target => volume
    @schedule repeat(2, sweep(fraction = 1 // 2), fields), after_mcs
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Jiang2005 sibling: a disc starves from inside" setup = [
    JiangSiblingSetup,
] tags = [:pottsmodels, :core] begin
    σ, n = zeros(Int32, 40, 40), 0
    for i in 5:4:33, j in 5:4:33
        hypot(i - 18.5, j - 18.5) < 16 || continue
        n += 1
        σ[i:(i + 3), j:(j + 3)] .= n
    end
    prob = PottsProblem(
        StarvingDisc(; name = :s), [ownership => σ, kind => fill(:living, n)], (0, 30);
        seed = 1, field_solver = BackwardEuler()
    )
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    @test Symbol(sol.retcode) === :Success
    u = sol.u[end]
    alive = u.cell.volume .> 0
    core = only(findall(alive .& (u.cell.kind .== 2)))            # one scar, in the middle
    @test u.cell.volume[core] > 32 && count(alive) > 5
    far(c) = maximum(I -> hypot(I[1] - 20.5, I[2] - 20.5), findall(==(c), u.ownership))
    @test far(core) < 14 && u.ownership[20, 20] == core
    # nothing starves without uptake
    fed = solve(remake(prob; p = [:k_f => 0.0]), SequentialCPM(); save_everystep = false)
    @test count(==(2), fed.u[end].cell.kind) == 0 && fed.stats.lifecycle.removals == 0
end
