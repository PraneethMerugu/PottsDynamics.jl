# `Mulberry2020` (M2051, M2052, M2053): the energy, the neighbor means and the equations
# against the oracles of shared/mulberry2020.jl, the jump twin against the rate equations,
# the layers of the three circuits with a control without cadherin adhesion, and warm steps
# without allocations. The device items are acceptance/mulberry2020_device_tests.jl.

@testsetup module MulberrySetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "mulberry2020.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "call_allocs.jl"))
using Statistics: var
using PottsDynamics: Rosenbrock23, SSA
const CIRCUITS = (:two_layer, :three_layer, :single_genotype)
const EDGELIST = SequentialCPM(; skip_interior = true)
"""A checkered block of 12 × 12 cells; the kind of each is given by `kinds`."""
function tissue(kinds; side = 12)
    n = isqrt(length(kinds))
    σ = zeros(Int32, n * side + 12, n * side + 12)
    for c in eachindex(kinds)
        i, j = fldmod(c - 1, n)
        σ[(6 + side * i) .+ (1:side), (6 + side * j) .+ (1:side)] .= c
    end
    return σ
end
"""`circuit` on a lattice of side `L` at the paper's density, run for `n` MCS."""
function layers(circuit, L, n, seed; dynamics = :ode, p = [], kwargs...)
    @named m = Mulberry2020(; circuit, dynamics, lattice = (L, L))
    op = [mulberry2020_state(; circuit, lattice = (L, L), seed); p]
    prob = PottsProblem(m, op, (0, n); seed, ode_solver = Rosenbrock23())
    return solve(prob, EDGELIST; save_everystep = false, kwargs...)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Mulberry2020: contact energy and the sign of the adhesion" setup = [
    MulberrySetup,
] tags = [:pottsmodels, :core] begin
    kinds = [isodd(c) ? :A : :B for c in 1:9]
    σ = tissue(kinds)
    cad = [1.5c for c in 1:9]
    @named m = Mulberry2020(; lattice = size(σ))
    prob = PottsProblem(m, [mulberry2020_state(σ, kinds); :cad => cad], (0, 1))
    @test total_energy(prob) ≈ morpheus_energy(σ, cad) rtol = 1.0e-10
    # cadherin lowers the energy, as strength = -1.6 does in Morpheus
    bare = remake(prob; p = [:s_E => 0.0])
    @test total_energy(prob) < total_energy(bare)
    @test total_energy(bare) ≈ morpheus_energy(σ, zeros(9)) rtol = 1.0e-10
    # control: the other sign is not our energy
    wrong = morpheus_energy(σ, cad; strength = 1.6)
    @test !isapprox(total_energy(prob), wrong; rtol = 0.01)
end

@testitem "Mulberry2020: neighbor means and equations of each circuit" setup = [
    MulberrySetup,
] tags = [:pottsmodels, :core] begin
    @testset "$circuit" for circuit in CIRCUITS
        kinds = [circuit !== :single_genotype && c % 3 == 0 ? :B : :A for c in 1:16]
        σ = tissue(kinds)
        # one MCS is 0.1 time units here, the time step of the Morpheus files
        @named m = Mulberry2020(;
            circuit, lattice = size(σ), mcs_duration = 0.1, signal_every = 1
        )
        start = mulberry2020_state(σ, kinds; circuit)
        prob = PottsProblem(
            m, start, (0, 150); seed = 3, ode_solver = Rosenbrock23(reltol = 1.0e-7)
        )
        sol = solve(prob, SequentialCPM(); saveat = 1)
        @test Symbol(sol.retcode) === :Success
        species = (:net₊L, :net₊R, :net₊I, :net₊E)
        levels(u) = [Tuple(getproperty(u.cell, s)[c] for s in species) for c in 1:16]
        y = levels(sol.u[1])
        @test all(c -> y[c][1] == (kinds[c] === :A ? 3000 : 0), 1:16)
        @test all(
            c -> y[c][2] == (kinds[c] === :B || circuit === :single_genotype ? 1000 : 0),
            1:16
        )
        means = worst = 0.0
        for k in 2:length(sol.u)
            u, v = sol.u[k - 1], sol.u[k]
            # one MCS: the sweep, the means and `cad` from the levels before the step of
            # the equations, then that step with the means held
            near = touching(v.ownership)
            for (name, x) in ((:L_nb, u.cell.net₊L), (:R_nb, u.cell.net₊R))
                ours, ref = getproperty(v.cell, name), reporter(circuit, kinds, x, near)
                means = max(means, maximum(abs.(ours .- ref) ./ (1 .+ ref)))
            end
            for c in 1:16
                y[c] = morpheus_step(
                    circuit, kinds[c], y[c], v.cell.L_nb[c], v.cell.R_nb[c], 0.1
                )
                worst = max(worst, maximum(abs.(levels(v)[c] .- y[c]) ./ (1 .+ y[c])))
            end
        end
        @test means < 1.0e-10
        @test worst < 1.0e-4
        # contact turns the cadherin on, and in the two-layer circuit only in the receivers
        o = mulberry2020_observables(sol.u[end])
        if circuit === :two_layer
            @test o.cadherin_B > 5 && o.cadherin_A == 0
        elseif circuit === :three_layer
            @test o.cadherin_B > 5 && 0.1 < o.cadherin_A < 10 / 3
        end
        # the adhesion reads a third of `E` in the A cells of the three-layer circuit
        share = [circuit === :three_layer && k === :A ? 1 / 3 : 1.0 for k in kinds]
        @test sol.u[end].cell.cad ≈ share .* sol.u[end - 1].cell.net₊E
    end
    # control: a receiver without a sender stays off
    σ = tissue(fill(:B, 4))
    @named m = Mulberry2020(; lattice = size(σ), mcs_duration = 0.1, signal_every = 1)
    alone = PottsProblem(
        m, mulberry2020_state(σ, fill(:B, 4)), (0, 150); ode_solver = Rosenbrock23()
    )
    u = solve(alone, SequentialCPM(); save_everystep = false).u[end]
    @test all(==(0), u.cell.net₊I) && all(==(0), u.cell.cad)
end

@testitem "Mulberry2020: the jump twin has the law of the rate equations" setup = [
    MulberrySetup,
] tags = [:pottsmodels, :core] begin
    # 64 cells without neighbors that carry a partner: independent birth-death processes.
    # A ligand starts at 3000, is made at the rate 1000 and lost at 0.1 per molecule.
    kinds = fill(:A, 64)
    σ = tissue(kinds)
    function ligand(dynamics, Ω)
        @named m = Mulberry2020(;
            dynamics, lattice = size(σ), mcs_duration = 0.1, signal_every = 1
        )
        prob = PottsProblem(
            m, mulberry2020_state(σ, kinds; Ω), (0, 100); seed = 5,
            ode_solver = Rosenbrock23(reltol = 1.0e-7)
        )
        sol = solve(prob, EDGELIST; save_everystep = false)
        @test Symbol(sol.retcode) === :Success
        return sol.u[end].cell.net₊L
    end
    e = exp(-1)
    μ = 1.0e4 * (1 - e) + 3000e                    # the solution at t = 10
    @test all(x -> isapprox(x, μ; rtol = 1.0e-5), ligand(:ode, 1.0))
    @testset "Ω = $Ω" for Ω in (1.0, 0.1)
        n = ligand(:ssa, Ω)
        @test all(isinteger, n)
        # binomial survivors of the start, and a Poisson number of new molecules
        v = Ω * (3000e * (1 - e) + 1.0e4 * (1 - e))
        @test abs(mean(n) - Ω * μ) < 4 * sqrt(v / 64)
        # the relative error of a variance of 64 normal draws is sqrt(2 / 63) = 0.18
        @test abs(var(n) / v - 1) < 4 * sqrt(2 / 63)
    end
    # the whole two-layer network in a tissue: means over the cells of 8 runs
    kinds = [isodd(c) ? :A : :B for c in 1:25]
    σ = tissue(kinds)
    function receivers(dynamics)
        @named m = Mulberry2020(;
            dynamics, lattice = size(σ), mcs_duration = 0.1, signal_every = 1
        )
        prob = PottsProblem(
            m, mulberry2020_state(σ, kinds), (0, 200); ode_solver = Rosenbrock23()
        )
        ens = EnsembleProblem(
            prob; prob_func = (q, ctx) -> remake(q; seed = ctx.sim_id)
        )
        sols = solve(
            ens, SequentialCPM(), EnsembleThreads(); trajectories = 8,
            save_everystep = false
        )
        B = findall(==(:B), kinds)
        return map(s -> mean(getproperty(s.u[end].cell, :net₊R)[B]), sols.u),
            map(s -> mean(s.u[end].cell.cad[B]), sols.u),
            reduce(vcat, [s.u[end].cell.cad[B] for s in sols.u])
    end
    R, E, _ = receivers(:ode)
    R′, E′, single = receivers(:ssa)
    @test mean(R′) ≈ mean(R) rtol = 0.02
    @test abs(mean(E′) - mean(E)) < 4 * sqrt(mean(E) / length(single)) + 0.1
    # fewer than ten cadherins per cell: Poisson noise, which the rate equations lack
    @test 0.6 < var(single) / mean(single) < 1.5
end

@testitem "Mulberry2020: what is refused, the start and the layer measures" setup = [
    MulberrySetup,
] tags = [:pottsmodels, :core] begin
    @test_throws "`circuit` must be" Mulberry2020(; name = :m, circuit = :four_layer)
    @test_throws "`dynamics` must be" Mulberry2020(; name = :m, dynamics = :sde)
    @test_throws "`circuit` must be" mulberry2020_state(; circuit = :none)
    @test_throws "2D" mulberry2020_state(; lattice = (30, 30, 30))
    @test_throws "positive" mulberry2020_state(; Ω = 0)
    @test_throws "the kinds are" mulberry2020_state(ones(Int, 12, 12), [:C])
    @test_throws "not both 0" mulberry2020_state(; senders = 0, receivers = 0)
    for (circuit, a, b) in (
            (:two_layer, 60, 40), (:three_layer, 90, 18), (:single_genotype, 100, 0),
        )
        σ, kinds = last.(mulberry2020_state(; circuit, seed = 4)[1:2])
        @test (count(==(:A), kinds), count(==(:B), kinds)) == (a, b)
        @test all(c -> count(==(c), σ) == 1, eachindex(kinds))
        @test all(i -> hypot(i[1] - 150.5, i[2] - 150.5) <= 100, findall(>(0), σ))
    end
    @test mulberry2020_state(; seed = 1) != mulberry2020_state(; seed = 2)
    # a disk of B in a ring of A, the ring without a core, and the two swapped
    r = [hypot(x - 30.5, y - 30.5) for x in 1:60, y in 1:60]
    sector = [1 + (x > 30) + 2 * (y > 30) for x in 1:60, y in 1:60]
    σ = map((d, s) -> d > 25 ? 0 : d > 12 ? 4 + s : s, r, sector)
    inside = [fill(:B, 4); fill(:A, 4)]
    o = mulberry2020_observables(σ, inside, [fill(9.0, 4); fill(3.0, 4)])
    @test o.layer_order == 1 && o.core_exposed == 0 && o.core_joined == 1
    @test o.roundness ≈ 1 atol = 0.01
    @test (o.aggregates, o.cells, o.core, o.middle) == (1, 8, 4, 4)
    @test ismissing(o.middle_order) && (o.cadherin_A, o.cadherin_B) == (3, 9)
    o = mulberry2020_observables(σ, reverse(inside), zeros(8))
    @test o.layer_order == 0 && o.core_exposed == 1
    # three layers: two of the outer cells are induced
    o = mulberry2020_observables(σ, fill(:A, 8), [9.0, 9, 3, 3, 0, 0, 0, 0])
    @test o.middle_order == 1 && (o.core, o.middle) == (2, 2)
    # beside B cells, an A cell with much cadherin (noise) is not in the core
    o = mulberry2020_observables(σ, inside, [fill(9.0, 4); 6.0; 3.0; 0.0; 0.0])
    @test (o.core, o.middle, o.layer_order, o.middle_order) == (4, 2, 1, 0.5)
    # two aggregates, one core each; the larger one gives the center
    two = zeros(Int, 40, 20)
    two[3:12, 5:14] .= 1
    two[25:36, 5:16] .= 2
    o = mulberry2020_observables(two, [:B, :B], [9.0, 9.0])
    @test o.aggregates == 2 && o.core_joined == 0.5 && ismissing(o.layer_order)
    @test o.roundness ≈ 3 / π atol = 0.01                # a square
    @test_throws "no cell" mulberry2020_observables(zeros(Int, 4, 4), [:A], [0.0])
    @test_throws DimensionMismatch mulberry2020_observables(two, [:B, :B], [1.0])
end

@testitem "Mulberry2020: warm steps allocate nothing" setup = [MulberrySetup] tags = [
    :pottsmodels, :core,
] begin
    @testset "$dynamics $(nameof(typeof(alg)))" for dynamics in (:ode, :ssa),
            alg in (EDGELIST, CheckerboardCPM())
        # a neighbor reading in every MCS, so the measured step has one
        @named m = Mulberry2020(; dynamics, lattice = (60, 60), signal_every = 1)
        op = mulberry2020_state(; lattice = (60, 60), senders = 5, receivers = 4)
        prob = PottsProblem(m, op, (0, 200); ode_solver = Rosenbrock23())
        integ = init(prob, alg; save_start = false, save_everystep = false)
        foreach(_ -> step!(integ), 1:50)
        @test minimum(_ -> call_allocated(step!, integ), 1:3) == 0
    end
end
