# Population folds in model ODE rates: a fold that is constant over the step is computed
# once per MCS, into a model slot before the ODE phase; one that reads a model ODE unknown
# or `time` stays in the rate, at every solver stage.

@testsetup module ModelODEFoldsSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, generated_code
using PottsDynamics.ModelingToolkitBase: mtkcompile
using OrdinaryDiffEqTsit5: Tsit5

# `held = ε * time` in every fold, with `ε = 0`, keeps the folds in the rates: the same
# model, unhoisted.
@potts_model PoolFolds begin
    @structural_parameters held = false
    @kinds medium A B
    @parameters ε = 0.0
    @variables begin
        y(cell) = 1.0
        M(model) = 1.0
        N(model) = 2.0
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 9.0)^2
    @equations D(y) ~ 0.02 * volume - 0.3 * y
    if held
        @equations begin
            D(M) ~ -0.5 * M + 0.01 * sum(y * volume * (1 + ε * time) for c in cells(B)) *
                (1 + any(volume + ε * time > 9 for c in cells(A)))
            D(N) ~ 0.1 * M - 0.1 * N * mean(y * (1 + ε * time) for c in cells) +
                0.01 * sum(y * mcs * (1 + ε * time) for c in cells)
        end
    else
        @equations begin
            D(M) ~ -0.5 * M + 0.01 * sum(y * volume for c in cells(B)) *
                (1 + any(volume > 9 for c in cells(A)))
            D(N) ~ 0.1 * M - 0.1 * N * mean(y for c in cells) +
                0.01 * sum(y * mcs for c in cells)
        end
    end
    @sweep Metropolis(; temperature = 5.0)
end

# One fold of each kind: constant, of an unknown, of the other unknown, of `time`
@potts_model MixedFolds begin
    @kinds medium A
    @variables begin
        y(cell) = 1.0
        M(model) = 1.0
        N(model) = 2.0
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 9.0)^2
    @equations begin
        D(M) ~ 0.01 * sum(volume for c in cells) - 0.01 * sum(y * M for c in cells)
        D(N) ~ 0.01 * sum(y * M for c in cells) - 0.1 * N +
            0.01 * sum(y * cos(time) for c in cells)
    end
    @sweep Metropolis(; temperature = 5.0)
end

# The fold in the rate, or stored by an update before the equations
@potts_model StoredFold begin
    @structural_parameters stored = false
    @kinds medium A B
    @variables begin
        M(model) = 1.0
        S(model) = 0.0
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 9.0)^2
    @after_mcs S ~ sum(volume^2 for c in cells(B))
    if stored
        @equations D(M) ~ 0.01 * S - 0.3 * M^2
    else
        @equations D(M) ~ 0.01 * sum(volume^2 for c in cells(B)) - 0.3 * M^2
    end
    @sweep Metropolis(; temperature = 5.0)
end

"""The state of 16 cells in 3 × 3 blocks: σ and the kinds."""
function pool_op(; kinds = (:A, :B))
    σ = zeros(Int32, 20, 20)
    c = 0
    for j in 2:5:17, i in 2:5:17
        σ[i:(i + 2), j:(j + 2)] .= (c += 1)
    end
    return [ownership => σ, kind => [kinds[mod1(k, length(kinds))] for k in 1:c]]
end

slots(c) = getfield(c, :model_ode_pops)
"""The loops over the cell slots in the code `ex`."""
function cell_loops(ex)
    n = Ref(0)
    walk(x) = x isa Expr && (
        n[] += x.head === :for && occursin("length(st.cell.kind)", string(x.args[1]));
        foreach(walk, x.args)
    )
    walk(ex)
    return n[]
end
"""The phases' code that writes the model column `name`, in run order."""
writers(code, name) = findall(code.phases) do ex
    occursin(Regex("st\\.model\\.$name\\[1\\] = "), string(ex))
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "model ODE folds: constant folds run once, before the ODE phase" setup = [
    ModelODEFoldsSetup,
] tags = [:potts, :symbolic] begin
    solvers = (
        ExplicitEuler(), PottsDynamics.RK4(; substeps = 2), PottsDynamics.Rosenbrock23(),
    )
    for ode_solver in solvers
        c = mtkcompile(PoolFolds(; name = :pool))
        @test length(slots(c)) == 4
        code = generated_code(c; ode_solver)
        fold = only(writers(code, "__modelodepop1"))
        ode = only(writers(code, "M"))
        # directly before the model ODEs, after the cell ODE that writes `y`
        @test ode == fold + 1
        @test occursin("st.cell.y[c] = ", string(code.phases[fold - 1]))
        @test cell_loops(code.phases[fold]) == 4
        @test cell_loops(code.phases[ode]) == 0
        # the control: the same folds with `time` are in the rates, at every stage
        # (`Rosenbrock23` has no derivative of them, and refuses them)
        ode_solver isa PottsDynamics.Rosenbrock23 && continue
        h = mtkcompile(PoolFolds(; name = :pool, held = true))
        @test isempty(slots(h))
        held = generated_code(h; ode_solver)
        @test isempty(writers(held, "__modelodepop1"))
        @test cell_loops(held.phases[only(writers(held, "M"))]) >= 4
    end
end

@testitem "model ODE folds: a fold of an unknown or of `time` stays in the rate" setup = [
    ModelODEFoldsSetup,
] tags = [:potts, :symbolic] begin
    c = mtkcompile(MixedFolds(; name = :mixed))
    @test occursin("volume", string(last(only(slots(c)))))
    code = generated_code(c; ode_solver = ExplicitEuler())
    @test cell_loops(code.phases[only(writers(code, "__modelodepop1"))]) == 1
    @test cell_loops(code.phases[only(writers(code, "M"))]) == 3
    # two substeps against a host oracle: the folds of `M` and `time` follow the stages
    n = 2
    prob = PottsProblem(
        MixedFolds(; name = :mixed), pool_op(; kinds = (:A,)), (0, 4); seed = 5,
        ode_solver = ExplicitEuler(; substeps = n)
    )
    sol = solve(prob, SequentialCPM(); saveat = 0:4)
    M, N, y = 1.0, 2.0, 16.0
    for (k, u) in enumerate(sol.u[2:end])
        V = sum(u.cell.volume)
        for s in 0:(n - 1)
            dM = 0.01 * V - 0.01 * y * M
            dN = 0.01 * y * M - 0.1 * N + 0.01 * y * cos(k - 1 + s / n)
            M, N = M + dM / n, N + dN / n
        end
        @test u.model.M[1] ≈ M && u.model.N[1] ≈ N
    end
end

@testitem "model ODE folds: the values of the unhoisted rates" setup = [
    ModelODEFoldsSetup,
] tags = [:potts, :symbolic] begin
    RK4, Rosenbrock23, Adaptive = PottsDynamics.RK4, PottsDynamics.Rosenbrock23,
        PottsDynamics.Adaptive
    runs(model, T, alg; kw...) = map((false, true)) do off
        solve(
            PottsProblem(model(off), pool_op(), (0, 8); seed = 2, T, kw...), alg;
            saveat = 0:8
        ).u
    end
    algs = (SequentialCPM(), CheckerboardCPM())
    # a rate of two terms: bit for bit the rate that reads the fold stored by an update
    stored(off) = StoredFold(; name = :fold, stored = off)
    for ode_solver in (
                ExplicitEuler(; substeps = 3), RK4(; substeps = 2), Rosenbrock23(),
                Adaptive(Tsit5()),
            ), T in (Float64, Float32), alg in algs
        a, b = runs(stored, T, alg; ode_solver)
        @test all(((x, y),) -> x.model.M == y.model.M, zip(a, b))
        @test allunique([x.model.M[1] for x in a])
    end
    # Rates of more terms: the generated code adds the terms in the order of their code
    # (D-107), which a slot changes, so the last bits can differ
    held(off) = PoolFolds(; name = :pool, held = off)
    for kw in (
                (; ode_solver = ExplicitEuler(; substeps = 3)),
                (; ode_solver = RK4(; substeps = 2)), (; ode_solver = Adaptive(Tsit5())),
                # two groups: `N` reads the `M` of the start of the step
                (; solvers = [:M => RK4(), :N => ExplicitEuler()]),
            ), T in (Float64, Float32), alg in algs
        for (a, b) in zip(runs(held, T, alg; kw...)...)
            @test a.ownership == b.ownership && a.cell.y == b.cell.y
            @test isapprox(a.model.M, b.model.M; rtol = 16 * eps(T))
            @test isapprox(a.model.N, b.model.N; rtol = 16 * eps(T))
        end
    end
end

@testitem "model ODE folds: a warm step! allocates nothing" setup = [
    ModelODEFoldsSetup,
] tags = [:potts, :symbolic] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    for ode_solver in (PottsDynamics.RK4(), PottsDynamics.Rosenbrock23()),
            alg in (SequentialCPM(), CheckerboardCPM())
        prob = PottsProblem(
            PoolFolds(; name = :pool), pool_op(), (0, 100); seed = 2, ode_solver
        )
        integ = init(prob, alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:3)
        @test [call_allocated(step!, integ) for _ in 1:3] == [0, 0, 0]
    end
end
