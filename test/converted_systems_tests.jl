# Components in the forms that converters write (#178): the `System`s of Catalyst's
# `ode_model`, `sde_model` and `jump_model`, and of SBMLToolkit's `readSBML`. Neither
# package is a test dependency (license), so each form is written by hand. The reference is
# the same model in the plain form, and a closed solution where there is one.

@testsetup module ConvertedSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, PottsCompileError, RK4, SSA, t, D
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, System, JumpSystem, Equation,
    MassActionJump, complete, @variables, @parameters
const MTK = ModelingToolkitBase
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

@potts_model InCells begin
    @structural_parameters sys = nothing
    @kinds medium cell other
    @components cells(cell) net = sys
    @observed read(cell) ~ 2 * net.X
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @sweep Metropolis(; temperature = 1.0e-9)
end
@potts_model InModel begin
    @structural_parameters sys = nothing
    @kinds medium cell other
    @components model net = sys
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @sweep Metropolis(; temperature = 1.0e-9)
end
@potts_model Bare begin
    @kinds medium cell other
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @sweep Metropolis(; temperature = 1.0e-9)
end
function two()
    σ = zeros(Int32, 20, 20)
    σ[4:8, 4:8] .= 1
    σ[12:16, 12:16] .= 2
    return [ownership => σ, kind => [:cell, :other]]
end
problem(host, sys; T = Float64, kw...) =
    PottsProblem(host(; name = :h, sys), two(), (0, 8); seed = 3, T, kw...)
run(host, sys; alg = SequentialCPM(), kw...) = solve(problem(host, sys; kw...), alg)
"""The series of the unknown `x` of the component, for every cell (or the model)."""
series(sol, x) = [copy(u) for u in sol[Symbol("net₊", x)]]

function says(f, words...)
    m = try
        f()
        ""
    catch e
        e isa PottsCompileError || rethrow()
        sprint(showerror, e)
    end
    return all(w -> occursin(w, m), words) || (println(m); false)
end

@variables X(t) = 4.0 Y(t) = 1.0 A(t) B(t) C(t)
@parameters k = 0.3 d = 0.2 q = 2.0

# a jump as Catalyst writes it: unwrapped species, no reactant for a source
bare(x) = MTK.unwrap(x)
species(x, n) = [bare(x) => n]
const NONE = Pair{typeof(bare(X)), Int}[]
jump(rate, from, to) = MassActionJump(
    MTK.Num(rate), from, to; scale_rates = false, useiszero = false
)
catalyst_jumps() = [
    jump(10k, NONE, species(X, 1)), jump(d, species(X, 1), species(X, -1)),
    jump(k / 20, species(X, 2), [bare(X) => -2, bare(Y) => 1]),
]
plain_jumps() = [
    MassActionJump(10k, [0 => 1], [X => 1]; scale_rates = false),
    MassActionJump(d, [X => 1], [X => -1]; scale_rates = false),
    MassActionJump(k / 20, [X => 2], [X => -2, Y => 1]; scale_rates = false),
]
network(jumps; name = :net) = JumpSystem(jumps, t, [X, Y], [k, d]; name)

# the chemical Langevin equation of `0 → X → Y`: one column of `noise_eqs` per reaction
langevin() = System(
    [D(X) ~ 10k - d * X, D(Y) ~ d * X], t, [X, Y], [k, d]; name = :net,
    noise_eqs = [sqrt(abs(10k)) -sqrt(abs(d * X)); 0 sqrt(abs(d * X))]
)

# a symbolic system of another package, as `Catalyst.ReactionSystem` is
struct Network <: MTK.AbstractSystem
    name::Symbol
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "converted systems: ODEs" setup = [ConvertedSetup] tags = [
    :potts, :symbolic,
] begin
    using .ConvertedSetup: X, Y, A, B, C, k, d, q, t, D, @parameters, Equation
    S = ConvertedSetup
    solver = (; ode_solver = S.RK4(substeps = 4))
    decay = S.System([D(X) ~ -k * X, D(Y) ~ k * X], t; name = :net)
    ref = S.run(S.InCells, decay; solver...)
    @testset "a completed system" begin
        # (`complete` turns namespacing off: `net.X` would be a bare `X`)
        for host in (S.InCells, S.InModel)
            sol = S.run(host, S.complete(decay); solver...)
            @test S.series(sol, :X) == S.series(S.run(host, decay; solver...), :X)
        end
        # under another name than the component's, completed or not; the model reads
        # `net.X`
        long = S.System([D(X) ~ -k * X, D(Y) ~ k * X], t; name = Symbol("##SBML#1"))
        for sys in (long, S.complete(long))
            h = S.InCells(; name = :h, sys)
            @test string(h.net.X) == "net₊X(t)" && string(h.net.k) == "net₊k"
            sol = S.run(S.InCells, sys; solver...)
            @test S.series(sol, :X) == S.series(ref, :X)
            @test PottsDynamics.observe(sol, :read) == 2 .* S.series(ref, :X)
        end
        # the argument is not changed
        done = S.complete(decay)
        S.InCells(; name = :h, sys = done)
        @test S.MTK.iscomplete(done) && !S.MTK.does_namespacing(done)
        # a change after `complete` is not in the system that the component is built from
        values = copy(S.MTK.get_initial_conditions(done))
        values[S.bare(X)] = 9.0
        for (change, word) in (
                (; initial_conditions = values) => "9.0",
                (; eqs = [D(X) ~ -2k * X, D(Y) ~ k * X]) => "equations",
            )
            sys = PottsDynamics.ConstructionBase.setproperties(done, change)
            words = ("net", "changed after `complete`", word)
            @test S.says(() -> S.InCells(; name = :h, sys), words...)
            @test S.says(() -> compose(S.Bare(; name = :h), [sys]), words...)
        end
        # the same change before `complete`
        sys = S.complete(
            PottsDynamics.ConstructionBase.setproperties(
                decay, (; initial_conditions = values)
            )
        )
        @test S.series(S.run(S.InCells, sys; solver...), :X)[1] == [9.0, 9.0]
        simple = S.MTK.mtkcompile(decay)
        @test S.says(() -> S.InCells(; name = :h, sys = simple), "net", "mtkcompile")
    end
    @testset "rate rules `f ~ D(x)`" begin
        sys = S.System([0.5 ~ D(Y), D(X) ~ -k * X], t; name = :net)
        sol = S.run(S.InCells, sys; solver...)
        @test [y[1] for y in S.series(sol, :Y)] ≈ 1 .+ 0.5 .* (0:8)
        # a cell of another kind keeps its state
        @test all(y -> y[2] == 1.0, S.series(sol, :Y))
        @test S.series(sol, :X) == S.series(ref, :X)
        # in a subsystem
        outer = S.System(
            Equation[], t; name = :net,
            systems = [S.System([0.5 ~ D(Y)], t; name = :in)]
        )
        sol = S.run(S.InModel, outer; solver...)
        @test S.series(sol, :in₊Y)[end] ≈ 5.0
    end
    @testset "assignment rules `0 ~ f - y`" begin
        # listed in the wrong order: `A` reads `B`, and `B` reads `C`
        rules = [0 ~ -A + 2B * X, 0 ~ q + C - B, 0 ~ -C + X / q]
        rate = D(X) ~ -k * A / 10
        sol = S.run(S.InCells, S.System([rate; rules], t; name = :net); solver...)
        plain = S.System([D(X) ~ -k * (2 * (q + X / q) * X) / 10], t; name = :net)
        own = S.run(S.InCells, plain; solver...)
        @test S.series(sol, :X) ≈ S.series(own, :X) rtol = 1.0e-14
        @test propertynames(sol.u[end].cell) == propertynames(own.u[end].cell)
        # a conservation rule: `B` is the only variable without an equation
        sys = S.System([D(X) ~ -k * X + d * B, 0 ~ X + B - q * 3], t; name = :net)
        own = S.System([D(X) ~ -k * X + d * (6 - X)], t; name = :net)
        a, b = (S.series(S.run(S.InCells, s; solver...), :X) for s in (sys, own))
        @test a ≈ b rtol = 1.0e-14
        # a factor other than ±1: `A = 2X` in each
        own = S.System([D(X) ~ -k * 2X], t; name = :net)
        b = S.series(S.run(S.InCells, own; solver...), :X)
        for eq in (0 ~ 3A - 6X, 0 ~ X - A / 2, 6X ~ 3A, 0 ~ q * X - A)
            sys = S.System([D(X) ~ -k * A, eq], t; name = :net)
            @test S.series(S.run(S.InCells, sys; solver...), :X) ≈ b rtol = 1.0e-14
        end
        # refused: an equation that no variable solves with a constant factor
        for eq in (0 ~ A^2 - X, 0 ~ X * A - q)
            sys = S.System([D(X) ~ -A, eq], t; name = :net)
            @test S.says(() -> S.run(S.InCells, sys), "net", "cannot solve", "constant")
        end
    end
    @testset "a conservation law as an observed variable" begin
        @parameters Γ = 5.0
        sys = S.System(
            [D(X) ~ -k * X + d * (Γ - X)], t, [X], [k, d, Γ]; name = :net,
            observed = [Y ~ Γ - X]
        )
        own = S.System([D(X) ~ -k * X + d * Y, D(Y) ~ k * X - d * Y], t; name = :net)
        a, b = (S.series(S.run(S.InCells, s; solver...), :X) for s in (sys, own))
        @test a ≈ b rtol = 1.0e-13
        # a constant that MTK would solve for at initialization
        @parameters Λ = missing [guess = 1.0]
        sys = S.System([D(X) ~ -k * X + d * (Λ - X)], t, [X], [k, d, Λ]; name = :net)
        @test S.says(() -> S.run(S.InCells, sys), "net", "Λ", "missing", "give")
    end
    @testset "systems that are no `System`" begin
        network = S.Network(:net)
        @test S.says(
            () -> S.InCells(; name = :h, sys = network), "net", "Network", "ode_model"
        )
    end
end

@testitem "converted systems: noise and jumps" setup = [ConvertedSetup] tags = [
    :potts, :symbolic,
] begin
    S, CP = ConvertedSetup, PottsDynamics.CorePotts
    @testset "a noise matrix with one column per reaction" begin
        n = 4
        solver = (; ode_solver = EulerMaruyama(substeps = n))
        sol = S.run(S.InCells, S.langevin(); solver...)
        # Euler–Maruyama on the host with the documented draws
        function ξ(j, m, s)
            stream = CP.stream_id("Potts.brownian.net₊αₘₜₖ_$j")
            key = CP.RNGKey(3, 0, 0)
            return CP.gaussian(Float64, CP.draw(key, m, CP.cell_entity(1, 1), stream, s))
        end
        x, y, h = 4.0, 1.0, 1 / n
        for m in 0:7, s in 0:(n - 1)
            made, turned = sqrt(3.0) * ξ(1, m, s), sqrt(abs(0.2x)) * ξ(2, m, s)
            x, y = x + h * (3 - 0.2x) + sqrt(h) * (made - turned),
                y + h * 0.2x + sqrt(h) * turned
        end
        @test S.series(sol, :X)[end] ≈ [x, 4.0]
        @test S.series(sol, :Y)[end] ≈ [y, 1.0]
    end
    @testset "noise is never dropped" begin
        using .ConvertedSetup: X, A, Y, k, t, D
        # `noise_eqs` in a subsystem, beside a rate rule or an assignment rule
        inside = S.MTK.rename(S.langevin(), :in)
        for eq in (1.0 ~ D(A), 0 ~ A - 1)
            sys = S.System([eq], t; name = :net, systems = [inside])
            @test S.says(() -> S.run(S.InModel, sys), "net", "noise equations", "hierarchy")
        end
        # a noise row of an equation that is not solved for its variable
        for eq in (0 ~ k * X - A, 0 ~ 2k * X - 2A, k * X ~ D(A)),
                noise in ([0.1, 0.2], [0.1 0.0; 0.0 0.2])

            sys = S.System([D(X) ~ -A, eq], t, [X, A], [k]; name = :net, noise_eqs = noise)
            @test S.says(() -> S.run(S.InCells, sys), "net", "noise_eqs", "@brownians")
        end
        # noise that is changed, removed or added after `complete`
        set(sys, noise) = PottsDynamics.ConstructionBase.setproperties(
            sys, (; noise_eqs = noise)
        )
        noisy, quiet = S.langevin(), set(S.langevin(), nothing)
        rows = S.MTK.get_noise_eqs(noisy)
        done = S.complete(noisy)
        for sys in (
                set(done, 2 .* rows), set(done, rows[[2, 1], :]), set(done, nothing),
                set(S.complete(quiet), rows),
                # and between two `complete`s
                S.complete(set(done, nothing)),
            )
            words = ("net", "changed after `complete`", "noise equations")
            @test S.says(() -> S.InCells(; name = :h, sys), words...)
        end
        # unchanged, it keeps its noise
        a, b = (S.series(S.run(S.InCells, sys), :X) for sys in (done, noisy))
        @test a == b && a[end][1] != S.series(S.run(S.InCells, quiet), :X)[end][1]
        # a zero row is no noise
        zero_row(eq, a) = S.System(
            [D(X) ~ -a, eq], t, [X, A], [k]; name = :net, noise_eqs = [0.1 0.2; 0 0]
        )
        a, b = (
            S.series(S.run(S.InCells, zero_row(eq, A)), :X)
                for eq in (0 ~ 2k * X - 2A, A ~ k * X)
        )
        @test a ≈ b rtol = 1.0e-13
        @test a[end][1] != 4.0
    end
    @testset "jumps of unwrapped species" begin
        converted, plain = S.network(S.catalyst_jumps()), S.network(S.plain_jumps())
        for host in (S.InCells, S.InModel), T in (Float64, Float32)
            a, b = (S.run(host, s; T) for s in (converted, plain))
            @test all(x -> S.series(a, x) == S.series(b, x), (:X, :Y))
            @test S.series(a, :X)[end] != S.series(a, :X)[1]
        end
        # `compose` adds the same component
        host = S.InModel(; name = :h, sys = S.System(S.Equation[], S.t; name = :net))
        with = compose(host, [S.network(S.catalyst_jumps(); name = :rn)])
        @test string.(S.MTK.unknowns(with)) ⊇ ["rn₊X(t)", "rn₊Y(t)"]
        prob = PottsProblem(with, S.two(), (0, 8); seed = 3)
        @test all(isinteger, solve(prob, SequentialCPM())[:rn₊X])
        # and a completed one
        done = S.complete(S.network(S.catalyst_jumps(); name = :rn))
        with = compose(S.Bare(; name = :h), [done])
        again = PottsProblem(with, S.two(), (0, 8); seed = 3)
        @test solve(again, SequentialCPM())[:rn₊X] == solve(prob, SequentialCPM())[:rn₊X]
        # completed twice
        twice = S.complete(S.complete(converted))
        a, b = (S.run(S.InCells, s) for s in (twice, plain))
        @test S.series(a, :X) == S.series(b, :X)
        # in a subsystem (ModelingToolkitBase itself cannot build a system that has
        # unwrapped species two levels down)
        nest(sys) = S.System(S.Equation[], S.t; name = :net, systems = [sys])
        a, b = (
            S.run(S.InModel, nest(S.network(jumps; name = :in)))
                for jumps in (S.catalyst_jumps(), S.plain_jumps())
        )
        @test S.series(a, :in₊X) == S.series(b, :in₊X)
        @test S.series(a, :in₊X)[end] != 4.0
        # a rate jump in a subsystem is refused by name, also beside unwrapped species
        X = S.X
        burst = S.MTK.ConstantRateJump(0.1 * X, [X ~ S.MTK.Pre(X) + 1])
        sys = nest(S.network([S.catalyst_jumps(); burst]; name = :in))
        words = ("net", "subsystem `in`", "own component")
        @test S.says(() -> S.run(S.InModel, sys), words...)
    end
end

@testitem "converted systems on the device (Float32)" setup = [ConvertedSetup] tags = [
    :potts, :device,
] begin
    @testset "converted systems on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            S = ConvertedSetup
            using .ConvertedSetup: X, Y, A, k, d, t, D
            backend = PottsDevices.device_backend()
            alg = CheckerboardCPM()
            rules = S.complete(
                S.System([D(X) ~ -k * A, 0.5 ~ D(Y), 0 ~ -3A + X / (1 + X)], t; name = :net)
            )
            for (sys, solver) in (
                    (rules, S.RK4(substeps = 4)),
                    (S.langevin(), EulerMaruyama(substeps = 4)),
                    (S.network(S.catalyst_jumps()), S.SSA()),
                )
                prob = S.problem(S.InCells, sys; T = Float32, ode_solver = solver)
                kw = (; save_everystep = false, verbose = false)
                last_x(sol) = Array(sol[:net₊X][end])
                gpu = solve(prob, alg; backend, kw...)
                @test last_x(gpu) ≈ last_x(solve(prob, alg; kw...)) rtol = 1.0f-4
                batch = solve(
                    EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 3,
                    backend, kw...
                )
                for sol in batch.u
                    solo = remake(prob; replica = sol.prob.replica)
                    @test last_x(sol) == last_x(solve(solo, alg; backend, kw...))
                end
            end
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
