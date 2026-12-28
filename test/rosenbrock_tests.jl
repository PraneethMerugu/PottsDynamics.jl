# `PottsDynamics.Rosenbrock23` (#175): the error-controlled stiff ODE solver in the kernel.
# The reference is OrdinaryDiffEq's `Rodas5P` at tight tolerances, through `Adaptive`, on
# the same model.

@testsetup module StiffSetup
using PottsDynamics, Test
using PottsDynamics.SciMLBase: ReturnCode
using PottsDynamics: CorePotts, t, D
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, System, @variables,
    @parameters
using PottsDynamics.Symbolics: @register_symbolic
using OrdinaryDiffEqRosenbrock: Rodas5P
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

@variables y1(t) = 1.0 y2(t) = 0.0 y3(t) = 0.0
@parameters k₁ = 0.04 k₂ = 3.0e7 k₃ = 1.0e4
# Robertson's reaction
robertson() = System(
    [
        D(y1) ~ -k₁ * y1 + k₃ * y2 * y3, D(y2) ~ k₁ * y1 - k₃ * y2 * y3 - k₂ * y2^2,
        D(y3) ~ k₂ * y2^2,
    ], t; name = :ode
)
# The Oregonator (Field and Noyes), a stiff oscillator, with 1 MCS = 1 unit of time
@variables o1(t) = 1.0 o2(t) = 2.0 o3(t) = 3.0
oregonator() = System(
    [
        D(o1) ~ 77.27 * (o2 + o1 * (1 - 8.375e-6 * o1 - o2)),
        D(o2) ~ (o3 - (1 + o1) * o2) / 77.27, D(o3) ~ 0.161 * (o1 - o3),
    ], t; name = :ode
)
# Six variables in the form of the cell-cycle models of Tyson and Novak: a cyclin, its two
# antagonists with Michaelis–Menten switches, a transcription step, a relay and the mass.
# (The constants are of that kind, and not those of a published model.)
@variables B(t) = 0.3 C(t) = 0.8 X(t) = 0.05 A(t) = 0.02 I(t) = 0.05 M(t) = 0.6
hill = (B * M / 0.3)^4
cycle() = System(
    [
        D(B) ~ 0.04 - (0.04 + C) * B,
        D(C) ~ (1 + 10A) * (1 - C) / (1.04 - C) - 35M * B * C / (0.04 + C),
        D(X) ~ 0.005 + 0.2 * hill / (1 + hill) - 0.1X,
        D(A) ~ I * (X - A) / (1.0e-3 + X - A) - 0.5A / (1.0e-3 + A) - 0.1A,
        D(I) ~ 0.1M * B * (1 - I) - 0.02I, D(M) ~ 0.005 * M * (1 - M / 10),
    ], t; name = :ode
)

@potts_model Host begin
    @structural_parameters sys = cycle()
    @kinds medium cell other
    @parameters V₀ = 25.0
    @components cells(cell) ode = sys
    @lattice Lattice((20, 20))
    @energy cells => (volume - V₀)^2
    @sweep Metropolis(; temperature = 5.0)
end
function two()
    σ = zeros(Int32, 20, 20)
    σ[4:8, 4:8] .= 1
    σ[12:16, 12:16] .= 2
    return [ownership => σ, kind => [:cell, :other]]
end
ros(; kw...) = PottsDynamics.Rosenbrock23(; kw...)
reference() = Adaptive(Rodas5P(); reltol = 1.0e-10, abstol = 1.0e-12, maxiters = 10^6)

"""The states of cell 1 after each MCS, one row per unknown."""
function path(sys, solver, mcs; T = Float64, alg = SequentialCPM(), run = (;), kw...)
    prob = PottsProblem(
        Host(; name = :h, sys), two(), (0, mcs); T, ode_solver = solver, kw...
    )
    sol = solve(prob, alg; run...)
    names = [
        Symbol("ode₊", ModelingToolkitBase.getname(x)) for x in
            ModelingToolkitBase.unknowns(sys)
    ]
    return [Float64(Array(sol[n][i])[1]) for n in names, i in eachindex(sol.t)], sol
end
"""The largest error of each unknown relative to its range in the reference."""
function relative_error(a, b)
    return maximum(axes(b, 1)) do i
        maximum(abs, a[i, :] .- b[i, :]) / maximum(abs, b[i, :])
    end
end

# the lifecycle rules at fixed times, beside the six stiff equations
@potts_model Events begin
    @structural_parameters sys = cycle()
    @kinds medium cell other
    @parameters V₀ = 25.0
    @components cells(cell) ode = sys
    @lattice Lattice((24, 24))
    @energy cells => (volume - V₀)^2
    @remove cells(other) when = mcs == 2
    @create cell when = mcs == 4, at = Sphere((18.0, 18.0), 2.5)
    @divide cells(cell) when = mcs == 6
    @transition cells(cell) => other when = mcs == 9
    @sweep Metropolis(; temperature = 2.0)
end
function events_problem(; kw...)
    σ = zeros(Int32, 24, 24)
    σ[4:9, 4:9] .= 1
    σ[4:8, 15:19] .= 2
    return PottsProblem(
        Events(; name = :e), [ownership => σ, kind => [:cell, :other]], (0, 12);
        seed = 6, capacity = 8, ode_solver = ros(), kw...
    )
end
events_state(st) = map(
    n -> Array(getproperty(st.cell, n)),
    (:ode₊B, :ode₊C, :ode₊X, :ode₊A, :ode₊I, :ode₊M, :kind, :generation)
)

function says(f, words...)
    m = try
        f()
        ""
    catch e
        e isa Union{ArgumentError, PottsDynamics.PottsCompileError} || rethrow()
        sprint(showerror, e)
    end
    return all(w -> occursin(w, m), words) || (println(m); false)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Rosenbrock23: accuracy on stiff systems" setup = [StiffSetup] tags = [
    :potts, :symbolic, :stiff,
] begin
    S = StiffSetup
    # (name, system, MCS, tolerances)
    @testset "$name" for (name, sys, mcs, tol) in (
            ("Robertson", S.robertson(), 100, (reltol = 1.0e-5, abstol = 1.0e-9)),
            ("Oregonator", S.oregonator(), 60, (reltol = 1.0e-6, abstol = 1.0e-6)),
            ("six variables", S.cycle(), 200, (reltol = 1.0e-5, abstol = 1.0e-7)),
        )
        ref, _ = S.path(sys, S.reference(), mcs)
        y, sol = S.path(sys, S.ros(; tol...), mcs)
        @test sol.retcode == ReturnCode.Success
        @test S.relative_error(y, ref) < 1.0e-3
        # a tolerance 10 times larger is less accurate
        loose, _ = S.path(sys, S.ros(; reltol = 100tol.reltol, tol.abstol), mcs)
        @test S.relative_error(loose, ref) > S.relative_error(y, ref)
        # the cell of the other kind keeps its state to the bit
        u₀ = sol.u[1].cell
        n = first(k for k in keys(u₀) if startswith(string(k), "ode₊"))
        @test all(u -> u.cell[n][2] == u₀[n][2], sol.u)
    end
    @testset "Float32, and the checkerboard" begin
        ref, _ = S.path(S.cycle(), S.reference(), 200)
        for alg in (SequentialCPM(), CheckerboardCPM())
            y, sol = S.path(
                S.cycle(), S.ros(; reltol = 1.0e-5, abstol = 1.0e-6), 200; T = Float32, alg
            )
            @test eltype(sol.u[end].cell.ode₊B) === Float32
            @test S.relative_error(y, ref) < 1.0e-3
        end
    end
end

@testitem "Rosenbrock23: rates that read the time, folds and other solvers" setup = [
    StiffSetup,
] tags = [:potts, :symbolic, :stiff] begin
    S = StiffSetup
    @potts_model Forced begin
        @kinds medium cell other
        @variables begin
            x(cell) = 0.0
            z(cell) = 1.0
            w(cell) = 0.5
            g(model) = 0.0
        end
        @equations begin
            D(x) ~ -1000.0 * (x - cos(time)) + 0.0 * volume
            D(z) ~ -200.0 * (z - sum(volume for c in cells) / 50.0) * z
            D(w) ~ -w * max(w, 0.1)
            D(g) ~ -500.0 * (g - sin(time)) - abs(g)
        end
        @lattice Lattice((20, 20))
        @energy cells => (volume - 25.0)^2
        @sweep Metropolis(; temperature = 5.0, mcs_duration = 0.5)
    end
    f = Forced(; name = :f)
    run(s; kw...) = solve(
        PottsProblem(f, two(), (0, 12); seed = 2, ode_solver = s, kw...), SequentialCPM()
    )
    ref = run(S.reference())
    y = run(S.ros(; reltol = 1.0e-6, abstol = 1.0e-8))
    for n in (:x, :z, :w), i in eachindex(ref.t)
        @test y[n][i] ≈ ref[n][i] rtol = 1.0e-4 atol = 1.0e-6
    end
    @test y[:g] ≈ ref[:g] rtol = 1.0e-4 atol = 1.0e-6
    # one variable by this solver, the others by theirs
    mixed = run(
        PottsDynamics.RK4(; substeps = 400); solvers = [:x => S.ros(; reltol = 1.0e-6)]
    )
    @test mixed[:x][end] ≈ ref[:x][end] rtol = 1.0e-4
    @test mixed[:z][end] ≈ ref[:z][end] rtol = 1.0e-4
end

@testitem "Rosenbrock23: a failure ends the run" setup = [StiffSetup] tags = [
    :potts, :symbolic, :stiff,
] begin
    S = StiffSetup
    @testset "the attempts run out" begin
        for alg in (SequentialCPM(), CheckerboardCPM())
            _, sol = @test_logs (:warn, r"maxiters") match_mode = :any S.path(
                S.cycle(), S.ros(; reltol = 1.0e-8, maxiters = 3), 20; alg
            )
            @test sol.retcode == ReturnCode.Failure
        end
    end
    @testset "a rate that is not finite, and a finite escape time, $T" for T in
        (Float64, Float32)
        # (`y1 = 1 / (1 - t)`, `1 / √(1 - 2t)` and `-log(…)`: poles inside an MCS)
        for rate in (1 / (S.y1 - 1), S.y1^2, 1.3 * S.y1^2, S.y1^3, exp(S.y1))
            sys = S.System([S.D(S.y1) ~ rate], S.t; name = :ode)
            y, sol = S.path(sys, S.ros(), 5; T, run = (; verbose = false))
            @test sol.retcode == ReturnCode.Failure
            # the last accepted step
            @test all(isfinite, y)
        end
    end
end

@testitem "Rosenbrock23: rates that jump, and unstable systems" setup = [
    StiffSetup,
] tags = [:potts, :symbolic, :stiff] begin
    S = StiffSetup
    S.@variables u(S.t) = 1.0 v(S.t) = 0.0 w(S.t) = 0.0
    system(eqs...) = S.System([eqs...], S.t; name = :ode)
    clock = S.D(w) ~ 1.0
    late = ifelse(w > 1.37, 50.0, 0.0)
    low = ifelse(u < 0.5, 1.0e3, 0.0)
    pulse = 20 * exp(-(5 * (w - 0.6))^2)
    @testset "$name, $T" for (name, sys, mcs, tol) in (
                # a threshold crossed inside a step, from rest
                ("step", system(S.D(v) ~ late - 80v, clock), 4, 1.0e-3),
                (
                    "switch by the state",
                    system(S.D(u) ~ -u, S.D(v) ~ low - 1.0e3 * v), 4, 1.0e-3,
                ),
                ("pulse", system(S.D(v) ~ pulse - v, clock), 3, 1.0e-3),
                # a pivot `1 - γ h λ` that passes through 0, and a zero diagonal
                ("growth", system(S.D(u) ~ 5u), 2, 5.0e-3),
                ("rotation", system(S.D(u) ~ -10v, S.D(v) ~ 10u), 2, 5.0e-3),
            ), T in (Float64, Float32)
        ref, _ = S.path(sys, S.reference(), mcs)
        y, sol = S.path(sys, S.ros(; reltol = 1.0e-5), mcs; T)
        @test sol.retcode == ReturnCode.Success
        @test S.relative_error(y, ref) < tol
    end
end

@testitem "Rosenbrock23: arguments and refusals" setup = [StiffSetup] tags = [
    :potts, :symbolic, :stiff,
] begin
    S = StiffSetup
    @test S.says(() -> S.ros(; reltol = 0), "reltol")
    @test S.says(() -> S.ros(; abstol = -1), "abstol")
    @test S.says(() -> S.ros(; maxiters = 0), "maxiters")
    @test S.says(
        () -> S.path(S.cycle(), S.ros(; reltol = 1.0e-8), 1; T = Float32), "Float32",
        "reltol"
    )
    # noise needs `EulerMaruyama`
    S.ModelingToolkitBase.@brownians W
    noisy = S.System([S.D(S.y1) ~ -S.y1 + W], S.t; name = :ode)
    @test S.says(() -> S.path(noisy, S.ros(), 1), "ode₊y1", "EulerMaruyama")
    # a function without a derivative rule
    hidden(x) = -x
    S.@register_symbolic hidden(x)
    opaque = S.System([S.D(S.y1) ~ hidden(S.y1)], S.t; name = :ode)
    @test S.says(() -> S.path(opaque, S.ros(), 1), "derivative", "ode₊y1")
    # solvers that differ are different problems
    prints = map((S.ros(), S.ros(; reltol = 1.0e-3), S.ros(; maxiters = 9))) do s
        PottsProblem(S.Host(; name = :h), two(), (0, 2); ode_solver = s).f.fingerprint
    end
    @test allunique(prints)
end

@testitem "Rosenbrock23: independent equations are stepped apart" setup = [
    StiffSetup,
] tags = [:potts, :symbolic, :stiff] begin
    S = StiffSetup
    P = PottsDynamics
    @test P._independent_blocks(Bool[1 0 0; 0 1 0; 0 0 1]) == [[1], [2], [3]]
    @test P._independent_blocks(Bool[1 0 1; 0 1 0; 0 0 1]) == [[1, 3], [2]]
    @test P._independent_blocks(Bool[0 0 0 0; 1 0 0 0; 0 0 0 1; 0 1 0 0]) == [[1, 2, 3, 4]]
    # two components: the same steps as each one alone
    @potts_model Both begin
        @structural_parameters begin
            p = StiffSetup.robertson()
            q = StiffSetup.oregonator()
        end
        @kinds medium cell other
        @components cells(cell) ode = p
        @components cells(cell) two = q
        @lattice Lattice((20, 20))
        @energy cells => (volume - 25.0)^2
        @sweep Metropolis(; temperature = 5.0)
    end
    prob = PottsProblem(Both(; name = :b), two(), (0, 20); ode_solver = S.ros())
    sol = solve(prob, SequentialCPM())
    a, _ = S.path(S.robertson(), S.ros(), 20)
    b, _ = S.path(S.oregonator(), S.ros(), 20)
    @test [x[1] for x in sol[:ode₊y1]] == a[1, :]
    @test [x[1] for x in sol[:two₊o1]] == b[1, :]
    # the LU code against `\`: a structure with fill-in
    using LinearAlgebra: I
    n = 5
    W = [
        2.0 0 0 0.3 0; 0.5 3 0 0 0; 0 0.7 2 0 0.1; 0 0 0.2 4 0; 0.9 0 0 0 5
    ]
    nz = W .!= 0
    code = Any[:($(P._w(i, j)) = $(W[i, j])) for i in 1:n for j in 1:n if nz[i, j]]
    r = [Symbol(:r, i) for i in 1:n]
    append!(code, [:($(r[i]) = $(Float64(i))) for i in 1:n])
    P._lu_code!(code, nz)
    P._lu_solve!(code, nz, r)
    body = Expr(:block, code..., Expr(:vect, r...))
    x = Core.eval(Module(), Expr(:let, Expr(:block), body))
    @test x ≈ W \ (1.0:5.0)
end

@testitem "Rosenbrock23: warm steps allocate nothing" setup = [StiffSetup] tags = [
    :potts, :symbolic, :stiff,
] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    @testset "$(nameof(typeof(alg))) $T" for alg in (SequentialCPM(), CheckerboardCPM()),
            T in (Float64, Float32)
        prob = PottsProblem(
            StiffSetup.Host(; name = :h), two(), (0, 50); T, ode_solver = StiffSetup.ros()
        )
        integ = init(prob, alg; save_everystep = false)
        step!(integ)
        @test (call_allocated(step!, integ)) == 0
    end
end

@testitem "Rosenbrock23: a batch on the host, with lifecycle events" setup = [
    StiffSetup,
] tags = [:potts, :symbolic, :stiff] begin
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    S = StiffSetup
    @testset "$T, workgroup $G" for T in (Float64, Float32), G in (0, 64)
        alg = CheckerboardCPM()
        prob = S.events_problem(; T)
        probs = [remake(prob; replica = r) for r in 0:3]
        B = host_batch(probs, alg; group = G, fuse = 4)
        CorePotts._batch_solve!(B)
        for (q, b) in zip(probs, B.integs)
            solo = init(q, alg; save_start = false, save_everystep = false)
            foreach(_ -> step!(solo), 1:12)
            @test b.t == 12 && S.events_state(b.state) == S.events_state(solo.state)
            @test count(>(0), Array(b.state.cell.volume)) == 4
        end
    end
end

@testitem "Rosenbrock23 on the device (Float32)" setup = [StiffSetup] tags = [
    :potts, :device,
] begin
    @testset "Rosenbrock23 on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            S = StiffSetup
            backend = PottsDevices.device_backend()
            alg = CheckerboardCPM()
            for (sys, mcs) in ((S.robertson(), 60), (S.oregonator(), 60), (S.cycle(), 200))
                ref, _ = S.path(sys, S.reference(), mcs)
                gpu, sol = S.path(
                    sys, S.ros(; reltol = 1.0e-5), mcs; T = Float32, alg, run = (; backend)
                )
                @test sol.retcode == ReturnCode.Success
                @test S.relative_error(gpu, ref) < 1.0e-3
            end
            # a failure is reported
            _, sol = S.path(
                S.cycle(), S.ros(; maxiters = 1), 20; T = Float32, alg,
                run = (; backend, verbose = false)
            )
            @test sol.retcode == ReturnCode.Failure
            # a batch equals solo runs, with every lifecycle event
            prob = S.events_problem(; T = Float32)
            nosave = (; save_everystep = false)
            batch = solve(
                EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 4, backend,
                nosave...
            )
            for sol in batch.u
                solo = solve(
                    remake(prob; replica = sol.prob.replica), alg; backend, nosave...
                )
                @test S.events_state(sol.u[end]) == S.events_state(solo.u[end])
                @test count(>(0), Array(sol.u[end].cell.volume)) == 4
            end
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
