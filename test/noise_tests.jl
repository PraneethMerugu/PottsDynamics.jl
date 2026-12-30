# Noise in cell and model ODEs (#175): `@brownians` in a component's MTK System and in a
# model's own `@equations`, integrated by `EulerMaruyama`. The reference is the method
# written out on the host with the documented draw addresses.

@testsetup module NoiseSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, t, D
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, System, SDESystem,
    ShiftIndex, Equation, @variables, @parameters, @brownians
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

@variables x(t) = 1.0 y(t) = 0.0
@parameters θ = 0.5 s = 0.2 r = 0.3
@brownians W V

ou() = System([D(x) ~ -θ * x + s * W], t; name = :ou)
# `W` drives both equations and `V` only the second
pair() = System([D(x) ~ -θ * x + s * W, D(y) ~ -y + s * W + r * V], t; name = :ou)

# a component in the cells of kind `cell` only
@potts_model Host begin
    @structural_parameters begin
        sys = ou()
        n = 20
    end
    @kinds medium cell other
    @parameters begin
        V₀ = 25.0
    end
    @components cells(cell) ou = sys
    @lattice Lattice((n, n))
    @energy cells => (volume - V₀)^2
    @sweep Metropolis(; temperature = 5.0)
end

# the model's own brownians: `W` is shared by two equations, `G` is the model's
@potts_model Own begin
    @kinds medium cell other
    @variables begin
        z(cell) = 1.0
        q(cell) = 0.0
        g(model) = 0.0
    end
    @parameters begin
        V₀ = 25.0
        κ = 0.2
    end
    @brownians W V G
    @lattice Lattice((20, 20))
    @energy cells => (volume - V₀)^2
    @equations begin
        D(z) ~ -z + κ * z * W
        D(q) ~ 0.1 * W + 0.3 * V
        D(g) ~ 1.0 + 0.5 * G
    end
    @sweep Metropolis(; temperature = 5.0)
end

# Every lifecycle rule beside noise. The events have fixed times, so that their cells do not
# depend on the copies: cell 2 (`other`) is removed, a new cell is created, cell 1 divides,
# and the `cell` kind is left for some MCS. `z` has noise in every kind, `ou` in `cell`.
@potts_model Events begin
    @structural_parameters sys = ou()
    @kinds medium cell other
    @parameters V₀ = 25.0
    @variables z(cell) = 1.0
    @brownians W
    @components cells(cell) ou = sys
    @lattice Lattice((24, 24))
    @energy cells => (volume - V₀)^2
    @equations D(z) ~ -0.5 * z + 0.2 * W
    @remove cells(other) when = mcs == 2
    @create cell when = mcs == 4, at = Sphere((18.0, 18.0), 2.5), z => 2.0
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
        seed = 6, capacity = 8, kw...
    )
end
# what the noise and the lifecycle set, and no copy
events_state(st) = map(
    n -> Array(getproperty(st.cell, n)), (:z, :ou₊x, :kind, :generation)
)

"""`m × m` cells of 5 × 5 sites, 8 apart; kinds alternate `cell`, `other` if `mixed`."""
function squares(m; mixed = false)
    n = 8m
    σ = zeros(Int32, n, n)
    for i in 1:m, j in 1:m
        σ[(8i - 6):(8i - 2), (8j - 6):(8j - 2)] .= m * (i - 1) + j
    end
    return [
        ownership => σ,
        kind => [mixed && iseven(c) ? :other : :cell for c in 1:(m^2)],
    ]
end
function two()
    σ = zeros(Int32, 20, 20)
    σ[4:8, 4:8] .= 1
    σ[12:16, 12:16] .= 2
    return [ownership => σ, kind => [:cell, :other]]
end

"""The normal of brownian `w` for `entity` at MCS `m` and substep `k`."""
function normal(T, w, entity, m, k; seed = 0, replica = 0)
    key = CorePotts.RNGKey(seed, replica, 0)
    s = CorePotts.stream_id("Potts.brownian.$w")
    return CorePotts.gaussian(T, CorePotts.draw(key, m, entity, s, k - 1))
end
cell(c, generation = 1) = CorePotts.cell_entity(c, generation)

"""`mcs` MCS of `n` Euler–Maruyama substeps of `step(u, h, k -> normal)` on the host."""
function euler_maruyama(rate, u, mcs, n)
    h = 1 / n
    for m in 0:(mcs - 1), k in 1:n
        f, g = rate(u, m, k)
        u = u .+ h .* f .+ sqrt(h) .* g
    end
    return u
end

message(f) = try
    f()
    ""
catch e
    e isa Union{ArgumentError, PottsDynamics.PottsCompileError} || rethrow()
    sprint(showerror, e)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "component parameters are read and set by their MTK symbols" setup = [
    NoiseSetup,
] tags = [:potts, :symbolic, :noise] begin
    using PottsDynamics.SymbolicIndexingInterface: setp, getp
    decay = NoiseSetup.System(
        [NoiseSetup.D(NoiseSetup.x) ~ -NoiseSetup.θ * NoiseSetup.x], NoiseSetup.t;
        name = :ou
    )
    @testset "component parameters are read and set by their MTK symbols" begin
        h = NoiseSetup.Host(; name = :h, sys = decay)
        prob = PottsProblem(h, two(), (0, 5))
        θ = h.ou.θ
        @test prob.ps[θ] == prob.ps[:ou₊θ] == 0.5
        @test remake(prob; p = [θ => 0.9]).ps[:ou₊θ] == 0.9
        @test remake(prob; p = Dict(θ => 0.9)).ps[θ] == 0.9
        @test PottsProblem(h, [two(); θ => 0.8], (0, 5)).ps[θ] == 0.8
        integ = init(prob, SequentialCPM())
        setp(integ, θ)(integ, 0.7)
        @test integ.ps[:ou₊θ] == getp(integ, θ)(integ) == 0.7
        integ.ps[θ] = 0.6
        @test integ.ps[θ] == 0.6
        # an accessor of the model, and an expression of the symbols
        setp(h, θ)(integ, 0.4)
        @test integ.ps[:ou₊θ] == 0.4
        sol = solve(remake(prob; p = [θ => 0.25]), SequentialCPM())
        @test sol[h.ou.x][end][1] ≈ 0.75^5
        @test sol[2 * h.ou.x * h.ou.θ][end][1] ≈ 0.5 * 0.75^5
        # the same run by symbol and by name
        named = solve(remake(prob; p = [:ou₊θ => 0.25]), SequentialCPM())
        @test sol[h.ou.x] == named[:ou₊x]
        # A symbol whose name is no parameter of this model is an error. Symbols are matched
        # by name: `ou₊s` exists only in the component with noise.
        o = NoiseSetup.Host(; name = :h, sys = NoiseSetup.ou())
        @test occursin("ou₊s", message(() -> remake(prob; p = [o.ou.s => 1.0])))
    end
end

@testitem "units of a kind-scoped component and of noise amplitudes" setup = [
    NoiseSetup,
] tags = [:potts, :units, :noise] begin
    using DynamicQuantities: @u_str
    using PottsDynamics.ModelingToolkitBase: @variables, @parameters, @brownians, System
    N = NoiseSetup
    @variables m(N.t) = 1.0 [unit = u"mol"]
    @brownians W
    host(eq) = N.Host(; name = :h, sys = System([eq], N.t; name = :ou, checks = false))
    @testset "units of a kind-scoped component and of noise amplitudes" begin
        @parameters k = 0.5 [unit = u"s^-1"] a = 0.1 [unit = u"mol/s^(1/2)"]
        @parameters b = 0.1 [unit = u"mol/s"] c = 0.1 [unit = u"mol"]
        @test mtkcompile(host(N.D(m) ~ -k * m)) isa CompiledPottsSystem
        # a wrong rate is still found under the kind condition
        @test occursin("rate has units", message(() -> mtkcompile(host(N.D(m) ~ -k))))
        # an amplitude is [x] per square root of time (or [x], as a rate may be)
        @test mtkcompile(host(N.D(m) ~ -k * m + a * W)) isa CompiledPottsSystem
        @test mtkcompile(host(N.D(m) ~ -k * m + c * W)) isa CompiledPottsSystem
        e = message(() -> mtkcompile(host(N.D(m) ~ -k * m + b * W)))
        @test occursin("amplitude", e) && occursin("ou₊W", e)
        # a zero drift has every unit, also under the kind condition; the amplitude is
        # still checked
        @test mtkcompile(host(N.D(m) ~ a * W)) isa CompiledPottsSystem
        @test mtkcompile(host(N.D(m) ~ 0)) isa CompiledPottsSystem
        @test occursin("amplitude", message(() -> mtkcompile(host(N.D(m) ~ b * W))))
    end
end

@testitem "noise: Euler–Maruyama with the documented draws" setup = [NoiseSetup] tags = [
    :potts, :symbolic, :noise,
] begin
    using PottsDynamics.ModelingToolkitBase: get_noise_eqs
    @testset "$(nameof(typeof(alg))) $T, $n substeps" for alg in
            (SequentialCPM(), CheckerboardCPM()), T in (Float64, Float32), n in (1, 4)
        rtol = 40 * eps(T)
        kw = (; seed = 3, T, ode_solver = EulerMaruyama(; substeps = n))
        ξ(w, c, m, k) = Float64(NoiseSetup.normal(T, w, c, m, k; seed = 3))
        # a component with a brownian that drives both of its equations
        h = NoiseSetup.Host(; name = :h, sys = NoiseSetup.pair())
        sol = solve(PottsProblem(h, two(), (0, 6); kw...), alg)
        c = NoiseSetup.cell(1)
        x, y = NoiseSetup.euler_maruyama([1.0, 0.0], 6, n) do u, m, k
            w, v = ξ(:ou₊W, c, m, k), ξ(:ou₊V, c, m, k)
            [-0.5 * u[1], -u[2]], [0.2 * w, 0.2 * w + 0.3 * v]
        end
        @test eltype(sol.u[end].cell.ou₊x) === T
        @test isapprox(sol[h.ou.x][end][1], x; rtol)
        @test isapprox(sol[h.ou.y][end][1], y; rtol, atol = rtol)
        # the cell of the other kind keeps its state exactly
        @test sol[h.ou.x][end][2] == 1 && sol[h.ou.y][end][2] == 0
        # the model's own equations: multiplicative, shared and model-scope noise
        o = solve(PottsProblem(NoiseSetup.Own(; name = :o), two(), (0, 6); kw...), alg)
        for i in 1:2
            c = NoiseSetup.cell(i)
            z, q = NoiseSetup.euler_maruyama([1.0, 0.0], 6, n) do u, m, k
                w, v = ξ(:W, c, m, k), ξ(:V, c, m, k)
                [-u[1], 0.0], [0.2 * u[1] * w, 0.1 * w + 0.3 * v]
            end
            @test isapprox(o[:z][end][i], z; rtol, atol = rtol)
            @test isapprox(o[:q][end][i], q; rtol, atol = rtol)
        end
        g, = NoiseSetup.euler_maruyama([0.0], 6, n) do u, m, k
            [1.0], [0.5 * ξ(:G, 0, m, k)]
        end
        @test isapprox(o[:g][end], g; rtol)
    end
    @testset "the default solver, and MTK's view of the model" begin
        h, o = NoiseSetup.Host(; name = :h), NoiseSetup.Own(; name = :o)
        build(p; kw...) = PottsProblem(p, two(), (0, 6); seed = 3, kw...)
        run(p; kw...) = solve(build(p; kw...), SequentialCPM())
        @test run(h)[:ou₊x] == run(h; ode_solver = EulerMaruyama())[:ou₊x]
        @test run(h)[:ou₊x] != run(h; ode_solver = EulerMaruyama(; substeps = 2))[:ou₊x]
        # `remake` keeps the default
        prob = PottsProblem(h, two(), (0, 6); seed = 3)
        @test solve(remake(prob; solvers = []), SequentialCPM())[:ou₊x] == run(h)[:ou₊x]
        # the brownians are in the inner System, the amplitudes in the compiled template
        M = PottsDynamics.ModelingToolkitBase
        @test Set(M.getname.(M.brownians(PottsDynamics.inner(o)))) == Set([:W, :V, :G])
        G = get_noise_eqs(PottsDynamics.ode_system(mtkcompile(o), :cell))
        @test G isa AbstractMatrix && size(G) == (2, 2)
        # a plain MTK `SDESystem` and a hierarchy of systems with a brownian
        sde = NoiseSetup.SDESystem(
            [NoiseSetup.D(NoiseSetup.x) ~ -0.5 * NoiseSetup.x], [0.2], NoiseSetup.t;
            name = :ou
        )
        a = run(NoiseSetup.Host(; name = :h, sys = sde))[:ou₊x][end]
        @test a[1] != 1 && a[2] == 1
        top = NoiseSetup.System(
            NoiseSetup.Equation[], NoiseSetup.t; systems = [NoiseSetup.ou()], name = :ou
        )
        b = run(NoiseSetup.Host(; name = :h, sys = top))
        @test b[:ou₊ou₊x][end][1] != 1 && b[:ou₊ou₊x][end][2] == 1
    end
end

@testitem "noise: the variance is Euler–Maruyama's" setup = [NoiseSetup] tags = [
    :potts, :symbolic, :noise,
] begin
    using Statistics: var, cor
    @testset "noise: the variance is Euler–Maruyama's" begin
        # x ← (1 - θ h) x + s √h ξ has the stationary variance s² / (2 θ - θ² h)
        h = NoiseSetup.Host(; name = :h, n = 80)
        prob = PottsProblem(h, [squares(10); h.ou.s => 1.0], (0, 820); seed = 5)
        for (n, expected) in ((1, 4 / 3), (4, 16 / 15))
            sol = solve(
                remake(prob; ode_solver = EulerMaruyama(; substeps = n)), CheckerboardCPM();
                saveat = 20
            )
            xs = reduce(hcat, sol[h.ou.x][3:end])          # 100 cells × 40 times
            se = expected * sqrt(2 / length(xs))
            @test length(xs) >= 4000
            @test abs(var(xs) - expected) < 5se
            # one substep is told apart from the continuous-time variance s² / 2θ = 1
            n == 1 && @test abs(var(xs) - 1) > 5se
            @test abs(sum(xs) / length(xs)) < 5 * sqrt(expected / length(xs))
            # cells are independent
            @test abs(cor(vec(xs[1:50, :]), vec(xs[51:100, :]))) < 5 / sqrt(length(xs) / 2)
        end
    end
end

@testitem "noise: warm steps allocate nothing" setup = [
    NoiseSetup,
] tags = [:potts, :symbolic, :noise] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    @testset "0 B per warm step, $(nameof(typeof(alg)))" for alg in
        (SequentialCPM(), CheckerboardCPM())
        for m in (
                NoiseSetup.Host(; name = :h, sys = NoiseSetup.pair()),
                NoiseSetup.Own(; name = :o),
            )
            prob = PottsProblem(
                m, two(), (0, 50); ode_solver = EulerMaruyama(; substeps = 4)
            )
            integ = init(prob, alg; save_everystep = false)
            step!(integ)
            @test (call_allocated(step!, integ)) == 0
        end
    end
end

@testitem "noise: transitions keep the dormant state, divisions draw anew" setup = [
    NoiseSetup,
] tags = [:potts, :symbolic, :noise] begin
    @potts_model Life begin
        @structural_parameters sys = NoiseSetup.ou()
        @kinds medium cell other
        @parameters V₀ = 25.0
        @components cells(cell) ou = sys
        @lattice Lattice((24, 24))
        @energy cells => (volume - V₀)^2
        @transition cells(cell) => other when = mcs == 2
        @transition cells(other) => cell when = mcs == 5
        @divide cells(cell) when = mcs == 8
        @sweep Metropolis(; temperature = 2.0)
    end
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        σ = zeros(Int32, 24, 24)
        σ[8:16, 8:16] .= 1
        prob = PottsProblem(
            Life(; name = :l), [ownership => σ, kind => [:cell]], (0, 12);
            seed = 4, capacity = 8
        )
        sol = solve(prob, alg; saveat = 1)
        x(i) = sol[:ou₊x][i]
        k(i) = sol.u[i].cell.kind[1]
        dormant = findall(i -> k(i) == 2, eachindex(sol.t))
        @test length(dormant) == 3
        # unchanged, to the bit, while the cell is of the other kind
        @test allequal(x(i)[1] for i in dormant)
        # it moves before and after
        @test x(first(dormant) - 1)[1] != x(first(dormant) - 2)[1]
        # (the lifecycle is after the ODEs: the noise is back one MCS after the kind)
        @test x(last(dormant) + 1)[1] == x(last(dormant))[1]
        @test x(last(dormant) + 2)[1] != x(last(dormant))[1]
        # the daughter starts from its parent's value and takes its own noise
        born = findfirst(i -> count(>(0), sol.u[i].cell.volume) == 2, eachindex(sol.t))
        @test born !== nothing
        @test x(born)[1] == x(born)[2]
        @test x(born + 1)[1] != x(born + 1)[2]
    end
end

@testitem "noise: removed and created cells" setup = [NoiseSetup] tags = [
    :potts, :symbolic, :noise,
] begin
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        prob = NoiseSetup.events_problem()
        sol = solve(prob, alg; saveat = 1)
        at(m) = sol.u[findfirst(==(m), sol.t)].cell      # the state after `m` MCS
        ξ(w, c, g, m) = NoiseSetup.normal(Float64, w, NoiseSetup.cell(c, g), m, 1; seed = 6)
        # one MCS of `z` for cell `c`, whose generation at its start is `g`
        next(z, c, g, m) = z - 0.5 * z + 0.2 * ξ(:W, c, g, m)
        # cell 2 has noise until the rule removes it (after the ODEs of MCS 2) ...
        @test at(2).volume[2] > 0 && at(3).volume[2] == 0
        @test at(3).z[2] ≈ next(at(2).z[2], 2, 1, 2)
        @test at(3).z[2] != at(2).z[2]
        # ... and its free slot keeps its value
        @test at(4).z[2] == at(3).z[2]
        # the created cell takes the value of the rule, or the default of the component,
        # and from the next MCS its own noise, under the generation of its slot
        c = only(findall(i -> at(5).volume[i] > 0 && at(4).volume[i] == 0, 1:8))
        g = at(5).generation[c]
        @test g == at(4).generation[c] + 1
        @test at(5).z[c] == 2 && at(5).ou₊x[c] == 1
        @test at(6).z[c] ≈ next(2.0, c, g, 5)
        @test at(6).ou₊x[c] ≈ 0.5 + 0.2 * ξ(:ou₊W, c, g, 5)
        @test !(at(6).z[c] ≈ next(2.0, c, g + 1, 5))
        # cell 1 keeps its generation and its noise beside these events
        @test all(m -> at(m + 1).z[1] ≈ next(at(m).z[1], 1, 1, m), 0:5)
    end
end

@testitem "noise and lifecycle events in a batch, on the host" setup = [NoiseSetup] tags = [
    :potts, :symbolic, :noise,
] begin
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    # (`solve` refuses `EnsembleBatched()` on the CPU, so the test builds the batch)
    include(
        joinpath(
            @__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl"
        )
    )
    @testset "$T, workgroup $G" for T in (Float64, Float32), G in (0, 64)
        alg = CheckerboardCPM()
        prob = NoiseSetup.events_problem(; T, ode_solver = EulerMaruyama(; substeps = 4))
        probs = [remake(prob; replica = r) for r in 0:3]
        B = host_batch(probs, alg; group = G, fuse = 4)
        CorePotts._batch_solve!(B)
        ends = [NoiseSetup.events_state(b.state) for b in B.integs]
        for (q, b, e) in zip(probs, B.integs, ends)
            solo = host_solo(q, alg; save_start = false, save_everystep = false)
            foreach(_ -> step!(solo), 1:12)
            @test b.t == 12 && e == NoiseSetup.events_state(solo.state)
            # the removal, the creation and the divisions took place
            @test count(>(0), Array(b.state.cell.volume)) == 4
        end
        @test allunique(first.(ends))                    # each replica has its own noise
    end
end

@testitem "noise: what is refused, by name" setup = [NoiseSetup] tags = [
    :potts, :symbolic, :noise,
] begin
    using PottsDynamics.ModelingToolkitBase: System, @variables, @parameters, @brownians,
        @poissonians
    using OrdinaryDiffEqTsit5: Tsit5
    N = NoiseSetup
    function says(f, words...)
        m = message(f)
        return all(w -> occursin(w, m), words) || (println(m); false)
    end
    @testset "solvers" begin
        h = N.Host(; name = :h)
        build(; kw...) = PottsProblem(h, two(), (0, 5); kw...)
        for s in (ExplicitEuler(), PottsDynamics.RK4(), Adaptive(Tsit5()))
            @test says(() -> build(; ode_solver = s), "ou₊x", "ou₊W", "EulerMaruyama")
            @test says(() -> build(; solvers = [h.ou => s]), "ou₊x", "EulerMaruyama")
            @test says(() -> remake(build(); ode_solver = s), "ou₊x", "EulerMaruyama")
        end
        # another solver for the rest of the model is fine
        @test build(;
            ode_solver = PottsDynamics.RK4(), solvers = [h.ou.x => EulerMaruyama()]
        ) isa PottsProblem
        @test says(() -> EulerMaruyama(; substeps = 0), "at least 1")
        # equations that share a brownian take one solver
        p = N.Host(; name = :h, sys = N.pair())
        @test says(
            () -> PottsProblem(
                p, two(), (0, 5); solvers = [p.ou.x => EulerMaruyama(; substeps = 2)]
            ), "share the brownian `ou₊W`"
        )
        # Euler–Maruyama without noise is Euler
        d = N.Host(; name = :h, sys = System([N.D(N.x) ~ -N.θ * N.x], N.t; name = :ou))
        run(s) = solve(PottsProblem(d, two(), (0, 5); ode_solver = s), SequentialCPM())
        @test run(EulerMaruyama(; substeps = 3))[:ou₊x] ==
            run(ExplicitEuler(; substeps = 3))[:ou₊x]
    end
    @testset "models" begin
        comp(sys; kw...) = mtkcompile(N.Host(; name = :h, sys, kw...))
        @variables η(N.t)
        for f in (W -> W^2, W -> exp(W), W -> ifelse(W > 0, 1.0, 0.0), W -> W * N.V)
            sys = System([N.D(N.x) ~ -N.x + f(N.W)], N.t; name = :ou)
            @test says(() -> comp(sys), "not linear", "W")
        end
        # an algebraic variable may carry the noise into a rate, but has no value itself
        alg = System([N.D(N.x) ~ -N.x + η, η ~ N.s * N.W], N.t; name = :ou)
        @test comp(alg) isa CompiledPottsSystem
        reads(ex) = Core.eval(
            @__MODULE__, :(
                @potts_model Reads begin
                    @structural_parameters sys = $alg
                    @kinds medium cell
                    @variables begin
                        u(cell) = 0.0
                        w(cell)
                        v(model) = 0.0
                    end
                    @brownians B
                    @components cells(cell) ou = sys
                    @lattice Lattice((20, 20))
                    @energy cells(cell) => (volume - 25.0)^2
                    $ex
                    @sweep Metropolis(; temperature = 5.0)
                end
            )
        )
        bad(ex, words...) = (
            F = reads(ex);
            says(() -> mtkcompile(Base.invokelatest(F; name = :r)), words...)
        )
        @test bad(:(@after_mcs u ~ ou.η), "ou₊η", "no value")
        # (`ou.W` is MTK's refusal: a brownian is not a quantity of a System)
        @test bad(:(@after_mcs u ~ ou.W), "W does not exist")
        @test bad(:(@after_mcs u ~ B), "`B`", "randn()")
        @test bad(:(@energy cells(cell) => B), "`B`", "no value")
        @test bad(:(@observed o ~ B), "`B`", "no value")
        @test bad(:(@equations w ~ u + B), "algebraic", "`w`")
        @test bad(:(@equations D(u) ~ B^2), "not linear", "B")
        @test bad(
            :(
                @equations begin
                    D(u) ~ B
                    D(v) ~ B
                end
            ), "`B`", "a cell equation and in a model equation"
        )
        # jumps beside noise in one system, and clocked noise
        @poissonians P(1.0)
        @test says(
            () -> comp(System([N.D(N.x) ~ P + N.W], N.t; name = :ou)), "two components"
        )
        k = N.ShiftIndex(N.t)
        ticks = System([N.x(k) ~ N.x(k - 1) + N.W], N.t; name = :ou)
        @test says(() -> comp(ticks), "brownians", "discrete")
        # one name, one category
        @test_throws "`W` is already declared as a parameter" Core.eval(
            @__MODULE__, :(
                @potts_model Twice begin
                    @kinds medium cell
                    @parameters W = 1.0
                    @brownians W
                    @lattice Lattice((20, 20))
                    @sweep Metropolis(; temperature = 5.0)
                end
            )
        )
    end
    @testset "an extension shares its base's brownian" begin
        @potts_model NoisyChild begin
            @extend W, z = base = NoiseSetup.Own()
            @variables p(cell) = 0.0
            @equations D(p) ~ 0.1 * W
        end
        sol = solve(
            PottsProblem(NoisyChild(; name = :c), two(), (0, 5); seed = 3), SequentialCPM()
        )
        p = sum(0.1 * N.normal(Float64, :W, N.cell(1), m, 1; seed = 3) for m in 0:4)
        @test sol[:p][end][1] ≈ p
    end
end

@testitem "noise on the device (Float32)" setup = [NoiseSetup] tags = [
    :potts, :device,
] begin
    @testset "noise on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            backend = PottsDevices.device_backend()
            alg = CheckerboardCPM()
            nosave = (; save_everystep = false)
            host(x) = x isa Number ? [x] : Array(x)     # (a model variable is one number)
            close(a, b) = all(isapprox.(host(a), host(b); rtol = 1.0f-4, atol = 1.0f-5))
            h = NoiseSetup.Host(; name = :h, sys = NoiseSetup.pair())
            o = NoiseSetup.Own(; name = :o)
            for (m, names) in ((h, (:ou₊x, :ou₊y)), (o, (:z, :q, :g)))
                prob = PottsProblem(
                    m, two(), (0, 20); seed = 3, T = Float32,
                    ode_solver = EulerMaruyama(; substeps = 4)
                )
                gpu = solve(prob, alg; backend, nosave...)
                cpu = solve(prob, alg; nosave...)
                @test all(n -> close(gpu[n][end], cpu[n][end]), names)
                # a batch equals solo runs of its replicas, to the bit
                batch = solve(
                    EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 4,
                    backend, nosave...
                )
                for sol in batch.u
                    solo = solve(
                        remake(prob; replica = sol.prob.replica), alg; backend, nosave...
                    )
                    @test all(n -> host(sol[n][end]) == host(solo[n][end]), names)
                end
            end
            # removed, created, divided and dormant cells, in single runs and in a batch
            prob = NoiseSetup.events_problem(;
                T = Float32, ode_solver = EulerMaruyama(; substeps = 4)
            )
            state(sol) = NoiseSetup.events_state(sol.u[end])
            gpu, cpu = state(solve(prob, alg; backend, nosave...)),
                state(solve(prob, alg; nosave...))
            @test close(gpu[1], cpu[1]) && close(gpu[2], cpu[2])
            @test gpu[3] == cpu[3] && gpu[4] == cpu[4]
            batch = solve(
                EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 4, backend,
                nosave...
            )
            for sol in batch.u
                solo = solve(
                    remake(prob; replica = sol.prob.replica), alg; backend, nosave...
                )
                @test state(sol) == state(solo)
                @test count(>(0), Array(sol.u[end].cell.volume)) == 4
            end
            @test allunique(first.(state.(batch.u)))
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
