# Site ODEs `D(N) ~ rhs` of `@equations` with live cell sums (src/site_odes.jl): accuracy
# against exact solutions and OrdinaryDiffEq, the live algebraic variables, the refusals,
# the failures, and the lifecycle.

@testsetup module SiteODESetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, t, D
using PottsDynamics.SciMLBase: SciMLBase, ReturnCode
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, mtkcompile
using PottsDynamics.Symbolics: @register_symbolic
using OrdinaryDiffEqRosenbrock: Rodas5P
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
include(joinpath(@__DIR__, "shared", "site_ode_models.jl"))

"""The message of the error that `f` throws, or `""`."""
function message(f)
    try
        f()
        return ""
    catch e
        e isa LoadError && (e = e.error)
        e isa Union{ArgumentError, PottsDynamics.PottsCompileError} || rethrow()
        return sprint(showerror, e)
    end
end
says(f, words...) = (m = message(f); all(w -> occursin(w, m), words) || (println(m); false))

"""The bonds of the catch-slip model after 10 s from a reference solver, the sites of the
cell, and the initial state."""
function catch_slip_reference()
    op = catch_slip_state()
    on = findall(==(1), op[1][2])
    ρ = op[4][2][on]
    f = (du, u, p, t) -> catch_slip_rate!(du, u, ρ, t)
    prob = SciMLBase.ODEProblem(f, fill(50.0, length(on)), (0.0, 10.0))
    return solve(prob, Rodas5P(); reltol = 1.0e-9, abstol = 1.0e-9).u[end], on, op
end

"""A small model with the variables, equations and other lines of `body`."""
function tiny(body...)
    lines = Any[]
    for b in body
        append!(lines, b isa Expr && b.head === :block ? b.args : Any[b])
    end
    m = Module(gensym(:SiteTiny))
    Core.eval(m, :(using PottsDynamics; using PottsDynamics: t, D))
    ex = quote
        @kinds medium cell other
        $(lines...)
        @lattice Lattice((20, 20))
        @energy cells => (volume - 25.0)^2
        @sweep Metropolis(; temperature = 1.0e-9)
    end
    Core.eval(
        m, Expr(:macrocall, Symbol("@potts_model"), LineNumberNode(1, :tiny), :Tiny, ex)
    )
    return Base.invokelatest(() -> Core.eval(m, :(Tiny(; name = :tiny))))
end
run_tiny(sys, solvers; T = Float64, mcs = 1, kw...) = solve(
    PottsProblem(sys, site_two(), (0, mcs); T, solvers), SequentialCPM(); kw...
)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "site ODEs: a linear pool against its exact solution" setup = [
    SiteODESetup,
] tags = [:potts, :site_odes] begin
    ros(tol) = Rosenbrock23(; reltol = tol, abstol = tol)
    @testset "$T, $alg" for (T, alg) in
        ((Float64, SequentialCPM()), (Float32, CheckerboardCPM()))

        for (s, tol) in (
                (ExplicitEuler(; substeps = 1000), 1.5e-4), (RK4(; substeps = 10), 1.0e-6),
                (ros(1.0e-4), 6.0e-4), (ros(1.0e-5), 2.0e-4),
            )
            sol = solve(pool_problem(s; T, tspan = (0, 3)), alg)
            @test sol.retcode == ReturnCode.Success
            for i in 1:4
                N = sol[:N][i]
                @test eltype(N) === T
                @test maximum(abs, N[4:8, 4:8] .- pool_exact(i - 1)) < tol
                @test N[12:16, 12:16] == N[4:8, 4:8]
                # a site of the medium keeps its value
                @test N[1, 1] == 1
                free = 100 - 25 * pool_exact(i - 1)
                @test maximum(abs, sol[:free][i] .- free) < 26tol
            end
            @test round(sol[:N][2][6, 6]; digits = 3) in (1.664, T(1.664))
        end
    end
    # the error of a step follows the tolerance
    err(tol) = abs(
        solve(pool_problem(ros(tol)), SequentialCPM())[:N][end][6, 6] - pool_exact(1)
    )
    @test err(1.0e-6) < 2.0e-5
    @test err(1.0e-8) < 1.0e-6
    # A stiff pool: `25 k` is the rate. The coupled Jacobian takes steps that an explicit
    # method on the pool cannot (`k = 1.0e4`: over 100,000 of them).
    for T in (Float64, Float32), k in (1.0, 100.0, 1.0e4)
        prob = remake(
            pool_problem(Rosenbrock23(; reltol = 1.0e-4, maxiters = 100); T); p = [:k => k]
        )
        sol = solve(prob, SequentialCPM())
        @test sol.retcode == ReturnCode.Success
        @test sol[:N][end][6, 6] ≈ pool_exact(1; k) atol = 1.0e-4
    end
end

@testitem "site ODEs: catch-slip bonds against Rodas5P" setup = [SiteODESetup] tags = [
    :potts, :site_odes,
] begin
    ref, on, op = catch_slip_reference()
    @test count(<(50), ref) > 50                 # the floor hides these sites
    for floored in (true, false), T in (Float64, Float32)
        prob = PottsProblem(
            CatchSlip(; name = :fa, floored), op, (0, 1); T,
            solvers = [:N => Rosenbrock23(; reltol = 1.0e-3, abstol = 1.0e-3)]
        )
        sol = solve(prob, SequentialCPM())
        @test sol.retcode == ReturnCode.Success
        want = floored ? max.(ref, 50) : ref
        N = sol[:N][end]
        @test maximum(abs, N[on] .- want) / maximum(ref) < 1.0e-4
        @test all(iszero, N[setdiff(eachindex(N), LinearIndices(N)[on])])
        # nothing is lost: free and bound bonds
        @test only(sol[:N_a][end]) + sum(N) ≈ 1.0e5
    end
end

@testitem "site ODEs: two unknowns, shared sums, time and kinds" setup = [
    SiteODESetup,
] tags = [:potts, :site_odes] begin
    # the reference integrates both cells and their mean `m` in one system
    prob = site_pair_problem(RK4(; substeps = 40))
    w = Array(prob.u0.site.w)
    sites = [vec(LinearIndices(w)[4:8, 4:8]), vec(LinearIndices(w)[12:16, 12:16])]
    f = function (du, u, p, t)
        for c in 1:2
            A, C = view(u, 1:25, 1, c), view(u, 1:25, 2, c)
            wc = w[sites[c]]
            free = (60 - sum(A .+ 2 .* C .* wc)) / 25
            load, peak = sum(C) / 2, maximum(A) - minimum(A)
            du[1:25, 1, c] .= (0.02, 0.01)[c] * free * (1 + sin(1.7t)) .-
                0.3 .* A .* load .+ 0.01 .* wc
            du[1:25, 2, c] .= c == 1 ? 0.5 .* A .* free .- C .* (1 + 0.1peak) : 0.0
        end
        return nothing
    end
    u₀ = cat(
        [hcat(fill(0.4, 25), fill(0.1, 25)) for _ in 1:2]...; dims = 3
    )
    ref = solve(
        SciMLBase.ODEProblem(f, u₀, (0.0, 3.0)), Rodas5P();
        reltol = 1.0e-9, abstol = 1.0e-9, saveat = 1.0
    )
    ros(tol) = Rosenbrock23(; reltol = tol, abstol = tol / 10, maxiters = 100_000)
    # the error follows the tolerance down
    for (T, s, tol) in (
            (Float64, RK4(; substeps = 40), 1.0e-5),
            (Float32, RK4(; substeps = 40), 1.0e-5),
            (Float64, ros(1.0e-5), 2.0e-4), (Float32, ros(1.0e-5), 2.0e-4),
            (Float64, ros(1.0e-7), 1.0e-5), (Float64, ros(1.0e-8), 2.0e-6),
        )
        sol = solve(site_pair_problem(s; T), SequentialCPM())
        @test sol.retcode == ReturnCode.Success
        for i in eachindex(sol.t), c in 1:2
            @test sol[:A][i][sites[c]] ≈ ref.u[i][:, 1, c] rtol = tol
            @test sol[:C][i][sites[c]] ≈ ref.u[i][:, 2, c] rtol = tol
        end
        # `m` is a cell ODE that reads `integral(C)` after the site ODEs of the MCS
        m = 0.0
        for i in 2:4
            m = sum(ref.u[i][:, 2, 1]) + (m - sum(ref.u[i][:, 2, 1])) * exp(-1)
        end
        @test sol[:m][end][1] ≈ m rtol = 10tol
    end
end

@testitem "site ODEs: the system, the parts and the generated code" setup = [
    SiteODESetup,
] tags = [:potts, :site_odes] begin
    MTK = ModelingToolkitBase
    name(x) = PottsDynamics.SymbolicIndexingInterface.getname(x)
    c = mtkcompile(CatchSlip(; name = :fa))
    sys = PottsDynamics.ode_system(c, :site)
    @test name.(MTK.unknowns(sys)) == [:N] && MTK.iscomplete(sys)
    @test issubset([:γ, :N_b, :s_max, :N_a, :time, :owner, :ρ], name.(MTK.parameters(sys)))
    @test PottsDynamics.ode_system(mtkcompile(SitePair(; name = :p)), :site) |>
        MTK.unknowns .|> name |> Set == Set([:A, :C])
    @test PottsDynamics.ode_system(c, :cell) |> MTK.unknowns |> isempty
    @test says(() -> PottsDynamics.ode_system(c, :link), "`:site`, `:cell` or `:model`")
    # the live sum has no cell column; one that a cell ODE reads has
    st = pool_problem(RK4()).u0
    @test !any(k -> startswith(string(k), "integral"), keys(st.cell))
    # one fused phase, with no closure in its code
    code = generated_code(c; solvers = [:N => Rosenbrock23()])
    ex = only(e for e in code.phases if first(e.args[1].args) === :w)
    arrows = Ref(0)
    walk(x) = x isa Expr && (x.head === :-> && (arrows[] += 1); foreach(walk, x.args))
    walk(ex)
    @test arrows[] == 1
    prob = pool_problem(RK4())
    phases = [ph for e in prob.f.phases.mcs if e isa Tuple for ph in e]
    @test count(ph -> ph isa CorePotts.CellSitePhase, phases) == 1
    # the solver is in the fingerprint
    f(s) = pool_problem(s).f.fingerprint
    @test f(RK4()) == f(RK4()) != f(RK4(; substeps = 2))
    @test f(Rosenbrock23()) != f(Rosenbrock23(; reltol = 1.0e-5))
end

@testitem "site ODEs: remake, parameters and checkpoints" setup = [SiteODESetup] tags = [
    :potts, :site_odes,
] begin
    prob = site_pair_problem(Rosenbrock23(); tspan = (0, 6))
    alg = SequentialCPM()
    q = pool_problem(RK4(; substeps = 20))
    k(p) = solve(p, alg)[:N][end][6, 6]
    @test k(remake(q; p = [:k => 0.05])) ≈ pool_exact(1; k = 0.05) atol = 1.0e-6
    setp(q, :k)(q, 0.03)
    @test q.ps[:k] == 0.03
    @test k(q) ≈ pool_exact(1; k = 0.03) atol = 1.0e-6
    q.ps[:k] = 0.02
    @test k(q) ≈ pool_exact(1; k = 0.02) atol = 1.0e-6
    # another solver, and back
    r = remake(prob; solvers = [:A => RK4(; substeps = 40), :C => RK4(; substeps = 40)])
    @test r.f.fingerprint != prob.f.fingerprint
    @test solve(r, alg)[:A][end] ≈ solve(prob, alg)[:A][end] rtol = 1.0e-3
    back = remake(r; solvers = [:A => Rosenbrock23(), :C => Rosenbrock23()])
    @test back.f.fingerprint == prob.f.fingerprint
    @test says(() -> remake(prob; solvers = []), "`A`, `C`", "no solver")
    # a run continued from a checkpoint equals the whole run
    whole = init(prob, alg)
    foreach(_ -> step!(whole), 1:6)
    half = init(prob, alg)
    foreach(_ -> step!(half), 1:3)
    ck = checkpoint(half)
    rest = init(prob, alg; checkpoint = ck)
    foreach(_ -> step!(rest), 1:3)
    @test rest.t == 6 && rest.state.site.A == whole.state.site.A
    @test rest.state.site.C == whole.state.site.C
    @test rest.state.cell.m == whole.state.cell.m
    # another solver is another problem
    @test_throws ArgumentError init(r, alg; checkpoint = ck)
end

@testitem "site ODEs: what the other statements read" setup = [SiteODESetup] tags = [
    :potts, :site_odes,
] begin
    # `integral(N)` is fresh in every phase after the site ODEs, in each order
    @testset "$order" for order in (:default, :last)
        sys = tiny(
            quote
                @variables begin
                    N(site) = 1.0
                    before(site) = 0.0
                    free(cell)
                    after(cell) = 0.0
                    ode(cell) = 0.0
                    held(cell) = 0.0
                    all(model) = 0.0
                    grid(site) = 0.0
                end
                @equations begin
                    free ~ 100.0 - integral(N)
                    D(N) ~ 0.01 * free[owner] + 0.0 * sum(N[s] for s in sites)
                    D(ode) ~ integral(N)
                    D(all) ~ sum(free for c in cells)
                end
                @after_mcs begin
                    after ~ free
                    grid ~ lag(N, 1)
                end
                @before_mcs held ~ integral(N)
                @transition cells(cell) => other when = integral(N) > 40.0
            end,
            order === :last ? :(@schedule sweep, components, after_mcs) : quote end
        )
        sol = run_tiny(sys, [:N => RK4(; substeps = 20)]; mcs = 2)
        S(t) = 25 * pool_exact(t)
        @test sol[:ode][2] ≈ fill(S(1), 2)
        @test sol[:ode][3] ≈ fill(S(1) + S(2), 2)
        @test sol[:held][3] ≈ fill(S(1), 2)
        @test sol[:after][3] ≈ fill(100 - S(order === :last ? 2 : 1), 2)
        # a trigger after the components sees the sum of this MCS (S(1) = 41.6)
        @test sol.u[2].cell.kind[1] == 2
        @test only(sol[:all][3]) ≈ sum(2 * (100 - S(t)) for t in 1:2)
        @test sol[:N][3][6, 6] ≈ pool_exact(2) atol = 1.0e-6
    end
    # a chain of definitions, `maximum`, a frozen integral, a lag and a model definition
    sys = tiny(
        quote
            @variables begin
                N(site) = 1.0
                q(site) = 2.0
                s(cell)
                r(cell)
                g(model)
            end
            @equations begin
                g ~ 2.0
                s ~ integral(N) / volume + integral(q) / 50
                r ~ g * s - maximum(N)
                D(N) ~ -r[owner] * N[site] / g + 0 * lag(N, 1)
            end
        end
    )
    # s = N + 1, r = N + 2, dN/dt = -(N + 2) N / 2: N = 2 / (3 exp(t) - 1)
    for s in (RK4(; substeps = 40), Rosenbrock23(; reltol = 1.0e-6))
        N = run_tiny(sys, [:N => s])[:N][end]
        @test N[6, 6] ≈ 2 / (3 * exp(1) - 1) atol = 5.0e-5
        @test N[1, 1] == 1
    end
    # unknowns that do not read each other may have different solvers
    sys = tiny(
        quote
            @variables N(site) = 1.0 M(site) = 1.0
            @equations begin
                D(N) ~ -N
                D(M) ~ -200.0 * (M - 0.5)
            end
        end
    )
    sol = run_tiny(sys, [:N => RK4(; substeps = 20), :M => Rosenbrock23()])
    @test sol[:N][end][6, 6] ≈ exp(-1) atol = 1.0e-6
    @test sol[:M][end][6, 6] ≈ 0.5 atol = 1.0e-3
end

@testitem "site ODEs: refusals" setup = [SiteODESetup] tags = [:potts, :site_odes] begin
    vars = :(@variables N(site) = 1.0 M(site) = 1.0 S(cell) x(cell) = 1.0)
    eqs(lines...) = Expr(
        :macrocall, Symbol("@equations"), LineNumberNode(1, :tiny),
        Expr(:block, lines...)
    )
    compile(lines...) = mtkcompile(tiny(vars, eqs(lines...)))
    pool = :(S ~ 10.0 - integral(N))
    refused(words, lines...) = says(() -> compile(lines...), words...)
    # a site equation reads cell quantities at `owner`, through an algebraic variable
    @test refused(("site equation of `N`", "`S[owner]`"), :(D(N) ~ -integral(N)))
    @test refused(("`S` bare", "`S[owner]`"), pool, :(D(N) ~ S))
    @test refused(("`x` bare", "`x[owner]`"), :(D(N) ~ x))
    @test refused(("volume",), :(D(N) ~ volume))
    # an unknown at another site
    @test refused(
        ("`N` at another site", "N_old"),
        :(D(N) ~ sum(N[n] for n in VonNeumann(1)(site)) - N)
    )
    @test refused(
        ("definition of `S`", "`N` at another site"),
        :(S ~ integral(sum(N[n] for n in VonNeumann(1)(site)))), :(D(N) ~ S[owner])
    )
    # an algebraic variable at another index, or in another equation
    @test refused(
        ("read bare", "`S[owner]`"), pool,
        :(D(N) ~ sum(S[owner[n]] for n in VonNeumann(1)(site)))
    )
    @test refused(("read bare",), pool, :(D(N) ~ S[owner]), :(D(x) ~ S[id]))
    @test refused(
        ("over a cluster", "`S"), :(S ~ integral(N; over = cluster)), :(D(N) ~ S[owner])
    )
    @test refused(("`D(N)`", "several equations"), :(D(N) ~ 1.0), :(D(N) ~ 2.0))
    @test says(
        () -> mtkcompile(tiny(vars, :(@brownians W), eqs(:(D(N) ~ W)))), "brownian `W`",
        "site equation of `N`"
    )
    # solvers
    build(solvers; T = Float64, kw...) = PottsProblem(
        tiny(vars, eqs(pool, :(D(N) ~ S[owner] + M), :(D(M) ~ -M))), site_two(), (0, 1); T,
        solvers, kw...
    )
    ok = RK4()
    @test says(() -> build([]), "`N`, `M`", "no solver", "Rosenbrock23")
    @test says(() -> build([:N => ok]), "site ODE of `M`", "no solver")
    @test says(() -> build([]; ode_solver = Rosenbrock23()), "no solver", "`ode_solver`")
    @test says(() -> build([:N => ok, :M => Rosenbrock23()]), "`N` reads `M`", "one solver")
    @test build([:N => ok, :M => ok]) isa PottsProblem
    for s in (
            Adaptive(Rodas5P()), EulerMaruyama(), PottsDynamics.SSA(),
            BackwardEuler(), :RK4,
        )
        @test says(() -> build([:N => s, :M => ok]), "site ODE of `N` takes", "RK4")
    end
    @test says(
        () -> build([:N => ExplicitEuler(; init = :steady), :M => ok]), "init", "`N`"
    )
    tight = Rosenbrock23(; reltol = 1.0e-8)
    @test says(() -> build([:N => tight, :M => tight]; T = Float32), "Float32", "reltol")
    # a rate without a derivative: no advice that a site ODE cannot follow (`Adaptive`)
    opaque(x) = x^2
    @register_symbolic opaque(x)
    function ros(lines...)
        sys = tiny(:(@variables N(site) = 1.0 c(site) = 1.0 S(cell)), eqs(lines...))
        return message() do
            PottsProblem(sys, site_two(), (0, 1); solvers = [:N => Rosenbrock23()])
        end
    end
    fold(body) = :(sum($body for n in VonNeumann(1)(site)))
    outside = "outside the fold"
    for (msg, words) in (
            (ros(:(D(N) ~ $(fold(:(c[n] * N))))), ("rate of `N`", "reads `N`", outside)),
            (
                ros(pool, :(D(N) ~ $(fold(:(c[n] * S[owner]))))),
                ("rate of `N`", "integral(N(t))", outside, "`S[owner] * sum(…)`"),
            ),
            (ros(:(D(N) ~ $(fold(:(c[n] * time))))), ("reads `time`", outside)),
            (
                ros(:(S ~ integral($(fold(:(c[n] * N))))), :(D(N) ~ S[owner])),
                ("operand of an `integral`", "reads `N`", outside),
            ),
            (ros(:(D(N) ~ $opaque(N))), ("opaque(N)", "@register_derivative")),
            (
                ros(:(S ~ $opaque(integral(N))), :(D(N) ~ S[owner])),
                ("algebraic cell variable", "opaque(integral(N(t)))"),
            ),
        )
        @test all(w -> occursin(w, msg), words) || (println(msg); false)
        @test occursin("RK4(; substeps)", msg) && !occursin("Adaptive", msg)
        @test !occursin("__", msg) && !occursin("live_", msg)
    end
    # the forms that the message names
    @test isempty(ros(pool, :(D(N) ~ (N + S[owner]) * $(fold(:(c[n]))))))
    # the message of a field line still names the fields
    @test says(
        () -> PottsDynamics.initialization_system(compile(:(D(N) ~ 1.0)), :site), ":cell"
    )
end

@testitem "site ODEs: a failure ends the run" setup = [SiteODESetup] tags = [
    :potts, :site_odes,
] begin
    solvers = (
        ExplicitEuler(; substeps = 50), RK4(; substeps = 50), Rosenbrock23(),
    )
    fails(sys, s, T; op = []) = begin
        prob = PottsProblem(
            sys, [site_two(); op], (0, 3); T, solvers = [:N => s]
        )
        sol = @test_logs (:warn, r"the run failed at MCS") match_mode = :any solve(
            prob, SequentialCPM()
        )
        sol.retcode == ReturnCode.Failure && length(sol.t) < 4
    end
    decl = :(@variables N(site) = 1.0 S(cell))
    # a pole of the solution, and a rate that is not a number
    pole = tiny(decl, :(@equations D(N) ~ N^2))
    bad = tiny(decl, :(@equations D(N) ~ 1 / (N - 1)))
    # A sum beyond the type, which the rate hides: 0 in place of Inf. The sites are finite.
    hidden = tiny(
        decl, quote
            @equations begin
                S ~ 1.0 - integral(N)
                D(N) ~ max(S[owner], 0.0)
            end
        end
    )
    for T in (Float64, Float32)
        for s in solvers
            @test fails(bad, s, T)
            @test fails(hidden, s, T; op = [:N => fill(floatmax(T) / 5, 20, 20)])
        end
        @test fails(pole, Rosenbrock23(), T)
        @test fails(pole, RK4(; substeps = 2000), T)
    end
    # one site of one cell is enough
    N = ones(20, 20)
    N[13, 14] = Inf
    @test fails(pole, RK4(), Float64; op = [:N => N])
    # the attempts run out
    @test fails(pole, Rosenbrock23(; maxiters = 2), Float64)
end

@testitem "site ODEs: lifecycle, schedules and allocations" setup = [
    SiteODESetup,
] tags = [:potts, :site_odes] begin
    for T in (Float64, Float32), s in (RK4(; substeps = 20), Rosenbrock23())
        prob = site_life_problem(s; T)
        ig = init(prob, CheckerboardCPM())
        old = nothing
        for mcs in 1:9
            step!(ig)
            st = ig.state
            live = findall(>(0), st.cell.volume)
            # what the updates saw is the solved state
            if !(mcs in (3, 5))                  # (an event moved sites after the update)
                sums = [sum(st.site.N[st.ownership .== c]) for c in live]
                @test st.cell.seen[live] ≈ sums
            end
            @test st.cell.now[live] ≈ 60 .- st.cell.seen[live]
        end
        st = ig.state
        @test ig.t == 9 && all(isfinite, st.site.N)
        @test count(>(0), st.cell.volume) == 9 + 2 - 1
        # the ODE of cell 1 stopped with its kind; its sites keep their values
        @test st.cell.kind[1] == 2
        @test any(>(0), st.site.N[st.ownership .== 1])
    end
    # `@divide`: the sites keep `N`, and each daughter has a pool of its own
    ig = init(site_life_problem(RK4(; substeps = 20)), SequentialCPM())
    foreach(_ -> step!(ig), 1:2)
    σ = copy(ig.state.ownership)
    step!(ig)
    kids = unique(ig.state.ownership[σ .== 1])
    @test length(filter(>(9), ig.state.ownership)) > 0 && length(kids) >= 2
    # `@remove`: the sites of cell 3 go to the medium with the `N` that they had. (A copy
    # of the medium sets 0, so the values are those of the removed cell.)
    σ = copy(ig.state.ownership)
    while count(==(3), ig.state.ownership) > 0
        step!(ig)
    end
    gone = (σ .== 3) .& (ig.state.ownership .== 0)
    @test count(>(0), ig.state.site.N[gone]) > 10
    # a warm MCS allocates nothing
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM())), s in (
                ExplicitEuler(; substeps = 5), RK4(; substeps = 5), Rosenbrock23(),
            )
        ig = init(
            site_pair_problem(s; T, tspan = (0, 100)), alg; save_start = false,
            save_everystep = false
        )
        foreach(_ -> step!(ig), 1:5)
        @test call_allocated(step!, ig) == 0
    end
end

@testitem "site ODEs: units" setup = [SiteODESetup] tags = [:potts, :site_odes] begin
    using DynamicQuantities: @u_str
    @potts_model SiteUnits begin
        @structural_parameters which = :good
        @kinds medium cell
        @parameters begin
            k = 0.1, [unit = u"s^-1"]
            P = 10.0, [unit = u"mol"]
            L = 10.0, [unit = u"m"]
        end
        @variables begin
            N(site) = 0.0, [unit = u"mol"]
            S(cell), [unit = u"mol"]
        end
        @lattice Lattice((20, 20))
        @energy cells => (volume - 25.0)^2
        @equations begin
            S ~ P - integral(N)
            D(N) ~ which === :good ? k * S[owner] :
                which === :rate ? P * S[owner] : k * (S[owner] + L)
        end
        @sweep Metropolis(; temperature = 1.0)
    end
    @test mtkcompile(SiteUnits(; name = :u)) isa CompiledPottsSystem
    for which in (:rate, :sum)
        @test says(
            () -> mtkcompile(SiteUnits(; name = :u, which)), "units", "N(t)",
            "(P - integral(N(t)))"
        )
    end
end

@testitem "site ODEs: a batch on the host" setup = [SiteODESetup] tags = [
    :potts, :site_odes,
] begin
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    for T in (Float64, Float32)
        alg = CheckerboardCPM()
        prob = site_life_problem(Rosenbrock23(); T)
        probs = [remake(prob; replica = r, p = [:P => 20.0r]) for r in 1:4]
        B = host_batch(probs, alg)
        CorePotts._batch_solve!(B)
        for (q, b) in zip(probs, B.integs)
            solo = host_solo(q, alg; save_start = false, save_everystep = false)
            foreach(_ -> step!(solo), 1:9)
            @test b.state.ownership == solo.state.ownership
            @test b.state.site.N == solo.state.site.N
        end
    end
end

@testitem "site ODEs on the device (Float32)" setup = [SiteODESetup] tags = [
    :potts, :device,
] begin
    @testset "site ODEs on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            backend, alg, T = PottsDevices.device_backend(), CheckerboardCPM(), Float32
            host(st) = CorePotts.Adapt.adapt(Array, st)
            solvers = (ExplicitEuler(; substeps = 50), RK4(; substeps = 20), Rosenbrock23())
            # against the CPU, for every solver and two unknowns
            for s in solvers
                prob = site_pair_problem(s; T)
                cpu, gpu = solve(prob, alg), solve(prob, alg; backend)
                @test gpu.retcode == ReturnCode.Success
                x, y = cpu.u[end], host(gpu.u[end])
                @test y.site.A ≈ x.site.A rtol = 1.0e-5
                @test y.site.C ≈ x.site.C rtol = 1.0e-5
                @test y.cell.m ≈ x.cell.m rtol = 1.0e-5
            end
            ref, on, op = catch_slip_reference()
            for floored in (true, false)
                prob = PottsProblem(
                    CatchSlip(; name = :fa, floored), op, (0, 1); T,
                    solvers = [:N => Rosenbrock23(; reltol = 1.0e-3, abstol = 1.0e-3)]
                )
                sol = solve(prob, alg; backend)
                want = floored ? max.(ref, 50) : ref
                @test sol.retcode == ReturnCode.Success
                N = host(sol.u[end]).site.N
                @test maximum(abs, N[on] .- want) / maximum(ref) < 1.0e-4
            end
            # a batch equals its solo runs; two whose rate overflows fail, two others stop
            quiet = (; backend, verbose = false, save_everystep = false)
            prob = site_life_problem(Rosenbrock23(); T, volume_term = false, stops = true)
            R = 16
            bad(r) = r in (3, 11)
            stopped(r) = r in (5, 8)
            probs = [
                remake(
                    prob; replica = UInt32(r),
                    p = [
                        :P => bad(r) ? 3.0f38 : 10.0f0 * r, :k => bad(r) ? 20 : 0.02,
                        :stop_at => stopped(r) ? r : 100,
                    ]
                ) for r in 1:R
            ]
            batch = solve(
                EnsembleProblem(prob; prob_func = (q, ctx) -> probs[ctx.sim_id]),
                alg, EnsembleBatched(); trajectories = R, quiet...
            )
            solo = [solve(q, alg; quiet...) for q in probs]
            @test [s.retcode for s in solo] ==
                [
                bad(r) ? ReturnCode.Failure :
                    stopped(r) ? ReturnCode.Terminated : ReturnCode.Success for r in 1:R
            ]
            @test [last(s.t) for s in solo if s.retcode == ReturnCode.Terminated] == [5, 8]
            @test [s.retcode for s in batch.u] == [s.retcode for s in solo]
            for (a, b) in zip(batch.u, solo)
                @test a.t == b.t
                x, y = host(a.u[end]), host(b.u[end])
                @test x.ownership == y.ownership && isequal(x.site.N, y.site.N)
                @test isequal(x.cell.seen, y.cell.seen)
            end
            # a warm MCS moves nothing to or from the device, and allocates nothing of ours
            for s in solvers
                ig = init(
                    site_pair_problem(s; T, tspan = (0, 100)), alg; backend,
                    save_start = false, save_everystep = false
                )
                foreach(_ -> step!(ig), 1:5)
                counts() = (ig.stats.syncs, ig.stats.transfers, ig.stats.transfer_bytes)
                before = counts()
                foreach(_ -> step!(ig), 1:20)
                @test counts() == before
                bytes(ig) = @allocated step!(ig)
                bytes(ig)
                @test PottsDevices.launches_only(minimum(_ -> bytes(ig), 1:8))
            end
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
