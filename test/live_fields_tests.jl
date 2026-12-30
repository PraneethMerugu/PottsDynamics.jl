# Live cell sums in the fields of `@fields` (src/field_sums.jl): an algebraic cell variable
# that an input reads follows the fields from substep to substep. Exact solutions, wave
# pinning, the refusals, the lifecycle and a batch.

@testsetup module LiveFieldSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, LatticePDE, t, D
using PottsDynamics.SciMLBase: SciMLBase, ReturnCode
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, mtkcompile
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
include(joinpath(@__DIR__, "shared", "field_pde.jl"))
include(joinpath(@__DIR__, "shared", "live_field_models.jl"))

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
# (the message also names nothing internal)
const INTERNAL = r"population\(|cell_(integral|m)|live_(integral|m)|at_owner"
function says(f, words...)
    m = message(f)
    ok = all(w -> occursin(w, m), words) && !occursin(INTERNAL, m)
    ok || println(m)
    return ok
end

"""The live input of model problem `prob`, or `nothing`."""
live(prob) = only(ph.live for ph in CorePotts._field_phases(prob.f.phases))

# models for the refusals: each takes one structural choice
@potts_model LiveChoice begin
    @structural_parameters which = :good
    @kinds medium cell other
    @parameters P = 100.0
    @variables begin
        free(cell)
        mean_n(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.linear()
    @fields N = pde (
        free => which === :bare ? free :
            which === :time ? free[owner] * (1 + time) : free[owner],
    )
    @equations begin
        mean_n ~ integral(N) / volume
        free ~ which === :fold ? P - sum(integral(N) for c in cells) :
            which === :plain ? P / volume : P - volume * mean_n
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
@potts_model LivePair begin
    @structural_parameters which = :own
    @kinds medium cell other
    @parameters P = 100.0
    @variables begin
        free(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.pair()
    @fields N, M = pde (free => free[owner])
    @equations free ~ which === :own ? P - integral(N) :
        which === :other ? P - integral(M) : P - integral(N + M)
    @sweep Metropolis(; temperature = 1.0e-9)
end
# a fold over cells of such a sum, and the same through a model variable
@potts_model LiveFold begin
    @structural_parameters direct = true
    @kinds medium cell other
    @variables begin
        S(model) = 0.0
        g(model)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @fields N, M = LivePDE.pair() (free => 1.0)
    @equations g ~ sum(integral(N) for c in cells)
    second = LivePDE.linear(; u = LivePDE.L)
    @fields L = second (
        free => direct === :algebraic ? g :
            direct ? sum(integral(N) for c in cells) : S,
    )
    @after_mcs S ~ sum(integral(N) for c in cells)
    @sweep Metropolis(; temperature = 1.0e-9)
end
struct OtherDiscretization <: SciMLBase.AbstractDiscretization end
struct OtherAlgorithm <: SciMLBase.AbstractODEAlgorithm end
# the sum of a field of an earlier line, written in an input
@potts_model LiveDirect begin
    @kinds medium cell
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @fields N, M = LivePDE.pair() (free => 1.0)
    second = LivePDE.linear(; u = LivePDE.L)
    @fields L = second (free => integral(N))
    @sweep Metropolis(; temperature = 1.0)
end
choice(which; solver = ExplicitEuler(; substeps = 10), kw...) = PottsProblem(
    LiveChoice(; name = :choice, which), field_two(), (0, 1); field_solver = solver, kw...
)
pair(which, solvers; T = Float64) = PottsProblem(
    LivePair(; name = :pair, which), field_two(), (0, 1); T, solvers
)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "live field sums: a linear pool against its exact solution" setup = [
    LiveFieldSetup,
] tags = [:potts, :fields, :fields_live] begin
    @testset "$T, $alg" for T in (Float64, Float32), alg in
            (SequentialCPM(), CheckerboardCPM())
        # the discrete solution of explicit Euler, also after an odd number of substeps
        for n in (1, 7, 100)
            sol = solve(field_pool(n; T, tspan = (0, 2)), alg)
            for (k, u) in enumerate(sol.u)
                m = sol.t[k]
                N = u.site.N[u.ownership .!= 0]
                want = 4 - 3 * (1 - 0.25 / n)^(n * m)
                @test all(x -> isapprox(x, want; rtol = 200eps(T)), N)
                @test all(==(1), u.site.N[u.ownership .== 0])
            end
            # the definition, observed, and the total by construction
            left = 100 - 25 * (4 - 3 * (1 - 0.25 / n)^2n)
            @test all(x -> isapprox(x, left; rtol = 1.0e-5), sol[:free][end])
        end
    end
    at(prob) = solve(prob, SequentialCPM())[:N][end][6, 6]
    @test at(field_pool(100)) ≈ 1.6636 atol = 1.0e-3
    # first order in the substep
    e(n) = abs(at(field_pool(n)) - (4 - 3 * exp(-0.25)))
    @test e(100) / e(200) ≈ 2 rtol = 0.02
    @test e(2000) < 5.0e-5
    # a stored pool is read once per MCS, as before
    @test at(field_pool(100; stored = true)) ≈ 1.75 rtol = 1.0e-12
    @test live(field_pool(100; stored = true)) === nothing
    @test live(field_pool(100)) isa CorePotts.LiveInputs
end

@testitem "live field sums: wave pinning (Mori et al. 2008)" setup = [
    LiveFieldSetup,
] tags = [:potts, :fields, :fields_live] begin
    run_pin(args...; kw...) = solve(
        pinning_problem(args...; kw...), SequentialCPM(); save_everystep = false
    )
    cell(sol) = sol.u[1].ownership .== 1
    active(a, on) = count(>(0.8), a[on]) / count(on)
    err(sol, ref) = maximum(abs, (sol[:G][end] .- ref)[cell(sol)])
    @testset "a front that moves and stops" begin
        ref = pinning_reference(60.0; h = 0.02)
        sol = run_pin(10.0, 60.0)
        on = cell(sol)
        @test active(sol[:G][1], on) ≈ 0.13 atol = 0.005
        @test active(sol[:G][end], on) ≈ 0.25 atol = 0.01
        # it stays: the same front after twice the time
        late = run_pin(10.0, 120.0)
        @test abs(active(late[:G][end], on) - active(sol[:G][end], on)) < 0.005
        # both states of the cell are present
        lo, hi = extrema(late[:G][end][on])
        @test lo < 0.25 && hi > 1.0
        # without diffusion no front moves
        still = solve(
            remake(pinning_problem(10.0, 60.0); p = [:D_G => 0.0]), SequentialCPM();
            save_everystep = false
        )
        @test active(still[:G][end], on) ≈ active(still[:G][1], on)
        # one MCS of 10 s: the pool once per MCS is wrong, whatever the substeps
        held = run_pin(10.0, 60.0; stored = true)
        @test err(sol, ref) < 1.0e-3
        @test err(held, ref) > 0.05
        @test err(held, ref) > 100 * err(sol, ref)
        # nothing crosses the border, and the total holds by construction
        @test all(iszero, sol[:G][end][.!on])
        total = sum(sol[:G][end][on]) + count(on) * only(sol[:inactive][end])
        @test total ≈ 2.268 * count(on) rtol = 1.0e-12
    end
    @testset "the length of an MCS does not matter" begin
        ref = pinning_reference(10.0)
        es = [err(run_pin(Δt, 10.0), ref) for Δt in (1.0, 5.0, 10.0)]
        # (the same substep length: the same values)
        @test es[1] ≈ es[2] rtol = 1.0e-6
        @test es[1] ≈ es[3] rtol = 1.0e-6
        @test maximum(es) < 5.0e-3
        @test err(run_pin(5.0, 10.0; stored = true), ref) > 10 * es[2]
        # `Float32`
        @test err(run_pin(5.0, 10.0; T = Float32), ref) ≈ es[2] rtol = 1.0e-2
    end
end

@testitem "live field sums: which inputs are live, and the refusals" setup = [
    LiveFieldSetup,
] tags = [:potts, :fields, :fields_live] begin
    be = BackwardEuler()
    # a chain of definitions ends in the sum
    s = solve(choice(:good), SequentialCPM())
    @test s[:N][end][6, 6] ≈ euler_pool(10) rtol = 1.0e-12
    # a definition that reads no field is an ordinary input, for any solver
    for solver in (ExplicitEuler(), be)
        p = choice(:plain; solver)
        @test live(p) === nothing
        @test solve(p, SequentialCPM())[:N][end][6, 6] ≈ 1.04 rtol = 1.0e-6
    end
    # `time` beside it is the time of the substep
    x = foldl((x, j) -> x + 0.1 * 0.01 * (100 - 25x) * (1 + 0.1j), 0:9; init = 1.0)
    @test solve(choice(:time), SequentialCPM())[:N][end][6, 6] ≈ x rtol = 1.0e-12

    words = ("integral(N", "@variables S(cell)", "S[owner]")
    @test says(() -> mtkcompile(LiveDirect(; name = :direct)), words...)
    own = :(
        @potts_model OwnSum begin
            @kinds medium cell
            @lattice Lattice((20, 20))
            @fields N = LivePDE.linear() (free => 100 - integral(N))
            @sweep Metropolis(; temperature = 1.0)
        end
    )
    @test says(() -> macroexpand(@__MODULE__, own), words...)
    # a fold over cells: the route is a model variable, which does compile
    words = ("integral(N)", "S(model)", "@after_mcs")
    @test says(
        () -> mtkcompile(LiveFold(; name = :fold)), words...,
        "input `free`", "`sum(integral(N) for c in cells)`"
    )
    own = :(
        @potts_model OwnFold begin
            @kinds medium cell
            @lattice Lattice((20, 20))
            @fields N = LivePDE.linear() (free => sum(integral(N) for c in cells))
            @sweep Metropolis(; temperature = 1.0)
        end
    )
    @test says(() -> macroexpand(@__MODULE__, own), words..., "fold over cells")
    @test mtkcompile(LiveFold(; name = :fold, direct = false)) isa CompiledPottsSystem
    @test says(
        () -> mtkcompile(LiveFold(; name = :fold, direct = :algebraic)), words...,
        "`g ~ sum(integral(N) for c in cells)`"
    )
    @test says(() -> choice(:bare), "[owner]")
    @test says(() -> choice(:fold), "free[owner]", "`sum(integral(N) for c in cells)`")
    # the solvers
    for solver in (BackwardEuler(), CrankNicolson(), BDF2(), QuasiSteady())
        @test says(
            () -> choice(:good; solver), string(nameof(typeof(solver))),
            "ExplicitEuler(; substeps = 100)"
        )
    end
    @test says(
        () -> choice(:good; solver = ExplicitEuler()), "needs `substeps`",
        "ExplicitEuler(; substeps = 100)"
    )
    @test says(() -> choice(:good; solver = nothing), "needs `substeps`")
    grid = LatticePDE.LatticeDiscretization(LatticePDE.Grid((20, 20)); T = Float64)
    # (the lattice's own discretization is the same fused phase)
    @test solve(choice(:good; discretization = grid), SequentialCPM())[:N][end] ==
        s[:N][end]
    @test says(
        () -> choice(
            :good; discretization = OtherDiscretization(), solver = OtherAlgorithm()
        ),
        "discretization", "leave `discretization` out"
    )
    # groups: a sum of the group's own field follows; one of another group's cannot
    e(n) = ExplicitEuler(; substeps = n)
    one = solve(pair(:both, [:N => e(20), :M => e(20)]), SequentialCPM())
    n, m = 1.0, 0.5
    for _ in 1:20
        f = 100 - 25 * (n + m)
        n, m = n + (0.01f - 0.1n + 0.05m) / 20, m + (0.1n - 0.05m) / 20
    end
    @test one[:N][end][6, 6] ≈ n rtol = 1.0e-12
    @test one[:M][end][6, 6] ≈ m rtol = 1.0e-12
    two = pair(:own, [:N => e(20), :M => e(5)])
    @test [ph.live === nothing for ph in CorePotts._field_phases(two.f.phases)] ==
        [false, true]
    solve(two, SequentialCPM())
    # the other group may use any solver
    @test solve(pair(:own, [:N => e(20), :M => be]), SequentialCPM()).retcode ==
        ReturnCode.Success
    for which in (:other, :both)
        @test says(
            () -> pair(which, [:N => e(20), :M => e(5)]), "another solver group", "`M`",
            "one solver"
        )
    end
end

@testitem "live field sums: derivatives, parameters and checkpoints" setup = [
    LiveFieldSetup,
] tags = [:potts, :fields, :fields_live] begin
    using ForwardDiff: ForwardDiff, Dual
    prob = field_pool(20; tspan = (0, 4))
    last_N(p) = solve(p, SequentialCPM(); save_everystep = false)[:N][end][6, 6]
    # derivative parts are refused, never dropped
    for q in (:P, :k)
        @test says(() -> remake(prob; p = [q => Dual(1.0, 1.0)]), "ForwardDiff", "finite")
    end
    @test says(
        () -> PottsProblem(
            FieldPool(; name = :pool), [field_two(); :N => Dual(1.0, 1.0)], (0, 1);
            field_solver = ExplicitEuler(; substeps = 5)
        ), "ForwardDiff"
    )
    # finite differences of the run: dN/dP of the discrete solution
    ϵ = 1.0e-4
    q = (1 - 0.25 / 20)^80
    at(P) = last_N(remake(prob; p = [:P => P]))
    fd = (at(100 + ϵ) - at(100 - ϵ)) / 2ϵ
    @test fd ≈ (1 - q) / 25 rtol = 1.0e-6
    # `remake` and a write on the integrator
    ig = init(prob, SequentialCPM())
    ig.ps[:P] = 200.0
    solve!(ig)
    twice = solve(remake(prob; p = [:P => 200.0]), SequentialCPM())
    @test ig.state.site.N == twice.u[end].site.N
    @test remake(prob; p = [:P => 200.0]).f.fingerprint == prob.f.fingerprint
    # the stored and the live model differ, and so do two substep counts
    @test field_pool(20).f.fingerprint != field_pool(20; stored = true).f.fingerprint
    @test field_pool(20).f.fingerprint != field_pool(21).f.fingerprint
    @test field_pool(20).f.fingerprint == field_pool(20).f.fingerprint
    # a run from a checkpoint is the same run
    for alg in (SequentialCPM(), CheckerboardCPM())
        prob = field_life_problem()
        full = init(prob, alg)
        foreach(_ -> step!(full), 1:4)
        back = init(prob, alg; checkpoint = checkpoint(full))
        foreach(ig -> foreach(_ -> step!(ig), 1:4), (full, back))
        @test back.state.ownership == full.state.ownership
        @test back.state.site.N == full.state.site.N
        reinit!(full)
        foreach(_ -> step!(full), 1:8)
        @test full.state.site.N == back.state.site.N
    end
    # the inputs as the fields read them, at the end of the MCS
    ig = init(field_pool(20), SequentialCPM())
    step!(ig)
    ins = PottsDynamics.field_inputs(ig)
    N = ig.state.site.N
    @test only(values(ins))[6, 6] ≈ 100 - sum(N[ig.state.ownership .== 1])
    @test only(values(ins))[1, 1] == 0
    @test only(values(ins)) == ig.state.site.field1__in
end

@testitem "live field sums: lifecycle, schedules and allocations" setup = [
    LiveFieldSetup,
] tags = [:potts, :fields, :fields_live] begin
    # one MCS of the field against plain arrays, for cells that move and divide
    function euler!(N, σ, kinds, n)
        lap(N, i, j) = sum(
            N[mod1(i + a, end), mod1(j + b, end)] - N[i, j]
                for (a, b) in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
        for _ in 1:n
            free = Dict(
                c => (v = N[σ .== c]; (60 - sum(v)) / (1 + maximum(v) - minimum(v)))
                    for c in unique(σ) if c != 0
            )
            pool = [c != 0 && kinds[c] == 1 ? free[c] : 0.0 for c in σ]
            N .+= [
                (0.1 * lap(N, i, j) + 0.02 * pool[i, j] - 0.5 * N[i, j]) / n
                    for i in axes(N, 1), j in axes(N, 2)
            ]
        end
        return N
    end
    for alg in (SequentialCPM(), CheckerboardCPM())
        ig = init(field_life_problem(), alg)
        N = copy(ig.state.site.N)
        cells = Int[]
        for mcs in 1:9
            σ0, k0 = copy(ig.state.ownership), copy(ig.state.cell.kind)
            step!(ig)
            st = ig.state
            # the fields step before the lifecycle, so an MCS with an event is compared at
            # the ownership of neither end: take the state again there
            if mcs in (3, 5, 7)
                N = copy(st.site.N)
            else
                euler!(N, st.ownership, k0, 20)
                @test st.site.N ≈ N rtol = 1.0e-12
                N = copy(st.site.N)
                # what a cell ODE and the state's sums read after the field step
                live_cells = findall(>(0), st.cell.volume)
                @test all(isfinite, st.cell.q[live_cells])
            end
            push!(cells, count(>(0), st.cell.volume))
        end
        @test maximum(cells) == 11 && cells[end] == 10
        @test ig.state.cell.kind[1] == 2
    end
    # a warm MCS allocates nothing
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM())), prob in (
                field_pool(5; T, tspan = (0, 100)),
                field_sums(3; T), field_sums(6; T), field_aux(:in, 5; T, tspan = (0, 100)),
                field_life_problem(; T, tspan = (0, 100)),
                pinning_problem(1.0, 100.0; T),
            )
        ig = init(prob, alg; save_start = false, save_everystep = false)
        foreach(_ -> step!(ig), 1:12)
        @test call_allocated(step!, ig) == 0
    end
end

@testitem "live field sums: an aux field at the end of an MCS" setup = [
    LiveFieldSetup,
] tags = [:potts, :fields, :fields_live] begin
    @testset "$which, n = $n" for which in (:out, :in, :face, :map), n in (1, 10)
        for alg in (SequentialCPM(), CheckerboardCPM())
            sol = solve(field_aux(which, n), alg)
            for (u, t) in zip(sol.u, sol.t)
                # (at the start of a run a map does not evaluate its aux field, and no
                # aux field reads a face value that varies)
                which in (:map, :face) && t == 0 && continue
                @test u.site.K ≈ aux_definition(u, which, t) rtol = 1.0e-12
            end
            # the stale value would mix the last pool but one with the final field
            @test sol[:K][2] != sol[:K][3]
        end
    end
    e(n) = ExplicitEuler(; substeps = n)
    function two(which, solvers)
        model = which in (:through, :chain) ? FieldAuxThree : FieldAuxTwo
        return PottsProblem(model(; name = :aux, which), field_two(), (0, 3); solvers)
    end
    # two solver groups: the group that neither reads `K` nor holds its sums leaves it out,
    # whatever its solver
    whole = solve(two(:beside, [:N => e(20), :M => e(20)]), SequentialCPM())
    for other in (e(5), BackwardEuler())
        prob = two(:beside, [:N => e(20), :M => other])
        a, b = CorePotts._field_phases(prob.f.phases)
        aux(ph) = any(k -> k.key == "aux:K", ph.program.kernels)
        @test (a.live !== nothing, aux(a), b.live !== nothing, aux(b)) ==
            (true, true, false, false)
        s = solve(prob, SequentialCPM())
        @test s[:N][end] == whole[:N][end]
        @test s[:K][end] == whole[:K][end]
        @test s[:K][end] ≈ aux_definition(s.u[end], :beside, 3) rtol = 1.0e-12
    end
    # a group that reads `K`, and a `K` whose sum is of two groups
    @test says(
        () -> two(:read, [:N => e(20), :M => e(5)]), "field `M` reads", "integral(N)",
        "another solver group"
    )
    @test says(
        () -> two(:both, [:N => e(20), :M => e(5)]), "aux field `K` reads",
        "another solver group"
    )
    # a `K` that reads `M` too: refused when `M` steps after `N`, exact when it steps before
    for (which, k) in ((:times, "K"), (:through, "K"), (:chain, "J"))
        for other in (e(5), BackwardEuler())
            @test says(
                () -> two(which, [:N => e(20), :M => other]), "aux field `$k` reads",
                "another solver group"
            )
        end
        @test two(which, [:N => e(20), :M => QuasiSteady()]) isa PottsProblem
    end
    for solvers in ([:N => e(20), :M => QuasiSteady()], [:N => e(20), :M => e(20)])
        s = solve(two(:times, solvers), SequentialCPM())
        for (u, t) in zip(s.u, s.t)
            @test u.site.K ≈ aux_definition(u, :times, t) rtol = 1.0e-12
        end
    end
end

@testitem "live field sums: boundary normals" setup = [LiveFieldSetup] tags = [
    :potts, :fields, :fields_live,
] begin
    using PottsDynamics: boundary_normal
    @potts_model LiveNormal begin
        @kinds medium cell other
        @variables begin
            free(cell)
            n1(site) = 0.0
            n2(site) = 0.0
        end
        @lattice Lattice((20, 20))
        @energy cells => (volume - 25.0)^2
        pde = LivePDE.linear()
        @fields N = pde (
            free => free[owner] * (1 + boundary_normal()[1]^2 + boundary_normal()[2]),
        )
        @equations free ~ 100 - integral(N * (1 + 0.5 * boundary_normal()[1]))
        @after_mcs begin
            n1 ~ boundary_normal()[1]
            n2 ~ boundary_normal()[2]
        end
        @sweep Metropolis(; temperature = 1.0e-9)
    end
    solver = ExplicitEuler(; substeps = 7)
    prob = PottsProblem(
        LiveNormal(; name = :n), field_two(), (0, 2); field_solver = solver
    )
    @test live(prob) !== nothing
    s = solve(prob, SequentialCPM())
    st = s.u[end]
    σ, n1, n2 = st.ownership, st.site.n1, st.site.n2
    @test maximum(abs, n1) > 0.5
    N = ones(20, 20)
    for _ in 1:14
        pool = [
            c == 0 ? 0.0 : 100 - sum((N .* (1 .+ 0.5 .* n1))[σ .== c]) for c in σ
        ]
        N .+= 0.01 / 7 .* pool .* (1 .+ n1 .^ 2 .+ n2)
    end
    @test st.site.N ≈ N rtol = 1.0e-12
    # the fills of the inputs compute the normal of a site once
    code = generated_code(LiveNormal(; name = :n); field_solver = solver)
    fills = filter(s -> occursin(r"__in\[i\] = ", s), string.(code.phases))
    @test sum(s -> count("CorePotts.boundary_normal(", s), unique(fills)) == 1
end

@testitem "live field sums: units" setup = [LiveFieldSetup] tags = [
    :potts, :fields, :fields_live,
] begin
    using DynamicQuantities: @u_str
    # the fields of a PDESystem are plain numbers to the check: `P` in mol needs a scale
    @potts_model LiveUnits begin
        @structural_parameters good = true
        @kinds medium cell
        @parameters begin
            P = 10.0, [unit = u"mol"]
            one_mol = 1.0, [unit = u"mol"]
        end
        @variables free(cell)
        @lattice Lattice((20, 20))
        @energy cells => (volume - 25.0)^2
        @fields N = LivePDE.linear() (free => free[owner])
        @equations free ~ (good ? P / one_mol : P) - integral(N)
        @sweep Metropolis(; temperature = 1.0)
    end
    @test mtkcompile(LiveUnits(; name = :u)) isa CompiledPottsSystem
    bad = LiveUnits(; name = :u, good = false)
    @test says(() -> mtkcompile(bad), "units", "mol", "integral(N")
end

@testitem "live field sums: a batch on the host" setup = [LiveFieldSetup] tags = [
    :potts, :fields, :fields_live,
] begin
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    alg = CheckerboardCPM()
    for T in (Float64, Float32), n in (20, 7)
        prob = field_life_problem(; T, n)
        probs = [remake(prob; replica = r, p = [:P => 20.0r]) for r in 1:4]
        B = host_batch(probs, alg)
        # one launch per kernel for all trajectories, the live sums too
        phases = [ph for e in B.order if e isa Tuple for ph in e]
        caches = filter(ph -> ph isa CorePotts.BatchedFieldCache, phases)
        @test length(caches) == 1 && only(caches).phase.live !== nothing
        CorePotts._batch_solve!(B)
        for (q, b) in zip(probs, B.integs)
            solo = host_solo(q, alg; save_start = false, save_everystep = false)
            foreach(_ -> step!(solo), 1:9)
            @test b.state.ownership == solo.state.ownership
            @test b.state.site.N == solo.state.site.N
            @test b.state.cell.q == solo.state.cell.q
        end
    end
    # two solver groups, one of them live, with trajectories that stop early
    prob = field_aux_groups(; tspan = (0, 9), stops = true)
    probs = [
        remake(prob; replica = r, p = [:P => 5.0r, :stop_at => r in (2, 5) ? r : 100])
            for r in 1:6
    ]
    B = host_batch(probs, alg)
    CorePotts._batch_solve!(B)
    for (r, b) in enumerate(B.integs)
        solo = solve!(host_solo(probs[r], alg))
        @test b.t == solo.t[end] == (r in (2, 5) ? r : 9)
        for k in (:N, :K, :M)
            @test getfield(b.state.site, k) == getfield(solo.u[end].site, k)
        end
    end
    # the aux field of the end of the MCS, in the batched kernels too
    for which in (:out, :in, :face), n in (1, 10)
        prob = field_aux(which, n)
        probs = [remake(prob; replica = r, p = [:P => 5.0r]) for r in 1:3]
        B = host_batch(probs, alg)
        CorePotts._batch_solve!(B)
        for (r, b) in enumerate(B.integs)
            st = b.state
            solo = solve!(host_solo(probs[r], alg)).u[end]
            @test st.site.N == solo.site.N && st.site.K == solo.site.K
            @test st.site.K ≈ aux_definition(st, which, 3; P = 5.0r) rtol = 1.0e-12
        end
    end
end

@testitem "live field sums on the device (Float32)" setup = [LiveFieldSetup] tags = [
    :potts, :device,
] begin
    @testset "live field sums on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            backend, alg, T = PottsDevices.device_backend(), CheckerboardCPM(), Float32
            host(st) = CorePotts.Adapt.adapt(Array, st)
            probs = (
                field_pool(100; T), field_pool(7; T), pinning_problem(5.0, 20.0; T),
                field_aux(:out, 1; T), field_aux(:in, 10; T), field_aux(:face, 10; T),
                field_aux_groups(; T), field_sums(3; T, tspan = (0, 3)),
                field_sums(6; T, tspan = (0, 3)),
            )
            for prob in probs
                cpu, gpu = solve(prob, alg), solve(prob, alg; backend)
                @test gpu.retcode == ReturnCode.Success
                x, y = cpu.u[end], host(gpu.u[end])
                n = haskey(x.site, :G) ? :G : :N
                @test getfield(y.site, n) ≈ getfield(x.site, n) rtol = 1.0e-5
                haskey(x.site, :K) && @test y.site.K ≈ x.site.K rtol = 1.0e-4
            end
            quiet = (; backend, verbose = false, save_everystep = false)
            R = 16
            stopped(r) = r in (5, 8)
            # cells that move, an aux field, and two solver groups with one of them live
            @testset "a batch of $R" for prob in (
                    field_life_problem(; T, volume_term = false, stops = true),
                    field_aux(:in, 10; T, tspan = (0, 9), stops = true),
                    field_aux_groups(; T, tspan = (0, 9), stops = true),
                )
                probs = [
                    remake(
                        prob; replica = UInt32(r),
                        p = [:P => 10.0f0 * r, :stop_at => stopped(r) ? r : 100]
                    ) for r in 1:R
                ]
                batch = solve(
                    EnsembleProblem(prob; prob_func = (q, ctx) -> probs[ctx.sim_id]),
                    alg, EnsembleBatched(); trajectories = R, quiet...
                )
                for (a, q) in zip(batch.u, probs)
                    b = solve(q, alg; quiet...)
                    @test a.retcode == b.retcode && a.t == b.t
                    x, y = host(a.u[end]), host(b.u[end])
                    @test x.ownership == y.ownership
                    for part in (:site, :cell), k in (:N, :K, :M, :q)
                        haskey(getfield(x, part), k) || continue
                        @test isequal(
                            getfield(getfield(x, part), k), getfield(getfield(y, part), k)
                        )
                    end
                end
            end
            # a warm MCS moves nothing to or from the device, and allocates nothing of ours
            bytes(ig) = @allocated step!(ig)
            for prob in (
                    pinning_problem(1.0, 100.0; T), field_sums(3; T), field_sums(6; T),
                    field_aux(:in, 10; T, tspan = (0, 100)),
                )
                ig = init(prob, alg; backend, save_start = false, save_everystep = false)
                foreach(_ -> step!(ig), 1:5)
                counts() = (ig.stats.syncs, ig.stats.transfers, ig.stats.transfer_bytes)
                before = counts()
                foreach(_ -> step!(ig), 1:20)
                @test counts() == before
                bytes(ig)
                @test PottsDevices.launches_only(minimum(_ -> bytes(ig), 1:8))
            end
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
