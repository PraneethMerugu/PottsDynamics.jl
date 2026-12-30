# Builds on several threads (#419). `Symbolics.derivative` writes into the argument vector
# of a product, which every equal expression of the session shares, so a build could read
# another task's intermediate product: the code was wrong, with no error. LatticePDE and
# PottsDynamics now do their symbolic work under one lock (`LatticePDE.symbolic_build`).

@testsetup module ConcurrentBuildsSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, LatticePDE, Rosenbrock23
using PottsDynamics.LatticePDE: LatticeDiscretization, Grid, laplacian
using PottsDynamics.LatticeFields: Problems
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, @parameters
using PottsDynamics.Symbolics: Symbolics, @variables

# two cell ODEs, whose Jacobian lost its diagonal entry
@potts_model RacedODEs begin
    @kinds medium A
    @parameters g = 0.3
    @variables begin
        X(cell) = 1.0
        Y(cell) = 0.0
        u(cell) = 2.0
    end
    @equations begin
        D(X) ~ g * u - 0.1X
        D(Y) ~ X - 0.1Y
    end
    @lattice Lattice((12, 12))
    @energy cells => (volume - 9.0)^2
    @sweep Metropolis(; temperature = 1.0)
end
function labels()
    σ = zeros(Int32, 12, 12)
    σ[2:4, 2:4] .= 1
    σ[7:9, 7:9] .= 2
    return [ownership => σ]
end
stiff() = Rosenbrock23(; reltol = 1.0e-6)
code(sys) = PottsDynamics._code_hash(
    generated_code(sys; ode_solver = stiff()).phases
)

# a nonlinear reaction, whose implicit operator is a symbolic derivative
function raced_field()
    t, D = ModelingToolkitBase.t_nounits, ModelingToolkitBase.D_nounits
    x, y = @variables x y
    Dc, k = @parameters Dc = 0.3 k = 2.0
    c = only(@variables c(..))
    ce = c(t, x, y)
    return LatticePDE.pdesystem(
        [D(ce) ~ Dc * laplacian(ce) - k * x * ce * (1 + ce)],
        [c(0, x, y) ~ 0.5]; name = :raced,
        domain = LatticePDE.lattice_domain(t, [x, y], (8, 8))
    )
end
disc() = LatticeDiscretization(Grid((8, 8)))
function operator(sys = raced_field())
    spec = LatticePDE.lower_group(sys, disc())
    op = Problems.operator_spec(spec)
    return string(op.jac), [string(r.jloc) for r in op.rows]
end

"""How many of `rounds` builds in each of `tasks` tasks differ from `expected`."""
function wrong(build::F, expected; tasks, rounds) where {F}
    work = [Threads.@spawn(count(_ -> build() != expected, 1:rounds)) for _ in 1:tasks]
    return sum(fetch, work)
end

four_threads() = Threads.nthreads() >= 4 ||
    error("This testitem requires at least 4 Julia threads \
        (got $(Threads.nthreads())); run GROUP=Multithreaded with `julia -t 4`")
end

@testitem "concurrent builds generate the code of a serial build" setup = [
    ConcurrentBuildsSetup,
] tags = [:multithreaded] begin
    using PottsDynamics, Test
    using .ConcurrentBuildsSetup: RacedODEs, labels, stiff, code, operator, wrong,
        four_threads
    four_threads()
    n = (; tasks = 4, rounds = 40)
    csys = mtkcompile(RacedODEs(; name = :raced))
    serial = code(csys)
    # control: a serial build has one code
    @test all(==(serial), [code(csys) for _ in 1:10])
    # one compiled system
    @test wrong(() -> code(csys), serial; n...) == 0
    # a new system in each task
    @test wrong(() -> code(RacedODEs(; name = :raced)), serial; n...) == 0
    # problems, and `remake` with a new solver
    prob = PottsProblem(csys, labels(), (0, 2))
    print_of(p) = p.f.fingerprint
    built = print_of(PottsProblem(csys, labels(), (0, 2); ode_solver = stiff()))
    @test print_of(remake(prob; ode_solver = stiff())) == built != print_of(prob)
    @test wrong(
        () -> print_of(PottsProblem(csys, labels(), (0, 2); ode_solver = stiff())), built;
        n...
    ) == 0
    @test wrong(() -> print_of(remake(prob; ode_solver = stiff())), built; n...) == 0
    # LatticePDE: the operator of an implicit field (a fast build that is seldom wrong)
    @test wrong(operator, operator(); tasks = 4, rounds = 400) == 0
    # a wrong write that stayed in a shared expression would show in a later serial build
    @test code(csys) == serial
end

@testsetup module SymbolicLockSetup
using PottsDynamics, Test
using PottsDynamics: LatticePDE

@potts_model LockedValues begin
    @kinds medium A
    @parameters begin
        r₁ = 2.0
        r₂ = 2r₁                       # computed: one compiled derivation
    end
    @variables begin
        w(cell) = r₂ * rand()         # drawn: one compiled host function
        v(cell) = 1.0
    end
    @equations D(v) ~ r₂ - r₁ * v
    @lattice Lattice((12, 12))
    @energy cells => (volume - 9.0)^2
    @sweep Metropolis(; temperature = 1.0)
end

# a field, cell ODEs and `@initialization_equations`
Fielded() = PottsDynamics._PrecompileModel(; name = :fielded)
function fielded_op()
    σ = zeros(Int32, 16, 16)
    σ[4:8, 4:8] .= 1
    return [ownership => σ, kind => [:cell]]
end

"""
Whether `f()` on another task waits while this task holds the lock of symbolic work. `f`
runs once before (compiled), and the wait is judged against 20 times its next run.
"""
function waits(f::F) where {F}
    f()
    grace = max(0.3, 20 * @elapsed(f()))
    task, waited = lock(LatticePDE.SYMBOLIC_LOCK) do
        task = Threads.@spawn f()
        task, timedwait(() -> istaskdone(task), grace; pollint = 0.01) === :timed_out
    end
    wait(task)
    return waited
end
"""Whether `f()` on another task ends while this task holds that lock."""
function ends(f::F) where {F}
    f()
    task, ended = lock(LatticePDE.SYMBOLIC_LOCK) do
        task = Threads.@spawn f()
        task, timedwait(() -> istaskdone(task), 60.0; pollint = 0.01) === :ok
    end
    wait(task)
    return ended
end
end

@testitem "the lock of symbolic work: who takes it" setup = [
    ConcurrentBuildsSetup, SymbolicLockSetup,
] tags = [:multithreaded] begin
    using PottsDynamics, Test
    using .ConcurrentBuildsSetup: RacedODEs, labels, stiff, raced_field, disc, four_threads
    using .SymbolicLockSetup: LockedValues, Fielded, fielded_op, waits, ends
    using PottsDynamics: LatticePDE, observe, B
    using PottsDynamics.LatticePDE: symbolic_discretize, lower_group, resolve_bound,
        derivation, stability_bound, parse_bcs
    using PottsDynamics.LatticeFields: Problems
    using PottsDynamics.SciMLBase: EnsembleProblem, EnsembleThreads
    four_threads()
    op = labels()
    model = RacedODEs(; name = :raced)
    csys = mtkcompile(model)
    prob = PottsProblem(csys, op, (0, 2))
    fielded = PottsProblem(mtkcompile(Fielded()), fielded_op(), (0, 2); capacity = 8)
    n = Ref(0)
    @testset "builds wait: $name" for (name, f) in [
            "mtkcompile" => () -> mtkcompile(model),
            "generated_code" => () -> generated_code(csys),
            "PottsProblem" => () -> PottsProblem(csys, op, (0, 2)),
            "remake(ode_solver)" => () -> remake(prob; ode_solver = stiff()),
            "remake(track)" => () -> remake(prob; track = (:energy_change,)),
            "remake(field_solver)" =>
                () -> remake(fielded; field_solver = BackwardEuler()),
            # MTK compiles an initialization problem per state
            "remake(u0) with initialization equations" =>
                () -> remake(fielded; u0 = fielded_op()),
            # an expression that was not read before
            "observe" => () -> observe(prob, B.volume + (n[] += 1)),
        ]
        @test waits(f)
    end
    pde = raced_field()
    cf = symbolic_discretize(pde, disc())
    deferred = lower_group(pde, disc(); bound = false)
    @testset "LatticePDE's builds wait: $name" for (name, f) in [
            "discretize" => () -> LatticePDE.discretize(pde, disc()),
            "symbolic_discretize" => () -> symbolic_discretize(pde, disc()),
            "lower_group" => () -> lower_group(pde, disc()),
            "resolve_bound" => () -> resolve_bound(deferred),
            "stability_bound" => () -> stability_bound(cf, pde),
            "build_operator" => function ()
                d = deferred.operator
                fresh = LatticePDE.DeferredOperator(d.cf, d.sys, d.disc)
                return Problems.build_operator(fresh, deferred)
            end,
            "derivation" => () -> derivation([:a], [:b => 2.0]),
            "parse_bcs" => () -> parse_bcs([], Dict(), [], []),
        ]
        @test waits(f)
    end
    values = PottsProblem(mtkcompile(LockedValues(; name = :values)), op, (0, 2))
    integ = init(values, SequentialCPM(); save_everystep = false)
    built = Problems.build_operator(deferred.operator, deferred)
    @testset "no build, no wait: $name" for (name, f) in [
            "remake(p), computed parameters" => () -> remake(values; p = [:r₁ => 3.0]),
            "remake(seed), drawn defaults" => () -> remake(values; seed = 4),
            "remake(u0 = operating point)" => () -> remake(values; u0 = op),
            "remake(u0 = state)" => () -> remake(values; u0 = values.u0),
            "remake(tspan)" => () -> remake(values; tspan = (0, 3)),
            "remake(p) with fields" => () -> remake(fielded; p = [:T => 12.0]),
            "observe, built before" => () -> observe(prob, B.volume + 0.5),
            "step!" => () -> step!(integ),
            "solve" => () -> solve(values, SequentialCPM()),
            "solve with fields" => () -> solve(fielded, SequentialCPM()),
            "ensemble of values" => () -> solve(
                EnsembleProblem(
                    values; prob_func = (p, ctx) -> remake(p; p = [:r₁ => 1.0 + ctx.sim_id])
                ), SequentialCPM(), EnsembleThreads(); trajectories = 8
            ),
            "an operator built before" =>
                () -> Problems.build_operator(deferred.operator, deferred) === built ||
                error("the operator was built again"),
        ]
        @test ends(f)
    end
end

# Trajectories that build whole problems, and solve an implicit field, end and give the
# fields of a serial run. The item does not test the order of the locks: it also passes with
# the opposite order, since each of its cache builds already holds the lock of symbolic
# work.
@testitem "ensembles whose prob_func builds problems end" setup = [
    ConcurrentBuildsSetup, SymbolicLockSetup,
] tags = [:multithreaded] begin
    using PottsDynamics, Test
    using .ConcurrentBuildsSetup: four_threads
    using .SymbolicLockSetup: Fielded, fielded_op
    using PottsDynamics.SciMLBase: EnsembleProblem, EnsembleThreads
    four_threads()
    kw = (; field_solver = BackwardEuler(), capacity = 8)
    csys = mtkcompile(Fielded())
    build(sys, i) = PottsProblem(sys, fielded_op(), (0, 2); seed = i, kw...)
    # compiled systems and new ones in turn, each trajectory with its own operator
    pick(i) = isodd(i) ? csys : Fielded()
    ens = EnsembleProblem(
        build(csys, 1); prob_func = (p, ctx) -> build(pick(ctx.sim_id), ctx.sim_id)
    )
    task = Threads.@spawn solve(
        ens, SequentialCPM(), EnsembleThreads(); trajectories = 12
    )
    @test timedwait(() -> istaskdone(task), 300.0) === :ok
    if istaskdone(task)
        sols = fetch(task).u
        fields(sol) = Array(sol.u[end].site.c)
        for i in (2, 5, 12)
            @test fields(sols[i]) == fields(solve(build(csys, i), SequentialCPM()))
        end
    end
end
