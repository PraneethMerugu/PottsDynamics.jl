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
    using .ConcurrentBuildsSetup
    using .ConcurrentBuildsSetup: RacedODEs, labels, stiff, code, operator, wrong,
        four_threads, raced_field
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
    # LatticePDE: the operator of an implicit field
    @test wrong(operator, operator(); n...) == 0
    # a wrong write that stayed in a shared expression would show in a later serial build
    @test code(csys) == serial
end
