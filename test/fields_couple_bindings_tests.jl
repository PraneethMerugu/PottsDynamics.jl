# Constant bindings and bare-symbol keys of a coupled PDESystem. Uses the definitions of
# couple_testsetup.jl (CpPDE, CpCases, CpHost, cp_msg, cp_run, cp_same, cp_build_err).
#
# A constant binding is refused whether Julia gives it as `false` or as `Num(false)`. In a
# vector that also holds a symbolic binding, `PottsDynamics.kind == :A` (Julia's `false`) is
# promoted to `Num(false)`; at the base 4ca38af7 the `e isa Bool` guard missed it and the
# input was false at every site (0 true sites). Negative control at 4ca38af7: the first
# testset fails, the mixed and the single `Num` bindings build ("built").
#
# A bare-symbol key of an `@fields` binding names an input of the PDESystem first, and its
# value in the constructor only when no input has that name, so `endo => kind == endo` works
# in a model with a kind `endo`. Negative control at 4ca38af7: "`1` is not a dependent
# variable" (the kind number), and a key naming nothing is an `UndefVarError`.
#
# A binding reads an unknown of a component, `comp.x[owner]`, as the cell variable that it
# becomes. The value is held over the MCS: it equals a cell variable that `@before_mcs`
# copies from the unknown, bit for bit. Controls: the two orders of `@schedule` differ.
# Negative control at 4ed6ed499: every component model below is refused ("not a quantity
# of").

@testitem "a constant symbolic binding is a constant (mixed vectors, one binding)" setup = [
    CoupleSetup,
] tags = [
    :potts, :fields_couple_bindings,
] begin
    @testset "a constant symbolic binding is a constant (mixed vectors, one binding)" begin
        host = CpHost(; name = :m)
        vol = PottsDynamics.value_at(PottsDynamics.B.volume, PottsDynamics.B.owner)
        # the mixed vector: Julia promotes the `false` (the real reason of the bug)
        b = [CpPDE.endo => PottsDynamics.kind == :A, CpPDE.vol => vol]
        @test last(eltype(b).parameters) === PottsDynamics.Num
        e = cp_msg(() -> PottsDynamics.couple(host, CpPDE.sys(); inputs = b))
        @test occursin("the input `endo` is bound to the constant `false`", e) &&
            occursin("PottsDynamics.is_kind(model, :A)", e) || (println(e); false)
        # either order, and a `Bool` and a numeric input mixed with a test
        e = cp_msg(
            () -> PottsDynamics.couple(
                host, CpPDE.sys();
                inputs = [CpPDE.vol => vol, CpPDE.endo => PottsDynamics.kind == :A]
            )
        )
        @test occursin("bound to the constant `false`", e) || (println(e); false)
        # one constant binding, given symbolic: the same refusal as the plain one
        for (sym, plain) in (
                (PottsDynamics.Num(false), false), (PottsDynamics.Num(true), true),
            )
            es, ep = (
                cp_msg(
                    () -> PottsDynamics.couple(
                        host, CpCases.first_sys(); inputs = [
                            CpCases.endo =>
                                v,
                        ]
                    )
                ) for v in (sym, plain)
            )
            @test es == ep &&
                occursin("a binding to a constant is the same at every site", es) ||
                (println(es); false)
        end
        # a numeric input bound to a symbolic constant equals the plain constant (bitwise)
        ms = PottsDynamics.couple(
            host, CpPDE.sys();
            inputs = [
                CpPDE.endo => PottsDynamics.kind == 1, CpPDE.vol => PottsDynamics.Num(16.0),
            ]
        )
        mp = PottsDynamics.couple(
            host, CpPDE.sys(); inputs = [
                CpPDE.endo => PottsDynamics.kind == 1, CpPDE.vol => 16.0,
            ]
        )
        rs, rp = cp_run(ms, ExplicitEuler()), cp_run(mp, ExplicitEuler())
        @test cp_same(rs, rp) && maximum(rs.u[end].site.c) > 0.1
        # the route: a test that is not constant still binds (a mixed vector of symbolic
        # tests)
        mr = PottsDynamics.couple(
            host,
            CpPDE.sys();
            inputs = [
                CpPDE.endo => PottsDynamics.kind == PottsDynamics.lookup(host, :A),
                CpPDE.vol => vol,
            ]
        )
        @test count(
            ==(1), PottsDynamics.field_inputs(PottsProblem(mr, cp_op(), (0, 1)))[:kind]
        ) ==
            32
    end
end

@testitem "a bare key names an input first, its value second" setup = [CoupleSetup] tags = [
    :potts, :fields_couple_bindings,
] begin
    @testset "a bare key names an input first, its value second" begin
        function ce_op(k)
            σ = zeros(Int32, 24, 20)
            σ[5:8, 5:8] .= 1
            σ[14:17, 10:13] .= 2
            return [ownership => σ, kind => [k, k]]
        end
        ref = cp_run(CpFields2(; name = :m), ExplicitEuler())
        kn = cp_run(CeKindNamed(; name = :m), ExplicitEuler(); op = ce_op(:endo))
        # bitwise, kind `endo` ≡ kind `A`
        @test cp_same(kn, ref) && maximum(ref.u[end].site.c) > 0.1
        @test count(
            ==(1),
            PottsDynamics.field_inputs(
                PottsProblem(
                    CeKindNamed(; name = :m), ce_op(:endo), (
                        0, 1,
                    )
                )
            )[:kind]
        ) == 32
        # the value of a name that is no input
        @test cp_same(cp_run(CeAlias(; name = :m), ExplicitEuler()), ref)
        # a key that names neither an input nor a value: the refusal names the inputs
        e = cp_build_err(
            quote
                @potts_model CeNeither begin
                    @kinds medium A
                    @lattice Lattice((24, 20); boundary = Closed())
                    @energy cells(A) => (volume - 16.0)^2
                    @fields CpPDE.sys2() (ce_nothing_here => kind == A)
                    @sweep Metropolis(; temperature = 4.0)
                end
                CeNeither(; name = :m)
            end
        )
        @test occursin(
            "`ce_nothing_here` is not a dependent variable of the PDESystem `fields`", e
        ) &&
            occursin("`endo`", e) ||
            (println(e); false)
        # a key whose value is no input (a kind number) keeps the existing refusal
        e = cp_build_err(
            quote
                @potts_model CeKindKey begin
                    @kinds medium A
                    @lattice Lattice((24, 20); boundary = Closed())
                    @energy cells(A) => (volume - 16.0)^2
                    @fields CpPDE.sys2() (A => kind == A)
                    @sweep Metropolis(; temperature = 4.0)
                end
                CeKindKey(; name = :m)
            end
        )
        @test occursin("`1` is not a dependent variable", e) || (println(e); false)
    end
end

@testsetup module CompBindSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))

module CbPDE
    using PottsDynamics: PottsDynamics
    using PottsDynamics.Fields
    @variables c(..) src(..) [input = true]
    function sys(; dims = (20, 16))
        t = PottsDynamics.t
        @variables x y
        @parameters Dc = 0.2 kc = 0.1
        C, S = c(t, x, y), src(t, x, y)
        return PDESystem(
            [Differential(t)(C) ~ Dc * laplacian(C) + S - kc * C], [],
            lattice_domain(t, (x, y), dims), [t, x, y], [C, S], [Dc, kc]; name = :cb
        )
    end
end

module CbComp
    using PottsDynamics.ModelingToolkitBase: System, JumpSystem, MassActionJump,
        @parameters, @variables, ShiftIndex, t_nounits as t, D_nounits as D
    # a receptor that decays, with a quantity given by an algebraic equation
    function ode()
        @variables R(t) = 1.0 total(t)
        ps = @parameters ku = 0.15
        return System([D(R) ~ -ku * R, total ~ 2R], t, [R, total], ps; name = :ode)
    end
    # a value that changes at each tick
    function ticks()
        @variables n(t) = 1.0
        k = ShiftIndex(t, 0)
        return System([n(k) ~ 0.8 * n(k - 1) + 0.1], t; name = :ticks)
    end
    # a number of molecules that decay, one jump each
    function jumps()
        @variables N(t) = 30.0
        ps = @parameters kd = 0.05
        decay = MassActionJump(kd, [N => 1], [N => -1]; scale_rates = false)
        return JumpSystem([decay], t, [N], ps; name = :jumps)
    end
end

# `binding` with the components above it and the statements of `rest` below it
macro comp_model(name, binding, rest...)
    return esc(
        quote
            @potts_model $name begin
                @kinds medium A B
                @lattice Lattice((20, 16); boundary = Closed())
                @components begin
                    hep = CbComp.ode()
                    net = CbComp.ticks()
                end
                @components model pk = CbComp.ode()
                @variables begin
                    mirror(cell) = 1.0
                    q(cell) = 1.0
                end
                $(rest...)
                @fields c = CbPDE.sys() (src => $binding)
                @energy cells(A, B) => (volume - 16.0)^2
                @sweep Metropolis(; temperature = 4.0)
            end
        end
    )
end
# each pair: the unknown read by the binding, and a cell variable copied from it
@comp_model CbDirect hep.R[owner]
@comp_model CbMirror mirror[owner] (@before_mcs mirror ~ hep.R)
@comp_model CbFold sum(hep.R[owner[n]] for n in Moore(1)(site))
@comp_model(
    CbFoldMirror, sum(mirror[owner[n]] for n in Moore(1)(site)), @before_mcs(mirror ~ hep.R)
)
@comp_model CbTicks net.n[owner] * (kind == A)
@comp_model CbTicksMirror mirror[owner] * (kind == A) (@before_mcs mirror ~ net.n)
@comp_model CbJumps gene.N[owner] (@components gene = CbComp.jumps())
@comp_model(
    CbJumpsMirror, mirror[owner], @components(gene = CbComp.jumps()),
    @before_mcs(mirror ~ gene.N)
)
@comp_model CbCells sum(hep.R[k] for k in cells) * (kind == B)
@comp_model(
    CbCellsMirror, sum(mirror[k] for k in cells) * (kind == B), @before_mcs(mirror ~ hep.R)
)
@comp_model CbObserved hep.total[owner]
@comp_model CbObservedMirror mirror[owner] (@before_mcs mirror ~ hep.total)
@comp_model CbDouble 2 * hep.R[owner]
# the same read with the components stepped before the fields, and after them (the sweep is
# after the fields in both, so both fields see the same cells)
@comp_model CbStepped hep.R[owner] (@schedule components, fields, sweep)
@comp_model CbHeld hep.R[owner] (@schedule fields, sweep, components)
# model scope: an unknown of a model component and a parameter have no index
@comp_model CbModel pk.R * (kind == A)
@comp_model CbParam hep.ku * (kind == A)
@comp_model CbConst 0.15 * (kind == A)

function cb_problem(M; T = Float64, tspan = (0, 20), seed = 3)
    σ = zeros(Int32, 20, 16)
    σ[3:6, 3:6] .= 1
    σ[10:13, 5:8] .= 2
    σ[14:17, 5:8] .= 3
    m = M(; name = :m)
    return PottsProblem(
        m, [
            ownership => σ, kind => [:A, :B, :A], :hep₊R => [1.0, 0.5, 2.0],
            :mirror => [1.0, 0.5, 2.0],
        ], tspan; T, seed, field_solver = ExplicitEuler(; substeps = 2)
    )
end
function cb_final(M, alg = SequentialCPM(); kw...)
    u = solve(cb_problem(M; kw...), alg; save_everystep = false).u[end]
    return (; c = Array(u.site.c), ownership = Array(u.ownership))
end

include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "an input reads an unknown of a component: equal to a copied variable" setup = [
    CompBindSetup,
] tags = [
    :potts, :fields_couple_bindings,
] begin
    @testset "$(nameof(A)), $(nameof(typeof(alg))), $T" for (A, B) in (
                (CbDirect, CbMirror), (CbFold, CbFoldMirror), (CbTicks, CbTicksMirror),
                (CbCells, CbCellsMirror), (CbObservedMirror, CbDouble),
                (CbJumps, CbJumpsMirror),
            ),
            (alg, T) in ((SequentialCPM(), Float64), (CheckerboardCPM(), Float32))

        a, b = cb_final(A, alg; T), cb_final(B, alg; T)
        @test a.c == b.c                                          # bitwise
        @test a.ownership == b.ownership
        @test eltype(a.c) === T && maximum(a.c) > 0.1
    end
    # `total ~ 2R` has no stored value: the refusal names the variable that stores it
    @test_throws "cannot index" cb_problem(CbObserved)
    @test_throws "`@before_mcs v ~ comp.y`" cb_problem(CbObserved)
    # the jumps do fire, and each cell has its own number of molecules
    N = solve(cb_problem(CbJumps), SequentialCPM(); save_everystep = false)[:gene₊N][end]
    @test all(n -> 0 <= n < 30 && isinteger(n), N) && !allequal(N)
    # an unknown of a model component and a parameter
    @test maximum(cb_final(CbModel).c) > 0.01
    @test cb_final(CbParam).c == cb_final(CbConst).c
end

@testitem "an input reads an unknown of a component: held over the MCS" setup = [
    CompBindSetup,
] tags = [
    :potts, :fields_couple_bindings,
] begin
    # by default the components step after the fields, so a field step reads the value at
    # the end of the MCS before; `@schedule components, fields, sweep` steps them first
    default, stepped = cb_final(CbDirect), cb_final(CbStepped)
    @test !isapprox(default.c, stepped.c; rtol = 1.0e-2)
    # with the same cells, the stepped source is one ODE step ahead at every MCS (explicit
    # Euler: a factor 1 - ku), and a field that starts at 0 is linear in its source
    held = cb_final(CbHeld)
    @test held.ownership == stepped.ownership
    @test maximum(held.c) > 0.1
    @test stepped.c ≈ (1 - 0.15) * held.c rtol = 1.0e-12
    @test !isapprox(stepped.c, held.c; rtol = 1.0e-2)             # control
end

@testitem "an input reads an unknown of a component: allocations and a batch" setup = [
    CompBindSetup,
] tags = [
    :potts, :fields_couple_bindings, :qa,
] begin
    using AllocCheck: check_allocs
    using PottsDynamics.CorePotts: KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    # the Float64 literals of the generated code (the ODE step has `Float32(1.0)`)
    literals(x::Expr) = reduce(vcat, map(literals, x.args); init = Float64[])
    literals(x::Union{Tuple, AbstractVector, NamedTuple}) =
        reduce(vcat, map(literals, collect(Any, x)); init = Float64[])
    literals(x::QuoteNode) = literals(x.value)
    literals(x) = x isa Float64 ? [x] : Float64[]
    @testset "$(nameof(M))" for (M, copied) in (
            (CbDirect, CbMirror), (CbFold, CbFoldMirror), (CbTicks, CbTicksMirror),
            (CbJumps, CbJumpsMirror),
        )
        # the read of the component adds none in Float32
        code(M) = literals(generated_code(M(; name = :m); T = Float32))
        @test code(M) == code(copied)
        for T in (Float64, Float32), alg in (SequentialCPM(), CheckerboardCPM())
            integ = init(cb_problem(M; T, tspan = (0, 1000)), alg; save_everystep = false)
            foreach(_ -> step!(integ), 1:3)
            @test minimum(call_allocated(step!, integ) for _ in 1:5) == 0
        end
        s = init(cb_problem(M), SequentialCPM(); save_everystep = false)
        args = (s.state, s.kf, s.p, s.ctx, s.law, s.key, 0)
        @test isempty(check_allocs(CorePotts.sequential_mcs!, typeof.(args)))
        # each replica of a batch (`EnsembleBatched`, on the host) is its solo run
        prob = cb_problem(M; T = Float32)
        reps = [
            remake(prob; replica = UInt32(r), p = [:hep₊ku => 0.05f0 * r]) for r in 1:3
        ]
        alg = CheckerboardCPM()
        B = host_batch(reps, alg)
        foreach(_ -> CorePotts._bstep!(B), 1:10)
        for (x, q) in zip(B.integs, reps)
            y = host_solo(q, alg; save_everystep = false)
            foreach(_ -> step!(y), 1:10)
            @test x.state.ownership == y.state.ownership
            @test x.state.site.c == y.state.site.c && any(!iszero, x.state.site.c)
        end
        M === CbTicks || @test B.integs[1].state.site.c != B.integs[3].state.site.c
    end
end
