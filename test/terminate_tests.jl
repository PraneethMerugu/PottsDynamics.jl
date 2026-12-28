# `@terminate when = cond` (#123, D-387): the run ends at the first checked MCS at whose end
# the condition holds, with that MCS's state and `ReturnCode.Terminated`. The condition is
# a symbolic model-scope expression, evaluated by the generated code. The end is checked
# against the same model run without the rule, whose saved states give the MCS.

@testsetup module TerminateSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, PottsCompileError
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

const NMODEL = Ref(0)
# Cells of kinds `stem` and `prey`; the prey shrink and die (a target volume of 0). `rules`:
# `@terminate` lines and other statements.
function dying_model(rules...)
    m = Module()
    Core.eval(m, :(using PottsDynamics))
    name = Symbol(:Terminate, NMODEL[] += 1)
    return Core.eval(
        m, quote
            @potts_model $name begin
                @kinds medium stem prey
                @parameters begin
                    V₀[kind] = [0.0, 16.0, 0.0]
                    left = 0.0
                end
                @variables total(model) = 100.0
                @lattice Lattice((24, 24); neighborhood = Moore(1))
                @energy cells => (volume - V₀[kind])^2
                @after_mcs total ~ sum(volume for c in cells(prey))
                @observed alive_prey ~ count(true for c in cells(prey))
                $(rules...)
                @sweep Metropolis(; temperature = 10.0)
            end
            $name(; name = :x)
        end
    )
end
function squares()
    σ = zeros(Int32, 24, 24)
    for (c, (i, j)) in enumerate(((2, 2), (10, 2), (2, 10), (10, 10)))
        σ[i:(i + 3), j:(j + 3)] .= c
    end
    return σ
end
function dying_problem(rules...; tspan = (0, 40), seed = 1, kw...)
    op = [ownership => squares(), kind => [:stem, :prey, :prey, :stem]]
    return PottsProblem(dying_model(rules...), op, tspan; seed, kw...)
end
nb(u) = count(c -> Array(u.cell.volume)[c] > 0 && Array(u.cell.kind)[c] == 2, 1:4)
# the first saved MCS ≥ 1 of `sol` at whose state `f` holds and `every` divides the MCS
first_mcs(f, sol; every = 1) =
    sol.t[
    findfirst(i -> sol.t[i] > 0 && sol.t[i] % every == 0 && f(sol.u[i]), eachindex(sol.t)),
]
function refusal(rules...)
    try
        mtkcompile(dying_model(rules...))
    catch e
        while e isa LoadError
            e = e.error
        end
        return e
    end
    return nothing
end
says(e, words...) = all(w -> occursin(w, sprint(showerror, e)), words)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "@terminate: ends at the first MCS that meets the condition (#123)" setup = [
    TerminateSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics.SciMLBase: ReturnCode
    extinct = :(@terminate when = count(true for c in cells(prey)) == 0)
    for alg in (SequentialCPM(), CheckerboardCPM())
        free = solve(dying_problem(), alg; saveat = 1)
        @test free.retcode == ReturnCode.Success && free.t[end] == 40
        n = first_mcs(u -> nb(u) == 0, free)
        @test 1 < n < 40
        prob = dying_problem(extinct)
        sol = solve(prob, alg; saveat = 1)
        @test sol.retcode == ReturnCode.Terminated
        @test sol.t == 0:n                    # the last MCS is saved, once
        @test sol.u[end].ownership == free.u[n + 1].ownership
        @test sol.stats.mcs == n
        # without a `saveat`, `save_end` saves the state of the end
        @test solve(prob, alg; save_everystep = false).t == [0, n]
        # the last MCS counts as an end by the rule, and one MCS less does not reach it
        @test solve(remake(prob; tspan = (0, n)), alg).retcode == ReturnCode.Terminated
        @test solve(remake(prob; tspan = (0, n - 1)), alg).retcode == ReturnCode.Success
        # the integrator interface: `step!` ends, `reinit!` starts again
        integ = init(prob, alg)
        foreach(_ -> step!(integ), 1:n)
        @test integ.t == n && integ.sol.retcode == ReturnCode.Terminated
        @test_throws ArgumentError step!(integ)
        reinit!(integ)
        step!(integ)
        @test integ.t == 1 && integ.sol.retcode == ReturnCode.Default
    end
end

@testitem "@terminate: forms, cadence and what a condition reads (#123)" setup = [
    TerminateSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics.SciMLBase: ReturnCode
    alg = SequentialCPM()
    free = solve(dying_problem(), alg; saveat = 1)
    n = first_mcs(u -> nb(u) == 0, free)
    function ends(rules...; kw...)
        s = solve(dying_problem(rules...; kw...), alg)
        return s.t[end], s.retcode
    end
    T = ReturnCode.Terminated
    # the condition alone, an `@observed` name, a model variable and a parameter
    @test ends(:(@terminate count(true for c in cells(prey)) == 0)) == (n, T)
    @test ends(:(@terminate when = alive_prey <= left)) == (n, T)
    v = first_mcs(u -> u.model.total[1] < 10, free)
    @test ends(:(@terminate when = total < 10)) == (v, T)
    # `mcs` is the number of completed MCS: `sol.t[end]`
    @test ends(:(@terminate when = mcs >= 7)) == (7, T)
    @test ends(:(@terminate when = (mcs >= 7) && (volume[1] > 0))) == (7, T)
    # the cadence: the first multiple of 6 at which the condition holds
    for k in (6, 50)
        got = ends(:(@terminate when = alive_prey == 0, check_every = $k))
        @test got == (k == 50 ? (40, ReturnCode.Success) : (cld(n, k) * k, T))
    end
    # several rules, of one cadence and of two: the first that holds
    @test ends(:(@terminate when = mcs >= 9), :(@terminate when = mcs >= 5)) == (5, T)
    @test ends(
        :(@terminate when = mcs >= 5, check_every = 4), :(@terminate when = mcs >= 9)
    ) == (8, T)
    # `remake` of a parameter that the condition reads
    prob = dying_problem(:(@terminate when = alive_prey <= left))
    m = first_mcs(u -> nb(u) <= 1, free)
    @test solve(remake(prob; p = [:left => 1.0]), alg).t[end] == m
    # a callback's own `terminate!` still ends the run, at its MCS
    cb = DiscreteCallback((u, t, integ) -> t == 2, terminate!)
    @test solve(prob, alg; callback = cb).t[end] == 2
    # the rule is data: symbolic, listed by the model, and in no other model's code
    sys = dying_model(:(@terminate when = alive_prey == 0, check_every = 3))
    r = only(PottsDynamics._p(sys, :terminations))
    @test r.check_every == 3 && !(r.when isa Function)
    @test occursin("terminate", sprint(show, MIME"text/plain"(), sys))
    @test !haskey(dying_problem().u0.model, PottsDynamics.CorePotts.TERMINATE)
end

@testitem "@terminate: `@extend` keeps the base's rule (#123)" setup = [
    TerminateSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics.SciMLBase: ReturnCode
    @potts_model StopBase begin
        @kinds medium stem
        @parameters n_stop = 6.0
        @lattice Lattice((20, 20); neighborhood = Moore(1))
        @energy cells(stem) => (volume - 16.0)^2
        @terminate when = mcs >= n_stop
        @sweep Metropolis(; temperature = 8.0)
    end
    @potts_model StopChild begin
        @kinds medium stem
        @extend n_stop = base = StopBase()
        @terminate when = mcs >= 9
    end
    σ = zeros(Int32, 20, 20)
    σ[5:8, 5:8] .= 1
    prob = PottsProblem(StopChild(; name = :c), [ownership => σ], (0, 20))
    @test length(PottsDynamics._p(StopChild(; name = :c), :terminations)) == 2
    last_t(p) = (s = solve(p, SequentialCPM()); (s.t[end], s.retcode))
    @test last_t(prob) == (6, ReturnCode.Terminated)
    @test last_t(remake(prob; p = [:n_stop => 12.0])) == (9, ReturnCode.Terminated)
end

@testitem "@terminate: refused conditions (#123)" setup = [TerminateSetup] tags = [
    :potts, :symbolic,
] begin
    using PottsDynamics
    for (rule, words) in (
            (:(@terminate when = rand() < 0.1), ("draws a random number", "@after_mcs")),
            (:(@terminate when = lag(total, 2) < 1), ("reads a lag",)),
            (
                :(@terminate when = count(true for n in neighbors(1)) == 0),
                ("neighbors",),
            ),
            (:(@terminate when = volume < 1), ("`volume`",)),
            (:(@terminate when = Pre(total) < 1), ("reads `Pre(…)`",)),
            (:(@terminate when = contact_point(1, 0, 1) < 3), ("contact_point",)),
        )
        e = refusal(rule)
        @test e isa PottsDynamics.PottsCompileError && says(e, words...)
    end
    @test says(refusal(:(@terminate)), "one condition")
    @test says(refusal(:(@terminate mcs > 1, when = mcs > 2)), "one condition")
    @test says(refusal(:(@terminate when = mcs > 1, check_every = 0)), "at least 1")
    @test says(refusal(:(@terminate when = left)), "Boolean")
    @test_throws ArgumentError PottsDynamics.terminate()
    @test PottsDynamics.terminate(true).check_every == 1
end

@testitem "comparisons of an integer with a Float32 use no Float64" setup = [
    TerminateSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using InteractiveUtils: code_llvm
    cmp = PottsDynamics._compare
    ops = (==, !=, <, <=, >, >=)
    llvm(f, T) = sprint(io -> code_llvm(io, f, T; debuginfo = :none))
    for op in ops, F in (Float32, Float16), T in ((Int32, F), (F, Int32))
        @test !occursin("double", llvm(cmp, Tuple{typeof(op), T...}))
    end
    @test occursin("double", llvm(<, Tuple{Int32, Float32}))         # control: Base
    # the same results as Base, exact beyond 2^24 too
    big = 2^24
    ints = Int32[0, 1, -7, big - 1, big, big + 1, big + 3, typemax(Int32), typemin(Int32)]
    floats = [Float32.(ints); 0.5f0; -0.5f0; prevfloat(2.0f0^31); Inf32; -Inf32; NaN32]
    @test all(
        cmp(op, i, x) == op(i, x) && cmp(op, x, i) == op(x, i)
            for op in ops, i in ints, x in floats
    )
    # generated only for a Float32 model, and only for an integer beside a float
    rules = (
        :(@variables tag(cell) = 0.0), :(@after_mcs tag ~ 1.0 * (id < left)),
        :(@terminate when = alive_prey <= left),
    )
    uses(T, rules...) =
        count("_compare", string(PottsDynamics.generated_code(dying_model(rules...); T)))
    @test uses(Float32, rules...) >= 2 && uses(Float64, rules...) == 0
    plain = :(@terminate when = count(kind == 2 for c in cells) == 0)
    @test uses(Float32, plain) == 0
end

@testitem "@terminate: a warm step allocates nothing (#123)" setup = [
    TerminateSetup,
] tags = [:potts, :symbolic] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    using PottsDynamics
    prob = dying_problem(:(@terminate when = alive_prey < 0))
    kw = (; save_start = false, save_end = false, save_everystep = false)
    for alg in (SequentialCPM(), CheckerboardCPM())
        w = init(prob, alg; kw...)
        foreach(_ -> step!(w), 1:4)
        integ = init(prob, alg; kw...)
        @test minimum(call_allocated(step!, integ) for _ in 1:6) == 0
    end
end

@testitem "@terminate on the device: single runs and a batch (#123)" setup = [
    TerminateSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    using PottsDynamics.SciMLBase: ReturnCode
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    # `id < left` beside the count: an integer with a float in an update, too (the scan of
    # the device IR finds a Float64 comparison)
    prob = dying_problem(
        :(@terminate when = alive_prey <= left),
        :(@variables tag(cell) = 0.0),
        :(@after_mcs tag ~ 1.0 * ((id < left) | (surface > left) | (left != kind)));
        T = Float32
    )
    of(q, ctx) = remake(q; seed = ctx.sim_id, p = [:left => Float32(ctx.sim_id % 2)])
    n = 16
    batch = solve(
        EnsembleProblem(prob; prob_func = of), alg, EnsembleBatched(; fallback = false);
        backend, trajectories = n, saveat = 1
    )
    single(i) = solve(
        remake(prob; seed = i, p = [:left => Float32(i % 2)]), alg; backend, saveat = 1
    )
    # A device run need not repeat (the lockless phase, D-370), so each run is checked
    # against its own saved states: it ends at the first of them that holds.
    for (i, s) in [collect(enumerate(batch.u)); [(i, single(i)) for i in 1:4]]
        @test s.retcode == ReturnCode.Terminated
        @test s.t == 0:s.stats.mcs
        @test s.t[end] == first_mcs(u -> nb(u) <= i % 2, s)
    end
    @test length(unique(b.t[end] for b in batch.u)) > 1   # the trajectories ended apart
end
