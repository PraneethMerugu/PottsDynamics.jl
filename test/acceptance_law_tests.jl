# `@sweep Acceptance(expr; temperature)` (#219): the model's own acceptance probability, an
# expression of `ΔH`, `temperature` and parameters.

@testsetup module AcceptanceSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts
using SciMLBase: ReturnCode

# `form`: the law. `:contacts_only` models have no per-cell energy, so a checkerboard run
# does not depend on the order of its work items
@potts_model LawModel begin
    @structural_parameters begin
        form = :metropolis
        volume_term = true
    end
    @kinds medium A
    @parameters begin
        T = 4.0
        δ = 1.5
        q = 0.5
        z = 0.0
        tab[1:2] = [0.25, 0.75]
    end
    @variables m(site) = 0.0
    @lattice Lattice((24, 24); boundary = Periodic(), neighborhood = Moore(1))
    @energy contacts => 2.0 * (kind != neighbor_kind) + 1.0 * (kind == neighbor_kind)
    if volume_term
        @energy cells => (volume - 16)^2
    end
    @drive copy => 0.3 * (new == 0)
    if form === :metropolis
        @sweep Metropolis(; temperature = T)
    elseif form === :offset
        @sweep Metropolis(; temperature = T, offset = 1.5)
    elseif form === :barker
        @sweep Barker(; temperature = T)
    elseif form === :as_metropolis
        @sweep Acceptance(ifelse(ΔH <= 0, 1.0, exp(-ΔH / temperature)); temperature = T)
    elseif form === :as_offset
        @sweep Acceptance(min(1, exp(-(ΔH - δ) / temperature)); temperature = T)
    elseif form === :as_barker
        @sweep Acceptance(1 / (1 + exp(ΔH / temperature)); temperature = T)
    elseif form === :first_order
        @sweep Acceptance(
            ΔH <= δ ? 1.0 : max(0.0, 1 - (ΔH - δ) / T); temperature = T, attempts = 2
        )
    elseif form === :constant
        @sweep Acceptance(q; temperature = T)
    elseif form === :table
        @sweep Acceptance(tab[1] + tab[2] * (ΔH < 0); temperature = T)
    elseif form === :nan
        @sweep Acceptance((exp(z) - 1) / z; temperature = T)      # 0 / 0
    elseif form === :overflow
        @sweep Acceptance(exp(1000 * ΔH^2 + 1000); temperature = T)      # Inf
    elseif form === :minus_overflow
        @sweep Acceptance(-exp(1000 * ΔH^2 + 1000); temperature = T)     # -Inf
    elseif form === :boltzmann
        @sweep Acceptance(exp(-ΔH / temperature); temperature = T)
    elseif form === :boltzmann_nan                  # NaN where `:boltzmann` is Inf
        @sweep Acceptance(
            ifelse(-ΔH / temperature > 710, (exp(z) - 1) / z, exp(-ΔH / temperature));
            temperature = T
        )
    end
end

function law_problem(form; T = Float64, tspan = (0, 8), volume_term = true, kw...)
    σ = zeros(Int32, 24, 24)
    for (k, (i, j)) in enumerate(Iterators.product(0:3, 0:3))
        σ[6i .+ (1:4), 6j .+ (1:4)] .= k
    end
    return PottsProblem(
        LawModel(; name = :l, form, volume_term),
        [ownership => σ, kind => fill(1, 16)], tspan; T, seed = 7, kw...
    )
end
last_sites(prob, alg; kw...) = Array(solve(prob, alg; kw...).u[end].ownership)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Acceptance(expr) with a built-in law's formula runs that law" setup = [
    AcceptanceSetup,
] tags = [:potts, :sweep_spec] begin
    pairs = (:metropolis => :as_metropolis, :offset => :as_offset, :barker => :as_barker)
    for T in (Float64, Float32), (law, own) in pairs
        a, b = law_problem(law; T), law_problem(own; T)
        for alg in (SequentialCPM(), SequentialCPM(; skip_interior = true))
            @test last_sites(a, alg) == last_sites(b, alg)
        end
        # the checkerboard on the order-independent model
        a, b = (law_problem(f; T, volume_term = false) for f in (law, own))
        @test last_sites(a, CheckerboardCPM()) == last_sites(b, CheckerboardCPM())
    end
    # control: another law gives another run
    @test last_sites(law_problem(:metropolis), SequentialCPM()) !=
        last_sites(law_problem(:first_order), SequentialCPM())
    # a probability of 0 accepts nothing, 1 every copy that ΔH reaches, and a constant its
    # share of them
    for alg in (SequentialCPM(), SequentialCPM(; skip_interior = true), CheckerboardCPM())
        n(q) = solve(remake(law_problem(:constant); p = [:q => q]), alg).stats.accepted
        @test n(0.0) == 0
        @test n(-1.0) == 0
        @test 0 < n(0.1) < n(1.0) == n(2.0)
    end
end

@testitem "Acceptance(expr): parameters, fingerprint, @extend and inspection" setup = [
    AcceptanceSetup,
] tags = [:potts, :sweep_spec] begin
    using PottsDynamics.ModelingToolkitBase: getmetadata
    using PottsDynamics.CorePotts.SymbolicIndexingInterface: getp, setp
    prob = law_problem(:constant)
    run(p) = solve(p, SequentialCPM()).stats.accepted
    # `remake` and `setp` reach the law without new code
    p0 = remake(prob; p = [:q => 0.0])
    @test run(prob) > 0 && run(p0) == 0
    @test p0.f.fingerprint == prob.f.fingerprint
    @test typeof(p0) === typeof(prob)
    @test getp(prob, :q)(p0) == 0.0
    for alg in (SequentialCPM(), CheckerboardCPM())
        integ = init(prob, alg)
        step!(integ)
        before = CorePotts.current_state(integ).ownership |> copy
        setp(integ, :q)(integ, 0.0)
        step!(integ)
        @test CorePotts.current_state(integ).ownership == before
        setp(integ, :q)(integ, 1.0)
        step!(integ)
        @test CorePotts.current_state(integ).ownership != before
    end
    # the vector's components are parameters
    @test solve(law_problem(:table), SequentialCPM()).retcode == ReturnCode.Success
    # the law is in the fingerprint
    fps = [law_problem(f).f.fingerprint for f in (:metropolis, :as_metropolis, :constant)]
    @test allunique(fps)
    @test law_problem(:constant).f.fingerprint == prob.f.fingerprint
    # an extension inherits the law, with its keywords, and may replace it
    @potts_model Child begin
        @extend base = LawModel(; form = :first_order)
    end
    @potts_model Other begin
        @extend T = base = LawModel(; form = :first_order)
        @sweep Metropolis(; temperature = T)
    end
    spec(s) = getmetadata(PottsDynamics.inner(s), PottsDynamics.PottsSweepSpec, nothing)
    child, other = Child(; name = :c), Other(; name = :o)
    @test spec(child).law === :acceptance && spec(child).attempts == 2
    @test occursin("ΔH", string(spec(child).acceptance))
    @test spec(other).law === :metropolis && spec(other).acceptance === nothing
    @test occursin("acceptance ", sprint(show, MIME"text/plain"(), spec(child)))
    @test occursin("acceptance = ", sprint(show, spec(child)))
    @test !occursin("acceptance", sprint(show, MIME"text/plain"(), spec(other)))
    @test occursin("ΔH", sprint(show, MIME"text/plain"(), child))
    @test isequal(spec(mtkcompile(child)).acceptance, spec(child).acceptance)
end

@testitem "Acceptance(expr): what it refuses, by name" setup = [AcceptanceSetup] tags = [
    :potts, :sweep_spec,
] begin
    helper = 2.0
    @potts_model Bad begin
        @structural_parameters case = :none
        @kinds medium A
        @parameters begin
            T = 4.0
            J[kind, kind] = 1.0
        end
        @variables begin
            u(site) = 0.0
            s(cell) = 0.0
        end
        @lattice Lattice((8, 8))
        @energy cells => (volume - 9)^2
        if case === :volume
            @sweep Acceptance(exp(-ΔH / volume); temperature = T)
        elseif case === :site
            @sweep Acceptance(u[target] * ΔH; temperature = T)
        elseif case === :cell
            @sweep Acceptance(s[new] * ΔH; temperature = T)
        elseif case === :mcs
            @sweep Acceptance(ΔH / (1 + mcs); temperature = T)
        elseif case === :new
            @sweep Acceptance(ifelse(new == 0, 0.0, 1.0); temperature = T)
        elseif case === :rand
            @sweep Acceptance(rand() * ΔH; temperature = T)
        elseif case === :integral
            @sweep Acceptance(integral(u) * ΔH; temperature = T)
        elseif case === :time
            @sweep Acceptance(ΔH * t; temperature = T)
        elseif case === :closure
            @sweep Acceptance((dH, T) -> 1.0; temperature = T)
        elseif case === :offset
            @sweep Acceptance(ΔH; temperature = T, offset = 1.0)
        elseif case === :keyword
            @sweep Acceptance(ΔH; temperature = T, law = 1)
        elseif case === :two
            @sweep Acceptance(ΔH, 1.0; temperature = T)
        elseif case === :dh_outside
            @sweep Metropolis(; temperature = ΔH)
        elseif case === :table_entry
            @sweep Acceptance(J[kind[new], kind[old]]; temperature = T)
        end
    end
    message(case) = try
        mtkcompile(Bad(; name = :b, case))
        ""
    catch e
        sprint(showerror, e)
    end
    for (case, says) in (
            :volume => "reads `volume`", :site => "reads `u`", :cell => "reads `s`",
            :mcs => "reads `mcs`", :new => "reads `new`", :rand => "reads `rand()`",
            :integral => "reads `integral`", :time => "reads `t`", :closure => "not a",
            :offset => "`ΔH - offset`", :keyword => "unknown keyword(s) `law`",
            :two => "takes one expression", :dh_outside => "ΔH",
            :table_entry => "reads `kind`",
        )
        @test occursin(says, message(case))
    end
    # a parameter with the name of the copy's temperature, not given as the temperature
    @potts_model Hides begin
        @structural_parameters same = true
        @kinds medium A
        @parameters temperature = 2.0
        @lattice Lattice((8, 8))
        @energy cells => (volume - 9)^2
        if same
            @sweep Acceptance(exp(-abs(ΔH) / temperature); temperature = temperature)
        else
            @sweep Acceptance(exp(-abs(ΔH) / temperature); temperature = 2 * temperature)
        end
    end
    @test mtkcompile(Hides(; name = :h)) isa PottsDynamics.CompiledPottsSystem
    @test_throws "declares another `temperature`" mtkcompile(Hides(; name = :h, same = false))
    # the Hastings ratio corrects a Boltzmann law only; another algorithm law replaces the
    # model's, as it always does
    prob = law_problem(:first_order)
    for alg in (SequentialCPM, CheckerboardCPM)
        @test_throws "does not combine with the model's own" init(
            prob, alg(; acceptance = MetropolisHastings())
        )
        @test init(prob, alg(; acceptance = Metropolis())).law isa Metropolis
    end
end

@testitem "Acceptance(expr): a NaN probability fails the run, ±Inf does not" setup = [
    AcceptanceSetup,
] tags = [:potts, :sweep_spec] begin
    says = (:warn, r"the probability of the model's `Acceptance` law was NaN")
    algs = (SequentialCPM(), SequentialCPM(; skip_interior = true), CheckerboardCPM())
    for T in (Float64, Float32), alg in algs
        sol = @test_logs says match_mode = :any solve(law_problem(:nan; T), alg)
        @test sol.retcode == ReturnCode.Unstable
        # Inf accepts every copy, as 1 does, and -Inf none
        law(form) = law_problem(form; T, volume_term = false)
        ones_ = solve(remake(law(:constant); p = [:q => 1.0]), alg)
        inf_ = solve(law(:overflow), alg)
        @test inf_.retcode == ReturnCode.Success
        @test inf_.stats.accepted == ones_.stats.accepted > 0
        @test inf_.u[end].ownership == ones_.u[end].ownership
        none = solve(law(:minus_overflow), alg)
        @test none.retcode == ReturnCode.Success
        @test none.stats.accepted == 0
        # `exp(-ΔH / temperature)` with no `min`: Metropolis, also where it overflows
        cold(form) = remake(law(form); p = [:T => 1.0e-3])
        a, b = solve(cold(:metropolis), alg), solve(cold(:boltzmann), alg)
        @test b.retcode == ReturnCode.Success
        @test b.stats.accepted == a.stats.accepted > 0
        @test b.u[end].ownership == a.u[end].ownership
        # control: the run does reach copies where the formula overflows
        c = @test_logs says match_mode = :any solve(cold(:boltzmann_nan), alg)
        @test c.retcode == ReturnCode.Unstable
    end
end

@testitem "Acceptance(expr): the sweep allocates nothing and is inferred" setup = [
    AcceptanceSetup,
] tags = [:potts, :sweep_spec, :qa] begin
    using JET: @test_opt
    using AllocCheck: check_allocs
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    ours = (CorePotts, PottsDynamics)
    # the default law and the model's own
    for form in (:metropolis, :first_order), T in (Float64, Float32)
        prob = law_problem(form; T, tspan = (0, 1000))
        for alg in (SequentialCPM(), SequentialCPM(; skip_interior = true), CheckerboardCPM())
            integ = init(prob, alg; save_everystep = false)
            step!(integ)
            step!(integ)
            @test_opt target_modules = ours step!(integ)
            call() = (step!(integ); nothing)
            call()
            @test minimum(call_allocated(call) for _ in 1:5) == 0
        end
        s = init(prob, SequentialCPM(); save_everystep = false)
        args = (s.state, s.kf, s.p, s.ctx, s.law, s.key, 0)
        @test isempty(check_allocs(CorePotts.sequential_mcs!, typeof.(args)))
        c = init(prob, CheckerboardCPM(); save_everystep = false)
        a = CorePotts._with_round(c.cache.args, (; c.p, mcs = 0, off = (0, 0), q = 1))
        stay = ((0, 0), CorePotts._stay_args(a)...)
        @test isempty(check_allocs(CorePotts.block_stay!, typeof.(stay)))
    end
    # a built-in law has no probability: a constant, so its branch has no code
    ir = only(code_typed(CorePotts._probability, Tuple{Metropolis{Int}, Any, Float32, Float32}))
    @test last(ir) === Nothing
end

@testitem "Acceptance(expr) on the device, solo and batched" setup = [
    GpuSetup, AcceptanceSetup,
] tags = [:potts, :gpu, :device] begin
    using Logging: NullLogger, with_logger
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    # the order-independent model: the law and its built-in twin run alike on the device
    a, b = (
        law_problem(f; T = Float32, volume_term = false) for f in (:metropolis, :as_metropolis)
    )
    @test last_sites(a, alg; backend) == last_sites(b, alg; backend)
    batch(p) = [
        Array(s.u[end].ownership) for s in solve(
                EnsembleProblem(p; safetycopy = false), alg, EnsembleBatched();
                backend, trajectories = 6
            ).u
    ]
    x = batch(b)
    @test x == batch(a)
    @test allunique(x)
    # each replica reads its own parameters
    p = law_problem(:constant; T = Float32, volume_term = false)
    ens = EnsembleProblem(
        p; safetycopy = false,
        prob_func = (q, ctx) -> remake(q; p = [:q => isodd(ctx.sim_id) ? 0.0f0 : 1.0f0])
    )
    sols = solve(ens, alg, EnsembleBatched(); backend, trajectories = 4)
    @test map(s -> s.stats.accepted > 0, sols.u) == [false, true, false, true]
    # a NaN probability reaches the status word; one that overflows to Inf accepts
    cold(form) = remake(
        law_problem(form; T = Float32, volume_term = false); p = [:T => 1.0e-3]
    )
    for p in (law_problem(:nan; T = Float32), cold(:boltzmann_nan))
        sol = with_logger(NullLogger()) do
            solve(p, alg; backend)
        end
        @test sol.retcode == ReturnCode.Unstable
    end
    a, b = (solve(cold(f), alg; backend) for f in (:metropolis, :boltzmann))
    @test b.retcode == ReturnCode.Success
    @test b.stats.accepted == a.stats.accepted > 0
    @test Array(b.u[end].ownership) == Array(a.u[end].ownership)
end
