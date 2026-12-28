# Per-cell conservation of a site quantity while cells move: the recipe of the manual
# (`@before_mcs` reference, `@on_copy` copy, `@after_mcs` rescale) on a site variable and on
# a field, its controls, and the schedules it must not be combined with.

@testsetup module ConservationSetup
using Test
using PottsDynamics, PottsDynamics.Layouts
include(joinpath(@__DIR__, "shared", "field_pde.jl"))
include(joinpath(@__DIR__, "shared", "conservation.jl"))
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "conservation recipe: a site variable" setup = [ConservationSetup] tags = [
    :potts, :conservation,
] begin
    @testset "$(nameof(typeof(alg))), $T" for alg in (SequentialCPM(), CheckerboardCPM()),
            T in (Float64, Float32)

        r = conserve_run(ConservedSite, alg; T)
        @test r.moved > 200 && r.finite
        @test maximum(abs, r.change) <= (T === Float64 ? 1.0e-13 : 2.0e-5)
    end
    # the control: the copies alone change the totals
    @test maximum(abs, conserve_run(CopiedSite, SequentialCPM()).change) > 0.3
end

@testitem "conservation recipe: a field that diffuses inside its cell" setup = [
    ConservationSetup,
] tags = [:potts, :conservation] begin
    solver = ExplicitEuler()
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        r = conserve_run(ConservedField, alg; field_solver = solver)
        @test r.moved > 200 && maximum(abs, r.change) <= 1.0e-13
        # the decay is not undone: every total follows it
        r = conserve_run(
            ConservedField, alg; field_solver = ExplicitEuler(; substeps = 10),
            p = [:k_c => 0.02]
        )
        @test r.change ≈ fill((1 - 0.002)^1000 - 1, 9) rtol = 1.0e-12
    end
    # the control: a permeable membrane exchanges dye with the other cells and the medium
    r = conserve_run(
        ConservedField, SequentialCPM(); field_solver = solver, p = [:P_c => 0.05]
    )
    @test maximum(abs, r.change) > 0.05
end

@testitem "conservation recipe: the schedules it does not hold in" setup = [
    ConservationSetup,
] tags = [:potts, :conservation] begin
    # the reference is taken once per MCS, before the sweep: the rescale undoes every field
    # step between the two (the default order loses none: 1 - (1 - 0.002)^1000 = 86 %)
    solver, p = ExplicitEuler(; substeps = 10), [:k_c => 0.02]
    run(M) = conserve_run(M, SequentialCPM(); field_solver = solver, p).change
    # `fields, sweep`: the whole decay
    @test maximum(abs, run(ConservedFieldFirst)) <= 1.0e-13
    # `repeat(4, …)`: the decay of every pass but the last (10 substeps of 1/40 MCS)
    @test run(ConservedRepeat) ≈ fill((1 - 0.02 / 40)^1000 - 1, 9) rtol = 1.0e-12
end

@testitem "conservation recipe: a division" setup = [ConservationSetup] tags = [
    :potts, :conservation,
] begin
    # every cell divides in MCS 1; both daughters copy `ref`
    @testset "$(nameof(M)), $(nameof(typeof(alg)))" for alg in
            (SequentialCPM(), CheckerboardCPM()),
            (M, factor) in ((ConservedDivision, 1), (ConservedDivisionInside, 2))

        @named m = M()
        op = layout(
            Tiling((8, 8); region = (9:32, 9:32), spacing = 0, kinds = [:cell]), m
        )
        prob = PottsProblem(
            m, [op; :c => conserve_start()], (0, 20); seed = 3, capacity = 64
        )
        sol = solve(prob, alg; saveat = 1)
        @test sol.stats.lifecycle.divisions == 9
        tot = [sum(sol[:c][k][sol.u[k].ownership .!= 0]) for k in eachindex(sol.u)]
        # the default order keeps the total; the lifecycle inside doubles it, once
        @test tot[end] ≈ factor * tot[1] rtol = 1.0e-12
        @test sol.u[end].ownership != sol.u[1].ownership
    end
end

@testitem "conservation: a field on the boundary sites of a cell" setup = [
    ConservationSetup,
] tags = [:potts, :conservation] begin
    on = [
        9 <= i <= 32 && 9 <= j <= 32 && (i % 8 in (0, 1) || j % 8 in (0, 1))
            for i in 1:40, j in 1:40
    ]
    c0 = conserve_start() .* on
    @testset "$(nameof(M)), $(nameof(typeof(solver)))" for M in (RimSite, RimCount),
            solver in (ExplicitEuler(), BackwardEuler())

        @named m = M()
        op = layout(
            Tiling((8, 8); region = (9:32, 9:32), spacing = 0, kinds = [:cell]), m
        )
        prob = PottsProblem(
            m, [op; :c => c0; :onrim => on], (0, 5); seed = 3, field_solver = solver
        )
        sol = solve(prob, SequentialCPM(); save_everystep = false)
        @test sol.u[end].ownership == sol.u[1].ownership
        u = sol[:c][end]
        tol = solver isa ExplicitEuler ? 1.0e-13 : 1.0e-6
        @test maximum(abs, u[.!on]) <= tol
        @test sum(u) ≈ sum(c0) rtol = tol
        @test maximum(abs, u .- c0) > 0.1
    end
end

@testitem "conservation: a biased membrane between kinds in a model" setup = [
    ConservationSetup,
] tags = [:potts, :conservation] begin
    σ = zeros(Int32, 40, 40)
    σ[9:16, 9:16] .= 1
    σ[17:24, 9:16] .= 2
    @named m = BiasedPair()
    op = [ownership => σ, kind => [:A, :B], :c => Float64.(σ .== 1)]
    @testset "$(nameof(typeof(solver)))" for solver in (ExplicitEuler(), BackwardEuler())
        prob = PottsProblem(m, op, (0, 5000); seed = 1, field_solver = solver)
        sol = solve(prob, SequentialCPM(); save_everystep = false)
        @test sol.u[end].ownership == σ
        a, b, out = (sum(sol[:c][end][σ .== i]) for i in (1, 2, 0))
        tol = solver isa ExplicitEuler ? 1.0e-12 : 1.0e-5
        @test abs(out) <= 64tol
        @test a + b ≈ 64 rtol = tol
        # no net flux: b₁₂ c₁ = b₂₁ c₂, with equal volumes
        @test b / a ≈ 2.0 / 0.5 rtol = max(tol, 1.0e-6)
    end
end

@testitem "conservation recipe on a device" setup = [ConservationSetup, GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    backend = PottsDevices.device_backend()
    r = conserve_run(ConservedSite, CheckerboardCPM(); T = Float32, backend)
    @test r.ondevice && r.moved > 200 && maximum(abs, r.change) <= 2.0e-5
    @testset "$(nameof(typeof(solver)))" for solver in (ExplicitEuler(), BackwardEuler())
        r = conserve_run(
            ConservedField, CheckerboardCPM(); T = Float32, backend, field_solver = solver
        )
        tol = solver isa ExplicitEuler ? 5.0e-5 : 1.0e-3
        @test r.ondevice && r.moved > 200 && maximum(abs, r.change) <= tol
    end
end

@testitem "conservation: a batch of biased membranes on a device" setup = [
    ConservationSetup, GpuSetup,
] tags = [:potts, :gpu, :device] begin
    backend = PottsDevices.device_backend()
    σ = zeros(Int32, 40, 40)
    σ[9:16, 9:16] .= 1
    σ[17:24, 9:16] .= 2
    @named m = BiasedPair()
    start(r) = [ownership => σ, kind => [:A, :B], :c => Float32.(r .* (σ .== 1))]
    # (diffusion inside the cells makes the steady state slow: 5000 MCS, as on the host)
    prob = PottsProblem(
        m, start(1), (0, 5000); seed = 1, T = Float32, field_solver = ExplicitEuler()
    )
    kw = (; backend, save_everystep = false)
    integ = init(prob, CheckerboardCPM(); kw...)
    @test integ.state.ownership isa PottsDevices.device_arraytype()
    solve!(integ)
    solo = integ.sol
    # before the steady state, the device equals the host
    short = remake(prob; tspan = (0, 500))
    ud, uh = map((backend, PottsDynamics.KernelAbstractions.CPU())) do b
        sol = solve(short, CheckerboardCPM(); backend = b, save_everystep = false)
        Float64.(Array(sol[:c][end]))
    end
    @test ud ≈ uh rtol = 1.0e-5
    @test sum(ud[σ .== 2]) / sum(ud[σ .== 1]) < 3.9
    # (each replica has its own start, so a mix of replicas shows)
    ens = solve(
        EnsembleProblem(
            prob; prob_func = (q, ctx) -> remake(q; u0 = start(ctx.sim_id))
        ), CheckerboardCPM(), EnsembleBatched(); trajectories = 4, kw...
    )
    cs = Float64.(Array(solo[:c][end]))
    for (r, sol) in enumerate(ens.u)
        c = Float64.(Array(sol[:c][end]))
        a, b = sum(c[σ .== 1]), sum(c[σ .== 2])
        @test Array(sol.u[end].ownership) == σ && all(iszero, c[σ .== 0])
        @test a + b ≈ 64r rtol = 1.0e-4
        @test b / a ≈ 4 rtol = 1.0e-3
        @test c ≈ r .* cs rtol = 1.0e-4
    end
end
