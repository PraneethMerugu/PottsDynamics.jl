# `@create … at = Weighted(w; within, radius)`: the center of the new cell is a site drawn
# with probability `w / Σ w` (an exponential race, D-345 as amended). The device item is in
# gpu_acceptance_tests.jl; the kernel's own items are in lib/CorePotts/test.

@testitem "Weighted @create: the sites follow the weights (χ²)" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    n = 12_000
    w = cw_weights((8, 8))
    @test maximum(w) / minimum(filter(>(0), w)) > 1000
    @testset "$T" for T in (Float64, Float32)
        prob = cw_problem(CWPoint(; name = :cw), w; T, tspan = (0, n), seed = 7)
        sites, integ = cw_run(prob, SequentialCPM(), n)
        @test all(>(0), sites) && integ.stats.lifecycle.creations == n
        counts = [count(==(i), sites) for i in eachindex(w)]
        @test all(==(0), counts[vec(w) .== 0])
        # Pearson's statistic, the sites with fewer than 5 expected draws in one class
        e = n .* vec(w) ./ sum(w)
        few = 0 .< e .< 5
        big = e .>= 5
        @test sum(e[few]) >= 5
        obs = [counts[big]; sum(counts[few])]
        ex = [e[big]; sum(e[few])]
        x2 = sum((obs .- ex) .^ 2 ./ ex)
        # the 99.9 % quantile of χ² (Wilson and Hilferty)
        df = length(ex) - 1
        q = df * (1 - 2 / (9df) + 3.0902 * sqrt(2 / (9df)))^3
        @info "Weighted @create: χ²" T x2 df q
        @test x2 < q
        # negative control: the same draws against uniform weights
        u = fill(n / count(>(0), w), count(>(0), w))
        @test sum((counts[vec(w) .> 0] .- u) .^ 2 ./ u) > 10q
    end
end

@testitem "Weighted @create: the oracle, site for site, over 1000 MCS" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    w = cw_weights((8, 8))
    @testset "$T, $(nameof(typeof(alg)))" for T in (Float64, Float32),
            alg in (SequentialCPM(), CW_CB)

        prob = cw_problem(CWPoint(; name = :cw), w; T, tspan = (0, 1000), seed = 3)
        sites, integ = cw_run(prob, alg, 1000)
        @test sites == [cw_oracle(T.(w), integ.key, m, 1) for m in 0:999]
        @test length(unique(sites)) > 20
    end
end

@testitem "Weighted @create: one sequence for every solver, batch and lane count" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    using SciMLBase: ReturnCode
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    n = 40
    @testset "$T" for T in (Float64, Float32)
        prob = cw_problem(
            CWLog(; name = :cw), cw_weights((12, 10)); T, tspan = (0, n + 2),
            capacity = n + 4
        )
        probs = cw_replicas(prob)
        solo(q, alg) = solve(q, alg; save_everystep = false).u[end]
        seqs = [cw_sites(solo(q, SequentialCPM()), n) for q in probs]
        @test all(r -> all(r in (3, 6) ? ==(0) : >(0), seqs[r]), 1:6)
        @test allunique(seqs[1:5])
        for (r, (q, s)) in enumerate(zip(probs, seqs))
            u = solo(q, CW_CB)
            @test cw_sites(u, n) == s
            r in (3, 6) || @test u.cell.born[1:n] == 0:(n - 1)
        end
        B = host_batch(probs, CW_CB)
        CorePotts._batch_solve!(B)
        for (r, (b, q, s)) in enumerate(zip(B.integs, probs, seqs))
            @test cw_sites(b.state, n) == s
            x = host_solo(q, CW_CB; CW_KW...)
            solve!(x)
            @test b.retcode == x.retcode
            @test (b.retcode == ReturnCode.Failure) == (r == 6)
            @test b.state.ownership == x.state.ownership
            @test b.state.cell.born == x.state.cell.born
            # a batch reads the status word at its end, a solo run on the CPU after each MCS
            r == 6 || @test cw_stats(b) == cw_stats(x)
        end
        # the lanes of the race
        for L in (1, 7, 64, 1024)
            u = Base.ScopedValues.with(() -> solo(prob, CW_CB), CorePotts._LCC_LANES => L)
            @test cw_sites(u, n) == cw_sites(solo(prob, SequentialCPM()), n)
        end
    end
end

@testitem "Weighted @create: equal keys go to the lowest site" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    # the quotient `E / w` of the smallest positive weight overflows, so the key of each of
    # these sites is the largest finite number: every one of them ties, in one lane and
    # across lanes
    ties = [19, 20, 23, 41, 60]
    # a CPU run has Float64 keys; the race by itself has Float32 keys, as on a device
    small(T) = (w = zeros(T, 8, 8); w[ties] .= nextfloat(zero(T)); w)
    sys = CWPoint(; name = :cw)
    for L in (1, 7, 64)
        for alg in (SequentialCPM(), CW_CB)
            run(w) = Base.ScopedValues.with(
                () -> first(cw_run(cw_problem(sys, w), alg, 10)), CorePotts._LCC_LANES => L
            )
            @test all(==(19), run(small(Float64)))
            # an ordinary weight wins against all of them
            w = small(Float64)
            w[50] = 1
            @test all(==(50), run(w))
        end
        for T in (Float64, Float32)
            integ = init(cw_problem(sys, small(T); T), SequentialCPM(); CW_KW...)
            @test all(m -> cw_race(integ, m; T, L) == 19, 0:9)
        end
    end
end

@testitem "Weighted @create: the race with Float32 keys, as on a device" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    w = cw_weights((8, 8))
    prob = cw_problem(CWPoint(; name = :cw), w; T = Float32, seed = 3)
    integ = init(prob, SequentialCPM(); CW_KW...)
    want = [cw_oracle(Float32.(w), integ.key, m, 1) for m in 0:999]
    for L in (1, 7, 64)
        @test [cw_race(integ, m; L) for m in 0:999] == want
    end
    # the region, by geometry
    w = cw_weights((20, 16))
    @testset "$name" for (name, kw) in CW_DISCS
        integ = init(
            cw_problem(CWDisc(; name = :cw, kw...), w; T = Float32, capacity = 8),
            SequentialCPM(); CW_KW...
        )
        region = cw_ball(
            integ.ctx.lattice, something(get(kw, :spacing, nothing), (1.0, 1.0)),
            get(kw, :center, (3.0, 8.0)), 4.0
        )
        for m in 0:199
            @test cw_race(integ, m; L = 7) ==
                cw_oracle(Float32.(w) .* region, integ.key, m, 1)
            @test cw_race(integ, m; j = 2, L = 7) ==
                (isodd(m) ? cw_oracle(Float32.(w), integ.key, m, 2) : 0)
        end
    end
end

@testitem "Weighted @create: the region and the ball (hex, spacing, edges)" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    w = cw_weights((20, 16))
    @testset "$name, $T" for (name, kw) in CW_DISCS, T in (Float64, Float32)
        prob = cw_problem(CWDisc(; name = :cw, kw...), w; T, capacity = 8)
        integ = init(prob, SequentialCPM(); CW_KW...)
        lat = integ.ctx.lattice
        h = something(get(kw, :spacing, nothing), (1.0, 1.0))
        c = get(kw, :center, (3.0, 8.0))
        region = cw_ball(lat, h, c, 4.0)
        @test 10 < count(region) < 100
        for m in 0:39
            step!(integ)
            σ = integ.state.ownership
            want = zeros(Int32, size(σ))
            # the first rule: a disc about a site of the region
            i = cw_oracle(T.(w) .* region, integ.key, m, 1)
            x = CorePotts.embed(lat, Float64.(CorePotts.coordinates(lat, i))) .* h
            disc = cw_ball(lat, h, x, 2.0)
            kinds = integ.state.cell.kind
            # the second rule: one site of the whole lattice, not one of the new disc
            k = isodd(m) ? cw_oracle(T.(w), integ.key, m, 2) : 0
            @test all(s -> s != 0 && kinds[s] == 1, σ[disc])
            k == 0 || disc[k] || @test kinds[σ[k]] == 2
            @test count(!=(0), σ) == count(disc) + (k != 0 && !disc[k])
        end
        s = integ.stats.lifecycle
        @test s.creations + s.create_empty == 60 && s.create_deferred == 0
    end
end

@testitem "Weighted @create: no weight, a bad weight, one site" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    using SciMLBase: ReturnCode
    @testset "$T, $(nameof(typeof(alg)))" for T in (Float64, Float32),
            alg in (SequentialCPM(), CW_CB)

        sys = CWPoint(; name = :cw)
        # every weight 0: no cell, and the run goes on
        sites, integ = cw_run(cw_problem(sys, zeros(8, 8); T), alg, 5)
        s = integ.stats.lifecycle
        @test all(==(0), sites) && integ.retcode == ReturnCode.Default
        @test (s.creations, s.create_empty, s.create_deferred) == (0, 5, 0)
        # one site: always that one; the smallest and the largest weights too
        for v in (1.0, floatmin(T), floatmax(T))
            w = zeros(8, 8)
            w[6, 3] = v
            sites, _ = cw_run(cw_problem(sys, w; T), alg, 5)
            @test all(==(22), sites)
        end
        # no free cell number: the creation waits
        prob = cw_problem(CWLog(; name = :cw), ones(12, 10); T, capacity = 3)
        sol = solve(prob, alg; save_everystep = false)
        s = sol.stats.lifecycle
        @test (s.creations, s.create_deferred) == (3, 37)
        # a weight that is negative or not finite: never drawn, and the run fails
        for bad in (-1.0, NaN, Inf, -Inf)
            w = ones(8, 8)
            w[1, 1] = bad
            prob = cw_problem(sys, w; T)
            sol = @test_logs (:warn, r"weight of a site .* negative or not finite") solve(
                prob, alg; save_everystep = false
            )
            @test sol.retcode == ReturnCode.Failure && sol.t[end] == 1
            u = sol.u[end]
            @test u.model[CorePotts.MODEL_STATUS][1] == CorePotts.STATUS_CREATE_WEIGHT
            @test cw_site(u) > 1
        end
    end
end

@testitem "Weighted @create: invalid rules" setup = [
    CreateWeightedSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    create = PottsDynamics.create
    ball = PottsDynamics._create_sphere((4.0, 4.0), 1.0)
    # the rule without the macro
    r = create(1; when = true, at = Weighted(1.0; within = ball, radius = 2.0))
    @test (r.weight, r.reach, r.radius, length(r.center)) == (1.0, 1.0, 2.0, 2)
    r = create(1; when = true, at = Weighted(1.0))
    @test r.reach === nothing && iszero(r.radius) && isempty(r.center)
    says(f, words...) = try
        f()
        false
    catch e
        msg = sprint(showerror, e)
        all(x -> occursin(x, msg), words) || (println(msg); false)
    end
    @test says(() -> create(1; when = true, at = Weighted(-1.0)), "at least 0")
    @test says(() -> create(1; when = true, at = Weighted(NaN)), "finite")
    @test says(() -> create(1; when = true, at = Weighted("a")), "expression of a site")
    @test says(() -> create(1; when = true, at = Weighted(1.0; within = 3.0)), "`within`")
    @test says(() -> create(1; when = true, at = Weighted(1.0; radius = "a")), "`radius`")
    @test says(
        () -> create(1; when = true, at = ball, radius = 2.0), "keyword of `Weighted`"
    )
    @test says(() -> Weighted(Moore(1)), "weight of an offset")
    # constant radii, and a weight that is not one value per site
    at(; kw...) = create(1; when = true, at = Weighted(1.0; kw...))
    for r in (-1.0, NaN, Inf)
        @test says(() -> at(; radius = r), "`radius`", "finite and at least 0")
    end
    for r in (-1.0, NaN)
        within = PottsDynamics._create_sphere((4.0, 4.0), r)
        @test says(() -> at(; within), "`within = Sphere(center, r)` is at least 0")
    end
    @test isinf(at(; within = PottsDynamics._create_sphere((4.0, 4.0), Inf)).reach)
    # a model with the site set `at` (an expression), compiled
    function model(at; when = true)
        ex = quote
            @potts_model CWBad begin
                @kinds medium A
                @parameters r0 = 2.0
                @variables begin
                    w(site) = 1.0
                    x(cell) = 1.0
                end
                @lattice Lattice((8, 8))
                @neighborhoods nb = Moore(1)
                @energy cells => (volume - 4.0)^2
                @create A when = $when, at = $at
                @sweep Metropolis(; temperature = 1.0)
            end
        end
        Core.eval(@__MODULE__, ex)
        bad = Base.invokelatest(getglobal, @__MODULE__, :CWBad)
        return Base.invokelatest(() -> mtkcompile(bad(; name = :e)))
    end
    @test model(:(Weighted(w; within = Sphere((4.0, 4.0), r0), radius = r0))) isa
        CompiledPottsSystem
    # a fold over the neighbors of the site, a cell variable at its owner, a kind
    @test model(:(Weighted(count(kind[n] == A for n in nb(site)) + x[owner]))) isa
        CompiledPottsSystem
    @test model(:(Weighted(kind == medium))) isa CompiledPottsSystem
    @test says(() -> model(:(Weighted(w * rand()))), "draws a random number")
    @test says(() -> model(:(Weighted(position))), "expression of a site", "`position[1]`")
    @test model(:(Weighted(position[1]))) isa CompiledPottsSystem
    @test says(() -> model(:(Weighted(volume))), "`volume`", "the weight of @create")
    @test says(() -> model(:(Weighted(w; radius = volume))), "the ball of @create")
    @test says(() -> model(:(Weighted(w; radius = w))), "site variable `w` needs a site")
    @test says(
        () -> model(:(Weighted(w; within = Sphere((4.0, 4.0, 4.0), 2.0)))),
        "the lattice has 2 axes"
    )
    @test says(() -> model(:(Weighted(w, 2.0))), "`within`", "`radius`")
    @test says(() -> model(:(Weighted(w; reach = 2.0))), "`within`", "`radius`")
    @test says(
        () -> model(
            :(Weighted(sum(common_surface_area(owner, n) for n in neighbors(owner))))
        ), "contact table"
    )
    # the printed rule
    text = sprint(show, MIME"text/plain"(), CWLog(; name = :cw))
    @test occursin("at Weighted(", text) && occursin("within = Sphere((", text)
end

@testitem "Weighted @create: warm MCSs allocate nothing; Float32 code" setup = [
    CreateWeightedSetup,
] tags = [:potts, :qa] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    using PottsDynamics, JET, AllocCheck
    using PottsDynamics: CorePotts
    literals(x) = x isa Float64 ? 1 : x isa Expr ? sum(literals, x.args; init = 0) : 0
    @testset "$(nameof(typeof(alg))) ($T)" for alg in (
                SequentialCPM(; proposal = Moore(1)), CW_CB,
            ),
            T in (Float64, Float32)

        # creations in MCS 0 to 5, then none
        sys = CWLog(; name = :cw, n = 6)
        prob = cw_problem(sys, cw_weights((12, 10)); T, capacity = 12)
        w = init(prob, alg; CW_KW...)
        foreach(_ -> step!(w), 1:10)
        integ = init(prob, alg; CW_KW...)
        bytes = zeros(Int, 10)
        for k in 1:10
            bytes[k] = call_allocated(step!, integ)
        end
        @test integ.stats.lifecycle.creations == 6
        @info "Weighted @create: bytes of the warm MCSs" alg T bytes
        # the creating MCSs, then the quiet ones
        if Base.JLOptions().check_bounds != 1
            @test bytes[1:6] == zeros(Int, 6)
            @test bytes[7:10] == zeros(Int, 4)
        end
        @test_opt target_modules = (CorePotts, PottsDynamics) step!(integ)
        # the race and the stages by themselves
        D = integ.lcache.device
        a = CorePotts._with_round(D.args, CorePotts._lc_round(D.rec.rt, integ.p, 1, 1))
        race = a.cr.race
        @test isempty(check_allocs(CorePotts._lcc_race_lane!, typeof.((race, a, 1))))
        for op in (CorePotts._LccTrigger(), CorePotts._LccApply())
            @test isempty(check_allocs(CorePotts._lcc_item!, typeof.((op, a))))
        end
        T === Float32 || continue
        @test eltype(integ.state.site.w) === Float32
        code = PottsDynamics.generated_code(sys; T).phases
        @test count(ex -> occursin("i, j", string(ex.args[1])), code) == 1
        @test sum(literals, code) == 0
    end
end
