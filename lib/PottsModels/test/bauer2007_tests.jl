# `Bauer2007` (Bauer, Jackson & Jiang 2007, Biophys. J. 92:3105): parameters, start, energy,
# drive, field, cell rules and observables, each against an oracle in Base Julia
# (shared/bauer2007.jl) or a value typed from the paper.

@testsetup module BauerSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "bauer2007.jl"))
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Bauer2007: Table 1 in lattice units" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = Bauer2007(; name = :b)
    @test PottsDynamics.lattice(sys).dims == bauer2007_dims() == (300, 192)
    @test bauer2007_dims(; buds = 5) == (300, 576)
    @test_throws ArgumentError Bauer2007(; name = :b, proliferation = :none)
    prob = PottsProblem(sys, bauer2007_state(), (0, 1); field_solver = BackwardEuler())
    g(s) = getp(prob, s)(prob)
    px = 0.5538                                    # μm per site
    @test 299px ≈ 165.6 atol = 0.05               # "∼165 μm" (p. 3109)
    @test g(:D_V) ≈ 3.6e-4 * 1.0e8 / px^2 rtol = 1.0e-4
    @test (g(:λ_V), g(:S), g(:v_a), g(:v_p)) == (0.6498, 0.035, 1.0e-4, 5.0e-3)
    @test g(:β) == 0.06 / 256 && g(:A_e) == 256
    @test g(:A_e) * px^2 ≈ π * 5^2 rtol = 0.01    # a cell of 10 μm diameter
    @test (g(:γ_e), g(:γ_t), g(:μ), g(:T), g(:cycle)) == (0.7, 0.8, -1.5e5, 0.01, 18)
    @test g(:d_p) * px ≈ 8.9 atol = 0.05
    @test g(:J) == [table1(a, b) for a in 0:7, b in 0:7]
end

@testitem "Bauer2007: the start" setup = [BauerSetup] tags = [:pottsmodels, :core] begin
    get_state(; kw...) = last.(bauer2007_state(; kw...))
    σ, kinds, bud = get_state()
    @test size(σ) == (300, 192) && sort(unique(σ)) == 1:length(kinds)
    @test count(==(:tissue), kinds) == 27 && count(==(:tip), kinds) == 1
    area(k) = [count(==(c), σ) for c in eachindex(kinds) if kinds[c] === k]
    @test all(==(256), area(:tissue)) && area(:tip) == [256]
    tip = findall(==(findfirst(==(:tip), kinds)), σ)
    @test extrema(tip) == (CartesianIndex(1, 80), CartesianIndex(16, 95))
    m, f = only(area(:matrix)), only(area(:fluid))
    @test 0.36 < m / (m + f) < 0.38
    @test get_state()[1] == σ && get_state(; seed = 2)[1] != σ
    # the four stromas of Table 2
    @test :matrix ∉ get_state(; fibers = false)[2]
    @test :tissue ∉ get_state(; tissue = false)[2]
    @test get_state(; fibers = false, tissue = false)[2] == [:fluid, :tip]
    σ5, kinds5, bud5 = get_state(; buds = 5)
    @test size(σ5) == (300, 576) && count(==(:tissue), kinds5) == 81
    @test bud5[kinds5 .== :tip] == 1:5
    @test findall(c -> kinds5[c] === :tip, σ5[1, :]) == reduce(
        vcat, [r:(r + 15) for r in 80:96:464]
    )
    @test_throws ArgumentError bauer2007_state(; lattice = (20, 192))
    @test_throws ArgumentError bauer2007_state(; buds = 3, lattice = (300, 192))
    @test_throws ArgumentError bauer2007_state(; fraction = 1.0)
end

@testitem "Bauer2007: ΔH and the Hamiltonian" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    lattice = (60, 48)
    sys = Bauer2007(; name = :b, lattice)
    for T in (Float64, Float32)
        prob = PottsProblem(
            sys, bauer2007_state(; lattice), (0, 45); T, capacity = 32, seed = 3,
            field_solver = BackwardEuler()
        )
        # a grown state with tip, stalk and proliferating cells, and the terms of the
        # collective volumes switched on
        u = solve(prob, SequentialCPM(); save_everystep = false).u[end]
        p2 = remake(prob; p = [:γ_m => 0.4, :γ_f => 0.1])
        kinds = Int.(u.cell.kind)
        live = findall(>(0), u.cell.volume)
        @test Set(kinds[live]) ⊇ [KIND.fluid, KIND.matrix, KIND.tissue]
        @test count(c -> is_ec(kinds[c]), live) >= 3
        γ = (; e = 0.7, t = 0.8, m = 0.4, f = 0.1)
        H(σ) = hamiltonian(σ, kinds, Float64.(u.cell.A_rest); γ)
        σ = Array(u.ownership)
        tol = T === Float64 ? 1.0e-9 : 1.0e-6
        @test total_energy(p2, u) ≈ H(σ) rtol = tol
        # copies from the 8 neighbors: every other site
        lin, h0, worst, tried = LinearIndices(σ), H(σ), 0.0, 0
        for (i, t) in enumerate(CartesianIndices(σ))
            i % 2 == 0 || continue
            o = CartesianIndices((-1:1, -1:1))[mod1(i ÷ 2, 9)]
            s = (t[1] + o[1], mod1(t[2] + o[2], 48))
            1 <= s[1] <= 60 && σ[s...] != σ[t] || continue
            prop = CorePotts.Proposal(lin[t], lin[s...], Tuple(t), 1, σ[t], σ[s...])
            a = copy(σ)
            a[t] = σ[s...]
            dH = energy_change(p2, u, prop)
            worst = max(worst, abs(dH - (H(a) - h0)) / max(1, abs(dH)))
            tried += 1
        end
        @test tried > 200 && worst < (T === Float64 ? 1.0e-9 : 1.0e-4)
    end
end

@testitem "Bauer2007: Eq. 3 and who may copy" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    # a ramp of slope g: only a copy won by the tip pays μ ΔV
    lattice = (60, 48)
    σ = ones(Int32, lattice)
    kinds = [:fluid, :matrix, :tissue, :tip, :stalk, :proliferating, :inactive]
    foreach(c -> σ[(6c - 5):6c, 11:30] .= c, 2:7)
    ramp = [1.0e-4 * x for x in 1:60, y in 1:48]
    prob = PottsProblem(
        Bauer2007(; name = :b, lattice),
        [ownership => σ, kind => kinds, :V => ramp], (0, 1); field_solver = BackwardEuler()
    )
    ctx = PottsDynamics._host_ctx(prob)
    lin = LinearIndices(σ)
    for both in (0.0, 1.0)
        q = remake(prob; p = [:both => both])
        seen = Set{Int}()
        for x in 2:59, y in (12, 20), dx in (-1, 1)
            a, b = σ[x, y], σ[x + dx, y]
            a == b && continue
            prop = CorePotts.Proposal(lin[x, y], lin[x + dx, y], (x, y), 1, a, b)
            drive = q.f.delta_H(q.u0, q.p, prop, ctx) - energy_change(q, q.u0, prop)
            moves = b == KIND.tip || (both == 1 && b == KIND.proliferating)
            @test drive ≈ moves * (-1.5e5) * (-1.0e-4 * dx) atol = 1.0e-6
            push!(seen, b)
        end
        @test seen == Set(1:7)
    end
    # the sweep: matrix and tissue never gain a site, and an inactive cell keeps its own
    σ2 = copy(σ)
    σ2[1:36, 31:48] .= 1
    hot = remake(
        prob; u0 = [ownership => σ2, kind => kinds], p = [:T => 200.0, :v_a => 0.0]
    )
    integ = init(hot, SequentialCPM(); save_everystep = false)
    before = copy(integ.u.ownership)
    CorePotts.step!(integ)
    after = Array(integ.u.ownership)
    fixed = (KIND.matrix, KIND.tissue)                  # sites are lost, never gained
    @test all(c -> all(before[after .== c] .== c), fixed)
    @test sum(c -> count(==(c), after), fixed) < sum(c -> count(==(c), before), fixed)
    @test (after .== KIND.inactive) == (before .== KIND.inactive)
    # fluid fills only what a cell gave up, and with `refill = 0` nothing
    gained = (after .== 1) .& (before .!= 1)
    @test any(gained) && all(c -> is_ec(c) || c == KIND.matrix, before[gained])
    strict = solve(remake(hot; p = [:refill => 0.0, :k_deg => 0.0]), SequentialCPM())
    @test !any((strict.u[end].ownership .== 1) .& (before .!= 1))
end

@testitem "Bauer2007: Eq. 1 against nested loops" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    lattice = (60, 48)
    op = bauer2007_state(; lattice, fibers = false)
    σ, kinds = last.(op)
    ec = [kinds[c] === :tip for c in σ]
    wave = [0.01 + 0.01 * sinpi(x / 30) * cospi(y / 24) for x in 1:60, y in 1:48]
    for T in (Float64, Float32)
        # a slow field in explicit steps: every term, both faces and the periodic axis
        prob = PottsProblem(
            BlockedBauer(; name = :b, lattice), [op; :V => wave; :D_V => 5.0; :β => 9.0e-3],
            (0, 1); T, field_solver = ExplicitEuler(substeps = 50)
        )
        got = solve(prob, SequentialCPM(); save_everystep = false)[:V][end]
        want = vegf_step(wave, ec; m = 50, D = 5.0, β = 9.0e-3)
        @test got ≈ want rtol = (T === Float64 ? 1.0e-10 : 1.0e-5)
        wrong = vegf_step(wave, .!ec; m = 50, D = 5.0, β = 9.0e-3)
        @test !isapprox(got, wrong; rtol = 1.0e-3)
        # the printed constants: the steady profile within a few MCS, from V = 0
        fast = PottsProblem(
            BlockedBauer(; name = :b), [bauer2007_state(; fibers = false); :β => 0.0],
            (0, 8); T, field_solver = BackwardEuler()
        )
        V = solve(fast, SequentialCPM(); save_everystep = false)[:V][end]
        exact = [steady_profile(x, 300) for x in 1:300]
        @test all(y -> isapprox(V[:, y], exact; rtol = 2.0e-3), 1:192)
        # no source, diffusion or decay: only the cells take VEGF, β per site and MCS
        bound = remake(
            prob; p = [:D_V => 0.0, :λ_V => 0.0, :β => 0.06 / 256], tspan = (0, 7)
        )
        V = solve(bound, SequentialCPM(); save_everystep = false)[:V][end]
        @test V[.!ec] ≈ wave[.!ec] rtol = 1.0e-6
        @test V ≈ vegf_step(wave, ec; m = 350, D = 0.0, λ = 0.0, h = 1 / 50) rtol = 1.0e-5
        rich = ec .& (wave .> 8 * 0.06 / 256)               # never below β: linear in time
        @test V[rich] ≈ wave[rich] .- 7 * 0.06 / 256 rtol = 1.0e-4
    end
end

@testitem "Bauer2007: tip, cell cycle and activation" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    # the copy-blocked twin from a hand state: four squares in a row, one MCS
    lattice = (120, 48)
    σ = ones(Int32, lattice)
    foreach(c -> σ[(16c - 31):(16c - 16), 17:32] .= c, 2:5)
    ramp = [1.0e-4 * x for x in 1:120, y in 1:48]
    sys = BlockedBauer(; name = :b, lattice)
    kinds0 = [:fluid, :stalk, :stalk, :tip, :stalk]
    frozen = [:D_V => 0.0, :λ_V => 0.0, :β => 0.0]
    base = PottsProblem(
        sys, [ownership => σ, kind => kinds0, :V => ramp], (0, 1); capacity = 32,
        field_solver = ExplicitEuler(substeps = 1)
    )
    function run(; p = Pair[], k = kinds0, n = 1, u = Pair[])
        q = remake(
            base; u0 = [ownership => σ; kind => k; :V => ramp; u], p = [frozen; p],
            tspan = (0, n)
        )
        return solve(q, SequentialCPM(); save_everystep = false).u[end]
    end
    kinds_of(u) = Int.(u.cell.kind[2:5])
    s, t, g, i = KIND.stalk, KIND.tip, KIND.proliferating, KIND.inactive
    # cell 5 leads; the cell nearest to 16 sites behind it is cell 4, 48 behind it cell 2
    @test kinds_of(run()) == [s, s, g, t]
    @test kinds_of(run(; p = [:d_p => 48.0])) == [g, s, s, t]
    @test kinds_of(run(; p = [:d_p => 1.0e3])) == [g, s, s, t]          # the base
    @test kinds_of(run(; p = [:d_p => 0.0])) == [s, s, s, g]            # the tip itself
    # one cell at a time: with cell 3 in its cycle, no other cell starts
    q = [:fluid, :stalk, :proliferating, :stalk, :tip]
    @test kinds_of(run(; k = q)) == [s, g, s, t]
    # activation compares the mean VEGF of the cell: means 0.85, 2.45, 4.05, 5.65 × 1e-3
    @test kinds_of(run(; p = [:v_a => 3.0e-3])) == [i, i, g, t]
    @test kinds_of(run(; p = [:v_a => 1.0])) == [i, i, i, i]
    @test kinds_of(run(; k = [:fluid; fill(:inactive, 4)])) == [s, s, g, t]
    # division: 18 MCS and doubled
    big(c) = [ownership => (z = copy(σ); z[33:48, 1:48] .= 4; z), :clock => [0, 0, 0, c, 0]]
    k = [:fluid, :stalk, :stalk, :proliferating, :tip]
    for (c, n) in ((16, 4), (17, 5))
        u = run(; k, u = big(c))
        @test count(c -> u.cell.volume[c] > 0 && is_ec(u.cell.kind[c]), 1:32) == n
        n == 5 && @test Int.(u.cell.kind[[4, 6]]) == [s, s] &&
            sum(u.cell.volume[[4, 6]]) == 768
    end
    young = run(; k, u = [:clock => [0, 0, 0, 30, 0]])           # old enough, not doubled
    @test all(==(0), young.cell.volume[6:end])
    # VEGF-dependent proliferation: every active cell above v_p but the leading one
    vegf = PottsProblem(
        BlockedBauer(; name = :b, lattice, proliferation = :vegf),
        [ownership => σ; kind => kinds0; :V => ramp; frozen; :v_p => 2.0e-3], (0, 1);
        field_solver = ExplicitEuler(substeps = 1)
    )
    last_state(q) = solve(q, SequentialCPM(); save_everystep = false).u[end]
    @test kinds_of(last_state(vegf)) == [s, g, g, t]
    # two buds: a leader and a proliferating cell each
    two = PottsProblem(
        BlockedBauer(; name = :b, lattice, buds = 2),
        [
            ownership => σ; kind => kinds0; :V => ramp; frozen;
            :bud => [1.0, 1.0, 1.0, 2.0, 2.0]
        ], (0, 1); field_solver = ExplicitEuler(substeps = 1)
    )
    @test kinds_of(last_state(two)) == [g, t, g, t]
end

@testitem "Bauer2007: one division every 18 MCS" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    prob = PottsProblem(
        Bauer2007(; name = :b), bauer2007_state(), (0, 91); capacity = 64, seed = 1,
        field_solver = BackwardEuler()
    )
    sol = solve(prob, SequentialCPM(); saveat = 1)
    cells(u) = count(k -> is_ec(k[1]) && k[2] > 0, zip(u.cell.kind, u.cell.volume))
    n = cells.(sol.u)
    @test n[1] == 1 && issorted(n) && sol.stats.lifecycle.divisions == n[end] - 1
    births = findall(>(0), diff(n))
    @test 4 <= length(births) <= 5 && all(>=(18), diff(births))
    for u in sol.u[2:end]                          # one cycle at a time, one tip at most
        k = u.cell.kind[u.cell.volume .> 0]
        @test count(==(KIND.proliferating), k) <= 1 && count(==(KIND.tip), k) <= 1
    end
end

@testitem "Bauer2007: the tip dissolves matrix" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    lattice = (60, 48)
    op = bauer2007_state(; lattice, seed = 4)
    base = PottsProblem(
        BlockedBauer(; name = :b, lattice), [op; :d_p => 16.0], (0, 1); capacity = 8,
        field_solver = BackwardEuler()
    )
    σ, kinds = last.(op)
    m = findfirst(==(:matrix), kinds)
    near = [
        any(
            kinds[σ[x + a, mod1(y + b, 48)]] === :tip
                for a in -1:1, b in -1:1 if 1 <= x + a <= 60
        ) for x in 1:60, y in 1:48
    ]
    lost = map(1:200) do seed
        # one MCS: the first cell is still the tip while the roles of MCS 1 are set
        u = solve(remake(base; seed), SequentialCPM(); save_everystep = false).u[end]
        gone = (σ .== m) .& (u.ownership .!= m)
        @assert all(near[gone]) && all(==(1), u.ownership[gone]) && sum(gone) + sum(
            u.ownership .== m
        ) == sum(σ .== m)
        sum(gone)
    end
    @test abs(mean(lost) - 1) < 4 / sqrt(200)
    none = solve(remake(base; p = [:k_deg => 0.0]), SequentialCPM(); save_everystep = false)
    @test none.u[end].ownership == σ
end

@testitem "Bauer2007: observables on drawn sprouts" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    # a bar of 2 cells, 20 sites wide, across the periodic edge or not
    for shift in (0, 100)
        σ = ones(Int32, 300, 192)
        σ[1:60, 78:97] .= 2
        σ[61:120, 78:97] .= 3
        σ = circshift(σ, (0, shift))
        o = bauer2007_observables(σ, [:fluid, :stalk, :tip]; mcs = 240)
        @test o.cells == 2 && o.sites == 2400 && o.pieces == 1 && o.branches == 0
        @test o.diameter ≈ 20 * 0.5538 && o.reach ≈ 120 * 0.5538
        shift == 0 && @test o.length ≈ 82 * 0.5538 && o.speed ≈ o.length / 10
        # a side branch of 30 sites counts, one of 20 does not, a drop of fluid is filled
        for (rise, n) in ((30, 1), (20, 0))
            τ = circshift(σ, (0, -shift))
            τ[40:55, 98:(97 + rise)] .= 2
            τ[10:12, 85:87] .= 1
            τ = circshift(τ, (0, shift))
            @test bauer2007_observables(τ, [:fluid, :stalk, :tip]; mcs = 1).branches == n
        end
    end
    # two buds that touch are fused
    σ = ones(Int32, 300, 192)
    σ[1:50, 80:95] .= 2
    σ[1:50, 176:191] .= 3
    k = [:fluid, :tip, :tip]
    @test bauer2007_observables(σ, k, [1, 1, 2]; mcs = 1).fused == 0
    σ[40:50, 96:140] .= 2
    σ[40:50, 141:176] .= 3
    @test bauer2007_observables(σ, k, [1, 1, 2]; mcs = 1).fused == 1
    @test_throws ArgumentError bauer2007_observables(ones(Int, 9, 9), [:fluid]; mcs = 1)
end

@testitem "Bauer2007: a warm step allocates nothing" setup = [BauerSetup] tags = [
    :pottsmodels, :core,
] begin
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM()))
        lattice = (60, 48)
        prob = PottsProblem(
            Bauer2007(; name = :b, lattice), bauer2007_state(; lattice), (0, 60); T,
            capacity = 32, field_solver = BackwardEuler()
        )
        integ = init(prob, alg; save_start = false, save_everystep = false)
        foreach(_ -> step!(integ), 1:10)
        # KA's PoCL wait can allocate in another task: the smallest of several steps counts
        @test minimum(_ -> (@allocated step!(integ)), 1:10) == 0
    end
end
