# `MoriWavePinning` (Mori, Jilkine & Edelstein-Keshet 2008, Biophys. J. 94, 3684): the
# predictions against their definitions, the field against a plain-Julia solver, the
# position of the pinned front with its controls, and the total under copies.

@testsetup module MoriSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
include(joinpath(@__DIR__, "shared", "split_cells.jl"))
include(joinpath(@__DIR__, "shared", "mori2008.jl"))

"The last state after `seconds` in a frozen disc, as the active fraction, `b` and `a`."
function pin(sys, raw; seconds = 300, substeps = 100, new = (), kw...)
    op = with_entries(mori_state(raw; kw...), new...)
    prob = PottsProblem(
        sys, op, (0, seconds ÷ 5); field_solver = ExplicitEuler(; substeps)
    )
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    a = sol[:active][end]
    return (; φ = active_fraction(a, op[1].second), b = only(sol[:inactive][end]), a)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "S2 Mori predictions: Eqs. 11 and 12, the arc and the width" setup = [
    MoriSetup,
] tags = [:pottsmodels, :core] begin
    f(a, b) = b * (0.067 + a^2 / (1 + a^2)) - a                        # Eq. 3
    integral(g, lo, hi; n = 100_000) =
        (hi - lo) / n * sum(g(lo + (i - 0.5) * (hi - lo) / n) for i in 1:n)
    p = mori_front(2.2683312)
    @test all(a -> abs(f(a, p.b_c)) < 1.0e-12, (p.a_low, p.threshold, p.a_high))
    @test p.a_low < p.threshold < p.a_high
    @test abs(integral(a -> f(a, p.b_c), p.a_low, p.a_high)) < 1.0e-9   # Eq. 11
    # Eq. 12, and the values of a standalone Python solution
    @test p.b_c + p.a_low + p.sharp * (p.a_high - p.a_low) ≈ 2.2683312
    @test [p.b_c, p.a_low, p.threshold, p.a_high] ≈
        [1.8016194, 0.1731511, 0.6142487, 1.134928] atol = 1.0e-6
    # The profile of a resting front, by shooting in the plane from the threshold: its
    # 10-90 % width, ∫(da/dn)² and the active form it lacks against a step
    function profile(D; dn = 1.0e-3)
        half(to) = begin
            # a' from the energy integral at the threshold, then the ODE D a'' = -f
            s0 = sqrt(2 / D * integral(a -> -f(a, p.b_c), p.a_low, p.threshold))
            a, s, out = p.threshold, s0, [p.threshold]
            dir = to > p.threshold ? 1 : -1
            for _ in 1:round(Int, 8 * sqrt(D / 0.1) / dn)
                k = s - dir * dn / 2 * f(a, p.b_c) / D
                a += dir * dn * k
                s = k - dir * dn / 2 * f(a, p.b_c) / D
                (k <= 0 || (to - a) * dir <= 0) && break
                push!(out, a)
            end
            out
        end
        return half(p.a_low), half(p.a_high)
    end
    down, up = profile(0.1)
    tenth = (p.a_high - p.a_low) / 10
    width = 1.0e-3 * (count(>(p.a_low + tenth), down) + count(<(p.a_high - tenth), up))
    @test p.width ≈ width rtol = 5.0e-3
    @test p.width ≈ 2.5 atol = 0.01
    @test mori_front(2.2683312; D_a = 0.01).width ≈ p.width / sqrt(10)
    lack = 1.0e-3 * (sum(a -> a - p.a_low, down) + sum(a -> a - p.a_high, up))
    @test lack ≈ -0.1448 atol = 2.0e-3
    # the arc: solved again from its center (d, 0) and radius r on a fine grid of points
    φ, κ = p.arc, (p.b_arc - p.b_c) * 1.2790608 / 0.1        # c′(b_c) of the Python solution
    r = 1 / κ
    d = sqrt(25 + r^2)                                       # a right angle at the edge
    grid = -4.995:0.01:4.995
    inside = [(x, y) for x in grid, y in grid if x^2 + y^2 <= 25]
    @test count(((x, y),) -> (x - d)^2 + y^2 <= r^2, inside) / length(inside) ≈ φ atol = 1.0e-3
    # the total of the two outer states at `b_arc`, and the total with the width
    rest(b) = [a for a in 0.0:1.0e-5:2.0 if f(a, b) * f(a + 1.0e-5, b) <= 0]
    lo, _, hi = rest(p.b_arc)
    @test p.b_arc + lo + φ * (hi - lo) ≈ 2.2683312 atol = 1.0e-4
    @test p.wide > p.arc
    # one half: a straight front, so the arc is Eq. 12
    half = mori_front(p.b_c + (p.a_low + p.a_high) / 2)
    @test half.arc ≈ 0.5 atol = 1.0e-3
    @test half.b_arc ≈ p.b_c atol = 1.0e-4
    # a sharp front in a large disc: the three agree
    big = mori_front(2.35; radius = 5000.0)
    @test big.arc ≈ big.sharp atol = 1.0e-3
    @test big.wide ≈ big.sharp atol = 1.0e-3
    @test isnan(mori_front(2.8).arc) && isnan(mori_front(2.8).b_arc)
end

@testitem "S2 Mori start and energy" setup = [MoriSetup] tags = [:pottsmodels, :core] begin
    @test mori_dims() == (56, 56)
    sys = MoriWavePinning(; name = :m)
    op = mori_state(sys; total = 2.3, front = 0.0)
    σ, kinds, a, amount, V₀ = last.(op)
    @test count(==(1), σ) == V₀ == 1257
    @test only(amount) ≈ 2.3 * 1257
    @test kinds == [:disc] && mori_state(sys; moving = true)[2].second == [:cell]
    @test all(iszero, a[σ .== 0])
    @test active_fraction(a, σ) ≈ 0.5 atol = 0.02
    @test_throws ArgumentError mori_state(sys; radius = 8.0)
    # ΔH of the moving cell against the brute-force energy
    prob = PottsProblem(
        sys, mori_state(sys; moving = true), (0, 5); field_solver = MORI_SOLVER, seed = 1
    )
    @test selfcheck(prob) < 1.0e-9
end

@testitem "S2 Mori field: against a plain solver" setup = [MoriSetup] tags = [
    :pottsmodels, :core,
] begin
    # the same scheme written without the engine: the same values to rounding
    raw = MoriWavePinning(; name = :m)
    op = mori_state(raw)
    σ, a, M = op[1].second, op[3].second, only(op[4].second)
    run = pin(mtkcompile(raw), raw; seconds = 60)
    plain, b = plain_steps(a, σ, M; n = 1200)
    @test run.a ≈ plain rtol = 1.0e-10
    @test run.b ≈ b rtol = 1.0e-10
    @test all(iszero, run.a[σ .== 0])
    held = MoriWavePinning(; name = :m, conserved = false)
    run = pin(mtkcompile(held), held; seconds = 60, new = (:b_fixed => 1.85,))
    @test run.a ≈ plain_steps(a, σ, M; n = 1200, b = 1.85)[1] rtol = 1.0e-10
end

@testitem "S2 Mori front: it stops where the total says" setup = [MoriSetup] tags = [
    :pottsmodels, :core,
] begin
    raw = MoriWavePinning(; name = :m)
    sys = mtkcompile(raw)
    for total in (2.2, 2.45, 2.65)
        runs = [pin(sys, raw; total, front) for front in (-1.0, 1.0)]
        # two starts, one state
        @test runs[1].φ ≈ runs[2].φ atol = 0.005
        @test runs[1].b ≈ runs[2].b atol = 5.0e-4
        p = mori_front(total)
        # The limits were set after a standalone solver had given the values. Eq. 12 is
        # for a straight and sharp front; its error grows with the total.
        @test runs[1].φ ≈ p.sharp atol = 0.06
        @test runs[1].φ ≈ p.wide atol = 0.015
        @test runs[1].b ≈ p.b_c atol = 0.02
        # the arc gives the sign and the size of the shift of `b`
        @test runs[1].b ≈ p.b_arc atol = 0.002
        # half the time step
        fine = pin(sys, raw; total, front = 1.0, substeps = 200)
        @test fine.φ ≈ runs[2].φ atol = 0.003
        @test fine.b ≈ runs[2].b atol = 2.0e-4
    end
    # outside the window there is no front
    @test pin(sys, raw; total = 2.05).φ == 0
    @test pin(sys, raw; total = 2.8, front = -1.0).φ == 1
    # controls: without the pool the front crosses the cell; without diffusion it stays
    held = MoriWavePinning(; name = :m, conserved = false)
    @test pin(mtkcompile(held), held; seconds = 120).φ == 1
    start = mori_state(raw; front = -1.0)
    still = pin(sys, raw; front = -1.0, new = (:D_a => 0.0,))
    @test still.φ == active_fraction(start[3].second, start[1].second)
end

@testitem "S2 Mori front: the lattice does not hold it" setup = [MoriSetup] tags = [
    :pottsmodels, :core,
] begin
    # b is held just above b_c, so a front that the lattice does not hold crosses the cell
    function sweep(; spacing, D_a, seconds)
        raw = MoriWavePinning(;
            name = :m, conserved = false, spacing, lattice = mori_dims(; spacing)
        )
        sys = mtkcompile(raw)
        new = (:D_a => D_a, :b_fixed => 1.82)
        return [pin(sys, raw; seconds = s, new).φ for s in seconds]
    end
    free = sweep(; spacing = 0.25, D_a = 0.1, seconds = (60, 300))
    @test 0.36 < free[1] < 0.9 && free[2] == 1
    # positive control: 1.6 sites across the front, where the lattice does hold it
    stuck = sweep(; spacing = 0.5, D_a = 0.01, seconds = (600, 1200))
    @test stuck[1] == stuck[2] < 0.5
end

@testitem "S2 Mori moving cell: the total under copies" setup = [MoriSetup] tags = [
    :pottsmodels, :core,
] begin
    raw = MoriWavePinning(; name = :m)
    sys = mtkcompile(raw)
    op = mori_state(raw; moving = true)
    M = only(op[4].second)
    problem(op, n) = PottsProblem(sys, op, (0, n); field_solver = MORI_SOLVER, seed = 3)
    for alg in (SequentialCPM(), CheckerboardCPM())
        sol = solve(problem(op, 40), alg; saveat = 1)
        moved = 0
        for (k, u) in enumerate(sol.u)
            σ, a = ownership(u), sol[:active][k]
            n = count(==(1), σ)
            # `b` and the sum of `a`, counted here from the saved arrays
            @test sum(a[σ .== 1]) + n * only(sol[:inactive][k]) ≈ M rtol = 1.0e-10
            @test all(iszero, a[σ .!= 1])
            k > 1 && (moved += count(ownership(sol.u[k - 1]) .!= σ))
        end
        @test moved > 1000
        @test all(u -> isempty(split_ids(ownership(u), (true, true))), sol.u)
    end
    # Each copy takes the value of its source site: with a value of its own on every site, no
    # other site of the cell passes
    σ = op[1].second
    labels = [σ[I] == 1 ? 1 + 0.001 * k : 0.0 for (k, I) in enumerate(CartesianIndices(σ))]
    prob = problem(with_entries(op, :active => labels), 1)
    ctx = PottsDynamics._host_ctx(prob)
    gained = lost = 0
    for t in CartesianIndices(σ), d in ((1, 0), (-1, 0), (0, 1), (0, -1))
        s = t + CartesianIndex(d)
        checkbounds(Bool, σ, s) && σ[s] != σ[t] || continue
        i, j = LinearIndices(σ)[t], LinearIndices(σ)[s]
        u = deepcopy(prob.u0)
        u.ownership[i] = σ[s]
        x = CorePotts.coordinates(prob.lattice, i)
        prob.f.commit!(u, prob.p, CorePotts.Proposal(i, j, x, 1, σ[t], σ[s]), ctx)
        @test u.site.active[i] == labels[s]              # 0 when the medium takes the site
        σ[t] == 0 ? (gained += 1) : (lost += 1)
    end
    @test gained == lost > 100
    # One MCS against an independent field step. The energy does not read `a`, so a run
    # without reactions and diffusion makes the same copies and shows the field after them.
    frozen = (:k₀ => 0.0, :γ => 0.0, :δ => 0.0, :D_a => 0.0)
    for start in 1:3
        o = op
        if start > 1                # from a state with a rough edge and a smooth front
            u = solve(problem(op, 10 * start), SequentialCPM(); save_everystep = false)
            o = with_entries(op, ownership => ownership(u.u[end]), :active => u[:active][end])
        end
        full, bare = solve(problem(o, 1), SequentialCPM()),
            solve(problem(with_entries(o, frozen...), 1), SequentialCPM())
        σ, copied = ownership(full.u[end]), bare[:active][end]
        entry(name) = first(p.second for p in o if isequal(first(p), name))
        before, old = entry(ownership), entry(:active)
        @test σ == ownership(bare.u[end]) != before
        # the copies of one MCS only move values, and leave 0 behind
        @test all(in(Set(old[before .== 1])), copied[σ .== 1])
        @test all(iszero, copied[σ .== 0])
        plain, b = plain_steps(copied, σ, M)
        @test full[:active][end] ≈ plain rtol = 1.0e-10
        @test only(full[:inactive][end]) ≈ b rtol = 1.0e-10
    end
end

@testitem "S2 Mori moving cell: no allocations" setup = [MoriSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = MoriWavePinning(; name = :m)
    prob = PottsProblem(
        sys, mori_state(sys; moving = true), (0, 100); field_solver = MORI_SOLVER, seed = 1
    )
    integ = init(prob, SequentialCPM(); save_start = false, save_everystep = false)
    foreach(_ -> step!(integ), 1:20)
    @test minimum(_ -> (@allocated step!(integ)), 1:10) == 0
end

@testitem "S2 Mori record of Figure 3" setup = [MoriSetup] tags = [:pottsmodels, :core] begin
    using Statistics: std
    dir = joinpath(@__DIR__, "..", "reproductions", "data", "S2", "figure3-2026-12-30")
    function table(file)
        lines = split.(readlines(joinpath(dir, file)), '\t')
        return [Dict(zip(lines[1], l)) for l in lines[2:end]]
    end
    num(r, name) = parse(Float64, r[name])
    runs, rows = table("runs.tsv"), table("summary.tsv")
    # the summary follows from the runs: per run, the mean over the second half
    column = Dict("phi" => "phi", "b" => "b", "volume" => "volume")
    checked = 0
    for row in rows
        haskey(column, row["quantity"]) || continue
        mine = filter(runs) do r
            r["panel"] == "moving" && r["case"] == row["case"] && num(r, "time") > 300 &&
                (row["start"] == "both" || num(r, "start") == num(row, "start"))
        end
        ids = unique(r["replicate"] for r in mine)
        v = [mean(num(r, row["quantity"]) for r in mine if r["replicate"] == i) for i in ids]
        @test length(v) == num(row, "n")
        @test mean(v) ≈ num(row, "mean") rtol = 1.0e-6
        @test std(v) ≈ num(row, "sd") rtol = 1.0e-4 atol = 1.0e-9
        checked += 1
    end
    @test checked == 27
    # the predictions in the record are those of `mori_front`
    scan = filter(r -> r["panel"] == "total" && num(r, "spacing") == 0.25, runs)
    for r in scan
        p = mori_front(num(r, "total"); D_a = num(r, "D_a"), radius = 0.25 * sqrt(1257 / π))
        for (name, value) in (("sharp", p.sharp), ("arc", p.arc), ("wide", p.wide))
            @test isapprox(num(r, name), value; rtol = 1.0e-6, nans = true)
        end
    end
    # what the page says of the scan at D_a = 0.1
    last_ones = filter(r -> r["case"] == "pool" && num(r, "time") == 600, scan)
    at(total) = [r for r in last_ones if num(r, "total") == total]
    alive = (2.15, 2.2, 2.2683312, 2.35, 2.45, 2.55, 2.65, 2.7)
    for r in reduce(vcat, at.(alive))
        @test abs(num(r, "phi") - num(r, "wide")) < 0.016
        @test abs(num(r, "b") - num(r, "b_arc")) < 0.004
    end
    @test all(t -> allequal(r["phi"] for r in at(t)), alive)
    @test sort([num(r, "phi") for r in at(2.12)]) ≈ [0, 0.108] atol = 0.001
    @test all(r -> num(r, "phi") == 0, [at(2.05); at(2.1)])
    @test all(r -> num(r, "phi") == 1, [at(2.75); at(2.8)])
    # the finer lattice
    fine = filter(r -> r["case"] == "finer lattice" && num(r, "time") == 600, runs)
    shift(name) = maximum(
        abs(num(r, name) - num(only(filter(x -> x["start"] == r["start"], at(t))), name))
            for t in alive for r in fine if num(r, "total") == t
    )
    @test shift("phi") ≈ 0.0082 atol = 1.0e-4
    @test shift("b") ≈ 0.0012 atol = 1.0e-4
    # the direction of the active region of the moving cells after 600 s
    last_moving = filter(runs) do r
        r["panel"] == "moving" && r["case"] == "pool" && num(r, "time") == 600
    end
    turns = [abs(num(r, "angle")) for r in last_moving]
    @test length(turns) == 12 && argmax(turns) == 1       # the page shows seed 1
    @test maximum(turns) ≈ 50.8 atol = 0.1
    @test sum(sort(turns)[6:7]) / 2 ≈ 6.8 atol = 0.1
end
