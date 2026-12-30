# `SeifertVesicle` (Seifert 1991, Phys. Rev. A 43, 6803): the exact shapes against the
# numbers of the paper, the energy units, and the three regimes of the model, each against
# the solution of the paper's equations.

@testsetup module SeifertSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "seifert1991.jl"))
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "SeifertVesicle: the paper's shapes" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    @test seifert_reduced_area(100π, 20π) ≈ 1
    # Sec. II C: the top is flat at p₃ (Fig. 3), at ε₁ = 0.18 (Sec. III C)
    top(ν) = seifert_shape(ν).top_curvature
    @test top(0.83) > 0 > top(0.81)
    @test seifert_shape(0.9).waist ≈ seifert_shape(0.9).lobe rtol = 1.0e-6
    # the contour closes: its area and length by quadrature give ν back
    function measure(points, sides)
        a = l = 0.0
        for (p, q) in zip(points, points[2:end])
            l += hypot(q[1] - p[1], q[2] - p[2])
            a += (p[1] + q[1]) * (p[2] - q[2]) / 2
        end
        return sides * a, sides * l
    end
    for ν in (0.52, 0.78, 0.95)
        s = seifert_shape(ν; radius = 7.0)
        a, l = measure(s.contour, 2)
        @test l ≈ 14π rtol = 1.0e-4
        @test seifert_reduced_area(a, l) ≈ ν rtol = 1.0e-3
    end
    # a bound shape leaves the wall with the curvature √(2w)/R (Eq. 3.6)
    for w in (0.5, 1.0, 4.0)
        s = seifert_shape(0.8; w, radius = 25.0)
        a, l = measure(s.contour, 2)
        @test l + s.contact ≈ 50π rtol = 1.0e-4
        @test seifert_reduced_area(a, 50π) ≈ 0.8 rtol = 1.0e-3
        (x1, y1, a1, b1), (x2, y2, a2, b2) = s.contour[(end - 1):end]
        turn = asin(a1 * b2 - a2 * b1)
        @test abs(turn) / hypot(x2 - x1, y2 - y1) ≈ sqrt(2w) / 25 rtol = 0.01
        @test hypot(a2, b2 + 1) < 1.0e-6              # tangential to the wall
    end
    # Eq. 5.1: q⁻² below √(tension / 2B), q⁻⁴ above
    P(k, τ) = seifert_fluctuations(k; radius = 100, B = 60, T = 1, tension = τ)
    @test log2(P(100, 0.0) / P(200, 0.0)) ≈ 4 atol = 0.01
    @test log2(P(10, 1.0e4) / P(20, 1.0e4)) ≈ 2 atol = 0.03
    for f in (() -> seifert_shape(0.3), () -> seifert_shape(0.8; w = -1.0))
        @test_throws ArgumentError f()
    end
end

@testitem "SeifertVesicle: start and energy units" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = SeifertVesicle(; name = :v, lattice = seifert_dims(1000; wall = 8))
    op = seifert_state(sys; area = 1000, ν = 0.7, wall = 8)
    σ, kinds, A, L = last.(op)
    @test kinds == [:vesicle, :wall] && all(==(2), σ[:, 1:8]) && !any(==(2), σ[:, 9:end])
    @test seifert_reduced_area(A, L) ≈ 0.7
    @test count(==(1), σ) ≈ 1000 rtol = 0.02
    @test seifert_observables(σ; wall = 8).contact > 0
    # the thickness of a bar is exact, wherever its centroid lies between the sites
    for n in (30, 31), h in (9, 10)
        bar = zeros(Int, 60, 40)
        bar[10:(9 + n), 11:(10 + h)] .= 1
        o = seifert_observables(bar)
        @test (o.width, o.waist, o.lobe) == (n, h, h)
    end
    @test_throws ArgumentError seifert_state(sys; ν = 1.2)
    @test_throws ArgumentError seifert_state(sys; area = 5000)
    energy(sys, op, new...) =
        total_energy(PottsProblem(sys, with_entries(op, new...), (0, 1)))
    # the bending energy of a disk is B ∮ C² ds = 2πB / R, so κ = 2B in Eq. 2.1. The
    # weights are exact in the mean over the places of the disk on the lattice only.
    raw = SeifertVesicle(; name = :v, lattice = (60, 60))
    disk = mtkcompile(raw)
    o = seifert_state(raw; area = 100, ν = 1, stretch = 1)
    for R in (15.0, 20.0)
        bending = mean(Iterators.product(0:15, 0:15)) do (i, j)
            at = [
                hypot(x - 30 - i / 16, y - 30 - j / 16) <= R ? 1 : 0 for x in 1:60, y in 1:60
            ]
            energy(disk, o, ownership => at, :B => 60.0) -
                energy(disk, o, ownership => at, :B => 0.0)
        end
        @test bending ≈ 60 * 2π / R rtol = 0.05
    end
    # a flush wall along an axis has 11 pairs per site; the mean over the directions is
    # Σ|o| / π = 11.31
    block = zeros(Int32, 60, 40)
    block[11:50, 9:30] .= 1
    block[:, 1:8] .= 2
    small = SeifertVesicle(; name = :v, lattice = (60, 40))
    b = [ownership => block, kind => [:vesicle, :wall]]
    ξ = 4 * (1 + sqrt(2) + 2 + 2 * sqrt(5)) / π
    @test energy(small, b, :W => 0.0) - energy(small, b, :W => 1.0) ≈ 11 * 40 / ξ rtol = 1.0e-3
    @test 11 / ξ ≈ 0.972 atol = 0.001
end

@testitem "SeifertVesicle: free shapes" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    raw = SeifertVesicle(; name = :v)
    sys = mtkcompile(raw)
    # the mean shape of a run, in units of the contour length
    function shape(ν, B, stretch, seed)
        op = with_entries(seifert_state(raw; ν, stretch), :B => B)
        sol = seifert_run(sys, op; T = 0.8, seed, from = 15_000, to = 40_000)
        o = [seifert_observables(ownership(u)) for u in sol.u]
        L = sqrt(4π * 1000 / ν)
        return [mean(x -> x.ratio, o), mean(x -> x.width, o) / L, mean(x -> x.waist, o) / L]
    end
    function exact(ν)
        s = seifert_shape(ν)
        return [s.waist / s.lobe, s.width / 2π, s.waist / 2π]
    end
    # Four runs from a short ellipse and four from a long one. The ratio of one run at
    # ν = 0.52 has a standard deviation of 0.09, so the tests judge means.
    starts = [(isodd(s) ? 1.35 : 1.9, s) for s in 1:8]
    function runs(ν, B)
        return fetch.([Threads.@spawn shape($ν, $B, $a, $s) for (a, s) in starts])
    end
    for ν in (0.95, 0.78, 0.52)
        x, e = mean(runs(ν, 60.0)), exact(ν)
        @test x[1] ≈ e[1] atol = 0.12
        # a little narrower and thicker: the fluctuations take up length (Eq. 5.2)
        @test 0.9 < x[2] / e[2] < 1.02
        @test 0.9 < x[3] / e[3] < 1.25
    end
    # control: without a bending energy the vesicle has no thin waist
    @test mean(runs(0.52, 0.0))[3] > 1.8 * exact(0.52)[3]
end

@testitem "SeifertVesicle: the contact curvature" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    rows, area, ν = 8, 1571, 0.8
    raw = SeifertVesicle(; name = :v, lattice = seifert_dims(area; ν, wall = rows))
    sys = mtkcompile(raw)
    R = sqrt(area / (π * ν))
    function bound(C, seed)
        op = with_entries(seifert_state(raw; area, ν, wall = rows), :W => 60 * C^2)
        sol = seifert_run(sys, op; T = 1.0, seed, from = 15_000, to = 40_000)
        nx, ny = sol[sys.nx], sol[sys.ny]
        points = [
            seifert_contour(ownership(u), nx[i], ny[i]) for (i, u) in enumerate(sol.u)
        ]
        walls = all(u -> count(==(2), ownership(u)) == rows * size(nx[1], 1), sol.u)
        contact = mean(sol.u) do u
            seifert_observables(ownership(u); wall = rows).contact
        end
        return (; C = seifert_contact_curvature(points; base = rows + 0.5), contact, walls)
    end
    # the same estimate on the exact contour (Eqs. 3.5 to 3.8); a flush wall has 11 / 11.31
    # of the mean number of pairs
    function exact(C)
        s = seifert_shape(ν; w = 0.972 * C^2 * R^2 / 2, radius = R)
        return seifert_contact_curvature([s.contour]; base = 0.0)
    end
    Cs = (0.1, 0.14, 0.17, 0.2)
    tasks = [Threads.@spawn bound($C, $s) for C in Cs, s in 1:4]
    runs = fetch.(tasks)
    @test all(r -> r.walls, runs)                       # the wall is frozen
    found = [mean(r.C for r in runs[i, :]) for i in eachindex(Cs)]
    @test issorted(found)
    @test found[2:end] ≈ collect(exact.(Cs[2:end])) rtol = 0.2
    # known deviation: weak adhesion bends the contour more than the law says
    @test 1 < found[1] / exact(0.1) < 1.3
    # the contact grows with the adhesion
    @test issorted([mean(r.contact for r in runs[i, :]) for i in eachindex(Cs)])
    # control: the paper's √(2W/κ) read with κ = B would be 0.28
    @test found[4] < 0.75 * sqrt(2) * 0.2
end

@testitem "SeifertVesicle: the fluctuation spectrum" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    # the estimator on a painted mode: ρ = R (1 + 0.1 cos 5θ)
    ρ(θ) = 45 * (1 + 0.1 * cos(5θ))
    wavy = [
        hypot(x - 60.5, y - 60.5) <= ρ(atan(y - 60.5, x - 60.5)) ? 1 : 0
            for x in 1:120, y in 1:120
    ]
    @test seifert_spectrum([wavy], [5]; radius = 45)[1] ≈ 0.01 rtol = 0.05
    @test seifert_spectrum([wavy], [3]; radius = 45)[1] < 1.0e-4

    R, tension, T = 45, 1.0, 2.0
    raw = SeifertVesicle(; name = :v, lattice = (120, 120))
    sys = mtkcompile(raw)
    # without the multiples of 4: the square lattice raises the modes 4 and 8
    modes = [5, 6, 7, 9, 10, 11, 13, 14]
    function spectrum(B, seed)
        op = with_entries(
            seifert_state(raw; area = π * R^2, ν = 1, stretch = 1),
            :L₀ => 0.0, :λ_L => tension / (4π * R), :B => B, :T => T
        )
        prob = PottsProblem(sys, op, (0, 50_000); seed)
        sol = solve(prob, SEIFERT_ALG; saveat = 5000:50:50_000, save_start = false)
        return seifert_spectrum([ownership(u) for u in sol.u], modes; radius = R)
    end
    tasks = [Threads.@spawn spectrum($B, $s) for B in (60.0, 0.0), s in 1:4]
    P = fetch.(tasks)
    bending, tense = mean(P[1, :]), mean(P[2, :])
    theory(B) = [seifert_fluctuations(k; radius = R, B, T, tension) for k in modes]
    # No fitted parameter. The limits come from groups of 4 of the 24 seeds of the record of
    # Figure 3. B = 0: slope -2.25, standard deviation 0.10, and mode ratios from 0.97 to 2.6.
    # B = 60: -3.29, 0.05, and 0.69 to 1.6. The slope limits are 5 standard deviations wide.
    fits(P; slope, atol, ratio, B) = (
        isapprox(loglog_slope(modes, P), slope; atol),
        all(r -> ratio[1] < r < ratio[2], P ./ theory(B)),
    )
    limits = (;
        tense = (; slope = -2.25, atol = 0.52, ratio = (0.6, 4.0), B = 0.0),
        bending = (; slope = -3.29, atol = 0.25, ratio = (0.4, 2.5), B = 60.0),
    )
    @test fits(tense; limits.tense...) == (true, true)
    @test fits(bending; limits.bending...) == (true, true)
    # control: each limit rejects the spectrum of the other modulus
    @test fits(bending; limits.tense...) == (false, false)
    @test fits(tense; limits.bending...) == (false, false)
    # the theory is not met: -2.03 and -3.65 on these modes
    @test loglog_slope(modes, theory(0.0)) ≈ -2.03 atol = 0.01
    @test loglog_slope(modes, theory(60.0)) ≈ -3.65 atol = 0.01
end

@testitem "SeifertVesicle: both algorithms, no allocations" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = SeifertVesicle(; name = :v, lattice = (60, 60), W = 1.0, T = 4.5)
    op = seifert_state(sys; area = 400, wall = 8)
    prob = PottsProblem(sys, op, (0, 200); seed = 1)
    for alg in (SEIFERT_ALG, CheckerboardCPM())
        u = solve(prob, alg; save_everystep = false).u[end]
        σ = Array(ownership(u))
        @test σ != op[1].second && count(==(2), σ) == 480
        @test Array(u.cell.volume) == [count(==(c), σ) for c in 1:2]
        @test Array(u.cell.volume)[1] ≈ 400 atol = 40
    end
    integ = init(prob, SEIFERT_ALG; save_start = false, save_everystep = false)
    foreach(_ -> step!(integ), 1:20)
    @test minimum(_ -> (@allocated step!(integ)), 1:10) == 0
end

@testitem "SeifertVesicle: the record of Figure 3" setup = [SeifertSetup] tags = [
    :pottsmodels, :core,
] begin
    using Statistics: std
    # the summary follows from the runs, and the page quotes the summary
    dir = joinpath(
        @__DIR__, "..", "reproductions", "data", "S3", "figure3-2026-12-30"
    )
    function table(file)
        lines = split.(readlines(joinpath(dir, file)), '\t')
        return [Dict(zip(lines[1], l)) for l in lines[2:end]]
    end
    key(r) = (r["panel"], r["case"], r["quantity"])
    runs, rows = table("runs.tsv"), Dict(key(r) => r for r in table("summary.tsv"))
    num(r, name) = parse(Float64, r[name])
    @test Set(key.(runs)) == Set(keys(rows))
    for (k, r) in rows
        v = [num(x, "value") for x in runs if key(x) == k]
        @test length(v) == parse(Int, r["n"])
        @test mean(v) ≈ num(r, "mean") rtol = 1.0e-7
        @test std(v) ≈ num(r, "sd") rtol = 1.0e-7
    end
    waist = rows[("shape", "nu=0.52 B=60 T=0.8", "waist_over_lobe")]
    @test (waist["n"], round(num(waist, "mean"); digits = 2)) == ("24", 0.67)
    @test round(num(waist, "sd"); digits = 2) == 0.09
    for (B, quoted) in ((0, (-2.22, 0.2, -2.03)), (60, (-3.27, 0.1, -3.65)))
        r = rows[("spectrum", "B=$B", "exponent")]
        @test r["n"] == "24"
        @test round.(num.((r,), ("mean", "sd", "exact")); digits = 2) == quoted
    end
end
