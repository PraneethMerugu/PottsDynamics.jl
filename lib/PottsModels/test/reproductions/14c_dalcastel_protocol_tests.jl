# Reproduction 14c, the chemotaxis study of Dal-Castel et al. (2025): the protocol in
# `lib/PottsModels/reproductions/data/14c/scripts/protocol.jl`, on synthetic data only:
# - the run set and the seeds of the three tiers;
# - the stationary series of one run: warm-up cut, unwrapping, the polarization;
# - the reduction of a set of walkers with a known drift speed, terminal speed and heading;
# - the verdict rules on the paper's own numbers (all pass) and on rows that break
#   each rule;
# - the committed tables: the pilot's verdicts, the hashes, and the screens of the defaults.

@testsetup module DalCastelProtocolSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
using PottsModels: PottsModels
using StableRNGs: StableRNG
const DIR14C = joinpath(pkgdir(PottsModels), "reproductions", "data", "14c", "scripts")
include(joinpath(DIR14C, "protocol.jl"))
const P14C = DalCastelProtocol
# The recorded columns of a walker of speed `v` (sites per sample) along a heading that is
# up the gradient with probability `up` and down it otherwise, redrawn every 50 samples
function recorded_walker(rng; v, up, n = 2000, every = 10, L = 59, sd = 0.02)
    t = every .* (1:n)
    o = (;
        t, cx = zeros(Float32, n), cy = zeros(Float32, n), nx = zeros(Float32, n),
        ny = zeros(Float32, n), vc = fill(3.0f3, n), vn = fill(1.0f3, n),
        vl = fill(2.0f2, n),
    )
    x, e = (30.0, 30.0), 1.0
    for k in 1:n
        k % 50 == 1 && (e = rand(rng) < up ? 1.0 : -1.0)
        o.nx[k], o.ny[k] = 1 .+ mod.(x .- 1, L)
        o.cx[k], o.cy[k] = 1 .+ mod.(x .+ (2e, 0.0) .- 1, L)
        x = x .+ (v * e, 0.0) .+ sd .* (randn(rng), randn(rng))
    end
    return o
end
paper_row(set) = (
    φ = set[1]; λ = set[2]; μ = set[3];
    vd = P14C.PAPER_VD[set]; led = μ > 0;
    (;
        V_d = vd, V_d_se = 0.02vd, bias = led ? 0.4 : 0.02, bias_se = 0.02,
        eps = led ? P14C.PAPER_EPS[(φ, λ)] : 0.0, eps_se = 0.02,
    )
)
function crr_row(lag, parallel, perpendicular)
    se = 1.0e-10
    return (; lag, parallel, parallel_se = se, perpendicular, perpendicular_se = se)
end
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "Dal-Castel protocol: the run set and the seeds" setup = [
    DalCastelProtocolSetup,
] tags = [:pottsmodels, :reproductions] begin
    @test length(P14C.SETS) == 18 && allunique(P14C.SETS)
    @test P14C.TIERS.full.tmax == 10^6 && P14C.TIERS.full.reps == 10    # p. 5, p. 6
    seeds = [
        P14C.seed(s, t, k) for s in P14C.SETS for t in keys(P14C.TIERS)
            for k in 1:P14C.TIERS[t].reps
    ]
    @test allunique(seeds) && all(<(typemax(Int32)), seeds)
    # every moving set has its values; the still one has none
    moving = filter(s -> s[1:2] != P14C.STILL, P14C.SETS)
    @test Set(keys(P14C.PAPER_VD)) == Set(moving)
    @test Set(keys(P14C.PAPER_EPS)) == Set(s[1:2] for s in moving)
    @test P14C.CRR_SET in P14C.SETS
end

@testitem "Dal-Castel protocol: the series and the reduction of a set" setup = [
    DalCastelProtocolSetup,
] tags = [:pottsmodels, :reproductions] begin
    # a steady walk of 0.5 sites per sample across the seam; Π = 3/4 of the offset 2
    o = recorded_walker(StableRNG(1); v = 0.5, up = 1.0, sd = 0.0)
    s = P14C.stationary(o, 0.05)
    @test length(s.track) == 1900                       # t > 1000 MCS
    @test all(i -> isapprox(s.track[i + 1][1] - s.track[i][1], 0.05; atol = 1.0e-5), 1:1899)
    @test all(p -> isapprox(p[1], 0.15; atol = 1.0e-5) && abs(p[2]) < 1.0e-6, s.Π)
    @test all(isapprox(c[1] - a[1], 0.15; atol = 1.0e-5) for (a, c) in zip(s.track, s.cn))
    @test_throws ArgumentError P14C.stationary(map(c -> c[1:50], o), 0.05)
    # walkers that go up the gradient with probability 0.75: V_d = v, bias = 0.5 = ε
    rng = StableRNG(2)
    runs = [P14C.stationary(recorded_walker(rng; v = 0.1, up = 0.75), 0.05) for _ in 1:12]
    a = P14C.analyze_set(runs, 10)
    v = 0.1 / 10 / 10                                   # R per MCS
    @test a.row.n == 12
    @test a.row.V_d ≈ v rtol = 0.05
    @test abs(a.row.bias - 0.5) < 4 * a.row.bias_se && a.row.bias_se < 0.06
    @test abs(a.row.eps - 0.5) < 4 * a.row.eps_se
    @test a.row.eps ≈ a.row.V_T / a.row.V_d
    @test first(a.velocities).delta == 10 && first(a.msd).delta == 10
    # C_rr of a walk that undoes part of each step is negative at lag 1
    c = P14C.analyze_crr(runs, [1, 10])
    @test c[2].parallel ≈ (0.15 * v * 10)^2 rtol = 0.3
end

@testitem "Dal-Castel protocol: the verdict rules" setup = [
    DalCastelProtocolSetup,
] tags = [:pottsmodels, :reproductions] begin
    moving = filter(s -> s[1:2] != P14C.STILL, P14C.SETS)
    rows = Dict{Any, Any}(s => paper_row(s) for s in moving)
    msds = Dict{Any, Any}(
        (P14C.STILL..., μ) => [(; delta = 1000, msd = 0.1), (; delta = 10_000, msd = 0.5)]
            for μ in P14C.MUS
    )
    crr = [crr_row(1, -4.0e-9, -1.0e-8), crr_row(200, 6.0e-9, 0.0)]
    result(V, id) = only(v.result for v in V if startswith(v.id, id))
    V = P14C.verdicts(rows, msds, crr)
    # 8 moving sets × (C1/flat, C1/peak, C2, C3, C5, C6), C1/strong, 2 × C8, 3 × C7
    @test length(V) == 8 * 6 + 1 + 2 + 3 && allunique(v.id for v in V)
    @test all(v -> v.result == "pass", V)
    # each rule fails on a row that breaks it
    s, f = (0.05, 125, 1.0e6), (0.05, 125, 0.0)
    function broken(set, change)
        changed = merge(rows, Dict(set => merge(rows[set], change)))
        return P14C.verdicts(changed, msds, crr)
    end
    @test result(broken(s, (; V_d = 1.3 * 5.75e-4)), "C5/φ0.05/λ125") == "fail"
    @test result(broken(f, (; V_d = 0.7 * 5.32e-4)), "C6/φ0.05/λ125") == "fail"
    @test result(broken(f, (; V_d = 0.7 * 5.32e-4)), "C2/φ0.05/λ125") == "fail"
    @test result(broken(s, (; eps = 0.68)), "C3/φ0.05/λ125") == "fail"
    @test result(broken(s, (; eps = 0.57, eps_se = 0.11)), "C3/φ0.05/λ125") == "unresolved"
    @test result(broken(s, (; bias = 0.05)), "C1/peak/φ0.05/λ125") == "fail"
    @test result(broken(s, (; bias = 0.25)), "C1/strong") == "fail"
    @test result(broken(f, (; bias = 0.2)), "C1/flat/φ0.05/λ125") == "fail"
    far = Dict(k => [(; delta = 10_000, msd = 2.0)] for k in keys(msds))
    @test result(P14C.verdicts(rows, far, crr), "C8/φ0.2/λ125/μ0.0") == "fail"
    up = [merge(crr[1], (; parallel = 1.0e-9)), merge(crr[2], (; parallel = 0.0))]
    W = P14C.verdicts(rows, msds, up)
    @test result(W, "C7/parallel") == result(W, "C7/long") == "fail"
    # missing sets give no rows
    @test isempty(P14C.verdicts(Dict{Any, Any}(), Dict{Any, Any}(), []))
end

@testitem "Dal-Castel protocol: the pilot record follows its rules" setup = [
    DalCastelProtocolSetup,
] tags = [:pottsmodels, :reproductions] begin
    record = joinpath(pkgdir(PottsModels), "reproductions", "data", "14c", "pilot-2026-12-29")
    function table(file)
        l = split.(readlines(joinpath(record, file)), '\t')
        return [NamedTuple{Tuple(Symbol.(l[1]))}(Tuple(r)) for r in l[2:end]]
    end
    numbers(r) = map(x -> something(tryparse(Float64, x), NaN), r)
    setof(r) = (r.phi, Int(r.lambda), r.mu)
    sets, crr = numbers.(table("sets.tsv")), numbers.(table("crr.tsv"))
    @test Set(setof.(sets)) == Set(P14C.SETS)
    @test all(r -> r.n + r.ended_early == P14C.TIERS.pilot.reps, sets)
    msds = Dict{Any, Any}()
    for r in numbers.(table("msd.tsv"))
        push!(get!(msds, setof(r), Any[]), (; r.delta, r.msd))
    end
    # the committed verdicts are those of the rules on the committed numbers
    V = P14C.verdicts(Dict{Any, Any}(setof(r) => r for r in sets), msds, crr)
    ids(rows) = [(r.id, r.result) for r in rows]
    @test ids(V) == ids(table("verdicts.tsv"))
end

@testitem "Dal-Castel protocol: the hashes and the screens of the record" setup = [
    DalCastelProtocolSetup,
] tags = [:pottsmodels, :reproductions] begin
    using SHA: sha256
    using TOML: TOML
    data = joinpath(pkgdir(PottsModels), "reproductions", "data", "14c")
    # provenance.toml has the hash of every table of its directory, and of no other file
    for dir in ("pilot-2026-12-29", "screens-2026-12-29")
        hashes = TOML.parsefile(joinpath(data, dir, "provenance.toml"))["sha256"]
        tables = filter(endswith(".tsv"), readdir(joinpath(data, dir)))
        @test Set(keys(hashes)) == Set(tables)
        for f in tables
            # a checkout on Windows can change the line ends
            text = replace(read(joinpath(data, dir, f), String), "\r\n" => "\n")
            @test bytes2hex(sha256(text)) == hashes[f]
        end
    end
    checks = TOML.parsefile(joinpath(data, "pilot-2026-12-29", "provenance.toml"))
    @test Set(c["file"] for c in checks["solver_check"]) ==
        Set(["solver_sequential.tsv", "solver_checkerboard.tsv"])
    # the evidence for the defaults: once per MCS the cell goes down the gradient, with both
    # solvers; the default form goes up
    function speeds(file, config)
        l = split.(readlines(joinpath(data, "screens-2026-12-29", file)), '\t')
        rows = [Dict(zip(l[1], r)) for r in l[2:end]]
        q = filter(rows) do r
            r["config"] == config && r["lambda"] == "125" && parse(Float64, r["mu"]) > 0
        end
        return [parse(Float64, r["V_T"]) for r in q]
    end
    function z(v)                                       # the mean over its error
        m, n = sum(v) / length(v), length(v)
        return m / sqrt(sum(abs2, v .- m) / (n - 1) / n)
    end
    @test length(speeds("screen.tsv", "C")) == 16
    @test length(speeds("sequential.tsv", "A")) == 6
    @test z(speeds("screen.tsv", "A")) < -10 && z(speeds("sequential.tsv", "A")) < -10
    @test z(speeds("screen.tsv", "D")) < -10
    @test z(speeds("screen.tsv", "C")) > 5
end
