# The protocol of the Starruß reproduction (reproductions/data/13/scripts/protocol.jl): the
# job counts, the pinned-head variants against a hand computation, a short run of each kind
# of job, and the decision rules on made-up results.

@testsetup module StarrussProtocolSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
using PottsModels.Analysis
include(
    joinpath(
        @__DIR__, "..", "..", "reproductions", "data", "13", "scripts", "protocol.jl"
    )
)
const P = Protocol13
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "Starruß protocol: the jobs" setup = [StarrussProtocolSetup] tags = [
    :pottsmodels, :reproductions,
] begin
    counts = Dict(
        "theta" => 30, "shell" => 30 + 360, "pin" => 30, "control" => 25,
        "still" => 5, "population" => 240, "xi" => 105
    )
    for (stage, n) in counts
        js = P.jobs(stage)
        @test length(js) == n && allunique(j.key for j in js)
    end
    @test_throws ArgumentError P.jobs("none")
    # both conventions hold the density; C1 has the cell counts of the spec
    c1 = [j for j in P.jobs("population") if j.convention == "c1"]
    @test extrema(j.rods for j in c1) == (60, 1200)
    @test all(
        j -> isapprox(12 * j.rods * j.segments / P.sites(j), j.density; rtol = 0.02),
        P.jobs("population")
    )
    # rods of 20 segments at 30 % jam for some seeds; each run still gets a start
    j = only(
        j for j in P.jobs("population")
            if j.convention == "c2" && j.density == 0.3 && j.segments == 20 && j.seed == 1
    )
    op, seed = P.start(j, P.system(j))
    @test maximum(op[1].second) == 2000 && seed ÷ 1000 == 13_001
end

@testitem "Starruß protocol: the pinned heads" setup = [StarrussProtocolSetup] tags = [
    :pottsmodels, :reproductions,
] begin
    js = P.jobs("pin")
    pick(pin) = first(j for j in js if j.pin == pin && j.segments == 12)
    # the extra ΔH of a variant against the plain model at the same state
    function gap(pin, expected)
        prob, lat, rods, _ = P.problem(pick(pin))
        plain = PottsProblem(
            StarrussMyxobacteria(; name = :r, lattice = P.BOX),
            first(P.start(pick(pin), P.system(pick(pin)))), (0, 1)
        )
        u = solve(remake(prob; tspan = (0, 20)), SequentialCPM()).u[end]
        σ = Array(ownership(u))
        ΔH(p, q) = p.f.delta_H(
            u, p.p, q, (; p.lattice, p.contact, p.relations...)
        )
        moore = CorePotts.relation(Hex(1), lat)
        worst, seen = 0.0, 0
        for t in eachindex(σ), o in moore.offsets
            x = CorePotts.coordinates(lat, t)
            _, y = CorePotts.shift(lat, x, o)
            s = CorePotts.linear_index(lat, y)
            (σ[t] == σ[s] || !(1 in (σ[t], σ[s]))) && continue
            q = CorePotts.Proposal(t, s, x, 1, σ[t], σ[s])
            w = copy(σ)
            w[t] = σ[s]
            count(==(1), w) == 0 && continue
            seen += 1
            extra = ΔH(prob, q) - ΔH(plain, q)
            worst = max(worst, abs(extra - expected(prob, lat, σ, w, .-o)))
        end
        @test seen > 10
        return worst
    end
    head(lat, σ) = collect(embed(lat, centroids(σ; periodic = true)[1]))
    @test gap(
        "tether", (p, lat, σ, w, d) -> 10 * (
            sum(abs2, head(lat, w) - [p.p.x₀, p.p.y₀]) -
                sum(abs2, head(lat, σ) - [p.p.x₀, p.p.y₀])
        )
    ) < 1.0e-8
    @test gap(
        "passive", (p, lat, σ, w, d) -> begin
            x = only(rod_centroids(σ, lat, [collect(1:12)]))
            0.5 * sum(collect(embed(lat, d)) .* first(rod_directions(x, lat)))
        end
    ) < 1.0e-8
    # the frozen head keeps its sites; the tethered one stays near; the passive one leaves
    frozen = P.run_job(pick("frozen"); mcs = 300)
    @test allequal(frozen["head"])
    drift(r) = maximum(p -> hypot((p .- r["head"][1])...), r["head"])
    @test drift(P.run_job(pick("tether"); mcs = 1000)) < sqrt(12)
    @test drift(P.run_job(pick("passive"); mcs = 1000)) > sqrt(12)
end

@testitem "Starruß protocol: short runs and the decision rules" setup = [
    StarrussProtocolSetup,
] tags = [:pottsmodels, :reproductions] begin
    j = first(j for j in P.jobs("shell") if j.kind === :relax)
    r = P.run_job(j; mcs = 200)
    @test length(r["E"]) == 21 && r["E"][end] < r["E"][1] && r["lowest_volume"] > 0
    j = first(j for j in P.jobs("xi") if j.segments == 4)
    r = P.run_job(j; mcs = 1000)
    @test r["t"] == [0, 500, 1000] && all(v -> 0.01 <= v <= 1, r["psi"])
    # S-S1 on made-up tracks: the right speed passes, a fast or a torn rod does not
    t = collect(0:10:20_000)
    track(v; split = 0) = Dict{String, Any}(
        "com" => [(v * k / 100, 0.0) for k in t], "split" => fill(split, 201), "t" => t
    )
    js = P.jobs("theta")
    made(unit, raw) = Dict(j.key => j.chord == "unit" ? unit : raw for j in js)
    rows = P.theta_table(js, made(track(1.8), track(9.0)))
    @test [q.survives for q in rows] == [true, false]
    @test rows[1].speed ≈ [1.8, 1.8, 1.8]
    @test !P.theta_table(js, made(track(1.8; split = 1), track(1.8)))[1].survives
    # S-S2 picks the best connected candidate, and none when all are torn
    row(shell, score, connected) = (; shell, score, connected)
    @test P.shell_winner([row("n12", 1.0, true), row("n6", 2.0, true)]) == "n12"
    @test P.shell_winner([row("n12", 1.0, false), row("n6", 2.0, true)]) == "n6"
    close = [row("n12", 1.0, true), row("n18", 0.9, true)]
    @test startswith(P.shell_winner(close), "n12 (")
    @test startswith(P.shell_winner([row("n12", 1.0, false)]), "none")
    # S-S3: the paper's own curves pass every rule; a flat curve fails
    js = P.jobs("population")
    times = collect(0:500:70_000)
    curve(f) = Dict(
        j.key => Dict{String, Any}("t" => times, "psi" => fill(f(j), length(times)))
            for j in js
    )
    paper(j) = P.FIG8[j.density][findfirst(==(j.segments), P.SEGMENTS)]
    rows, summary = P.population_table(js, curve(paper))
    @test all(q -> q.pass && q.steady == 5, rows)
    @test all(q -> q.rms < 1.0e-12 && q.critical_ok, summary)
    rows, summary = P.population_table(js, curve(j -> 0.3))
    @test !all(q -> q.pass, rows) && summary[1].rms > 0.2
end
