# The committed record of Model 05 (`reproductions/data/05/record-2026-12-29`): the files
# are those that the provenance names, the seeds are those of the protocol, and the screen
# and the verdicts follow from the values of the runs. The model's own tests are
# ../bauer2009_model_tests.jl.

@testsetup module Bauer2009RecordSetup
using Test, TOML, SHA
using Statistics: mean
const DATA = joinpath(@__DIR__, "..", "..", "reproductions", "data", "05")
const RECORD = joinpath(DATA, "record-2026-12-29")
include(joinpath(DATA, "scripts", "protocol.jl"))
function rows(file)
    lines = split.(readlines(joinpath(RECORD, file)), '\t')
    return [Dict(zip(lines[1], l)) for l in lines[2:end]]
end
sha(path) = bytes2hex(open(sha256, path))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "05 Bauer 2009: the record" setup = [Bauer2009RecordSetup] tags = [
    :pottsmodels, :core,
] begin
    prov = TOML.parsefile(joinpath(RECORD, "provenance.toml"))
    @test prov["tier"] == "full" && !prov["dirty"]
    tables = filter(!=("provenance.toml"), readdir(RECORD))
    for f in tables
        @test sha(joinpath(RECORD, f)) == prov["sha256"][f]
    end
    for f in ("protocol.jl", "run.jl", "analyze.jl")
        @test sha(joinpath(DATA, "scripts", f)) == prov["sha256"]["scripts/$f"]
    end
    # the superseded tier: the files that are kept are those that ran
    old = joinpath(DATA, "superseded-2026-12-29")
    first_run = TOML.parsefile(joinpath(old, "provenance.toml"))
    for f in filter(!=("provenance.toml"), readdir(old))
        @test sha(joinpath(old, f)) == first_run["sha256"][f]
    end
    for p in (prov, first_run), t in ("timing", "timing_screen")
        @test p[t]["threads_per_process"] == 1 && p[t]["wall_seconds"] > 0
        @test p[t]["processes"] > 0 && p[t]["started"] < p[t]["finished"]
    end
    values(R, arm, q) = [parse(Float64, r[string(q)]) for r in R if r["arm"] == arm]
    runs = Dict(tier => rows("$(tier)_runs.tsv") for tier in (:screen, :full))
    for tier in (:screen, :full)
        J = jobs(tier)
        @test allunique(j.seed for j in J)
        @test prov["seeds"][string(tier)] == Dict(key(j) => j.seed for j in J)
        @test [(r["arm"], r["seed"]) for r in runs[tier]] ==
            [(j.arm, string(j.seed)) for j in J]
    end
    # the screen again, by the rule of the protocol
    misses = map(first.(SCREEN)) do a
        count(SCREEN_TARGETS) do (_, q, lo, hi)
            !(lo <= mean(values(runs[:screen], a, q)) <= hi)
        end
    end
    table = rows("screen.tsv")
    @test [parse(Int, r["misses"]) for r in table] == misses
    chosen = only(r["candidate"] for r in table if r["state"] == "chosen")
    @test chosen == SCREEN[argmin(misses[1:12])][1]
    # the verdict of each mean target again
    result = Dict(r["target"] => r["result"] for r in rows("verdicts.tsv"))
    for (id, arm, q, _, lo, hi, _) in TARGETS
        x = values(runs[:full], arm, q)
        @test length(x) == 10
        @test result[id] == (lo <= mean(x) <= hi ? "PASS" : "FAIL")
    end
    @test all(c -> result[c[1]] in ("PASS", "FAIL"), COMPARISONS)
    @test all(p -> result[p[1]] == "PARKED", PARKED)
end
