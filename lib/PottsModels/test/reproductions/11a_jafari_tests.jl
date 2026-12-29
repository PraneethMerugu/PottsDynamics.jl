# The committed pilot record of Model 11a (`reproductions/data/11a/pilot-2026-12-29`): the
# files are those that the provenance names, and the verdicts follow from `runs.tsv` and the
# targets of the protocol. The model's own tests are ../jafari_model_tests.jl.

@testsetup module JafariRecordSetup
using Test, TOML, SHA
using Statistics: mean
const DATA = joinpath(@__DIR__, "..", "..", "reproductions", "data", "11a")
const RECORD = joinpath(DATA, "pilot-2026-12-29")
include(joinpath(DATA, "scripts", "protocol.jl"))
function rows(file)
    lines = split.(readlines(joinpath(RECORD, file)), '\t')
    return [Dict(zip(lines[1], l)) for l in lines[2:end]]
end
sha(path) = bytes2hex(open(sha256, path))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "11a Jafari: the pilot record" setup = [JafariRecordSetup] tags = [
    :pottsmodels, :core,
] begin
    prov = TOML.parsefile(joinpath(RECORD, "provenance.toml"))
    @test prov["tier"] == "pilot" && !prov["dirty"]
    for f in ("runs.tsv", "series.tsv", "verdicts.tsv")
        @test sha(joinpath(RECORD, f)) == prov["sha256"][f]
    end
    for line in readlines(joinpath(RECORD, "SHA256SUMS"))
        hash, file = split(line)
        @test sha(joinpath(RECORD, file)) == hash
    end
    @test Set(keys(prov["seeds"])) == Set(key.(jobs(:pilot)))
    # the verdict of each target again, from the values of the runs
    runs, verdicts = rows("runs.tsv"), rows("verdicts.tsv")
    result = Dict(r["target"] => r["result"] for r in verdicts)
    for (id, q, _, lo, hi, _) in TARGETS
        x = [
            parse(Float64, r["value"]) for r in runs
                if r["arm"] == "effective" && r["quantity"] == string(q)
        ]
        @test length(x) == 3
        @test result[id] == (lo <= mean(x) <= hi ? "PASS" : "FAIL")
    end
    # what a pilot does not test is parked
    @test all(p -> result[first(p)] == "PARKED", PARKED)
    @test length(jobs(:full)) == 56
end
