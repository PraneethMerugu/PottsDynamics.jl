# The committed record of Model 07 (`reproductions/data/07`): the files are those that the
# provenance names, and the screens' winner and every verdict follow again from the tables
# and the targets of the protocol. The model's own tests are ../bauer2007_tests.jl.

@testsetup module BauerRecordSetup
using Test, TOML, SHA
const DATA = joinpath(@__DIR__, "..", "..", "reproductions", "data", "07")
const RECORD = joinpath(DATA, "sweep-2026-12-29")
include(joinpath(DATA, "scripts", "protocol.jl"))
function rows(file)
    lines = split.(readlines(joinpath(RECORD, file)), '\t')
    return [Dict(zip(lines[1], l)) for l in lines[2:end]]
end
sha(path) = bytes2hex(open(sha256, path))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "07 Bauer: the record" setup = [BauerRecordSetup] tags = [
    :pottsmodels, :core,
] begin
    prov = TOML.parsefile(joinpath(RECORD, "provenance.toml"))
    @test !prov["dirty"]
    for stage in ("screens", "sweep")                           # how it ran (D-146)
        @test keys(prov["execution"][stage]) ⊇
            ("command", "processes", "threads", "start", "finish", "wall_time")
    end
    files = filter(!=("provenance.toml"), readdir(RECORD))
    @test all(f -> prov["sha256"][f] == sha(joinpath(RECORD, f)), files)
    protocol = joinpath(DATA, "scripts", "protocol.jl")
    @test prov["sha256"]["scripts/protocol.jl"] == sha(protocol)
    # the winner of the screens, by the rule of the protocol
    lines = split.(readlines(joinpath(RECORD, "screens.tsv")), '\t')
    passes = [parse(Int, l[end]) for l in lines[2:(end - 1)]]
    n, i = findmax(passes)
    winner = n >= 2 && n > passes[1] ? i : 1
    @test lines[end] == ["winner", string(first(CANDIDATES[winner]))]
    # every registered run is there, with its seed
    js, runs = sweep(last(CANDIDATES[winner])), rows("runs.tsv")
    @test [(string(j.arm), string(j.seed)) for j in js] ==
        [(r["arm"], r["seed"]) for r in runs]
    @test allunique(j.seed for j in [screens(); js])
    x(arm, q) = [
        parse(Float64, r[string(q)]) for r in runs if r["arm"] == string(arm)
    ]
    result = Dict(r["target"] => r["result"] for r in rows("verdicts.tsv"))
    for (id, arm, q, _, lo, hi, _) in TARGETS
        v = x(arm, q)
        ok = !any(isnan, v) && lo <= MEAN(v) <= hi
        @test result[id] == (ok ? "PASS" : "FAIL")
    end
    for (id, _, _, _, required, f) in COMPARISONS
        @test result[id] == (last(f(x)) ? "PASS" : "FAIL")
        isempty(required) || @test result[id] == required       # a control must fail
    end
    @test all(p -> result[first(p)] == "PARKED", PARKED)
    @test length(result) == length(TARGETS) + length(COMPARISONS) + length(PARKED)
end
