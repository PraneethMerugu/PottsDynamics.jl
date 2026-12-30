# The committed pilot record of Model 11a (`reproductions/data/11a/pilot-2026-12-29`): the
# files are those that the provenance names, and every verdict follows from the runs and the
# protocol. Then the rows of a FULL run, on made-up runs that follow the paper's curves. The
# model's own tests are ../jafari_model_tests.jl.

@testsetup module JafariRecordSetup
using Test, TOML, SHA
using Statistics: mean
const DATA = joinpath(@__DIR__, "..", "..", "reproductions", "data", "11a")
const RECORD = joinpath(DATA, "pilot-2026-12-29")
include(joinpath(DATA, "scripts", "analyze.jl"))         # and with it protocol.jl
function rows(file)
    lines = split.(readlines(joinpath(RECORD, file)), '\t')
    return [Dict(zip(lines[1], l)) for l in lines[2:end]]
end
filehash(path) = bytes2hex(open(sha256, path))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "11a Jafari: the pilot record" setup = [JafariRecordSetup] tags = [
    :pottsmodels, :core,
] begin
    prov = TOML.parsefile(joinpath(RECORD, "provenance.toml"))
    @test prov["tier"] == "pilot" && !prov["dirty"] && prov["threads"] == 2
    for f in ("runs.tsv", "series.tsv", "verdicts.tsv")
        @test filehash(joinpath(RECORD, f)) == prov["sha256"][f]
    end
    for line in readlines(joinpath(RECORD, "SHA256SUMS"))
        hash, file = split(line)
        @test filehash(joinpath(RECORD, file)) == hash
    end
    names = Set(key.(jobs(:pilot)))
    @test Set(keys(prov["seeds"])) == names == Set(keys(prov["job_wall_s"]))
    # the verdicts again, from the values of the runs
    runs, series, verdicts = rows("runs.tsv"), rows("series.tsv"), rows("verdicts.tsv")
    result = Dict(r["target"] => r["result"] for r in verdicts)
    @test length(result) == length(verdicts)
    values_of(arm, q) = [
        parse(Float64, r["value"]) for r in runs
            if r["arm"] == string(arm) && r["quantity"] == string(q)
    ]
    first_ones = [(id, :effective, rest...) for (id, rest...) in TARGETS]
    for (id, arm, q, _, lo, hi, _) in [first_ones; TARGETS_ADDED]
        x = values_of(arm, q)
        @test length(x) == (arm === :effective ? 3 : 1)
        @test result[id] == (lo <= mean(x) <= hi ? "PASS" : "FAIL")
    end
    # the control: no quiescent cell in any hour of the printed arm, and it is required
    # to fail; the therapy: the last area over the largest one
    column(arm, c) = [parse(Float64, r[c]) for r in series if r["arm"] == arm]
    control = only(filter(r -> startswith(r["target"], "control"), verdicts))
    @test all(iszero, column("printed", "quiescent"))
    @test control["result"] == control["required"] == "FAIL"
    area = column("therapy3", "tumor_sites")
    @test (last(area) / maximum(area) <= 0.35) ==
        (result["V11a-10 therapy3: final over peak area"] == "PASS")
    # the speed rises from the first hour to the second in the mean of the runs
    path = mean(1:3) do k
        r = filter(series) do r
            r["arm"] == "effective" && r["seed"] == string(1100 + k)
        end
        i = findfirst(r -> parse(Float64, r["active"]) > 0, r)
        [parse(Float64, r[i + h]["tip_um"]) - parse(Float64, r[i]["tip_um"]) for h in 1:2]
    end
    @test path[2] - 2path[1] > 1
    @test result["V11a-2 largest rise of the sprout speed (μm/h)"] == "FAIL"
    # what a pilot does not test is parked, and rows added later say so
    @test all(p -> result[first(p)] == "PARKED", parked(:pilot))
    @test count(r -> isempty(r["added"]), verdicts) == 29
    count_of(k) = count(r -> r["result"] == k && isempty(r["required"]), verdicts)
    @test (count_of("PASS"), count_of("FAIL"), count_of("PARKED")) == (13, 13, 14)
end

@testitem "11a Jafari: a FULL run has a row for every target" setup = [
    JafariRecordSetup,
] tags = [:pottsmodels, :core] begin
    # the paper's areas (μm²) and counts, with and without angiogenesis (S1 Figures 9, 10)
    days = [0, 1, 2, 3, 4, 5, 8, 12, 13, 15]
    A = [2096, 3968, 7888, 15504, 29952, 45424, 61856, 89408, 146416, 268048]
    A0 = [2096, 3968, 7872, 15584, 30288, 41984, 50960, 73344, 83008, 99152]
    N = [4, 6, 12, 24, 41.5, 53.5, 72.5, 145, 226.5, 381]
    N0 = [4, 6, 12, 24, 39, 46, 58.5, 94, 108, 132]
    function along(y, t)
        i = clamp(searchsortedlast(days, t), 1, length(days) - 1)
        return y[i] + (y[i + 1] - y[i]) * (t - days[i]) / (days[i + 1] - days[i])
    end
    late = Dict(:therapy3 => 3500.0, :therapy5 => 5400.0, :therapy6 => 5800.0)
    function run(job; late = late)
        t = 0.0:(1 / 24):job.days
        plain = job.arm === :no_angio
        start = therapy_start(job.arm)
        area = [along(plain ? A0 : A, x) for x in t]
        start === nothing || (area[t .> start] .= late[job.arm])
        zero_ = zeros(length(t))
        return (;
            mcs = DAY .* t, tumor_sites = area ./ SITE_AREA, migrating = zero_,
            proliferating = [along(plain ? N0 : N, x) for x in t],
            quiescent = 1.0e-9 .* (t .>= 4.3), necrotic = 1.0 .* (t .>= 5),
            active = 1.0 .* (t .>= 4.5), n_min = zero_, V_max = zero_,
            tip_um = [3.65 * 24 * max(x - 4.5, 0) for x in t], endothelial_pieces = zero_,
        )
    end
    done = jobs(:full)
    @test length(done) == 56
    function verdicts(; kw...)
        S = Dict(key(j) => run(j; kw...) for j in done)
        Q = Dict(key(j) => Dict(quantities(S[key(j)], j.arm)) for j in done)
        out = split.(verdict_rows(S, Q, done, :full), '\t')
        @test all(r -> length(r) == length(split(HEADER, '\t')), out)
        return Dict(r[1] => r for r in out)
    end
    v = verdicts()
    result(id) = last(v[id])
    # every target of the spec has a row, and nothing that the tier runs is parked
    ids = Set(first(split(id)) for id in keys(v))
    spec = ["2", "2b", "3", "4", "5", "6", "6b", "7", "8", "9", "9b", "10", "10b", "11"]
    @test issubset("V11a-" .* spec, ids)
    @test !any(r -> occursin("FULL tier", r[4]), values(v))
    # each arm is read by a row
    @test Set(j.arm for j in done) == Set(
        [
            :effective; :printed; [t[2] for t in TARGETS_FULL]
        ]
    )
    # the paper's own curves pass, and the made-up speed is that of high T_V
    for id in keys(v)
        occursin(r"^V11a-(5|6|6b) ", id) && result(id) != "PARKED" || continue
        id == "V11a-6 doubling time days 0–4 (d)" || @test result(id) == "PASS"
    end
    @test result("V11a-3 sprout speed at high T_V, 10 h (μm/h)") == "PASS"
    order = "V11a-10 share of seeds with a smaller plateau for an earlier start"
    for a in keys(late)
        @test result("V11a-10 $a: plateau area, days 10–12 (μm²)") == "PASS"
    end
    @test result(order) == "PASS"
    # a tumor that disappears, as in the pilot, fails the plateau and its order
    v = verdicts(; late = Dict(k => 0.0 for k in keys(late)))
    @test result(order) == "FAIL"
    for d in 2:10
        @test result("V11a-10b area reduction $d days after the start (%)") == "FAIL"
    end
end
