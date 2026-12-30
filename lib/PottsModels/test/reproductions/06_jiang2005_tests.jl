# The committed record of Model 06 (`reproductions/data/06/record-2026-12-30`): the files
# are those that the provenance names, the quantities follow from the series, the verdicts
# from the quantities, and the protocol is the one that was committed before the runs. Then
# the analysis on a made-up spheroid with a known answer. The model's own tests are
# ../jiang_model_tests.jl.

@testsetup module JiangRecordSetup
using Test, TOML, SHA
const DATA = joinpath(@__DIR__, "..", "..", "reproductions", "data", "06")
const RECORD = joinpath(DATA, "record-2026-12-30")
include(joinpath(DATA, "scripts", "analyze.jl"))         # and with it protocol.jl
include(joinpath(DATA, "scripts", "onset.jl"))
filehash(path) = bytes2hex(open(sha256, path))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "06 Jiang: the record follows from its series and the protocol" setup = [
    JiangRecordSetup,
] tags = [:pottsmodels, :core] begin
    prov = TOML.parsefile(joinpath(RECORD, "provenance.toml"))
    # D-146: how the numbers were made
    @test !prov["dirty"] && length(prov["commit"]) == 40
    @test prov["processes"] == 2 && prov["threads"] == 4 && prov["wall_s"] > 0
    @test prov["started"] < prov["finished"]
    @test sort(collect(keys(prov["job_wall_s"]))) == sort(key.(jobs()))
    tables = filter(f -> endswith(f, ".tsv") || endswith(f, ".plane"), readdir(RECORD))
    scripts = "scripts/" .* collect(keys(prov["scripts_sha256"]))
    # the row of the model source is its hash at the commit of the runs: later edits of the
    # model may differ from it, and the page must then say how
    @test Set([tables; scripts; "src/jiang.jl"]) == Set(keys(prov["sha256"]))
    for file in tables
        @test filehash(joinpath(RECORD, file)) == prov["sha256"][file]
    end
    for (file, hash) in prov["scripts_sha256"]
        @test filehash(joinpath(DATA, "scripts", file)) == hash
        @test prov["sha256"]["scripts/$file"] == hash
    end
    # every MCS of every job is in the series, and the quantities follow from it
    lines = split.(readlines(joinpath(RECORD, "series.tsv")), '\t')
    names = Tuple(Symbol.(lines[1][3:end]))
    Q = map(jobs()) do j
        mine = filter(l -> l[1] == string(j.arm) && l[2] == string(j.rep), lines)
        M = reduce(vcat, (parse.(Float64, l[3:end])' for l in mine))
        @test M[:, 1] == 0:(j.days * MCS_PER_DAY)
        j => quantities(NamedTuple{names}(Tuple(eachcol(M))))
    end
    # the names are equal, and the numbers agree to rounding: the last digits of a sum or a
    # logarithm depend on the CPU
    runs = split.(readlines(joinpath(RECORD, "runs.tsv"))[2:end], '\t')
    @test [string.((j.arm, j.rep, k)) for (j, q) in Q for (k, _) in q] ==
        [Tuple(r[1:3]) for r in runs]
    @test all(
        isapprox.(
            [v for (_, q) in Q for (_, v) in q], [parse(Float64, r[4]) for r in runs];
            rtol = 1.0e-12, nans = true
        )
    )
    verdicts = readlines(joinpath(RECORD, "verdicts.tsv"))
    @test verdicts[1] == HEADER
    @test verdicts[2:end] == verdict_rows([j => Dict(q) for (j, q) in Q])
end

@testitem "06 Jiang: the analysis on a made-up spheroid" setup = [
    JiangRecordSetup,
] tags = [:pottsmodels, :core] begin
    # y = 5 exp(3 (1 − exp(−0.05 t))) has the initial doubling time log(2) / 0.15
    t = 1:60
    y = 5 .* exp.(3 .* (1 .- exp.(-0.05 .* t)))
    @test gompertz_doubling(t, y) ≈ log(2) / 0.15 rtol = 1.0e-3
    # a ball whose radius grows by 25 μm per day, with a core 145 μm below its surface from
    # a diameter of 555 μm on, and cells that double every 9 h
    n = 22 * MCS_PER_DAY
    day = (0:n) ./ MCS_PER_DAY
    R = 100 .+ 25 .* day
    sites(r) = 4π / 3 * r^3 / SPACING^3
    dead = R .>= 555 / 2
    core = [d ? sites(r - 145) : 0.0 for (d, r) in zip(dead, R)]
    cells = 2 .^ (24 .* day ./ 9)
    s = (;
        mcs = collect(0.0:n), viable = cells, quiescent = 1.0 .* (day .>= 5),
        dead = 1.0 .* dead, G1 = 0.75 .* cells, S = 0.2 .* cells, tumor_sites = sites.(R),
        core_sites = core, radius = R, lactate_max = zero(R), divisions = cells,
        shed = zero(R), arrest_protein = zero(R), arrest_chemistry = zero(R),
        arrest_volume = 0.25 .* (day .>= 5), quiescent_G1 = 0.75 .* (day .>= 5),
        wall_sites = 1.0 .* (day .>= 21),
    )
    q = Dict(quantities(s))
    shift = 9 * log2(26) / 24 - 1.76
    @test q[:clock_shift] ≈ shift
    @test q[:cells_10] ≈ 2^(24 * (10 + shift) / 9) rtol = 0.01
    @test q[:diameter_10] ≈ 2 * (100 + 25 * (10 + shift)) rtol = 1.0e-3
    @test q[:quiescent_day] ≈ 5 - shift
    @test q[:onset_diameter] ≈ 555 atol = 7
    @test q[:rim] ≈ 145 && q[:core_slope] ≈ 1
    @test q[:G1_late] ≈ 75 && q[:S_late] ≈ 20
    @test q[:arrest_volume_20] ≈ 25 && q[:resting_G1_20] ≈ 75
    @test q[:arrest_protein_20] == q[:arrest_chemistry_20] == 0
    @test q[:wall_day] ≈ 21 - shift
    @test isnan(q[:slowing_day])                    # it never takes 12 h to double
end

@testitem "06 Jiang: the lactate estimates of onset.jl" setup = [JiangRecordSetup] tags = [
    :pottsmodels, :core,
] begin
    # the bound of the text, and the factor of the sensitivity arm before rounding
    @test lactate_bound(0.08, 5.5) ≈ 4.54 atol = 0.005
    @test lactate_bound(0.28, 16.5) ≈ 16.17 atol = 0.005
    @test lactate_factor() ≈ 3.43 atol = 0.005
    @test round(lactate_factor(); digits = 1) == F_LAC
    # no size reaches the threshold of 8 mM: the center value stays below the bound
    @test all(R -> center_lactate(1, R) < lactate_bound(0.08, 5.5), (100, 300, 1000, 3000))
end

@testitem "06 Jiang: the defaults follow the rules of cells.jl" setup = [
    JiangRecordSetup,
] tags = [:pottsmodels, :core] begin
    rows = split.(readlines(joinpath(DATA, "cells.tsv"))[2:end], '\t')
    num(r, k) = parse(Float64, r[k])
    # rule 1: the pair at which a free cell doubles in 3 to 5 MCS, nearest to (10, 3)
    steps(r) = abs(log2(num(r, 2) / 10)) + abs(num(r, 3) - 3)
    free = filter(r -> r[1] == "free cell" && 3 <= num(r, 7) <= 5, rows)
    T_m, γ = (num(argmin(steps, free), k) for k in (2, 3))
    # rule 2: the smallest ε at which every founder has 8 cells after 24 MCS
    grown = filter(rows) do r
        r[1] == "colony" && r[5] == "24" && r[6] == "cells" && num(r, 2) == T_m &&
            num(r, 3) == γ && num(r, 8) >= 8
    end
    ε = minimum(r -> num(r, 4), grown)
    source = strip.(eachline(joinpath(DATA, "..", "..", "..", "src", "jiang.jl")))
    @test all((("T_m", T_m), ("γ", γ), ("ε", ε))) do (name, value)
        "$name = $value" in source
    end
end

@testitem "06 Jiang: the page shows the shipped model and the record's counts" setup = [
    JiangRecordSetup,
] tags = [:pottsmodels, :core] begin
    root = normpath(joinpath(@__DIR__, "..", ".."))
    page = read(joinpath(root, "reproductions", "06_jiang2005.jl"), String)
    source = readlines(joinpath(root, "src", "jiang.jl"))
    for head in ("module JiangFields", "@potts_model Jiang2005 begin")
        i = findfirst(==(head), source)
        block = source[i:findnext(==("end"), source, i)]
        listing = join((isempty(l) ? "#" : "# " * l for l in block), '\n')
        @test occursin("# ```julia\n" * listing * "\n# ```", page)
    end
    rows = split.(readlines(joinpath(RECORD, "verdicts.tsv"))[2:end], '\t')
    counted(arms, result) = count(r -> r[1] in arms && r[13] == result, rows)
    printed, varied = ("printed", "printed_high"), ("lactate", "lactate_high", "stiff")
    @test (counted(printed, "PASS"), counted(printed, "FAIL")) == (8, 17)
    @test [counted(varied, r) for r in ("PASS", "FAIL", "FITTED")] == [19, 24, 1]
    @test all(r -> (r[11] == "info") == (r[1] in varied), rows)
    @test all(r -> r[12] == r[13] == "PASS", filter(r -> r[1] == "control", rows))
    @test occursin("With the printed parameters 8 checks pass and 17 fail.", page)
end
