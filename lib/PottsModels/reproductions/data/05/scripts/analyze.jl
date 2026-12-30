# Turns the job files of `run.jl` into the record: `<tier>_series.tsv` (hourly series),
# `<tier>_runs.tsv` (one row per job and quantity), `screen.tsv` (the result of the screen)
# or `verdicts.tsv`, the maps of the shown runs, and `provenance.toml`.
#
#   julia --project=lib/PottsModels/test <this file> <out dir> <record dir>
#
# It reads files only and draws nothing at random, so it can be repeated.
using SHA, TOML, Dates
using Statistics: mean, std
using PottsModels.Analysis: welch_test
include(joinpath(@__DIR__, "protocol.jl"))

const T_CRITICAL = 2.1                      # two-sided 5 % of the t distribution, 18 d.o.f.

function read_table(path)
    lines = split.(readlines(path), '\t')
    names = Symbol.(lines[1])
    M = reduce(vcat, (permutedims(parse.(Float64, l)) for l in lines[2:end]))
    return NamedTuple{Tuple(names)}(Tuple(eachcol(M)))
end
# the value of a column at an hour, or NaN when the run ended before
at(s, x, h) = (i = findfirst(==(round(Int, h * HOUR)), s.mcs); i === nothing ? NaN : x[i])

function quantities(s)
    # a tip cell that is gone keeps its last distance
    tip = collect(s.tip_x)
    for i in 2:length(tip)
        tip[i] == 0 && (tip[i] = tip[i - 1])
    end
    advance = tip .- tip[1]
    q = Pair{Symbol, Float64}[]
    for h in (2, 4, 5, 6, 8, 10, 12, 14)
        push!(q, Symbol(:speed_, h) => at(s, advance, h) / h)
    end
    push!(
        q, :advance_14 => at(s, advance, 14), :front_14 => at(s, s.front_x, 14),
        :thickness_8 => at(s, s.thickness, 7.8), :thickness_14 => at(s, s.thickness, 14),
        :length_8 => at(s, s.cell_length, 7.8), :area_8 => at(s, s.area, 7.8),
        :cells_2 => at(s, s.cells, 2), :cells_4 => at(s, s.cells, 4),
        :recruited_12 => at(s, s.recruited, 12.5), :recruited_14 => at(s, s.recruited, 14),
        :parts_14 => at(s, s.parts, 14), :branches_14 => at(s, s.branches, 14),
        :loops_14 => at(s, s.loops, 14),
        :arrival => s.arrival[1] > 0 ? s.arrival[1] / HOUR : NaN,
        :divisions => s.divisions[1],
        :degraded_14 => s.matrix[1] - at(s, s.matrix, 14)
    )
    return q
end
fmt(x) = isnan(x) ? "NaN" : isinf(x) ? string(x) : string(round(x; sigdigits = 4))
mean_sd(x) = "$(fmt(mean(x))) ± $(fmt(std(x))) (n = $(length(x)))"
differ(a, b) = welch_test(a, b; z = T_CRITICAL).beyond

struct Runs
    q::Dict{Tuple{String, Symbol}, Vector{Float64}}
end
(r::Runs)(arm, name) = r.q[(arm, name)]

function collect_tier(tier, out, record)
    J = jobs(tier)
    paths = Dict(key(j) => joinpath(out, string(tier), key(j) * ".tsv") for j in J)
    missing_jobs = [k for (k, p) in paths if !isfile(p)]
    isempty(missing_jobs) || error("$tier: $(length(missing_jobs)) jobs miss")
    q = Dict{Tuple{String, Symbol}, Vector{Float64}}()
    open(joinpath(record, "$(tier)_series.tsv"), "w") do series
        open(joinpath(record, "$(tier)_runs.tsv"), "w") do runs
            for (i, j) in enumerate(J)
                lines = readlines(paths[key(j)])
                i == 1 && println(series, "arm\trep\t", lines[1])
                foreach(
                    l -> println(series, j.arm, '\t', j.rep, '\t', _short(l)),
                    lines[2:end]
                )
                values = quantities(read_table(paths[key(j)]))
                i == 1 && println(runs, "arm\trep\tseed\t", join(first.(values), '\t'))
                println(runs, join((j.arm, j.rep, j.seed, fmt.(last.(values))...), '\t'))
                for (name, v) in values
                    push!(get!(q, (j.arm, name), Float64[]), v)
                end
            end
        end
    end
    return Runs(q)
end
_short(line) = join((fmt(parse(Float64, x)) for x in split(line, '\t')), '\t')

function screen(r, record)
    misses(a) = count(((_, q, lo, hi),) -> !(lo <= mean(r(a, q)) <= hi), SCREEN_TARGETS)
    names = first.(SCREEN)
    n = misses.(names)
    chosen = names[argmin(n[1:(end - 2)])]
    open(joinpath(record, "screen.tsv"), "w") do io
        println(io, "candidate\t", join(first.(SCREEN_TARGETS), '\t'), "\tmisses\tstate")
        for (a, k) in zip(names, n)
            state = a == chosen ? "chosen" : a in names[(end - 1):end] ? "reported" : ""
            values = (fmt(mean(r(a, t[2]))) for t in SCREEN_TARGETS)
            println(io, join((a, values..., k, state), '\t'))
        end
    end
    print(read(joinpath(record, "screen.tsv"), String))
    return nothing
end

function verdicts(r, record)
    rows = NTuple{7, String}[]
    source = Dict(c[1] => c[3] for c in COMPARISONS)
    rule = Dict(c[1] => c[2] for c in COMPARISONS)
    row!(id, paper, ours, tolerance, src, required, ok) =
        push!(rows, (id, paper, ours, tolerance, src, required, ok ? "PASS" : "FAIL"))
    for (id, arm, name, paper, lo, hi, src) in TARGETS
        x = r(arm, name)
        # a run that never shows the quantity (no arrival) counts against the target
        seen = filter(!isnan, x)
        ours = isempty(seen) ? "not seen (n = $(length(x)))" :
            length(seen) < length(x) ? "$(fmt(mean(seen))), in $(length(seen)) of \
                $(length(x)) runs" : mean_sd(x)
        ok = length(seen) == length(x) && lo <= mean(x) <= hi
        row!(id, fmt(paper), ours, "$(fmt(lo)) to $(fmt(hi))", src, "", ok)
    end
    compare!(id, paper, ours, ok) = row!(id, paper, ours, rule[id], source[id], "", ok)

    v = [mean(r("baseline", Symbol(:speed_, h))) for h in (2, 4, 6, 8, 10, 12, 14)]
    compare!(
        "V1d speed falls from 2 h to 14 h", "14.9 to 10.0", join(fmt.(v), ", "),
        issorted(v; rev = true)
    )
    arm(ρ) = ρ == 0.4 ? "baseline" : "rho_$ρ"
    grid = [ρ for ρ in RHOS if 0.1 <= ρ <= 0.8]
    speed = [mean(r(arm(ρ), :speed_14)) for ρ in grid]
    best = grid[argmax(speed)]
    compare!("V6a density of the fastest sprout", "0.35", "$best ($(fmt(maximum(speed))) \
        μm/h)", 0.3 <= best <= 0.4)
    early = [mean(r(arm(ρ), :speed_5)) for ρ in grid]
    first_best = grid[argmax(early)]
    compare!(
        "V6c density of the fastest sprout at 5 h", "0.35",
        "$first_best ($(fmt(maximum(early))) μm/h)", 0.3 <= first_best <= 0.4
    )
    ratio = mean(r(arm(0.35), :speed_14)) / mean(r(arm(0.8), :speed_14))
    compare!("V6b speed at ρ = 0.35 over ρ = 0.8", "1.6", fmt(ratio), ratio > 1.3)
    branched = [mean(r(arm(ρ), :branches_14) .> 0) for ρ in RHOS]
    peak = RHOS[argmax(branched)]
    share = fmt(100 * maximum(branched))
    compare!(
        "V7a density with the most branches", "0.2", "$peak ($share % of runs)",
        0.15 <= peak <= 0.3
    )
    dense = reduce(vcat, r(arm(ρ), :branches_14) .> 0 for ρ in RHOS if ρ >= 0.4)
    compare!("V7b runs with a branch at ρ ≥ 0.4", "0", "$(count(dense)) of \
        $(length(dense))", mean(dense) <= 0.1)
    others = maximum(branched[collect(RHOS) .>= 0.4])
    compare!(
        "V7c the peak of V7a is above every ρ ≥ 0.4", "above",
        "$share % against up to $(fmt(100 * others)) %", maximum(branched) > others
    )
    angle(name, ρ) = r("aligned$(name)_$ρ", :speed_14)
    pair(ρ) = "$(fmt(mean(angle("90", ρ)))) against $(fmt(mean(angle("0", ρ)))) μm/h"
    q = mean(angle("90", 0.4)) / mean(angle("0", 0.4))
    compare!(
        "V10a 90° over 0°, ρ = 0.4", "0.55", "$(fmt(q)): $(pair(0.4))",
        0.4 <= q <= 0.75 && differ(angle("0", 0.4), angle("90", 0.4))
    )
    compare!(
        "V10b 90° below 0°, ρ = 0.6", "below", pair(0.6),
        mean(angle("90", 0.6)) < mean(angle("0", 0.6)) &&
            differ(angle("0", 0.6), angle("90", 0.6))
    )
    compare!(
        "V10c no effect of the angle, ρ = 0.2", "no strong effect", pair(0.2),
        !differ(angle("0", 0.2), angle("90", 0.2))
    )
    n = Dict(c => mean(r("cords_$c", :recruited_12)) for c in 'A':'E')
    compare!(
        "V11f order of the recruited cells", "3, 11, 15, 19, 19",
        join((fmt(n[c]) for c in "CBADE"), ", "),
        n['C'] < n['B'] < n['A'] < min(n['D'], n['E'])
    )
    gain(ρ) = 100 * (mean(r("degrade_$ρ", :speed_14)) / mean(r(arm(ρ), :speed_14)) - 1)
    compare!(
        "V12a degradation, ρ = 0.7", "+37 %", "$(fmt(gain(0.7))) %",
        20 <= gain(0.7) <= 55
    )
    compare!(
        "V12b degradation, ρ = 0.2", "slightly slower", "$(fmt(gain(0.2))) %",
        gain(0.2) < 0
    )
    b = count(>(0), r("degrade_0.4", :branches_14))
    compare!(
        "V14 branches with degradation, ρ = 0.4", "one example",
        "$b of 10 runs", b >= 1
    )
    without = count(>(0), r("baseline", :branches_14))
    compare!(
        "V14b more runs with a branch than without", "more",
        "$b against $without of 10 runs", b > without
    )
    χ = [1.0e4, 2.8e5, 5.5e5, 8.3e5, 1.11e6, 1.4e6]
    s = [mean(r(x == 1.11e6 ? "baseline" : "chi_$x", :speed_14)) for x in χ]
    k = findfirst(>=(maximum(s) / 2), s)
    half = k == 1 ? χ[1] :
        χ[k - 1] + (χ[k] - χ[k - 1]) * (maximum(s) / 2 - s[k - 1]) / (s[k] - s[k - 1])
    compare!("V15 half of the full speed at χ", "8e5 to 9e5", "$(fmt(half)); speeds \
        $(join(fmt.(s), ", "))", 7.0e5 <= half <= 1.0e6)
    w = [mean(r(a, :speed_14)) for a in ("kT_0.25", "baseline", "kT_11.0")]
    compare!(
        "V16a speed rises with kT", "rises", join(fmt.(w), ", "),
        issorted(w) && allunique(w)
    )
    a = mean(r("Jem_200.0", :advance_14))
    compare!("V16b no migration at J_em = 200", "immobile", "$(fmt(a)) μm", a < 10)
    c1, c2 = ((r("baseline", x), r("random_clock", x)) for x in (:speed_14, :recruited_14))
    compare!(
        "V18 random clocks change nothing", "no difference",
        "$(fmt(mean(c1[2]))) against $(fmt(mean(c1[1]))) μm/h, $(fmt(mean(c2[2]))) against \
        $(fmt(mean(c2[1]))) cells", !differ(c1...) && !differ(c2...)
    )
    for a in CONTROLS
        x = r(a, :speed_14)
        row!(
            "$a: the tip advances at ≥ 7.5 μm/h", "—", mean_sd(x), "≥ 7.5", "Fig. 8",
            "FAIL", mean(x) >= 7.5
        )
    end
    for (a, what) in (
            ("control_scrambled", "the same ρ without fibers"),
            ("control_no_recruitment", "a single cell (Video S2)"),
        )
        push!(rows, ("$a: $what, speed (μm/h)", "—", "$(mean_sd(r(a, :speed_14))) against \
            $(mean_sd(r("baseline", :speed_14)))", "none", "—", "", "reported"))
    end
    foreach(((id, why),) -> push!(rows, (id, "—", "—", why, "", "", "PARKED")), PARKED)
    open(joinpath(record, "verdicts.tsv"), "w") do io
        println(io, "target\tpaper\tours\ttolerance\tsource\trequired\tresult")
        foreach(x -> println(io, join(x, '\t')), rows)
    end
    return print(read(joinpath(record, "verdicts.tsv"), String))
end

# the maps that the page draws
const SHOWN = [
    "rho_0.05", "rho_0.2", "rho_0.25", "rho_0.6", "rho_0.7", "rho_0.975", "baseline",
    "cords_A", "cords_B", "cords_C", "cords_D", "cords_E", "degrade_0.4", "degrade_0.975",
]

function main(out, record)
    mkpath(record)
    screen(collect_tier(:screen, out, record), record)
    "--screen-only" in ARGS && return nothing
    verdicts(collect_tier(:full, out, record), record)
    for a in SHOWN, ext in ("kinds", "cells")
        from = joinpath(out, "full", "$(a)_r01.$ext")
        cp(from, joinpath(record, "$a.$ext"); force = true)
    end
    root = normpath(joinpath(@__DIR__, ntuple(_ -> "..", 6)...))
    sha(p) = bytes2hex(open(sha256, p))
    model = joinpath(root, "lib", "PottsModels", "src", "bauer2009.jl")
    changes(args...) = !isempty(git("status", "--porcelain", "--", args...))
    git(args...) = readchomp(`git -C $root $args`)
    tables = sort(filter(f -> f != "provenance.toml", readdir(record)))
    prov = Dict(
        "tier" => "full", "date" => string(today()), "commit" => git("rev-parse", "HEAD"),
        "dirty" => changes("src", "lib/PottsModels/src"),
        "julia" => string(VERSION), "cpu" => strip(Sys.cpu_info()[1].model),
        "algorithm" => "SequentialCPM(; skip_interior = true), Float64, 1 thread",
        "field_solver" => "BackwardEuler, one multigrid cycle and one Newton iteration",
        "manifest_sha256" => sha(joinpath(root, "Manifest.toml")),
        "seeds" => Dict(
            string(tier) => Dict(key(j) => j.seed for j in jobs(tier))
                for tier in (:screen, :full)
        ),
        "sha256" => merge(
            Dict("scripts/$f" => sha(joinpath(@__DIR__, f)) for f in readdir(@__DIR__)),
            Dict(f => sha(joinpath(record, f)) for f in tables),
            Dict(
                "src/bauer2009.jl" => sha(model)
            )
        )
    )
    open(joinpath(record, "provenance.toml"), "w") do io
        TOML.print(io, prov; sorted = true)
    end
    return nothing
end
main(ARGS[1], ARGS[2])
