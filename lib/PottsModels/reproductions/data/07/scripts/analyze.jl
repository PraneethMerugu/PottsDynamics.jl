# Turns the job files of a run into the record.
#
#   julia --project=lib/PottsModels/test <this file> <dir> --screens
#   julia --project=lib/PottsModels/test <this file> <dir> [--date yyyy-mm-dd]
#
# The first form writes `screens.tsv` with the winner of stage 1. The second writes
# `runs.tsv` (the last row of every run), `series.tsv` (the daily means of each arm),
# `verdicts.tsv` and `provenance.toml`. It reads files only and draws nothing at random.
using SHA, TOML, Dates
include(joinpath(@__DIR__, "protocol.jl"))

struct Series
    names::Vector{Symbol}
    rows::Matrix{Float64}
end
function read_series(path)
    lines = readlines(path)
    return Series(
        Symbol.(split(lines[1], '\t')),
        reduce(vcat, (parse.(Float64, split(l, '\t'))' for l in lines[2:end]))
    )
end
column(s::Series, q) = s.rows[:, findfirst(==(q), s.names)]
fmt(x) = x isa AbstractFloat ? string(round(x; sigdigits = 4)) : string(x)
sd(v) = length(v) < 2 ? NaN : sqrt(sum(abs2, v .- MEAN(v)) / (length(v) - 1))
function load(dir, js)
    return Dict(key(j) => read_series(joinpath(dir, "jobs", key(j) * ".tsv")) for j in js)
end

function write_screens(dir)
    js = screens()
    S = load(dir, js)
    x(arm, q) = [column(S[key(j)], q)[end] for j in js if j.arm === arm]
    passes = map(CANDIDATES) do (c, _)
        full, none = Symbol(c, :_full), Symbol(c, :_none)
        d, r = MEAN(x(full, :diameter)), ratio(x, none, full, :diameter)
        v, w = MEAN(x(full, :speed)), MEAN(x(none, :speed))
        checks = (11 <= d <= 18, 1.2 <= r <= 1.5, 5.81 <= v <= 7.87, 4.53 <= w <= 6.13)
        (c, d, r, v, w, count(checks))
    end
    default = last(passes[1])
    n, i = findmax(last, passes)
    winner = n >= 2 && n > default ? passes[i][1] : passes[1][1]
    open(joinpath(dir, "screens.tsv"), "w") do io
        head = ("candidate", "diameter_full", "diameter_ratio", "speed_full", "speed_none")
        println(io, join((head..., "passes"), '\t'))
        foreach(p -> println(io, join(fmt.(p), '\t')), passes)
        println(io, "winner\t", winner)
    end
    return print(read(joinpath(dir, "screens.tsv"), String))
end

function write_record(dir, date)
    winner = Symbol(split(readlines(joinpath(dir, "screens.tsv"))[end], '\t')[2])
    js = sweep(Dict(CANDIDATES)[winner])
    left = [key(j) for j in js if !isfile(joinpath(dir, "jobs", key(j) * ".tsv"))]
    isempty(left) || error("$(length(left)) jobs are not done: $(join(left, ", "))")
    S = load(dir, js)
    x(arm, q) = [column(S[key(j)], q)[end] for j in js if j.arm === arm]
    names = S[key(js[1])].names
    open(joinpath(dir, "runs.tsv"), "w") do io
        println(io, "arm\tseed\t", join(names, '\t'))
        for j in js
            println(io, j.arm, '\t', j.seed, '\t', join(fmt.(S[key(j)].rows[end, :]), '\t'))
        end
    end
    open(joinpath(dir, "series.tsv"), "w") do io
        println(io, "arm\tmcs\tn\tcells\tlength\tlength_sd\tdiameter\tdiameter_sd")
        for arm in unique(j.arm for j in js)
            own = [S[key(j)] for j in js if j.arm === arm]
            for (i, t) in enumerate(column(own[1], :mcs))
                v(q) = [column(s, q)[i] for s in own]
                r = (
                    MEAN(v(:cells)), MEAN(v(:length)), sd(v(:length)), MEAN(v(:diameter)),
                    sd(v(:diameter)),
                )
                println(io, arm, '\t', Int(t), '\t', length(own), '\t', join(fmt.(r), '\t'))
            end
        end
    end
    open(joinpath(dir, "verdicts.tsv"), "w") do io
        println(io, "target\tpaper\tours\ttolerance\tsource\trequired\tresult")
        for (id, arm, q, paper, lo, hi, source) in TARGETS
            v = x(arm, q)
            ours = any(isnan, v) ? "not seen in $(count(isnan, v)) of $(length(v)) runs" :
                "$(fmt(MEAN(v))) ± $(fmt(sd(v))) (SD, n = $(length(v)))"
            ok = !any(isnan, v) && lo <= MEAN(v) <= hi
            row = (id, paper, ours, "$lo to $hi", source, "", ok ? "PASS" : "FAIL")
            println(io, join(row, '\t'))
        end
        for (id, paper, rule, source, required, f) in COMPARISONS
            v, ok = f(x)
            row = (id, paper, fmt(v), rule, source, required, ok ? "PASS" : "FAIL")
            println(io, join(row, '\t'))
        end
        for (id, why) in PARKED
            println(io, join((id, "—", "—", why, "", "", "PARKED"), '\t'))
        end
    end
    root = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..", ".."))
    sha(p) = bytes2hex(open(sha256, p))
    git(args...) = readchomp(`git -C $root $args`)
    tables = filter(f -> endswith(f, ".tsv") || endswith(f, ".cells"), readdir(dir))
    prov = Dict(
        "tier" => "registered sweep", "date" => date, "commit" => git("rev-parse", "HEAD"),
        "dirty" => !isempty(git("status", "--porcelain", "--", "src", "lib")),
        "julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model,
        "algorithm" => "SequentialCPM(), Float64",
        "field_solver" => "BackwardEuler(; linsolve = LatticePCG(; maxiters = 200)); \
            ExplicitEuler(substeps = 1) in the `steep` arm",
        "runs" => length(js) + length(screens()), "winner" => string(winner),
        "manifest_sha256" => sha(joinpath(root, "Manifest.toml")),
        "seeds" => Dict(
            string(a) => [j.seed for j in [screens(); js] if j.arm === a]
                for a in unique(j.arm for j in [screens(); js])
        ),
        "sha256" => merge(
            Dict("scripts/$f" => sha(joinpath(@__DIR__, f)) for f in readdir(@__DIR__)),
            Dict(f => sha(joinpath(dir, f)) for f in tables),
            Dict(
                "src/$f" => sha(joinpath(root, "lib/PottsModels/src", f))
                    for f in ("bauer2007.jl",)
            )
        )
    )
    open(io -> TOML.print(io, prov; sorted = true), joinpath(dir, "provenance.toml"), "w")
    return print(read(joinpath(dir, "verdicts.tsv"), String))
end

if "--screens" in ARGS
    write_screens(ARGS[1])
else
    i = findfirst(==("--date"), ARGS)
    write_record(ARGS[1], i === nothing ? string(today()) : ARGS[i + 1])
end
