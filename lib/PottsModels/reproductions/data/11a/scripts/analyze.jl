# Turns the job files of a run into the record: `runs.tsv` (one row per job and quantity),
# `series.tsv` (the hourly series), `verdicts.tsv` and `provenance.toml`.
#
#   julia --project=lib/PottsModels/test <this file> <out dir> <tier> [--date yyyy-mm-dd]
#
# It reads files only and draws nothing at random, so it can be repeated.
using SHA, TOML, Dates
using Statistics: mean, std
include(joinpath(@__DIR__, "protocol.jl"))

function read_series(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], '\t'))
    M = reduce(vcat, (parse.(Float64, split(l, '\t'))' for l in lines[2:end]))
    return NamedTuple{Tuple(names)}(Tuple(eachcol(M)))
end
at(s, x, day) = (i = findfirst(==(day * DAY), s.mcs); i === nothing ? NaN : x[i])
first_day(s, x) = (i = findfirst(>(0), x); i === nothing ? NaN : s.mcs[i] / DAY)

# the slope of log2(area) over days 0 to 4, inverted
function doubling_time(s)
    k = findall(<=(4DAY), s.mcs)
    t, y = s.mcs[k] ./ DAY, log2.(s.tumor_sites[k])
    return sum(abs2, t .- mean(t)) / sum((t .- mean(t)) .* (y .- mean(y)))
end
# the mean speed of the farthest active site over `h` hours from the first hour with an
# active cell, in μm/h; NaN when no cell activates or the run ends before
function sprout_speed(s, h)
    i = findfirst(>(0), s.active)
    (i === nothing || i + h > length(s.mcs)) && return NaN
    return (s.tip_um[i + h] - s.tip_um[i]) / h
end
function quantities(s)
    area = SITE_AREA .* s.tumor_sites
    viable = s.migrating .+ s.proliferating .+ s.quiescent
    q = Pair{Symbol, Float64}[]
    for d in 1:6
        push!(q, Symbol(:area_, d) => at(s, area, d))
        push!(q, Symbol(:viable_, d) => at(s, viable, d))
    end
    for d in (2, 3)
        push!(q, Symbol(:diameter_, d) => 2sqrt(at(s, area, d) / π))
    end
    for d in (1.5, 2.5, 4.5, 6.0)
        n = Symbol(:radius_, replace(string(d), '.' => '_'))
        push!(q, n => sqrt(at(s, area, d) / 3.14))        # π ≈ 3.14 in S1 Figure 5
    end
    hypoxia = findfirst(>(0), s.quiescent)
    return push!(
        q, :doubling => maximum(s.mcs) >= 4DAY ? doubling_time(s) : NaN,
        :hypoxia_day => first_day(s, s.quiescent),
        :hypoxia_diameter => hypoxia === nothing ? NaN : 2sqrt(area[hypoxia] / π),
        :necrosis_day => first_day(s, s.necrotic),
        :activation_day => first_day(s, s.active),
        :speed_2h => sprout_speed(s, 2), :speed_10h => sprout_speed(s, 10),
        :n_min => minimum(s.n_min[2:end]), :final_viable => last(viable),
        :final_active => last(s.active), :max_endothelial_pieces =>
            maximum(s.endothelial_pieces)
    )
end
fmt(x) = isnan(x) ? "NaN" : string(round(x; sigdigits = 5))

function main(out, tier, date)
    done = [j for j in jobs(tier) if isfile(joinpath(out, "jobs", key(j) * ".tsv"))]
    all_jobs = length(jobs(tier))
    length(done) == all_jobs || error("$(length(done)) jobs of $all_jobs are done")
    S = Dict(key(j) => read_series(joinpath(out, "jobs", key(j) * ".tsv")) for j in done)
    Q = Dict(k => Dict(quantities(s)) for (k, s) in S)
    open(joinpath(out, "runs.tsv"), "w") do io
        println(io, "arm\tseed\tdays\tquantity\tvalue")
        for j in done, (q, v) in quantities(S[key(j)])
            println(io, join((j.arm, j.seed, j.days, q, fmt(v)), '\t'))
        end
    end
    open(joinpath(out, "series.tsv"), "w") do io
        println(io, "arm\tseed\t", join(keys(first(values(S))), '\t'))
        for j in done, r in zip(S[key(j)]...)
            println(io, j.arm, '\t', j.seed, '\t', join(fmt.(r), '\t'))
        end
    end
    arm(a, q) = [Q[key(j)][q] for j in done if j.arm === a]
    open(joinpath(out, "verdicts.tsv"), "w") do io
        println(io, "target\tpaper\tours\ttolerance\tsource\trequired\tresult")
        for (id, q, paper, lo, hi, source) in TARGETS
            x = arm(:effective, q)
            seen = filter(!isnan, x)
            # a quantity that a run never shows counts against the target
            ok = length(seen) == length(x) && lo <= mean(x) <= hi
            result = ok ? "PASS" : "FAIL"
            sd = length(seen) > 1 ? fmt(std(seen)) : "NaN"
            ours = isempty(seen) ? "not seen (n = $(length(x)))" :
                "$(fmt(mean(seen))) ± $sd (n = $(length(seen)) of $(length(x)))"
            println(
                io,
                join((id, paper, ours, "$lo to $hi", source, "", result), '\t')
            )
        end
        # negative control: no hypoxia with the printed diffusion constant
        x = arm(:printed, :hypoxia_day)
        println(
            io, "control: hypoxia with the printed D_n\t—\t$(count(!isnan, x)) of \
            $(length(x)) runs\tevery run\tFig 6D\tFAIL\t", all(!isnan, x) ? "PASS" : "FAIL"
        )
        # the therapy removes the viable tumor (V11a-10: at most 30 % of the peak in 2 days)
        for a in unique(j.arm for j in done if startswith(string(j.arm), "therapy"))
            r = map(filter(j -> j.arm === a, done)) do j
                s = S[key(j)]
                last(s.tumor_sites) / maximum(s.tumor_sites)
            end
            println(
                io, "V11a-10 $a: final over peak area\t—\t\
                $(fmt(mean(r))) (n = $(length(r)))\t\
                ≤ $(a === :therapy3 ? 0.35 : 0.3)\tS1 Figure 18\t\t",
                mean(r) <= (a === :therapy3 ? 0.35 : 0.3) ? "PASS" : "FAIL"
            )
        end
        for (id, why) in PARKED
            tier === :full && why == "FULL tier only" && continue
            println(io, id, "\t—\t—\t", why, "\t\t\tPARKED")
        end
    end
    root = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..", ".."))
    sha(p) = bytes2hex(open(sha256, p))
    git(args...) = readchomp(`git -C $root $args`)
    prov = Dict(
        "tier" => string(tier), "date" => date, "commit" => git("rev-parse", "HEAD"),
        "dirty" => !isempty(git("status", "--porcelain", "--", "src", "lib")),
        "julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model,
        "algorithm" => "SequentialCPM(; skip_interior = true), Float64",
        "field_solver" => "ExplicitEuler() (automatic substeps); BackwardEuler() in the \
            `printed` arm",
        "manifest_sha256" => sha(joinpath(root, "Manifest.toml")),
        "seeds" => Dict(key(j) => j.seed for j in done),
        "sha256" => merge(
            Dict("scripts/$f" => sha(joinpath(@__DIR__, f)) for f in readdir(@__DIR__)),
            Dict(
                f => sha(joinpath(out, f))
                    for f in ("runs.tsv", "series.tsv", "verdicts.tsv")
            ),
            Dict("src/jafari.jl" => sha(joinpath(root, "lib/PottsModels/src/jafari.jl")))
        )
    )
    open(io -> TOML.print(io, prov; sorted = true), joinpath(out, "provenance.toml"), "w")
    print(read(joinpath(out, "verdicts.tsv"), String))
    return nothing
end
let i = findfirst(==("--date"), ARGS)
    main(ARGS[1], Symbol(ARGS[2]), i === nothing ? string(today()) : ARGS[i + 1])
end
