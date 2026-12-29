# Reduces the series of `run.jl` to the committed record of the chemotaxis study:
#
#   julia --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/14c/scripts/analyze.jl <series dir> \
#       <record dir> pilot|full
#
# The record: sets.tsv (one row per set), headings.tsv (Fig 5), velocities.tsv (Figs 3, 4),
# msd.tsv (Fig 6), crr.tsv (Fig 10), paths.tsv (the nucleus tracks, every 200 samples),
# verdicts.tsv and provenance.toml. Copy the output of `solvers.jl` to <record dir> first:
# the provenance lists the SHA-256 of every table there. Notes that are kept by hand (the
# sections `solver_check`, `manifest` and `machine`) survive a rerun.
using Serialization, SHA, TOML
include(joinpath(@__DIR__, "protocol.jl"))
const P = DalCastelProtocol

num(x) = x isa AbstractFloat ? string(round(x; sigdigits = 6)) : string(x)
function table(path, rows)
    isempty(rows) && return nothing
    open(path, "w") do io
        println(io, join(keys(first(rows)), '\t'))
        foreach(r -> println(io, join(num.(values(r)), '\t')), rows)
    end
    return nothing
end

function main(series, record, tier)
    mkpath(record)
    rows, msds = Dict{Any, Any}(), Dict{Any, Any}()
    sets, headings, velocities, msd, paths = (NamedTuple[] for _ in 1:5)
    crr, runs_toml = NamedTuple[], Any[]
    for φ in P.PHIS
        stem = joinpath(series, "$(tier)_$φ")
        isfile(stem * ".toml") || continue
        push!(runs_toml, TOML.parsefile(stem * ".toml"))
        d = deserialize(stem * ".jls")
        for (j, set) in enumerate(d.sets)
            ks = ((j - 1) * d.reps + 1):(j * d.reps)
            ok = filter(k -> d.retcodes[k] == "Success", ks)
            id = (; phi = set[1], lambda = set[2], mu = set[3])
            isempty(ok) && continue
            runs = [P.stationary(d.observables[k], φ) for k in ok]
            a = P.analyze_set(runs, d.every; fit = tier == "full")
            rows[set], msds[set] = a.row, a.msd
            push!(sets, merge(id, a.row, (; ended_early = length(ks) - length(ok))))
            append!(
                headings, [
                    merge(id, (; theta = t, density = x))
                        for (t, x) in zip(a.headings.θ, a.headings.density)
                ]
            )
            append!(velocities, [merge(id, v) for v in a.velocities])
            append!(msd, [merge(id, m) for m in a.msd])
            for (k, r) in enumerate(runs), i in 1:200:length(r.track)
                x = r.track[i] .- r.track[1]
                point = (; rep = k, t = (i - 1) * d.every, x = x[1], y = x[2])
                push!(paths, merge(id, point))
            end
        end
    end
    stem = joinpath(series, "crr_$(P.CRR_SET[1])")
    if isfile(stem * ".toml")
        push!(runs_toml, TOML.parsefile(stem * ".toml"))
        d = deserialize(stem * ".jls")
        ok = findall(==("Success"), d.retcodes)
        runs = [P.stationary(d.observables[k], d.φ) for k in ok]
        crr = P.analyze_crr(runs, P.CRR_LAGS)
    end
    V = P.verdicts(rows, msds, crr)
    for (name, t) in (
            "sets" => sets, "headings" => headings, "velocities" => velocities,
            "msd" => msd, "crr" => crr, "paths" => paths, "verdicts" => V,
        )
        table(joinpath(record, name * ".tsv"), t)
    end
    path = joinpath(record, "provenance.toml")
    kept = isfile(path) ? TOML.parsefile(path) : Dict{String, Any}()
    files = filter(endswith(".tsv"), readdir(record))
    hashes = Dict(f => bytes2hex(sha256(read(joinpath(record, f)))) for f in files)
    toml = merge(kept, Dict("tier" => tier, "batch" => runs_toml, "sha256" => hashes))
    open(io -> TOML.print(io, toml; sorted = true), path, "w")
    for v in V
        println(
            rpad(v.result, 11), rpad(v.id, 26), num(v.value), " ± ", num(v.error),
            "  (paper ", num(v.paper), ", ", v.band, ")"
        )
    end
    return nothing
end
main(ARGS...)
