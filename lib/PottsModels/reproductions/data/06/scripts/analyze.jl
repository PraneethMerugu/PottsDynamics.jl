# Turns the job files of a run into the record: `series.tsv` (every MCS of every job),
# `runs.tsv` (one row per job and quantity), `verdicts.tsv` and `provenance.toml`.
#
#   julia --project=lib/PottsModels/test <this file> <dir> [--processes n] [--elapsed s]
#
# It reads files only and draws nothing at random, so it can be repeated.
using SHA, TOML
using Statistics: mean
include(joinpath(@__DIR__, "protocol.jl"))

function read_series(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], '\t'))
    M = reduce(vcat, (parse.(Float64, split(l, '\t'))' for l in lines[2:end]))
    return NamedTuple{Tuple(names)}(Tuple(eachcol(M)))
end
days(s) = s.mcs ./ MCS_PER_DAY
# the day on which `y` first reaches `level`, on a logarithmic scale between samples
function crossing(t, y, level)
    i = findfirst(>=(level), y)
    i === nothing && return NaN
    i == 1 && return t[1]
    a, b = log(y[i - 1]), log(y[i])
    return t[i - 1] + (log(level) - a) / (b - a) * (t[i] - t[i - 1])
end
# our day minus the paper's day: the first point of Fig 5a is 26 cells at day 1.76
clock_shift(s) = crossing(days(s), s.viable, 26) - 1.76
function at(s, y, day)
    t = days(s)
    (isnan(day) || day > t[end]) && return NaN
    i = clamp(searchsortedlast(t, day), 1, length(t) - 1)
    return y[i] + (y[i + 1] - y[i]) * (day - t[i]) / (t[i + 1] - t[i])
end
first_day(s, y) = (i = findfirst(>(0), y); i === nothing ? NaN : days(s)[i])

# y = y₀ exp(a (1 − exp(−b t))) by least squares on log y: a line in 1 − exp(−b t) for each
# b of a grid. Returns the initial doubling time log(2)/(a b), in the unit of `t`.
function gompertz_doubling(t, y)
    best = (Inf, NaN)
    z = log.(y)
    for b in exp.(range(log(1.0e-3), log(1.0); length = 2000))
        x = 1 .- exp.(-b .* t)
        dx = x .- mean(x)
        a = sum(dx .* (z .- mean(z))) / sum(abs2, dx)
        err = sum(abs2, z .- mean(z) .- a .* dx)
        err < best[1] && (best = (err, log(2) / (a * b)))
    end
    return best[2]
end
# the first day after 26 cells on which the cell number took more than twice the nominal
# cycle of 12 h to double, over one day
function slowing_day(s)
    t, n = days(s), s.viable
    for i in (MCS_PER_DAY + 1):length(t)
        n[i] >= 26 || continue
        log2(n[i] / n[i - MCS_PER_DAY]) < 1 && return t[i]
    end
    return NaN
end

const SITE = SPACING^3
ball(v) = cbrt(3v / 4π)                             # the radius of a ball of volume v
function quantities(s)
    shift = clock_shift(s)
    q = Pair{Symbol, Float64}[]
    add(k, v) = push!(q, k => v)
    volume = SITE .* s.tumor_sites
    add(:clock_shift, shift)
    for d in (3.76, 5.85, 6, 10, 15, 20)
        add(Symbol(:cells_, replace(string(d), '.' => '_')), at(s, s.viable, d + shift))
    end
    for d in (10, 15, 18, 20)
        add(Symbol(:volume_, d), at(s, volume, d + shift))
        add(Symbol(:diameter_, d), 2ball(at(s, volume, d + shift)))
    end
    add(:quiescent_day, first_day(s, s.quiescent) - shift)
    add(:necrosis_day, first_day(s, s.dead) - shift)
    add(:slowing_day, slowing_day(s) - shift)
    add(:doubling, s.viable[end] > 26 ? 24 * gompertz_doubling(days(s), s.viable) : NaN)
    late = findall(t -> t - shift >= 15, days(s))
    add(:G1_late, isempty(late) ? NaN : mean(100 .* s.G1[late] ./ s.viable[late]))
    add(:S_late, isempty(late) ? NaN : mean(100 .* s.S[late] ./ s.viable[late]))
    onset = findfirst(>(0), s.dead)
    R, C = ball.(volume), ball.(SITE .* s.core_sites)
    add(:onset_diameter, onset === nothing ? NaN : 2R[onset])
    # the plateau: from 100 μm of diameter after the onset on (Fig 7: from 650 μm)
    k = onset === nothing ? Int[] : findall(>=(R[onset] + 50), R)
    add(:rim, isempty(k) ? NaN : mean(R[k] .- C[k]))
    slope = length(k) < 8 ? NaN :
        sum((R[k] .- mean(R[k])) .* (C[k] .- mean(C[k]))) / sum(abs2, R[k] .- mean(R[k]))
    add(:core_slope, slope)
    ends = (:divisions, :shed, :arrest_protein, :arrest_chemistry, :arrest_volume, :viable)
    # the resting cells on the paper's day 20: why they stopped, and in which phase
    resting = at(s, s.quiescent, 20 + shift)
    for c in (:arrest_volume, :arrest_protein, :arrest_chemistry)
        add(Symbol(c, :_20), 100 * at(s, s[c], 20 + shift) / resting)
    end
    add(:resting_G1_20, 100 * at(s, s.quiescent_G1, 20 + shift) / resting)
    add(:wall_day, first_day(s, s.wall_sites) - shift)
    for c in ends
        add(c, s[c][end])
    end
    add(:dead_end, s.dead[end])
    add(:lactate_max, maximum(s.lactate_max))
    add(:radius_end, s.radius[end])
    # cells shed per mm² of surface and hour, over the MCS above the shedding radius
    big = findall(>(300), s.radius)
    area = 4π .* (s.radius[big] ./ 1000) .^ 2
    rate = length(big) < 2 ? NaN :
        (s.shed[big[end]] - s.shed[big[1]]) / (3 * sum(area[2:end]))
    add(:shed_rate, rate)
    return q
end

# The rows of the sensitivity arms have the kind `info`: the status page counts the others.
const HEADER = "arm\ttarget\tpaper\tlow\thigh\tsource\tvalue\tmin\tmax\tn\t" *
    "kind\trequired\tresult"
fmt(x) = isnan(x) ? "NaN" : string(round(x; sigdigits = 4))
function verdict_rows(Q)
    rows = String[]
    add(x...) = push!(rows, join(x, '\t'))
    values_of(arm, k) = [q[k] for (j, q) in Q if j.arm === arm]
    for (arm, (id, k, paper, lo, hi, source)) in TARGETS
        x = values_of(arm, k)
        m = mean(x)                       # NaN, so FAIL, when a replica has no such event
        result = (arm, k) in FITTED ? (lo <= m <= hi ? "FITTED" : "FAIL") :
            lo <= m <= hi ? "PASS" : "FAIL"
        add(
            arm, id, paper, lo, hi, source, fmt(m), fmt(minimum(x)), fmt(maximum(x)),
            length(x), startswith(string(arm), "lactate") ? "info" : "", "", result
        )
    end
    for (id, arm, k, lo, hi) in CONTROLS
        x = values_of(arm, k)
        ok = all(v -> lo <= v <= hi, x)
        add(
            "control", id, "", lo, hi, "protocol", fmt(mean(x)), fmt(minimum(x)),
            fmt(maximum(x)), length(x), "", "PASS", ok ? "PASS" : "FAIL"
        )
    end
    for (id, why) in PARKED
        add("", id, "", "", "", why, "", "", "", 0, "", "", "PARKED")
    end
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = ARGS[1]
    option(name) = ARGS[findfirst(==("--" * name), ARGS) + 1]
    done = jobs()
    file(j, ext) = joinpath(dir, "jobs", key(j) * ext)
    all(j -> isfile(file(j, ".tsv")), done) || error("some jobs have no result")
    S = [j => read_series(file(j, ".tsv")) for j in done]
    Q = [j => Dict(quantities(s)) for (j, s) in S]
    open(joinpath(dir, "series.tsv"), "w") do io
        println(io, "arm\treplica\t", join(keys(S[1][2]), '\t'))
        for j in done, l in readlines(file(j, ".tsv"))[2:end]
            println(io, j.arm, '\t', j.rep, '\t', l)
        end
    end
    open(joinpath(dir, "runs.tsv"), "w") do io
        println(io, "arm\treplica\tquantity\tvalue")
        for (j, s) in S, (k, v) in quantities(s)
            println(io, join((j.arm, j.rep, k, v), '\t'))
        end
    end
    write(
        joinpath(dir, "verdicts.tsv"), join([HEADER; verdict_rows(Q)], '\n') * "\n"
    )
    for f in filter(endswith(".plane"), readdir(joinpath(dir, "jobs")))
        cp(joinpath(dir, "jobs", f), joinpath(dir, f); force = true)
    end
    metas = Dict(key(j) => TOML.parsefile(file(j, ".toml")) for j in done)
    any(m -> m["trial"], values(metas)) && error("a trial is not a record")
    one(k) = only(unique(m[k] for m in values(metas)))
    hash(path) = bytes2hex(open(sha256, path))
    tables = filter(f -> endswith(f, ".tsv") || endswith(f, ".plane"), readdir(dir))
    scripts = filter(endswith(".jl"), readdir(@__DIR__))
    provenance = Dict(
        "commit" => one("commit"), "julia" => one("julia"), "dirty" => false,
        "capacity" => one("capacity"),
        "machine" => Dict(
            "cpu" => one("cpu"), "device" => one("device"), "backend" => one("backend")
        ),
        "algorithm" => "CheckerboardCPM(), Float32",
        "field_solver" => "BackwardEuler(; lower_bound = 0.0), 4 windows of 45 min per MCS",
        "processes" => parse(Int, option("processes")), "threads" => one("threads"),
        "started" => minimum(m["started"] for m in values(metas)),
        "finished" => maximum(m["finished"] for m in values(metas)),
        "wall_s" => parse(Float64, option("elapsed")),
        "manifest_sha256" => one("manifest_sha256"), "random_key" => RUN_KEY,
        "replicas" => Dict(string(a[1]) => collect(1:a[4]) for a in ARMS),
        "retcodes" => Dict(k => m["retcode"] for (k, m) in metas),
        "field_solves" => Dict(k => m["field_solves"] for (k, m) in metas),
        "linear_budget_hits" => Dict(k => m["linear_budget_hits"] for (k, m) in metas),
        "job_wall_s" => Dict(k => m["wall_s"] for (k, m) in metas),
        "sha256" => Dict(f => hash(joinpath(dir, f)) for f in tables),
        "scripts_sha256" => Dict(f => hash(joinpath(@__DIR__, f)) for f in scripts)
    )
    open(joinpath(dir, "provenance.toml"), "w") do io
        TOML.print(io, provenance; sorted = true)
    end
    print(read(joinpath(dir, "verdicts.tsv"), String))
end
