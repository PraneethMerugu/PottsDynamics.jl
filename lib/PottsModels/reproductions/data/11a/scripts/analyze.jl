# Turns the job files of a run into the record: `runs.tsv` (one row per job and quantity),
# `series.tsv` (the hourly series), `verdicts.tsv` and `provenance.toml`.
#
#   julia --project=lib/PottsModels/test <this file> <out dir> <tier> [--date yyyy-mm-dd]
#       [--note text]
#
# It reads files only and draws nothing at random, so it can be repeated.
using SHA, TOML, Dates
using Statistics: mean, median, std
include(joinpath(@__DIR__, "protocol.jl"))

function read_series(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], '\t'))
    M = reduce(vcat, (parse.(Float64, split(l, '\t'))' for l in lines[2:end]))
    return NamedTuple{Tuple(names)}(Tuple(eachcol(M)))
end
# the value at the hourly sample nearest to `day`, NaN when the run has none within 30 min
function at(s, x, day)
    i = argmin(abs.(s.mcs .- day * DAY))
    return abs(s.mcs[i] - day * DAY) <= 30 ? x[i] : NaN
end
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
# the tip readings of S1 Figure 4, in hours after the first active cell (its first reading,
# at 0.2 h, is below our hourly sampling), as the distance from the tip's start in μm
const READINGS = (1, 2, 4, 6, 8, 10, 12, 14)
function tip_path(s)
    i = findfirst(>(0), s.active)
    short = i === nothing || i + last(READINGS) > length(s.mcs)
    short && return fill(NaN, length(READINGS))
    return [s.tip_um[i + h] - s.tip_um[i] for h in READINGS]
end
# the speed between readings, and the displacement over the time since the start
between(path) = diff([0.0; path]) ./ diff([0; READINGS...])
overall(path) = path ./ READINGS
# the area reduction (%) `d` days after the start of a therapy, from the area at the start
reduction(s, start, d) =
    100 * (1 - at(s, s.tumor_sites, start + d) / at(s, s.tumor_sites, start))
therapy_start(arm) = startswith(string(arm), "therapy") ?
    parse(Int, chopprefix(string(arm), "therapy")) : nothing
function quantities(s, arm)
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
    # past day 6: the FULL tier
    for d in (8, 12, 13, 15)
        maximum(s.mcs) >= d * DAY || continue
        push!(q, Symbol(:area_, d) => at(s, area, d))
        push!(q, Symbol(:viable_, d) => at(s, viable, d))
    end
    for d in (7.6, 9.5, 10.8, 12.9, 13.6, 14.3)
        maximum(s.mcs) >= d * DAY || continue
        n = Symbol(:radius_, replace(string(d), '.' => '_'))
        push!(q, n => sqrt(at(s, area, d) / 3.14))
    end
    start = therapy_start(arm)
    if start !== nothing
        for d in 1:10
            maximum(s.mcs) >= (start + d) * DAY || continue
            push!(q, Symbol(:reduction_, d) => reduction(s, start, d))
        end
        late = findall(t -> 10DAY <= t <= 12DAY, s.mcs)
        isempty(late) || push!(q, :plateau => mean(area[late]))
    end
    path = tip_path(s)
    push!(
        q, :speed_progress => mean(between(path)[3:6]),
        :speed_progress_net => mean(overall(path)[3:6]),
        :speed_10h_median => median(overall(path)[1:6])
    )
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

# --- the rows of verdicts.tsv ----------------------------------------------------------
const HEADER = "target\tpaper\tours\ttolerance\tsource\trequired\tadded\tresult"
row(id, paper, ours, tolerance, source, required, result, added = "") =
    join((id, paper, ours, tolerance, source, required, added, result), '\t')
limit(x) = round(x; sigdigits = 6)
pass(ok) = ok ? "PASS" : "FAIL"
function target_row(id, x, paper, lo, hi, source, added)
    seen = filter(!isnan, x)
    # a quantity that a run never shows counts against the target
    ok = !isempty(x) && length(seen) == length(x) && lo <= mean(x) <= hi
    sd = length(seen) > 1 ? fmt(std(seen)) : "NaN"
    ours = isempty(seen) ? "not seen (n = $(length(x)))" :
        "$(fmt(mean(seen))) ± $sd (n = $(length(seen)) of $(length(x)))"
    return row(id, paper, ours, "$(limit(lo)) to $(limit(hi))", source, "", pass(ok), added)
end
# V11a-2, on the mean path of the runs that sprout: the speed must not rise by more than
# 1 μm/h from one reading to the next
function monotone_row(paths)
    seen = filter(p -> !any(isnan, p), paths)
    rise = isempty(seen) ? NaN : maximum(diff(between(mean(seen))))
    return row(
        "V11a-2 largest rise of the sprout speed (μm/h)", 0.0, fmt(rise), "≤ 1",
        "S1 Figure 4", "", pass(length(seen) == length(paths) && rise <= 1), AFTER_PILOT
    )
end
# rows that compare arms or read an ensemble mean, for the FULL tier
function full_rows(S, arm, runs)
    daily(a, x) = [mean(at(s, x(s), d) for s in runs(a)) for d in 1:15]
    viable(s) = s.migrating .+ s.proliferating .+ s.quiescent
    A, A0 = daily(:effective, s -> s.tumor_sites), daily(:no_angio, s -> s.tumor_sites)
    N, N0 = daily(:effective, viable), daily(:no_angio, viable)
    k = findfirst(d -> A[d] > 1.4A[d - 1], 9:15)
    jump = k === nothing ? NaN : 8.0 + k
    out = [
        row(
            "V11a-6 day of the first daily growth above 40 % after day 8", 12, fmt(jump),
            "10 to 14", "S1 Figure 9", "", pass(10 <= jump <= 14), AFTER_PILOT
        ),
        row(
            "V11a-6 area ratio on day 15, with over without angiogenesis", 2.7,
            fmt(A[15] / A0[15]), "≥ 1.5", "S1 Figure 9", "", pass(A[15] / A0[15] >= 1.5),
            AFTER_PILOT
        ),
        row(
            "V11a-6b days 4–15 with more cells with angiogenesis than without", "12 of 12",
            "$(count(d -> N[d] > N0[d], 4:15)) of 12", "every day", "S1 Figure 10", "",
            pass(all(d -> N[d] > N0[d], 4:15)), AFTER_PILOT
        ),
    ]
    plateau = [arm(a, :plateau) for a in (:therapy3, :therapy5, :therapy6)]
    ordered = mean(plateau[1] .< plateau[2] .< plateau[3])
    push!(
        out, row(
            "V11a-10 share of seeds with a smaller plateau for an earlier start", 1.0,
            fmt(ordered), "≥ 0.8", "S1 Figure 18", "", pass(ordered >= 0.8), AFTER_PILOT
        )
    )
    # V11a-10b: the three starts pooled (the paper does not say which it shows)
    starts = (:therapy3, :therapy5, :therapy6)
    pooled(d) = reduce(vcat, [arm(a, Symbol(:reduction_, d)) for a in starts])
    for d in 2:10
        id = "V11a-10b area reduction $d days after the start (%)"
        r = REDUCTION[d]
        lo, hi = r - 10, r + 10
        push!(out, target_row(id, pooled(d), r, lo, hi, "S1 Figure 19", AFTER_PILOT))
    end
    deepest = argmax([mean(pooled(d)) for d in 1:10])
    push!(
        out, row(
            "V11a-10b day of the largest reduction", 4, deepest, "3 to 6",
            "S1 Figure 19", "",
            pass(3 <= deepest <= 6), AFTER_PILOT
        )
    )
    return out
end
function verdict_rows(S, Q, done, tier)
    arm(a, q) = [get(Q[key(j)], q, NaN) for j in done if j.arm === a]
    runs(a) = [S[key(j)] for j in done if j.arm === a]
    out = [
        target_row(id, arm(:effective, q), paper, lo, hi, source, "")
            for (id, q, paper, lo, hi, source) in TARGETS
    ]
    # negative control: no hypoxia with the printed diffusion constant
    x = arm(:printed, :hypoxia_day)
    push!(
        out, row(
            "control: hypoxia with the printed D_n", "—",
            "$(count(!isnan, x)) of $(length(x)) runs", "every run", "Fig 6D", "FAIL",
            pass(all(!isnan, x))
        )
    )
    # the therapy removes the viable tumor (V11a-10): at most 30 % of the peak within 2
    # days, or 35 % within 3 days for the start on day 3; a shorter run is read at its end
    for a in unique(j.arm for j in done if therapy_start(j.arm) !== nothing)
        window, most = a === :therapy3 ? (3, 0.35) : (2, 0.3)
        r = map(runs(a)) do s
            k = findlast(<=((therapy_start(a) + window) * DAY), s.mcs)
            s.tumor_sites[k] / maximum(s.tumor_sites[1:k])
        end
        push!(
            out, row(
                "V11a-10 $a: final over peak area", "—",
                "$(fmt(mean(r))) (n = $(length(r)))",
                "≤ $most", "S1 Figure 18", "", pass(mean(r) <= most)
            )
        )
    end
    more = tier === :full ? [TARGETS_ADDED; TARGETS_FULL] : TARGETS_ADDED
    for (id, a, q, paper, lo, hi, source) in more
        push!(out, target_row(id, arm(a, q), paper, lo, hi, source, AFTER_PILOT))
    end
    push!(out, monotone_row(tip_path.(runs(:effective))))
    tier === :full && append!(out, full_rows(S, arm, runs))
    for (id, why, _, added) in parked(tier)
        push!(out, row(id, "—", "—", why, "", "", "PARKED", added))
    end
    return out
end

function main(out, tier, date)
    done = [j for j in jobs(tier) if isfile(joinpath(out, "jobs", key(j) * ".tsv"))]
    all_jobs = length(jobs(tier))
    length(done) == all_jobs || error("$(length(done)) jobs of $all_jobs are done")
    S = Dict(key(j) => read_series(joinpath(out, "jobs", key(j) * ".tsv")) for j in done)
    Q = Dict(key(j) => Dict(quantities(S[key(j)], j.arm)) for j in done)
    open(joinpath(out, "runs.tsv"), "w") do io
        println(io, "arm\tseed\tdays\tquantity\tvalue")
        for j in done, (q, v) in quantities(S[key(j)], j.arm)
            println(io, join((j.arm, j.seed, j.days, q, fmt(v)), '\t'))
        end
    end
    open(joinpath(out, "series.tsv"), "w") do io
        println(io, "arm\tseed\t", join(keys(first(values(S))), '\t'))
        for j in done, r in zip(S[key(j)]...)
            println(io, j.arm, '\t', j.seed, '\t', join(fmt.(r), '\t'))
        end
    end
    open(joinpath(out, "verdicts.tsv"), "w") do io
        println(io, HEADER)
        foreach(r -> println(io, r), verdict_rows(S, Q, done, tier))
    end
    # the runs' own metadata: every job at one commit, on a clean tree (the runner's check)
    metafile(j) = joinpath(out, "jobs", key(j) * ".toml")
    meta = Dict(key(j) => TOML.parsefile(metafile(j)) for j in done)
    any(m -> m["trial"], values(meta)) && error("a trial is not a record")
    same(k) = only(unique(m[k] for m in values(meta)))
    root = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..", ".."))
    sha(p) = bytes2hex(open(sha256, p))
    commit = same("commit")
    source = read(`git -C $root show $commit:lib/PottsModels/src/jafari.jl`)
    prov = Dict(
        "tier" => string(tier), "date" => date, "commit" => commit, "dirty" => false,
        "julia" => same("julia"), "cpu" => same("cpu"), "threads" => same("threads"),
        "job_wall_s" => Dict(k => m["wall_s"] for (k, m) in meta),
        "replicate_wall_summed_h" =>
            round(sum(m["wall_s"] for m in values(meta)) / 3600; digits = 2),
        "algorithm" => "SequentialCPM(; skip_interior = true), Float64",
        "field_solver" => "ExplicitEuler() (automatic substeps); BackwardEuler() in the \
            `printed` arm",
        "manifest_sha256" => same("manifest_sha256"),
        "seeds" => Dict(key(j) => j.seed for j in done),
        "sha256" => merge(
            Dict("scripts/$f" => sha(joinpath(@__DIR__, f)) for f in readdir(@__DIR__)),
            Dict(
                f => sha(joinpath(out, f))
                    for f in ("runs.tsv", "series.tsv", "verdicts.tsv")
            ),
            Dict("src/jafari.jl" => bytes2hex(sha256(source)))
        )
    )
    note = option("--note")
    note === nothing || (prov["note"] = note)
    open(io -> TOML.print(io, prov; sorted = true), joinpath(out, "provenance.toml"), "w")
    print(read(joinpath(out, "verdicts.tsv"), String))
    return nothing
end
option(name) = (i = findfirst(==(name), ARGS); i === nothing ? nothing : ARGS[i + 1])
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], Symbol(ARGS[2]), something(option("--date"), string(today())))
end
