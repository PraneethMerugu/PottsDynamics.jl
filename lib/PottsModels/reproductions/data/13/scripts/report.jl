# Writes the committed record of the finished stages: one row per run, the curves of the
# relaxation, the verdicts by the rules of protocol.jl, and the provenance.
#
#   julia --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/13/scripts/report.jl <out of run.jl> <record dir> \
#       [--raw <out>] [--population <out> --alg seq|cb|rocm --reps <n> --warmup <mcs>
#       --measure <mcs>] [--long <out>]
#
# The single-rod stages must be complete. The population runs, if given, are written to
# population.tsv. They get verdicts only at the registered length and number; from a shorter
# run the rows carry `info: pilot` and do not count. `--raw` adds the shell stage run with
# `--chord raw`, and `--long` population runs of the registered length, any part of them.
#
# pieces.tsv (pieces.jl) and kinetics_cpu.tsv (benchmark/kinetics/rods.jl) are made by their
# own scripts and must be in the record directory; SEPARATE describes their runs.
using Serialization, TOML, Printf
using SHA: sha256
using Statistics: mean, std
include(joinpath(@__DIR__, "protocol.jl"))
const P = Protocol13
using PottsModels.Analysis: relaxation_fit
const OUT, REC = abspath(ARGS[1]), mkpath(abspath(ARGS[2]))
function option(name, default)
    i = findfirst(==("--$name"), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
const COMMITS = Dict{String, Any}()
const SEEDS = Dict(
    "theta" => "1 to 15", "shell" => "1 to 15 (tracks), 1 to 10 (relaxation)",
    "shell_raw" => "1 to 15 (tracks), 1 to 10 (relaxation)", "pin" => "1 to 5",
    "control" => "1 to 15 (tracks), 1 to 10 (relaxation)", "still" => "1 to 3",
    "population" => "1 to 3", "population_long" => "1 to 3",
)
const SEPARATE = Dict(
    "pieces" => Dict(
        "file" => "pieces.tsv", "script" => "scripts/pieces.jl", "runs" => 12,
        "alg" => "seq", "seeds" => "1 to 6 for each chord", "segments" => 8,
        "mcs" => 20_000, "frame_every_mcs" => 100, "julia" => "1.13.4", "threads" => 6,
        "commit" => "3166c98380fbbbb7890ffa1ab0357aae64bf1d50",
        "note" => "The script was not committed yet at this commit. It is in \
            d65a0248622ee5e38c6b37e07f4c32a8d2289074.",
    ),
    "kinetics_cpu" => Dict(
        "file" => "kinetics_cpu.tsv", "script" => "benchmark/kinetics/rods.jl",
        "arguments" => "24 <out> seq,seq2,w0,w80,cb_cpu", "runs_per_arm" => 24,
        "mcs" => 5000, "rods" => 100, "segments" => 8, "density" => 0.3,
        "julia" => "1.13.4", "threads" => 12,
        "seeds" => "run i of arm a: 313 000 000 + 1 000 000 a + i; start i: \
            113 000 000 + i, and 50 000 more for seq2",
        "commit" => "ac11e991b7275f0212fcf2707445c92c774b06ab",
        "note" => "The tree also had an uncommitted change of a test file.",
    ),
)
function read_stage(js, alg = "seq"; out = OUT, stage = String(first(js).stage))
    rs = Dict(j.key => deserialize(joinpath(out, "jobs", alg, j.key * ".jls")) for j in js)
    all(j -> rs[j.key].job == j, js) || error("a run file holds another job")
    COMMITS[stage] = Dict(
        "commit" => only(unique(r.commit for r in values(rs))), "runs" => length(js),
        "alg" => alg, "julia" => string(first(values(rs)).julia),
        "wall_summed_h" =>
            round(sum(r.result["wall"] for r in values(rs)) / 3600; digits = 3),
        "seeds" => SEEDS[stage],
    )
    return Dict(k => r.result for (k, r) in rs)
end
write_tsv(name, rows) = write(
    joinpath(REC, name),
    join([join(keys(first(rows)), '\t'); [join(values(r), '\t') for r in rows]], '\n') *
        "\n"
)
d3(x) = x isa AbstractFloat ? round(x; sigdigits = 5) : x

const THETA, SHELL, PIN, CONTROL = P.jobs.(("theta", "shell", "pin", "control"))
const R1, R2, R5, RC = read_stage.((THETA, SHELL, PIN, CONTROL))

# the raw chord over every length and neighborhood: not registered, run after S-S1
const RAW = "--raw" in ARGS ? P.jobs("shell"; chord = "raw") : empty(SHELL)
const RR = isempty(RAW) ? empty(R2) :
    read_stage(RAW; out = abspath(option("raw", "")), stage = "shell_raw")

# --- one row per single-rod track --------------------------------------------------------
track_row(j, r) = map(
    d3, (;
        stage = j.stage, chord = j.chord, shell = j.shell, segments = j.segments,
        ω = get(j, :ω, 0.5), seed = j.seed, speed10 = P.speed(r, 10),
        speed100 = P.speed(r, 100), speed1000 = P.speed(r, 1000),
        efficiency90 = P.efficiency(r, 90), efficiency180 = P.efficiency(r, 180),
        efficiency360 = P.efficiency(r, 360), split_frames = mean(>(0), r["split"]),
    )
)
write_tsv(
    "tracks.tsv", [
        track_row(j, R[j.key]) for (js, R) in ((THETA, R1), (SHELL, R2), (RAW, RR), (CONTROL, RC))
            for j in js if j.kind === :track
    ]
)
# --- mean bending energy of the bent rods ------------------------------------------------
relax_mean(js, R) = [mean(R[j.key]["E"][i] for j in js) for i in 1:601]
const BENT = [
    shell => ([j for j in SHELL if j.kind === :relax && j.shell == shell], R2)
        for shell in ("n12", "n6", "n18")
]
const COLD = [j for j in CONTROL if j.kind === :relax]
const CURVES = Dict(k => relax_mean(v...) for (k, v) in [BENT; "cold" => (COLD, RC)])
const BENT_RAW = [j for j in RAW if j.kind === :relax && j.shell == "n12"]
isempty(BENT_RAW) || (CURVES["raw"] = relax_mean(BENT_RAW, RR))
write_tsv(
    "relaxation.tsv", [
        (;
            mcs = 10 * (i - 1), n12 = d3(CURVES["n12"][i]), n6 = d3(CURVES["n6"][i]),
            n18 = d3(CURVES["n18"][i]), cold = d3(CURVES["cold"][i]),
            raw = haskey(CURVES, "raw") ? d3(CURVES["raw"][i]) : NaN,
        ) for i in 1:601
    ]
)
# --- the paths of the first runs, every 100 MCS ------------------------------------------
write_tsv(
    "paths.tsv", [
        (; seed = j.seed, mcs = 100 * (i - 1), x = d3(q[1]), y = d3(q[2]))
            for j in SHELL if j.kind === :track && j.shell == "n12" && j.segments == 12 &&
            j.seed <= 5
            for (i, q) in enumerate(R2[j.key]["com"][1:10:end])
    ]
)

# --- verdicts ----------------------------------------------------------------------------
verdicts = NamedTuple[]
result(ok::Bool) = ok ? "PASS" : "FAIL"
function verdict(id, target, source, rule, value, ok; required = "")
    res = ok isa Bool ? result(ok) : ok
    return push!(verdicts, (; id, target, source, rule, value, required, result = res))
end
f2(x) = @sprintf("%.2f", x)
theta = P.theta_table(THETA, R1)
verdict(
    "S-S1", "One reading of the propulsion direction fits", "Eq. 9; Fig. 5a",
    "split frames ≤ 1 % and speed at s = 8 within 30 % of 1.81 at some interval",
    join(
        [
            "$(r.chord) chord: split $(f2(100r.split)) %, speed $(join(f2.(r.speed), ", "))"
                for r in theta
        ], "; "
    ), any(r -> r.survives, theta)
)
shell = P.shell_table(SHELL, R2)
write_tsv("shells.tsv", [map(d3, Base.structdiff(r, (; E = 0))) for r in shell])
n12 = only(r for r in shell if r.shell == "n12")
verdict(
    "S-S2", "A contact neighborhood that fits Figs. 2 and 5", "p.275",
    "split frames ≤ 1 %, then the lowest score", P.shell_winner(shell),
    any(r -> r.connected, shell)
)
E = CURVES["n12"]
fit = relaxation_fit(0:10:6000, E)
verdict(
    "V1", "A bent rod straightens exponentially", "Fig. 2, p.277",
    "R² of one exponential ≥ 0.9, and the energy at 6000 MCS < 15 % of the start",
    "R² $(f2(fit.r²)); $(f2(E[end])) of $(f2(E[1]))", fit.r² >= 0.9 && E[end] < 0.15E[1]
)
const TRACKS = Dict(
    s => P.select(SHELL, R2; shell = "n12", kind = :track, segments = s) for s in P.SEGMENTS
)
v = Dict(s => mean(r -> P.speed(r, n12.Δt), TRACKS[s]) for s in P.SEGMENTS)
verdict(
    "V4a", "Speed of a single rod", "Fig. 5a, p.279",
    "within 10 % of the paper at s = 3, 4, 8, 16 and 20",
    join(["$(f2(v[s])) ($(P.FIG5A[s]))" for s in (3, 4, 8, 16, 20)], ", "),
    all(s -> abs(v[s] / P.FIG5A[s] - 1) <= 0.1, keys(P.FIG5A))
)
w = [v[s] for s in P.SEGMENTS[2:end]]
verdict(
    "V4b", "Longer rods are slower", "Fig. 5a, p.279", "speed falls from s = 4 to s = 20",
    join(f2.(w), ", "), issorted(w; rev = true)
)
e = Dict(
    s => mean(filter(!isnan, [P.efficiency(r, n12.Lp) for r in TRACKS[s]])) for s in P.SEGMENTS
)
verdict(
    "V5a", "Motion efficiency of a single rod", "Fig. 5b, p.279",
    "within 0.15 (the paper's SD) of its value or range at every s",
    join(f2.([e[s] for s in P.SEGMENTS]), ", "),
    all(s -> P.FIG5B[s][1] - 0.15 <= e[s] <= P.FIG5B[s][2] + 0.15, P.SEGMENTS)
)
verdict(
    "V5b", "Efficiency rises up to κ ≈ 5", "Fig. 5b, p.279", "it rises from s = 3 to s = 6",
    join(f2.([e[s] for s in (3, 4, 5, 6)]), ", "), issorted([e[s] for s in (3, 4, 5, 6)])
)
verdict(
    "V14", "Segments stay connected", "p.279", "split frames ≤ 1 %, all lengths",
    "$(f2(100n12.split)) %", n12.connected
)
pins = P.pin_table(PIN, R5)
write_tsv("pinned.tsv", [map(d3, r) for r in pins])
held(pin) = [r for r in pins if r.pin == pin]
folded(pin) = join(["s = $(r.s): $(r.good)/5" for r in held(pin)], ", ")
verdict(
    "S-S5", "A rod with its head held folds like a snake", "Fig. 3, p.278",
    "head tethered or frozen: drift ≤ √12 and a fold by 1500 MCS in 4 of 5 runs, s = 12, 16",
    "tethered $(folded("tether")); frozen $(folded("frozen"))",
    any(pin -> all(r -> r.pass, held(pin)), ("tether", "frozen"))
)
verdict(
    "S-S5 control", "A free head without propulsion folds and stays", "ours",
    "the rule of S-S5", folded("passive"), all(r -> r.pass, held("passive"));
    required = "FAIL"
)
control = P.control_table(CONTROL, RC, P.select(SHELL, R2; shell = "n12", kind = :relax), TRACKS[8])
write_tsv("control.tsv", [map(d3, r) for r in control])
verdict(
    "V2", "At a low temperature a rod stays bent", "p.277",
    "energy over the last 1000 MCS higher at kT = 0.2 than at 0.8 by > 2 SE",
    "$(f2(control[1].value)) against $(f2(control[1].reference))", control[1].pass
)
verdict(
    "C1", "Without propulsion a rod stays in place", "ours",
    "speed over 1000 MCS above a third of that with propulsion",
    "$(f2(control[2].value)) against $(f2(control[2].reference))", !control[2].pass;
    required = "FAIL"
)

# --- populations -------------------------------------------------------------------------
function psi_row(j, r)
    q, late = P.psi(r), r["t"] .> j.warmup
    return map(
        d3, (;
            density = j.density, segments = j.segments, ω = get(j, :ω, 0.5), seed = j.seed,
            warmup = j.warmup, mcs = j.mcs, psi = q.mean, steady = q.steady,
            polar = mean(r["polar"][late]), nematic = mean(r["nematic"][late]),
            split_frames = mean(>(0), r["split"]),
        )
    )
end
if "--long" in ARGS
    out = abspath(option("long", ""))
    js = filter(
        j -> isfile(joinpath(out, "jobs", "seq", j.key * ".jls")),
        P.jobs("population"; conventions = ("c2",))
    )
    R = read_stage(js; out, stage = "population_long")
    write_tsv("population_long.tsv", [psi_row(j, R[j.key]) for j in js])
    write_tsv(
        "population_long_series.tsv", [
            (; segments = j.segments, seed = j.seed, mcs = t, psi = d3(q))
                for j in js for (t, q) in zip(R[j.key]["t"], R[j.key]["psi"])
        ]
    )
end
if "--population" in ARGS
    alg, out = option("alg", "seq"), abspath(option("population", ""))
    lengths = (; (k => parse(Int, option(String(k), "")) for k in P.LENGTHS)...)
    js = P.jobs("population"; conventions = ("c2",), lengths...)
    R = read_stage(js, alg; out)
    COMMITS["population"]["lengths"] = Dict(String(k) => x for (k, x) in pairs(lengths))
    still = P.jobs("still"; lengths...)
    RS = read_stage(still, alg; out)
    write_tsv(
        "population.tsv",
        [[psi_row(j, R[j.key]) for j in js]; [psi_row(j, RS[j.key]) for j in still]]
    )
    rows, summary = P.population_table(js, R; conventions = ("c2",))
    full = lengths.reps >= 5 && lengths.warmup >= P.WARMUP && lengths.measure >= P.MEASURE
    say(ok) = full ? ok : "info: pilot, $(ok ? "inside" : "outside")"
    for (id, ρ) in (("V8", 0.3), ("V9", 0.2), ("V10", 0.1))
        mine = [r for r in rows if r.density == ρ]
        verdict(
            id, "Largest cluster against κ at $(round(Int, 100ρ)) % density",
            "Fig. 8 left, p.282", "all 8 points within $(P.FIG8_TOLERANCE[ρ])",
            join(["$(f2(r.Ψ)) ($(r.target))" for r in mine], ", "),
            say(all(r -> r.pass, mine))
        )
    end
    s = only(summary)
    verdict(
        "V11", "The critical aspect ratio is about 4 to 5", "p.283",
        "steepest rise in [3.4, 5.2] at every density",
        join(f2.(s.κ_critical), ", "), say(s.critical_ok)
    )
    Ψ(n) = only(r.Ψ for r in rows if r.density == 0.3 && r.segments == n)
    verdict(
        "V13", "Long rods at high density cluster less", "p.283",
        "at 30 %, Ψ at s = 20 below s = 6 and 8", "$(f2(Ψ(20))) against $(f2(Ψ(6))), $(f2(Ψ(8)))",
        say(Ψ(20) < min(Ψ(6), Ψ(8)))
    )
end
write_tsv("verdicts.tsv", verdicts)
open(joinpath(REC, "provenance.toml"), "w") do io
    commits = unique(c["commit"] for c in values(COMMITS))
    TOML.print(
        io, Dict(
            "commit" => COMMITS["shell"]["commit"], "commits" => commits,
            "cpu" => Sys.cpu_info()[1].model, "threads" => 1,
            "runs" => sum(c["runs"] for c in values(COMMITS)),
            "replicate_wall_summed_h" =>
                round(sum(c["wall_summed_h"] for c in values(COMMITS)); digits = 3),
            "speed_interval_mcs" => n12.Δt, "path_length" => n12.Lp, "stage" => COMMITS,
            "separate" => SEPARATE,
            "seeds" => "The random seed of a run is the seed column of its table. Rod \
                starts of the clusters: 13 000 000 + 1000 seed + try, with try = 0, 1, ... \
                until the rods fit.",
            "note" => "The commits are those of the feature branch. A squash merge leaves \
                them out of the main branch; the scripts of the record are in the merge.",
            "sha256" => Dict(
                f => bytes2hex(open(sha256, joinpath(REC, f)))
                    for f in readdir(REC) if endswith(f, ".tsv")
            ),
        ); sorted = true
    )
end
foreach(r -> println(rpad(r.id, 13), rpad(r.result, 22), r.value), verdicts)
