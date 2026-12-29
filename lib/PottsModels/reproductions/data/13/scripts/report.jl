# Writes the committed record of the finished stages: one row per run, the curves of the
# relaxation, the verdicts by the rules of protocol.jl, and the provenance.
#
#   julia --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/13/scripts/report.jl <out of run.jl> <record dir> \
#       [--population seq|cb|rocm --reps <n> --warmup <mcs> --measure <mcs>]
#
# The single-rod stages must be complete. The population runs, if given, are written to
# population.tsv. They get verdicts only at the registered length and number; from a shorter
# run the rows carry `info: pilot` and do not count.
using Serialization, TOML, Printf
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
function read_stage(js, alg = "seq")
    rs = Dict(j.key => deserialize(joinpath(OUT, "jobs", alg, j.key * ".jls")) for j in js)
    all(j -> rs[j.key].job == j, js) || error("a run file holds another job")
    stage = String(first(js).stage)
    COMMITS[stage] = Dict(
        "commit" => only(unique(r.commit for r in values(rs))), "runs" => length(js),
        "alg" => alg, "julia" => string(first(values(rs)).julia),
        "wall_summed_h" =>
            round(sum(r.result["wall"] for r in values(rs)) / 3600; digits = 3),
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
        track_row(j, R[j.key]) for (js, R) in ((THETA, R1), (SHELL, R2), (CONTROL, RC))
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
write_tsv(
    "relaxation.tsv", [
        (;
            mcs = 10 * (i - 1), n12 = d3(CURVES["n12"][i]), n6 = d3(CURVES["n6"][i]),
            n18 = d3(CURVES["n18"][i]), cold = d3(CURVES["cold"][i]),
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
for r in theta
    verdict(
        "S-S1 $(r.chord)", "Direction of the drive read as the $(r.chord) chord",
        "Eq. 9; Fig. 5a", "split frames ≤ 1 % and speed at s = 8 within 30 % of 1.81",
        "split $(f2(100r.split)) %; speed $(join(f2.(r.speed), ", ")) at 10, 100, 1000 MCS",
        r.survives
    )
end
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
for (pin, what, required) in (
        ("frozen", "sites frozen", ""), ("tether", "tethered", ""),
        ("passive", "only not propelled", "FAIL"),
    )
    rs = [r for r in pins if r.pin == pin]
    verdict(
        "S-S5 $pin", "A rod with its head held ($what) folds", "Fig. 3, p.278",
        "drift ≤ √12 and a fold by 1500 MCS in 4 of 5 runs, s = 12 and 16",
        join(["s = $(r.s): $(r.good)/5" for r in rs], "; "), all(r -> r.pass, rs); required
    )
end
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
if "--population" in ARGS
    alg = option("population", "seq")
    lengths = (; (k => parse(Int, option(String(k), "")) for k in P.LENGTHS)...)
    js = P.jobs("population"; conventions = ("c2",), lengths...)
    R = read_stage(js, alg)
    COMMITS["population"]["lengths"] = Dict(String(k) => x for (k, x) in pairs(lengths))
    write_tsv(
        "population.tsv", [
            begin
                r = R[j.key]
                q, late = P.psi(r), r["t"] .> j.warmup
                map(
                    d3, (;
                        density = j.density, segments = j.segments, seed = j.seed,
                        psi = q.mean, steady = q.steady, polar = mean(r["polar"][late]),
                        nematic = mean(r["nematic"][late]),
                        split_frames = mean(>(0), r["split"]),
                    )
                )
            end for j in js
        ]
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
            "replicate_wall_summed_h" => sum(c["wall_summed_h"] for c in values(COMMITS)),
            "speed_interval_mcs" => n12.Δt, "path_length" => n12.Lp, "stage" => COMMITS,
        ); sorted = true
    )
end
foreach(r -> println(rpad(r.id, 13), rpad(r.result, 22), r.value), verdicts)
