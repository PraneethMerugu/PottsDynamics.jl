# Applies the pre-registered rules of protocol.jl to the runs of one stage and prints the
# tables; also written to <out>/<stage>_<alg>.tsv.
#
#   julia --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/13/scripts/evaluate.jl <stage> --out <dir> \
#       [--alg seq|cb|rocm] [the --chord, --shell, --conventions, --reps, --warmup and
#       --measure of run.jl]
#
# Every run of the stage must exist: a partial stage is an error, not a verdict.
using Serialization
include(joinpath(@__DIR__, "protocol.jl"))
const P = Protocol13
const STAGE = ARGS[1]
function option(name, default)
    i = findfirst(==("--$name"), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
const OUT, ALG = abspath(expanduser(option("out", "."))), option("alg", "seq")
const CONVENTIONS = Tuple(split(option("conventions", "c2,c1"), ','))
const JOBS = P.jobs(
    STAGE; chord = option("chord", "unit"), shell = option("shell", "n12"),
    conventions = CONVENTIONS,
    (k => parse(Int, option(String(k), "")) for k in P.LENGTHS if "--$k" in ARGS)...
)
file(j) = joinpath(OUT, "jobs", ALG, j.key * ".jls")
const MISSING = [j.key for j in JOBS if !isfile(file(j))]
isempty(MISSING) ||
    error("$(length(MISSING)) of $(length(JOBS)) runs are missing, first $(first(MISSING))")
const RECORDS = Dict(j.key => deserialize(file(j)) for j in JOBS)
length(unique(r.commit for r in values(RECORDS))) == 1 || error("runs of several commits")
all(j -> RECORDS[j.key].job == j, JOBS) || error("a run file holds another job")
const RES = Dict(k => r.result for (k, r) in RECORDS)

function table(rows, name = STAGE)
    lines = [join(keys(first(rows)), '\t'); [join(values(r), '\t') for r in rows]]
    foreach(println, lines)
    write(joinpath(OUT, "$(name)_$ALG.tsv"), join(lines, '\n') * "\n")
    return rows
end
if STAGE == "theta"
    rows = table(P.theta_table(JOBS, RES))
    alive = [r.chord for r in rows if r.survives]
    println("S-S1 survivors: ", isempty(alive) ? "none" : join(alive, ", "))
elseif STAGE == "shell"
    rows = table(P.shell_table(JOBS, RES))
    println("S-S2 winner: ", P.shell_winner(rows))
elseif STAGE == "pin"
    table(P.pin_table(JOBS, RES))
elseif STAGE == "control"
    # against the runs of the shell stage
    other = P.jobs("shell"; chord = option("chord", "unit"))
    at(kind, s) = [
        deserialize(file(j)).result for j in other
            if j.kind === kind && j.shell == option("shell", "n12") && j.segments == s
    ]
    table(P.control_table(JOBS, RES, at(:relax, 12), at(:track, 8)))
elseif STAGE == "population"
    rows, summary = P.population_table(JOBS, RES; conventions = CONVENTIONS)
    table(rows)
    table(summary, "population_summary")
else
    table(P.xi_table(JOBS, RES))
end
