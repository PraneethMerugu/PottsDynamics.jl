# Runs one stage of the Starruß calibration and reproduction protocol (protocol.jl).
#
#   julia -t <threads> --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/13/scripts/run.jl <stage> --out <dir> \
#       [--chord unit|raw] [--shell n12|n6|n18] [--conventions c2,c1] \
#       [--alg seq|cb|rocm] [--dry-run] [--pilot <mcs>] [--load <factor>] \
#       [--reps <n>] [--warmup <mcs>] [--measure <mcs>] [--lanes <n>] [--only <regex>]
#
# Stages, in the order of the plan: theta (S-S1), shell (S-S2 and S-S4), pin (S-S5),
# control (V2 and ω = 0), still (clusters at ω = 0), population (S-S3, Fig 8 left), xi (Fig 8 right). `--chord` and `--shell` carry the choices
# of the earlier stages. Run evaluate.jl after each stage.
#
# One run per thread, longest first. `rocm` runs the seeds of a setting as one batch on the
# GPU (`EnsembleBatched`), and `--lanes` settings side by side (4). `--reps`, `--warmup` and
# `--measure` apply to population and xi; without them the runs are as registered (5 runs,
# 20 000 and 50 000 MCS), and with a shorter one they are provisional. Every finished
# run is written to <out>/jobs/<alg>/<key>.jls with the commit and the job. A rerun skips a
# finished run of the same commit and job, and stops when they differ. A run refuses a
# dirty tree. `--dry-run` prints the number of runs and their cost under SequentialCPM, and
# runs nothing; `--load` is the slowdown of a run when every thread is busy (1.7 at 16
# threads on an AMD Ryzen AI Max+ 395). `--pilot <mcs>` runs the first job of every setting
# for that many MCS, prints its cost, and writes nothing.
#
# The kinetics check of CheckerboardCPM against SequentialCPM is benchmark/kinetics/rods.jl;
# run it before any stage with `--alg cb` or `--alg rocm`.
using PottsDynamics, PottsModels, Serialization, Printf
using Statistics: median
include(joinpath(@__DIR__, "protocol.jl"))
const P = Protocol13
const STAGE = ARGS[1]
function option(name, default)
    i = findfirst(==("--$name"), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
const ALG = option("alg", "seq")
ALG in ("seq", "cb", "rocm") || error("--alg must be seq, cb or rocm, got $ALG")
ALG == "rocm" && using AMDGPU
const ONLY = Regex(option("only", ""))                   # a part of a stage, by key
const JOBS = filter(
    j -> occursin(ONLY, j.key), P.jobs(
        STAGE; chord = option("chord", "unit"), shell = option("shell", "n12"),
        conventions = Tuple(split(option("conventions", "c2,c1"), ',')),
        (k => parse(Int, option(String(k), "")) for k in P.LENGTHS if "--$k" in ARGS)...
    )
)
const ROOT = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..", ".."))
git(args...) = readchomp(Cmd(`git $args`; dir = ROOT))
run_one(j; kw...) = if ALG == "seq"
    P.run_job(j; kw...)
elseif ALG == "cb"
    P.run_job(j, CheckerboardCPM(); kw...)
else
    P.run_job(j, CheckerboardCPM(); T = Float32, backend = ROCBackend(), kw...)
end

if "--dry-run" in ARGS
    load = parse(Float64, option("load", "1.7"))
    total = load * sum(P.cost, JOBS)
    @printf(
        "%s: %d runs, %.1f core-h, %.2f h on %d threads; longest run %.1f min\n", STAGE,
        length(JOBS), total / 3600, total / 3600 / Threads.nthreads(), Threads.nthreads(),
        load * maximum(P.cost, JOBS) / 60
    )
elseif "--pilot" in ARGS
    mcs = parse(Int, option("pilot", "1000"))
    first_of = unique(j -> (j.kind, j.chord, j.shell, P.dims(j), get(j, :pin, "")), JOBS)
    for j in first_of
        run_one(j; mcs = 10)                                          # compile
        r = run_one(j; mcs)
        @printf(
            "%-32s %4d × %-4d %8.3f ms/MCS %7.1f ns/attempt  split %.4f\n", j.key,
            P.dims(j)..., 1.0e3 * r["wall"] / mcs, 1.0e9 * r["wall"] / mcs / P.sites(j),
            sum(>(0), r["split"]) / length(r["split"])
        )
    end
else
    out = joinpath(abspath(expanduser(option("out", ""))), "jobs", ALG)
    option("out", "") == "" && error("run.jl: --out <dir> is required")
    commit = git("rev-parse", "HEAD")
    isempty(git("status", "--porcelain")) || error("run.jl: the tree is dirty")
    mkpath(out)
    path(j) = joinpath(out, j.key * ".jls")
    for j in JOBS
        isfile(path(j)) || continue
        old = deserialize(path(j))
        (old.commit == commit && old.job == j) ||
            error("run.jl: $(path(j)) is from another commit or job; use another --out")
    end
    todo = sort([j for j in JOBS if !isfile(path(j))]; by = P.cost, rev = true)
    println("$STAGE: $(length(todo)) of $(length(JOBS)) runs to do")
    foreach(P.system, todo)
    finished = Threads.Atomic{Int}(0)
    function save(j, r)
        tmp = path(j) * ".tmp"
        serialize(tmp, (; commit, job = j, alg = ALG, julia = VERSION, result = r))
        mv(tmp, path(j))
        k = Threads.atomic_add!(finished, 1) + 1
        @printf("%d/%d %s %.0f s\n", k, length(todo), j.key, r["wall"])
        flush(stdout)
        return nothing
    end
    if ALG == "rocm"
        settings = unique(P.setting(j) for j in todo)
        queue = Channel{Any}(length(settings))
        foreach(s -> put!(queue, [j for j in todo if P.setting(j) == s]), settings)
        close(queue)
        @sync for _ in 1:parse(Int, option("lanes", "4"))
            Threads.@spawn for js in queue
                foreach(save, js, P.run_batch(js, ROCBackend()))
            end
        end
    else
        Threads.@threads :greedy for j in todo
            save(j, run_one(j))
        end
    end
end
