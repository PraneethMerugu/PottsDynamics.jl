# The whole suite: each module in a process of its own, one after another, and then the
# figures.
#
#     julia benchmark/paper/run_all.jl --backend rocm --require-gpu --out <dir>
#     julia benchmark/paper/run_all.jl --backend cpu --smoke --out <dir>
#
# The options of the modules (common.jl) are passed on. `--modules 01,03` runs only these,
# `--threads <n>` sets Julia's threads for the ensemble modules (default: half of the CPUs)
# and `--no-plots` leaves the figures out. `--jobs <n>` runs up to `n` modules at once, for
# a smoke run only: two timed modules would disturb each other. The exit code is 1 when a
# module failed.
include("common.jl")

# (prefix, script, how many threads, more options)
const MODULES = [
    ("01", "01_single_run_scaling.jl", :one, String[]),
    ("02", "02_ensemble_batched.jl", :many, String[]),
    ("03", "03_model_zoo_atlas.jl", :one, String[]),
    ("04", "04_subcellular_and_pde_solvers.jl", :one, String[]),
    ("05", "05_streaming_io_and_checkpoints.jl", :many, String[]),
    ("06", "06_compiler_ablation_and_remake.jl", :one, String[]),
    ("07", "07_concurrency_pareto_and_kinetics.jl", :many, String[]),
]
# HIP reads its queue count once, so the runs on 4 queues are a pass of their own
const FOUR_QUEUES = (
    "02", "02_ensemble_batched.jl", :many,
    ["--hw-queues", "4", "--tag", "hwq4", "--panels", "threads"],
)

# the options of this script in `args`, and the others
function own_options(args)
    own, rest = Dict{String, String}(), String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--no-plots"
            own["no-plots"] = "true"
        elseif a in ("--modules", "--threads", "--jobs")
            i < length(args) || throw(PaperBench.UsageError("$a needs a value"))
            own[a[3:end]] = args[i += 1]
        else
            push!(rest, a)
        end
        i += 1
    end
    return own, rest
end

function main(args)
    own, rest = own_options(args)
    opts = PaperBench.parse_args(rest)          # a wrong option stops here
    haskey(opts, "help") && (println(PaperBench.USAGE); return 0)
    haskey(opts, "out") || throw(
        PaperBench.UsageError("run_all needs --out: all modules write into one directory")
    )
    only_these = haskey(own, "modules") ? split(own["modules"], ',') : first.(MODULES)
    all(in(first.(MODULES)), only_these) ||
        throw(PaperBench.UsageError("--modules is a list of 01 to 07"))
    many = parse(Int, get(own, "threads", string(max(Sys.CPU_THREADS ÷ 2, 1))))
    backend = PaperBench.GPUEnv.resolve_backend(
        get(opts, "backend", "auto"); require_gpu = haskey(opts, "require-gpu")
    )
    passes = copy(MODULES)
    backend == "rocm" && !haskey(opts, "smoke") && insert!(passes, 3, FOUR_QUEUES)
    jobs = parse(Int, get(own, "jobs", "1"))
    jobs == 1 || haskey(opts, "smoke") ||
        throw(PaperBench.UsageError("--jobs is for a smoke run: timed modules run alone"))
    # one process prepares the packages before the modules load them
    PaperBench.GPUEnv.precompile!(backend; dir = get(opts, "env-dir", nothing))
    failed = String[]
    asyncmap(filter(p -> p[1] in only_these, passes); ntasks = jobs) do pass
        _, script, threads, more = pass
        t = threads === :one ? 1 : many
        println("\n== ", script, " ", join(more, ' '), " (", t, " threads)")
        cmd = `$(Base.julia_cmd()) --startup-file=no -t $t $(joinpath(@__DIR__, script))
            $rest $more`
        success(run(ignorestatus(cmd))) || push!(failed, script)
    end
    if !haskey(own, "no-plots")
        println("\n== 08_plot_paper_figures.jl")
        plot = joinpath(@__DIR__, "08_plot_paper_figures.jl")
        dir = haskey(opts, "env-dir") ? ["--env-dir", opts["env-dir"]] : String[]
        cmd = `$(Base.julia_cmd()) --startup-file=no $plot $(opts["out"]) $dir`
        success(run(ignorestatus(cmd))) || push!(failed, basename(plot))
    end
    isempty(failed) || println("\nfailed: ", join(failed, ", "))
    return isempty(failed) ? 0 : 1
end
exit(main(ARGS))
