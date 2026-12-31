# The whole suite: each module in a process of its own, one after another, and then the
# figures.
#
#     julia benchmark/paper/run_all.jl --backend rocm --require-gpu --out <dir>
#     julia benchmark/paper/run_all.jl --backend cpu --smoke --out <dir>
#
# The options of the modules (common.jl) are passed on. `--modules 01,03` runs only these,
# `--threads <n>` sets Julia's threads for the ensemble modules (default: half of the CPUs)
# and `--no-plots` leaves the figures out, and with them the installation of CairoMakie.
# `--jobs <n>` runs up to `n` modules at once, for a smoke run only: two timed modules would
# disturb each other. The exit code is 1 when a module failed.
include("common.jl")

# One process: the script, its threads (`:one` or `:many`, or `:device`, which is one on the
# CPU and many beside a GPU, whose batches use a queue per thread), the panels of this pass
# (`nothing`: all), and more options
struct Pass
    id::String
    script::String
    threads::Symbol
    panels::Union{Nothing, Vector{String}}
    options::Vector{String}
end
Pass(id, script, threads; panels = nothing, options = String[]) =
    Pass(id, script, threads, panels, options)
# 06 comes last, and its panel `ttfx` last in it: no timed run follows the child processes
# of that panel (D-291)
const PASSES = [
    Pass("01", "01_single_run_scaling.jl", :one),
    Pass("02", "02_ensemble_batched.jl", :many),
    # HIP reads its queue count once, so the runs on 4 queues are a pass of their own
    Pass(
        "02", "02_ensemble_batched.jl", :many; panels = ["threads"],
        options = ["--hw-queues", "4", "--tag", "hwq4"]
    ),
    Pass("03", "03_model_zoo_atlas.jl", :one),
    Pass("04", "04_subcellular_and_pde_solvers.jl", :one),
    Pass("05", "05_streaming_io_and_checkpoints.jl", :many),
    Pass("07", "07_concurrency_pareto_and_kinetics.jl", :many),
    Pass(
        "06", "06_compiler_ablation_and_remake.jl", :many; panels = ["remake"],
        options = ["--tag", "scan"]
    ),
    Pass(
        "06", "06_compiler_ablation_and_remake.jl", :device;
        panels = ["waterfall", "precision", "cuda", "ttfx"]
    ),
]
const IDS = unique(p.id for p in PASSES)
four_queues(p::Pass) = "--hw-queues" in p.options

# The passes of a run, each with its options: those of the user's `--modules` and
# `--panels`. The pass on 4 queues is for ROCm only
function plan(ids, opts, rest, backend)
    out = Tuple{Pass, Vector{String}}[]
    for p in PASSES
        p.id in ids || continue
        four_queues(p) && backend != "rocm" && continue
        more = copy(p.options)
        if p.panels !== nothing
            on = haskey(opts, "panels") ? split(opts["panels"], ',') : p.panels
            mine = filter(in(on), p.panels)
            isempty(mine) && continue
            append!(more, ["--panels", join(mine, ',')])
        end
        # (the last one of a repeated option counts)
        push!(out, (p, [rest; more]))
    end
    return out
end

# the overlays that a run needs: Makie's only for the figures
overlays(backend, own) = haskey(own, "no-plots") ? [backend] : [backend, "plot"]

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
    haskey(opts, "tag") && throw(PaperBench.UsageError("run_all sets --tag itself"))
    ids = haskey(own, "modules") ? split(own["modules"], ',') : IDS
    all(in(IDS), ids) ||
        throw(PaperBench.UsageError("--modules is a list of 01 to 07"))
    many = parse(Int, get(own, "threads", string(max(Sys.CPU_THREADS ÷ 2, 1))))
    backend = PaperBench.GPUEnv.resolve_backend(
        get(opts, "backend", "auto"); require_gpu = haskey(opts, "require-gpu")
    )
    passes = plan(ids, opts, rest, backend)
    # before the first module runs, not after hours
    for (p, options) in passes
        o = PaperBench.parse_args(options)
        PaperBench.refuse_finished(
            PaperBench.out_dir(o["out"]), PaperBench.stem(splitext(p.script)[1], o), o
        )
    end
    jobs = parse(Int, get(own, "jobs", "1"))
    jobs == 1 || haskey(opts, "smoke") ||
        throw(PaperBench.UsageError("--jobs is for a smoke run: timed modules run alone"))
    # one process prepares the packages before the modules load them
    for name in overlays(backend, own)
        PaperBench.GPUEnv.precompile!(name; dir = get(opts, "env-dir", nothing))
    end
    failed = String[]
    asyncmap(passes; ntasks = jobs) do (p, options)
        one = p.threads === :one || (p.threads === :device && backend == "cpu")
        t = one ? 1 : many
        what = join([p.script; p.options], ' ')
        println("\n== ", what, " (", t, t == 1 ? " thread)" : " threads)")
        cmd = `$(Base.julia_cmd()) --startup-file=no -t $t $(joinpath(@__DIR__, p.script))
            $options`
        success(run(ignorestatus(cmd))) || push!(failed, what)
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
abspath(PROGRAM_FILE) == (@__FILE__) && exit(main(ARGS))
