# Run by `paper_suite_tests.jl` in a process of its own, for it needs the packages of the
# overlay. `<dir>` holds the atlas of a run on "Fake GPU" with gaps:
#
#     julia benchmark/test/paper_figure_checks.jl <dir>
#
# 1. The rows of module 07 beside a GPU, made here with the module's own functions on a run
#    that only says that it has a GPU. No GPU is used.
# 2. The figures: panels side by side have the same lines, and a host baseline is no GPU.
using Test
const DIR = only(ARGS)
const PAPER_DIR = joinpath(@__DIR__, "..", "paper")

# 08 defines its data at the top level, from the files that exist when it is loaded, so the
# rows of module 07 come first. It loads `common.jl` again, into this module.
module Rows
    include(joinpath(Main.PAPER_DIR, "common.jl"))
    PaperBench.GPUEnv.activate!("cpu")
    using PottsDynamics, PottsModels
    include(joinpath(Main.PAPER_DIR, "measure.jl"))
    include(joinpath(Main.PAPER_DIR, "cases.jl"))
    struct FakeGPU <: KA.GPU end
end

const HOST = String(Rows.PaperBench.BenchMachine.cpu_model())
const RELAXATION = ["seq2", "parts 8, region 1", "parts 8, region 3"]

@testset "rows beside a GPU" begin
    P = Rows.PaperBench
    run = P.Run(
        "07_concurrency_pareto_and_kinetics", Dict{String, String}(), true, 2, 0.5, 1, 2,
        "rocm", 8, "", "all", P.Dates.now(), P.git_state(), String[], DIR,
        Rows.FakeGPU(), nothing, "Fake GPU", 100.0, 0, Dict{String, Int}()
    )
    write(P.csv_path(run), join(P.COLUMNS, ',') * "\n")
    write(P.blocks_path(run), join(P.BLOCK_COLUMNS, ',') * "\n")
    seq, cb = Rows.SequentialCPM(), Rows.CheckerboardCPM()
    @test Rows.on_host(run, seq) && !Rows.on_host(run, cb)
    # a single run asked for with the columns of an ensemble is still one trajectory
    prob = Rows.graner(Float32, 1; seed = 1)
    Rows.bench_solo!(
        run, prob, seq; backend = Rows.KA.CPU(), figure = "5C", panel = "global",
        variant = "Global()", trajectories = 64
    )
    r = only(P.read_csv(P.csv_path(run)))
    @test r[:trajectories] == "1"
    @test (r[:backend], r[:device]) == ("cpu", HOST)
    num(k) = parse(Float64, r[k])
    @test num(:ensemble_mcs_per_s) ≈ 1000 / num(:ms_per_mcs)

    for (i, (variant, alg)) in enumerate(zip(RELAXATION, (seq, cb, cb)))
        cols = (;
            figure = "5A", panel = "relaxation", case = "droplets_2D", variant,
            float_type = "Float32", trajectories = 8, Rows.where_columns(run, alg)...,
        )
        P.row!(
            run; metric = "half_time_ratio", value = 1 + 0.1i, value_lo = 1.0,
            value_hi = 1.5, n_blocks = 8, cols...
        )
        P.row!(run; metric = "half_time", value = 20.0, n_blocks = i == 3 ? 5 : 8, cols...)
    end
    # the last panel of 5C has no "Local()" and the first one no "Simple()"
    for (metric, arms) in (
                ("volume_ratio", ["Global()", "Local()", "no rule"]),
                ("surface_ratio", ["Global()", "Local()", "Simple()", "no rule"]),
                ("accepted_ratio", ["Global()", "no rule"]),
            ), (i, variant) in enumerate(arms)
        P.row!(
            run; figure = "5C", panel = "global", variant, metric, value = 1 + 0.1i,
            value_lo = 1.0, value_hi = 1.5, float_type = "Float32",
            Rows.where_columns(run, cb)...
        )
    end
    rows = P.read_csv(P.csv_path(run))
    @test all(rows) do r
        host = r[:algorithm] == "SequentialCPM"
        (r[:backend], r[:device]) == (host ? ("cpu", HOST) : ("rocm", "Fake GPU"))
    end
    P.finish(run)
end

@testset "the block length of an ensemble" begin
    # 2 s of setup with 0.1 s of noise, and 0.1 ms per MCS: the first trial shows nothing
    noise = Iterators.Stateful(Iterators.cycle([0.1, 0.0, 0.05, -0.05, 0.02]))
    calls = Int[]
    once(n) = (push!(calls, n); 2.0 + popfirst!(noise) + 1.0e-4 * (n - 1))
    n = Rows.ensemble_mcs(once, [once(1) for _ in 1:7], 0.5)
    @test 3000 <= n <= 8000                 # 0.5 s are 5000 MCS
    @test maximum(calls) <= 20_000
    # 10 ms per MCS: the trial is short, and so is the block
    slow(n) = 0.01 + 0.01 * (n - 1)
    @test 45 <= Rows.ensemble_mcs(slow, fill(0.01, 7), 0.5) <= 60
end

empty!(ARGS)
append!(ARGS, [DIR, "--out", joinpath(DIR, "figures")])
include(joinpath(PAPER_DIR, "08_plot_paper_figures.jl"))

axes_of(fig) = filter(x -> x isa Axis, fig.content)
titled(fig, t) = only(filter(a -> startswith(a.title[], t), axes_of(fig)))
labels_of(ax) = String.(ax.yticks[][2])
# the lines on which an axis has dots. (Two series lie 0.25 beside their line)
lines_of(ax) = sort!(
    unique(
        round(Int, p[2]) for s in ax.scene.plots if s isa Makie.Scatter
            for p in s[1][]
    )
)
legend_labels(fig) = String[
    e.label[] for l in fig.content if l isa Legend
        for (_, es) in l.entrygroups[] for e in es
]

@testset "the lines of panels side by side" begin
    fig = figure_s1(OUT)
    first_, bytes, peak, full = titled.(
        Ref(fig), ("Throughput", "State and scratch", "Peak device", "Full run")
    )
    @test startswith.(labels_of(first_), ["A", "B", "C", "D"]) == trues(4)
    @test lines_of(first_) == lines_of(bytes) == [1, 2, 3]
    @test lines_of(peak) == [1, 2]
    @test lines_of(full) == [1, 3, 4]       # C and D stay beside their own names
    for ax in (bytes, peak, full)
        @test length(ax.yticks[][1]) == 4 && all(isempty, labels_of(ax))
        @test ax.limits[] == first_.limits[] || ax.limits[][2] == first_.limits[][2]
    end

    fig = figure5(OUT)
    v, s, a = titled.(Ref(fig), ("Mean cell volume", "Boundary", "Accepted copies"))
    names = labels_of(v)
    @test Set(names) == Set(["Global()", "Local()", "Simple()", "no rule"])
    at_(ax) = Set(names[lines_of(ax)])
    @test at_(v) == Set(["Global()", "Local()", "no rule"])
    @test at_(s) == Set(names)
    @test at_(a) == Set(["Global()", "no rule"])
end

@testset "a host baseline is no GPU point" begin
    fig = figure5(OUT)
    said = legend_labels(fig)
    @test any(l -> startswith(l, "ROCm, Fake GPU"), said)
    @test any(l -> startswith(l, "CPU, "), said)
    ax = titled(fig, "Relaxation of droplets, 2D")
    dots = [
        (names = labels_of(ax)[round(Int, p[2])], marker = s.marker[])
            for s in ax.scene.plots if s isa Makie.Scatter for p in s[1][]
    ]
    host = only(d for d in dots if d.names == "seq2")
    @test all(d -> d.marker != host.marker, filter(d -> d.names != "seq2", dots))
    # the runs without a half time are in the figure
    texts = [String(l.text[]) for l in fig.content if l isa Label]
    @test any(contains("region 3 (ROCm, Fake GPU, Float32): 3 of 8"), texts)
end
println("all figure checks passed")
