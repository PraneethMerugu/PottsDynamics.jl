# Run by `paper_suite_tests.jl` in a process of its own, for it needs the packages of the
# overlay `cpu`:
#
#     julia benchmark/test/helpers/paper_row_checks.jl <dir>
#
# The rows of module 07 beside a GPU, made here with the module's own functions on a run
# that only says that it has a GPU, and the block length of an ensemble. No GPU is used.
# `paper_figure_checks.jl` draws the rows, which go to `<dir>`.
using Test
const DIR = only(ARGS)
const PAPER_DIR = joinpath(@__DIR__, "..", "..", "paper")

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
println("all row checks passed")
