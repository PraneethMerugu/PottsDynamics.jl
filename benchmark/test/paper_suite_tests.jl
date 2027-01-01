# Tests of the paper benchmarks (`benchmark/paper`), on the CPU only:
#
#     julia --project=benchmark benchmark/test/paper_suite_tests.jl
#
# 1. The selection of the device: `--require-gpu` fails without a GPU, before it prepares
#    anything, and no run changes a Project.toml or Manifest.toml of the checkout.
# 2. The statistics, the CSV files and the metadata, against numbers worked out by hand.
# 3. The smoke run of modules 01 to 07 and the figures (08). It takes minutes and installs
#    the overlay on first use, so CI (`GITHUB_ACTIONS`) leaves it out;
#    `POTTS_PAPER_SMOKE=1` runs it there too, and `=0` leaves it out everywhere. No smoke
#    run touches a GPU: each gets `--backend cpu`.
# 4. With `POTTS_PAPER_RESULTS=<dir>`: the figures from the results of an earlier run, which
#    are only read. It installs the overlay of the figures on first use.
using Statistics: Statistics
using Test
using TOML: TOML

const PAPER = normpath(joinpath(@__DIR__, "..", "paper"))
include(joinpath(PAPER, "common.jl"))
const GPUEnv = PaperBench.GPUEnv
const IN_CI = get(ENV, "GITHUB_ACTIONS", "") == "true"
const SMOKE_ON = get(ENV, "POTTS_PAPER_SMOKE", IN_CI ? "0" : "1") == "1"
const BEFORE = GPUEnv.guarded_files()

# run a script of the suite; its exit code and its output
function run_script(script, args; env...)
    out = IOBuffer()
    cmd = `$(Base.julia_cmd()) --startup-file=no $(joinpath(PAPER, script)) $args`
    cmd = ignorestatus(addenv(cmd, (string(k) => v for (k, v) in env)...))
    p = run(pipeline(cmd; stdout = out, stderr = out))
    return p.exitcode, String(take!(out))
end

message(f) = try
    f()
    ""
catch err
    sprint(showerror, err)
end

@testset "device selection" begin
    resolve = GPUEnv.resolve_backend
    @test resolve("auto"; detect = () -> "cpu") == "cpu"
    @test resolve("auto"; require_gpu = true, detect = () -> "cuda") == "cuda"
    @test resolve("ROCm"; require_gpu = true, detect = () -> "cpu") == "rocm"
    @test_throws GPUEnv.GPUEnvError resolve("cpu"; require_gpu = true)
    @test occursin(
        "no GPU backend is active",
        message(() -> resolve("auto"; require_gpu = true, detect = () -> "cpu"))
    )
    @test_throws GPUEnv.GPUEnvError resolve("opencl")

    # the packages come before the GPU package (D-409)
    @test occursin("D-409", message(() -> GPUEnv.load_backend!("rocm"; loaded = Dict())))

    # HIP's queue count (D-407)
    env = Dict("HSA_OVERRIDE_GFX_VERSION" => "11.0.0")
    @test length(GPUEnv.prepare_rocm!(8; env)) == 1
    @test env == Dict("GPU_MAX_HW_QUEUES" => "8")
    @test isempty(GPUEnv.prepare_rocm!(8; env))
    @test_throws GPUEnv.GPUEnvError GPUEnv.prepare_rocm!(4; env)
    # a count that the user chose replaces the one that the shell exports
    GPUEnv.prepare_rocm!(4; env, override = true)
    @test env["GPU_MAX_HW_QUEUES"] == "4"

    # the overlay lies outside the checkout, also through a link
    @test_throws GPUEnv.GPUEnvError GPUEnv.env_root(joinpath(PAPER, "env"))
    @test_throws GPUEnv.GPUEnvError GPUEnv.env_root(GPUEnv.REPO)
    mktempdir() do dir
        @test GPUEnv.env_root(dir) == abspath(dir)
        symlink(GPUEnv.REPO, joinpath(dir, "link"))
        @test_throws GPUEnv.GPUEnvError GPUEnv.env_root(joinpath(dir, "link", "env"))
        withenv("POTTS_BENCH_ENV_DIR" => dir) do
            @test GPUEnv.env_root() == abspath(dir)
        end
    end
    p = GPUEnv.overlay_project("cuda")
    @test haskey(p["deps"], "CUDA") && !haskey(p["deps"], "AMDGPU")
    @test !haskey(GPUEnv.overlay_project("cpu")["deps"], "CUDA")
    @test all(isabspath(s["path"]) for s in values(p["sources"]))

    # Makie is in the overlay of the figures only, and that one has nothing else
    makie(name) = any(contains("Makie"), keys(GPUEnv.overlay_project(name)["deps"]))
    @test !any(makie, GPUEnv.BACKENDS)
    plot = GPUEnv.overlay_project("plot")
    @test collect(keys(plot["deps"])) == ["CairoMakie"] && !haskey(plot, "sources")
    @test_throws GPUEnv.GPUEnvError resolve("plot")         # it is no backend

    # a module with `--require-gpu` and no GPU: an error, and no overlay
    mktempdir() do dir
        for script in ("01_single_run_scaling.jl", "run_all.jl")
            code, out = run_script(
                script, ["--backend", "cpu", "--require-gpu", "--smoke", "--out", dir];
                POTTS_BENCH_ENV_DIR = joinpath(dir, "env")
            )
            @test code != 0
            @test occursin("no GPU backend is active", out)
        end
        @test isempty(readdir(dir))
    end
    @test GPUEnv.guarded_files() == BEFORE
    @test haskey(BEFORE, joinpath(GPUEnv.REPO, "lib", "CorePotts", "Project.toml"))
end

# The registry comes second only when there are versions to start from, and a failure that
# it repairs prints no stack trace
@testset "installing an overlay" begin
    # what ran, in order, when the attempts end as given
    function attempts(; seeded, offline = true, online = true, precompile = true)
        ran = String[]
        function step(cmd)
            env = Dict(split(e, '='; limit = 2) for e in cmd.env)
            pre = contains(last(cmd.exec), "Pkg.precompile")
            pre || @test env["JULIA_PKG_PRECOMPILE_AUTO"] == "0"
            off = get(env, "JULIA_PKG_OFFLINE", "") == "true"
            # a new Julia has no registry, and only the step that may ask for one adds it
            adds = contains(last(cmd.exec), "Pkg.Registry.add(\"General\")")
            @test adds == (!pre && !off)
            push!(ran, pre ? "precompile" : off ? "offline" : "online")
            return pre ? precompile : off ? offline : online
        end
        ok, err = mktemp() do path, io
            ok = redirect_stderr(io) do
                GPUEnv.install!(
                    "env"; seeded, quiet = c -> (step(c), "STACK TRACE"), shown = step
                )
            end
            close(io)
            ok, read(path, String)
        end
        return ok, ran, contains(err, "STACK TRACE")
    end
    @test attempts(; seeded = false) == (true, ["online", "precompile"], false)
    @test attempts(; seeded = true) == (true, ["offline", "precompile"], false)
    @test attempts(; seeded = true, offline = false) ==
        (true, ["offline", "online", "precompile"], false)
    @test attempts(; seeded = true, offline = false, online = false) ==
        (false, ["offline", "online"], true)
    @test attempts(; seeded = false, online = false) == (false, ["online"], false)
    @test !first(attempts(; seeded = true, precompile = false))
    ok, log = GPUEnv.success_logged(
        `$(Base.julia_cmd()) --startup-file=no -e 'println("a"); error("b")'`
    )
    @test !ok && contains(log, "a") && contains(log, "b")
end

# A package with a version of its own that is loaded before the overlay is active makes
# Julia precompile the overlay again in every process
@testset "common.jl loads no package before the overlay" begin
    code = """
    include($(repr(joinpath(PAPER, "common.jl"))))
    own = [k.name for (k, m) in Base.loaded_modules if pathof(m) !== nothing &&
        !startswith(realpath(pathof(m)), realpath(Sys.STDLIB))]
    names = [k.name for k in keys(Base.loaded_modules)]
    versioned = filter(in(("Statistics", "DelimitedFiles")), names)
    print(join([own; versioned], ' '))
    """
    @test readchomp(`$(Base.julia_cmd()) --startup-file=no -e $code`) == ""
end

@testset "options" begin
    o = PaperBench.parse_args(["--smoke", "--blocks", "9", "--out=x y"])
    @test o == Dict("smoke" => "true", "blocks" => "9", "out" => "x y")
    for bad in (["--nope"], ["free"], ["--blocks"], ["--smoke=1"])
        @test_throws PaperBench.UsageError PaperBench.parse_args(bad)
    end
    words = Dict("blocks" => "x")
    @test_throws PaperBench.UsageError PaperBench._number(Int, words, "blocks", 7)
    # fewer than five blocks is no measurement
    @test_throws PaperBench.UsageError PaperBench.start(
        ["--blocks", "4", "--backend", "cpu"]; name = "x"
    )
end

@testset "statistics and the roofline" begin
    s = PaperBench.block_stats([5.0, 1.0, 2.0, 4.0, 3.0])
    @test (s.median, s.q25, s.q75, s.iqr, s.min, s.max, s.n) == (3, 2, 4, 2, 1, 5, 5)
    @test_throws ArgumentError PaperBench.block_stats(Float64[])
    for n in 1:9, p in (0, 0.025, 0.25, 0.5, 0.75, 1)
        x = sin.(1:n)
        @test PaperBench.quantile(x, p) ≈ Statistics.quantile(x, p)
    end
    @test PaperBench.peak_bandwidth("Tesla T4") == 320
    @test PaperBench.peak_bandwidth("NVIDIA L4") == 300
    @test isnan(PaperBench.peak_bandwidth("NVIDIA L40S"))
    @test isnan(PaperBench.peak_bandwidth("unknown"))
    @test PaperBench.peak_bandwidth("unknown"; override = 100) == 100
    @test_throws ArgumentError PaperBench.peak_bandwidth("x"; override = 0)
    # 2 Gatt/s of 40 bytes are 80 GB/s, a quarter of 320
    @test PaperBench.roofline_pct(2.0, 40, 320.0) == 25
    @test isnan(PaperBench.roofline_pct(2.0, 40, NaN))
end

# a run without packages, to test the files
function fake_run(
        dir; opts = Dict{String, String}(), name = "00_test", backend = "cpu",
        device = "Tesla T4", git = PaperBench.git_state()
    )
    run = PaperBench.Run(
        name, opts, true, 2, 0.5, 1, 2, backend, 8, "", "all",
        PaperBench.Dates.now(), git, String[], dir, nothing, nothing, device, 320.0, 0,
        Dict{String, Int}()
    )
    for (f, c) in (
            (PaperBench.csv_path(run), PaperBench.COLUMNS),
            (PaperBench.blocks_path(run), PaperBench.BLOCK_COLUMNS),
        )
        write(f, join(c, ',') * "\n")
    end
    return run
end

@testset "CSV and metadata" begin
    mktempdir() do dir
        run = fake_run(dir)
        # five blocks of 10 MCS: 1 to 5 ms per MCS
        PaperBench.row!(
            run; blocks = 0.01 .* [1, 2, 3, 4, 5], mcs = 10, attempts = 3_000_000,
            trajectories = 4, case = "a, \"b\"", note = "two\nlines", dims = (8, 9),
            roofline_bytes_per_attempt = 40
        )
        PaperBench.row!(run; status = "oom_skip", case = "big", sites = 1024^3)
        PaperBench.guarded(() -> error("at $(GPUEnv.REPO)x"), run; case = "bad")
        # a panel that fails is one row, and `--panels` leaves a panel out
        PaperBench.run_panel(_ -> error("no"), run, "p"; figure = "4A")
        some = fake_run(mktempdir(); opts = Dict("panels" => "q"))
        PaperBench.run_panel(_ -> error("not run"), some, "p"; figure = "4A")
        @test isempty(PaperBench.read_csv(PaperBench.csv_path(some)))
        @test_throws ArgumentError PaperBench.row!(run; nonsense = 1)
        @test_throws ArgumentError PaperBench.row!(run; status = "fine")
        r1, r2, r3, r4 = PaperBench.read_csv(PaperBench.csv_path(run))
        num(k) = parse(Float64, r1[k])
        @test Set(keys(r1)) == Set(PaperBench.COLUMNS)
        @test r1[:case] == "a, \"b\"" && r1[:note] == "two lines" && r1[:dims] == "8x9"
        @test (num(:ms_per_mcs), num(:ms_per_mcs_iqr)) == (3, 2)
        @test (num(:ms_per_mcs_min), num(:ms_per_mcs_max)) == (1, 5)
        @test (num(:n_blocks), num(:mcs_per_block)) == (5, 10)
        @test num(:gattempts_per_s) ≈ 4 * 3.0e6 / 3.0e-3 / 1.0e9
        @test num(:ensemble_mcs_per_s) ≈ 4 / 3.0e-3
        @test num(:roofline_pct_peak_bw) ≈ 100 * 4 * 40 / 320
        @test r2[:status] == "oom_skip" && isempty(r2[:ms_per_mcs])
        @test r3[:status] == "error" && r3[:note] == "at <repo>/x"
        @test r4[:status] == "error" && (r4[:panel], r4[:figure]) == ("p", "4A")
        blocks = PaperBench.read_csv(PaperBench.blocks_path(run))
        @test [parse(Float64, b[:seconds]) for b in blocks] ≈ 0.01 .* (1:5)
        @test all(b -> b[:row_id] == "1", blocks)

        # an error row makes the module fail
        @test PaperBench.finish(run) == 1
        m = TOML.parsefile(joinpath(dir, "metadata.toml"))
        @test m["schema"] == 1
        t = m["module"]["00_test"]
        for k in (
                "git_sha", "git_dirty", "machine", "backend", "device", "float_type",
                "seed",
                "options", "started_utc", "finished_utc", "versions", "peak_bw_gbs",
            )
            @test haskey(t, k)
        end
        @test haskey(t["versions"], "julia") && haskey(t["versions"], "llvm")
        @test t["finished"] && t["row_status"]["ok"] == 1
        # a second module keeps the first one's table
        second = fake_run(dir; opts = Dict("tag" => "b", "out" => dir))
        PaperBench.finish(second)
        m = TOML.parsefile(joinpath(dir, "metadata.toml"))["module"]
        @test Set(keys(m)) == Set(["00_test", "00_test_b"])
        @test m["00_test_b"]["options"]["out"] == "set"
        @test PaperBench.finish(second) == 1            # no rows is a failure too

        # the commit is that of the start of the run, whatever the checkout is at its end
        git = (; sha = "a"^40, short = "a", dirty = true)
        old = fake_run(dir; name = "00_old", git)
        PaperBench.finish(old)
        t = TOML.parsefile(joinpath(dir, "metadata.toml"))["module"]["00_old"]
        @test t["git_sha"] == "a"^40 && t["git_dirty"]
        @test any(contains("moved to another commit"), t["notes"])
    end
end

@testset "peak device memory" begin
    ok = PaperBench.peak_memory(1000, 400)
    @test (ok.status, ok.value) == ("ok", 600)
    # no fall is no measurement: not 0, and not `ok`
    for after in (1000, 1500)
        bad = PaperBench.peak_memory(1000, after)
        @test bad.status == "not_available" && isnan(bad.value)
        @test contains(bad.note, "changed by $(after - 1000) B")
    end
    # the baseline is read when nothing more comes free
    reads(v) = (i = Ref(0); (() -> v[i[] += 1], i))
    for (v, free, n) in (([5, 5], 5, 2), ([5, 7, 7], 7, 3), ([5, 7, 6], 6, 3))
        f, i = reads(v)
        @test PaperBench.settled(f) == free && i[] == n
    end
    f, i = reads(1:9)
    @test PaperBench.settled(f) == 5 && i[] == 5
end

@testset "a finished run is not replaced" begin
    mktempdir() do dir
        name = "01_single_run_scaling"
        done = fake_run(dir; name)
        PaperBench.row!(done; case = "hours of work")
        PaperBench.write_metadata(done; finished = false)
        none = Dict{String, String}()
        @test PaperBench.refuse_finished(dir, name, none) === nothing    # not finished
        PaperBench.finish(done)
        @test_throws PaperBench.UsageError PaperBench.refuse_finished(dir, name, none)
        @test PaperBench.refuse_finished(dir, "$(name)_b", none) === nothing
        @test PaperBench.refuse_finished(dir, name, Dict("overwrite" => "true")) === nothing
        # the module and the whole suite stop, before they prepare anything
        before = Dict(f => read(joinpath(dir, f)) for f in readdir(dir))
        for script in ("$name.jl", "run_all.jl")
            code, out = run_script(
                script, ["--backend", "cpu", "--smoke", "--out", dir];
                POTTS_BENCH_ENV_DIR = joinpath(dir, "env")
            )
            @test code != 0
            @test occursin("--overwrite", out)
        end
        @test Dict(f => read(joinpath(dir, f)) for f in readdir(dir)) == before
    end
end

module Suite
    include(joinpath(@__DIR__, "..", "paper", "run_all.jl"))
end
@testset "the passes of the suite" begin
    none = Dict{String, String}()
    plan(backend, opts = none; ids = Suite.IDS) = Suite.plan(ids, opts, String[], backend)
    # `--no-plots` never installs Makie
    @test Suite.overlays("cuda", Dict("no-plots" => "true")) == ["cuda"]
    @test Suite.overlays("cuda", none) == ["cuda", "plot"]
    opts_of(p) = Suite.PaperBench.parse_args(p[2])
    stems(ps) = [Suite.PaperBench.stem(splitext(p[1].script)[1], opts_of(p)) for p in ps]
    for backend in ("cpu", "rocm", "cuda")
        ps = plan(backend)
        @test allunique(stems(ps))
        # nothing is timed after the child processes of `ttfx` (D-291)
        @test endswith(opts_of(last(ps))["panels"], ",ttfx")
        @test count(p -> occursin("ttfx", get(opts_of(p), "panels", "")), ps) == 1
        @test count(p -> get(opts_of(p), "hw-queues", "") == "4", ps) == (backend == "rocm")
    end
    # a smoke run on ROCm runs the code of every pass too
    @test stems(plan("rocm", Dict("smoke" => "true"))) == stems(plan("rocm"))
    # an ensemble on the CPU gets many threads
    scan = only(filter(p -> get(opts_of(p), "panels", "") == "remake", plan("cpu")))
    @test scan[1].threads === :many
    one = plan("cpu", Dict("panels" => "ttfx"); ids = ["06"])
    @test length(one) == 1 && opts_of(only(one))["panels"] == "ttfx"
    # `ttfx` is the last panel of its module too
    main = read(joinpath(PAPER, "06_compiler_ablation_and_remake.jl"), String)
    order = [m[1] for m in eachmatch(r"run_panel\(\w+, run, \"(\w+)\"", main)]
    @test last(order) == "ttfx" && length(order) == 5
end

const PANELS = Dict(
    "01_single_run_scaling" => ["2d", "3d", "skip_interior"],
    "02_ensemble_batched" => ["batched", "cpu", "devices"],
    "03_model_zoo_atlas" => ["atlas"],
    "04_subcellular_and_pde_solvers" => ["pde", "cell", "site"],
    "05_streaming_io_and_checkpoints" =>
        ["solo", "batch", "tables", "checkpoint", "pinned"],
    "06_compiler_ablation_and_remake" =>
        ["waterfall", "remake", "ttfx", "precision", "cuda"],
    "07_concurrency_pareto_and_kinetics" => ["relaxation", "race", "control", "global"],
)
const FIGURES = ["figure4", "figure5", "figureS1", "figureS2", "figureS3", "figureS4"]

SMOKE_ON && @testset "smoke run of the suite" begin
    mktempdir() do dir
        code, out = run_script(
            "run_all.jl",
            ["--backend", "cpu", "--smoke", "--out", dir, "--jobs", "2", "--threads", "2"]
        )
        code == 0 || println(out)
        @test code == 0
        meta = TOML.parsefile(joinpath(dir, "metadata.toml"))["module"]
        scan = "06_compiler_ablation_and_remake_scan"
        @test Set(keys(meta)) == Set([collect(keys(PANELS)); scan])
        for (name, panels) in PANELS
            @testset "$name" begin
                rows = PaperBench.read_csv(joinpath(dir, "$name.csv"))
                startswith(scan, name) &&
                    append!(rows, PaperBench.read_csv(joinpath(dir, "$scan.csv")))
                @test meta[name]["finished"] && meta[name]["smoke"]
                @test meta[name]["backend"] == "cpu"
                @test Set(r[:panel] for r in rows) == Set(panels)
                @test all(r -> r[:status] in PaperBench.STATUSES, rows)
                @test !any(r -> r[:status] in ("error", "failed"), rows)
                @test any(r -> r[:status] == "ok", rows)
                timed = filter(r -> !isempty(r[:ms_per_mcs]), rows)
                @test all(r -> parse(Float64, r[:ms_per_mcs]) > 0, timed)
                @test all(r -> r[:n_blocks] == "2", timed)
                @test all(r -> r[:backend] == "cpu", rows)
                # `trajectories` is what the block ran: 1 without an ensemble, and
                # the throughput counts all of them
                num(r, k) = parse(Float64, r[k])
                @test all(r -> !isempty(r[:trajectories]), timed)
                @test all(r -> !isempty(r[:ensemble]) || r[:trajectories] == "1", timed)
                @test all(timed) do r
                    num(r, :ensemble_mcs_per_s) ≈
                        num(r, :trajectories) * 1000 / num(r, :ms_per_mcs)
                end
            end
        end
        batch = filter(
            r -> r[:panel] == "batch" && !isempty(r[:ms_per_mcs]),
            PaperBench.read_csv(joinpath(dir, "05_streaming_io_and_checkpoints.csv"))
        )
        @test !isempty(batch) && all(r -> r[:trajectories] == "2", batch)
        rows = PaperBench.read_csv(joinpath(dir, "01_single_run_scaling.csv"))
        @test any(r -> r[:status] == "oom_skip", rows)
        for f in FIGURES, ext in ("pdf", "svg")
            p = joinpath(dir, "figures", "$f.$ext")
            @test isfile(p) && filesize(p) > 2000
        end
        @test startswith(read(joinpath(dir, "figures", "figure4.pdf"), String), "%PDF")
        # no file holds a path of this machine
        for f in readdir(dir; join = true)
            isfile(f) && @test !occursin(homedir(), read(f, String))
        end

        # the figures from a part of one run, alone and beside a run of another device
        mktempdir() do part
            only_one = Dict(
                "schema" => 1, "module" => Dict(
                    "01_single_run_scaling" => meta["01_single_run_scaling"]
                )
            )
            write_part() =
                open(io -> TOML.print(io, only_one), joinpath(part, "metadata.toml"), "w")
            csv = read(joinpath(dir, "01_single_run_scaling.csv"), String)
            write(joinpath(part, "01_single_run_scaling.csv"), csv)
            write_part()
            # twice the same module on the same device: which one would the mark show?
            code, out = run_script("08_plot_paper_figures.jl", [part, dir])
            @test code != 0 && occursin("both hold 01_single_run_scaling", out)
            cpu = only_one["module"]["01_single_run_scaling"]["device"]
            only_one["module"]["01_single_run_scaling"]["device"] = "Other CPU"
            write(
                joinpath(part, "01_single_run_scaling.csv"),
                replace(csv, cpu => "Other CPU")
            )
            write_part()
            for dirs in ([part], [part, dir])
                to = joinpath(part, "figures$(length(dirs))")
                code, out = run_script("08_plot_paper_figures.jl", [dirs; "--out"; to])
                code == 0 || println(out)
                @test code == 0
                @test all(f -> filesize(joinpath(to, "$f.pdf")) > 2000, FIGURES)
            end
        end
        code, _ = run_script("08_plot_paper_figures.jl", [mktempdir()])
        @test code != 0
    end
end

# The figures from an earlier run, without a simulation
const RESULTS = get(ENV, "POTTS_PAPER_RESULTS", "")
isempty(RESULTS) || @testset "the figures of an earlier run" begin
    files() = Dict(f => read(f) for f in readdir(RESULTS; join = true) if isfile(f))
    before = files()
    mktempdir() do dir
        code, out = run_script("08_plot_paper_figures.jl", [RESULTS, "--out", dir])
        code == 0 || println(out)
        @test code == 0
        for f in FIGURES, ext in ("pdf", "svg")
            p = joinpath(dir, "$f.$ext")
            @test isfile(p) && filesize(p) > 2000
        end
    end
    @test files() == before
end

# What the CPU smoke run cannot show: rows and figures of a run beside a GPU
# (`paper_row_checks.jl` and `paper_figure_checks.jl`, a process each with its overlay)
SMOKE_ON && @testset "a GPU run's host rows, and the lines of the panels" begin
    mktempdir() do dir
        atlas = fake_run(
            dir; name = "03_model_zoo_atlas", backend = "rocm", device = "Fake GPU"
        )
        # C has no valid peak memory, B no length of a full run and D only a length
        models = ["A", "B", "C", "D"]
        for (i, model) in enumerate(models)
            cols = (;
                figure = "4C", panel = "atlas", model, float_type = "Float32",
                algorithm = "CheckerboardCPM", trajectories = 1, basis = "published",
            )
            model == "D" || PaperBench.row!(
                atlas; blocks = [0.1i, 0.1i], mcs = 10, attempts = 1000,
                vram_bytes_per_site = 10i, cols...
            )
            model == "D" || PaperBench.row!(
                atlas; cols...,
                PaperBench.peak_memory(10^9, 10^9 - (model == "C" ? 0 : 10^7 * i))...
            )
            model == "B" || PaperBench.row!(
                atlas; status = "projected", metric = "full_run_h", value = 10.0i, cols...,
                basis = "pilot"
            )
        end
        PaperBench.finish(atlas)
        # the number types on the GPU, with a row of the host
        types = fake_run(
            dir; name = "06_compiler_ablation_and_remake", backend = "rocm",
            device = "Fake GPU"
        )
        cols = (; figure = "S4", panel = "precision", case = "c", dims = "32x32")
        PaperBench.row!(types; blocks = [0.1, 0.1], mcs = 10, variant = "Float32", cols...)
        for (variant, where_) in
            (("double-single fold", (;)), ("plain sum", PaperBench.host_columns()))
            PaperBench.row!(
                types; metric = "rel_error", value = 1.0e-6, variant, cols..., where_...
            )
        end
        PaperBench.finish(types)
        for part in ("row", "figure")
            script = joinpath("..", "test", "helpers", "paper_$(part)_checks.jl")
            code, out = run_script(script, [dir])
            code == 0 || println(out)
            @test code == 0
            @test occursin("all $part checks passed", out)
        end
    end
end

@testset "the checkout is unchanged" begin
    @test GPUEnv.guarded_files() == BEFORE
end
