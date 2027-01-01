# Figure 4D and its inset: what each compiler and launch optimization gives, and what a
# parameter scan costs.
#
# Panels:
#   waterfall   one launch per phase, a whole MCS in one launch (D-406), a batch of
#               trajectories (D-416)
#   remake      N = 1, 10, 100, 1000 parameter points of 10 MCS each: a rebuild from the
#               model for each point, `remake(prob; p)`, `setp` on one integrator, and one
#               ensemble whose `prob_func` is `remake`. A rebuild is timed for at most
#               `--rebuild-cap` points; the larger numbers are `projected` from it
#   ttfx        the first run of a fresh process: loading, the first problem and the first
#               `solve`, each with its compilation, against the second ones
#   precision   Float32 against Float64, the population folds in double-single (D-429), the
#               allocations of a warm `step!` (D-404), the device synchronizations of a
#               quiet MCS and the `double` instructions of the sweep's kernels
#   cuda        CUDA only: the sweep without `always_inline`, libNVVM and the approximate
#               reciprocal (D-424, D-434)
#
# `ttfx` runs after all timed panels. The ensembles of `waterfall` (on a device) and
# `remake` need several Julia threads, and on the CPU the other panels need one:
# `run_all.jl` makes two passes.
include("common.jl")
const RUN = PaperBench.start(ARGS; name = "06_compiler_ablation_and_remake", pin = :none)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")
include(joinpath("..", "..", "test", "shared", "device_ir_text.jl"))      # `doubles`
using SymbolicIndexingInterface: setp

const SMOKE = RUN.smoke
const T = float_type(RUN)
const FIG = (; figure = "4D")
const FIG_S = (; figure = "S4")

# ---------------------------------------------------------------------------------------
# The waterfall

waterfall_cases(run) = SMOKE ? [("GranerGlazier", () -> graner(T, 1; run.seed))] : [
        ("GranerGlazier", () -> graner(T, 2; run.seed)),
        ("WortelAct", () -> wortel(T, 200; run.seed)),
        ("Merks2008", () -> merks2008(T, 144; run.seed)),
        ("SeifertVesicle", () -> vesicle(T, 100; run.seed)),
    ]

function panel_waterfall(run)
    alg = CheckerboardCPM()
    R = SMOKE ? 2 : 64
    for (model, build) in waterfall_cases(run)
        wanted(run, model) || continue
        prob = guarded(build, run; FIG..., panel = "waterfall", case = model, model)
        prob === nothing && continue
        cols = (;
            FIG..., panel = "waterfall", model,
            case = "$(model)_$(size(prob.u0.ownership, 1))",
        )
        guarded(run; cols...) do
            bench_solo!(
                run, prob, alg; cols..., variant = "per phase",
                setup! = i -> CP._fuse_mcs!(i.cache, 0)
            )
        end
        guarded(run; cols...) do
            bench_fused!(run, prob, alg; cols..., variant = "fused MCS")
        end
        if isgpu(run)
            guarded(run; cols...) do
                bench_ensemble!(
                    run, prob, alg, EnsembleBatched(), R; cols..., variant = "batched"
                )
            end
        else
            row!(
                run; status = "unsupported", cols..., variant = "batched", trajectories = R,
                note = "a batch is for a device"
            )
        end
    end
    return nothing
end

# The CPU never fuses an MCS by itself, so a CPU run does not time it. A smoke run of one
# thread forces it, to run its code
function bench_fused!(run, prob, alg; cols...)
    n = CP.nblocks(init(prob, alg; NOSAVE...).cache.layout)
    if isgpu(run) && n <= CP.FUSED_GROUP_MAX
        return bench_solo!(run, prob, alg; cols...)
    elseif SMOKE && Threads.nthreads() == 1
        return bench_solo!(
            run, prob, alg; cols..., setup! = i -> CP._fuse_mcs!(i.cache, n),
            note = "forced on the CPU"
        )
    end
    why = isgpu(run) ? "$n blocks do not fit in one workgroup" :
        "the CPU launches per phase"
    row!(run; status = "unsupported", note = why, cols...)
    return nothing
end

# The knock-outs of the CUDA extension. Each replaces a method in this process and the old
# one is put back through its world, except the last, so only `ttfx`, whose processes are
# new, runs after this panel.
function panel_cuda(run)
    cols0 = (; FIG_S..., panel = "cuda")
    if run.backend_name != "cuda"
        row!(run; status = "unsupported", cols0..., note = "options of the CUDA compiler")
        return nothing
    end
    CUDA = run.package
    ext = Base.get_extension(CorePotts, :CorePottsCUDAExt)
    alg = CheckerboardCPM()
    function arm(variant, note = "")
        for (model, build) in waterfall_cases(run)
            cols = (; cols0..., case = model, model, variant)
            guarded(run; cols...) do
                bench_solo!(run, build(), alg; cols..., note)
            end
        end
        return nothing
    end
    world = Base.get_world_counter()
    generator = ext._sweep_codegen(
        CUDA.capability(CUDA.device()), CUDA.compiler_version(), ext.DEFAULT_CODEGEN,
        ext.CODEGEN_CHOSEN
    )
    arm("shipped", "code generator $generator")
    if generator === :nvvm
        Core.eval(
            ext, :(
                _sweep_codegen(::VersionNumber, ::VersionNumber, d::Symbol, ::Bool) = :nvptx
            )
        )
        Base.invokelatest(arm, "without libNVVM")
        Core.eval(
            ext, :(
                _sweep_codegen(a::VersionNumber, b::VersionNumber, d::Symbol, c::Bool) =
                    Base.invoke_in_world($world, _sweep_codegen, a, b, d, c)
            )
        )
    else
        row!(
            run; status = "unsupported", cols0..., variant = "without libNVVM",
            note = "this device's sweep uses $generator"
        )
    end
    options(inline) = Core.eval(
        ext, :(
            function KernelAbstractions.compiler_options(k::InlinedKernel)
                own = invoke(
                    KernelAbstractions.compiler_options,
                    Tuple{KernelAbstractions.Kernel{CUDABackend}}, k
                )
                return (; _options(k.f)..., own..., always_inline = $inline)
            end
        )
    )
    options(false)
    Base.invokelatest(arm, "without always_inline")
    options(true)
    # plain Float32 division and square root on the device. (`@device_override` is a macro
    # of the loaded package, so it is expanded here)
    Core.eval(
        ext, :(
            begin
                CUDA.@device_override CorePotts._fast_div(a::Float32, b::Float32) = a / b
                CUDA.@device_override CorePotts._fast_sqrt(x::Float32) = sqrt(x)
            end
        )
    )
    Base.invokelatest(arm, "without the fast reciprocal")
    return nothing
end

# ---------------------------------------------------------------------------------------
# A parameter scan

const POINT_MCS = 10
points(N) = N == 1 ? [1.0] : collect(range(0.5, 1.5; length = N))

# One scan: (name, function of the points). Each returns the number of runs that succeeded
function scans(run)
    alg = CheckerboardCPM()
    build(λ) = begin
        σ, k = graner_glazier_state(1)
        PottsProblem(
            GranerGlazier(; name = :sorting), [ownership => σ, kind => k, :λ => λ],
            (0, POINT_MCS); T, run.seed
        )
    end
    go(p) = solve(p, alg; NOSAVE..., backend_kw(run)...)
    good(s) = Symbol(s.retcode) === :Success
    base = build(1.0)
    ens = isgpu(run) ? EnsembleBatched() : EnsembleThreads()
    rebuild(λs) = count(λ -> good(go(build(λ))), λs)
    by_remake(λs) = count(λ -> good(go(remake(base; p = [:λ => λ]))), λs)
    function by_setp(λs)
        integ = init(base, alg; NOSAVE..., backend_kw(run)...)
        set! = setp(integ, :λ)
        return count(λs) do λ
            CP.reinit!(integ)
            set!(integ, λ)
            steps!(integ, POINT_MCS, run.backend)
            run_failed(integ) === nothing
        end
    end
    function by_ensemble(λs)
        point(p, ctx) = remake(p; p = [:λ => λs[ctx.sim_id]])
        ep = EnsembleProblem(
            base; prob_func = point, output_func = (s, _) -> (good(s), false)
        )
        return count(
            solve(ep, alg, ens; trajectories = length(λs), NOSAVE..., backend_kw(run)...).u
        )
    end
    return [
        ("rebuild", rebuild), ("remake", by_remake), ("setp", by_setp),
        ("remake + $(alg_name(ens))", by_ensemble),
    ]
end

function panel_remake(run)
    Ns = SMOKE ? (1, 3) : (1, 10, 100, 1000)
    cap = PaperBench._number(Int, run.opts, "rebuild-cap", SMOKE ? 2 : 100)
    cols0 = (;
        FIG..., panel = "remake", case = "GranerGlazier_72", model = "GranerGlazier",
        dims = (72, 72), sites = 72^2, algorithm = "CheckerboardCPM",
        float_type = string(T),
    )
    for (name, scan) in scans(run)
        wanted(run, name) || continue
        scan(points(1))                 # compile what one run of this process compiles once
        last_s = NaN
        for N in Ns
            cols = (; cols0..., variant = name, trajectories = N)
            if name == "rebuild" && N > cap
                row!(
                    run; status = "projected", metric = "scan_wall_s", unit = "s", cols...,
                    value = last_s * N, note = "$N times the time per point of the last row"
                )
                continue
            end
            guarded(run; cols...) do
                # an ensemble compiles other code for a batch than for one trajectory
                startswith(name, "remake + ") && scan(points(N))
                n = run.blocks
                s = [@timed(scan(points(N))) for _ in 1:n]
                all(x -> x.value == N, s) || error("a run of the scan failed")
                w = PaperBench.block_stats([x.time for x in s])
                last_s = w.median / N
                row!(
                    run; metric = "scan_wall_s", value = w.median, value_lo = w.q25,
                    value_hi = w.q75, unit = "s", n_blocks = n, cols...,
                    note = "median and quartiles of $n scans"
                )
                row!(
                    run; metric = "scan_compile_s", unit = "s", n_blocks = n, cols...,
                    value = PaperBench.median([x.compile_time for x in s])
                )
                row!(
                    run; metric = "scan_alloc_bytes", unit = "B", n_blocks = n, cols...,
                    value = PaperBench.median([x.bytes for x in s])
                )
            end
        end
    end
    return nothing
end

function panel_ttfx(run)
    cols = (;
        FIG_S..., panel = "ttfx", case = "GranerGlazier_72", model = "GranerGlazier",
        algorithm = "CheckerboardCPM", float_type = string(T),
    )
    guarded(run; cols...) do
        child = joinpath(@__DIR__, "ttfx_child.jl")
        n = SMOKE ? 1 : 5
        samples = Dict{String, Vector{Float64}}()
        order = String[]
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(run.env) $child
            $(run.backend_name) $(run.env) $(run.hw_queues)`
        # one process that does not count: a package whose cache file is missing or old is
        # precompiled there, and not in the timed ones
        success(pipeline(cmd; stdout = devnull, stderr)) ||
            error("the child process failed")
        for _ in 1:n, l in eachline(cmd)
            k, v = split(l)
            k in order || push!(order, k)
            push!(get!(samples, k, Float64[]), parse(Float64, v))
        end
        for k in order
            x = samples[k]
            row!(
                run; metric = "ttfx_$(k)_s", value = PaperBench.median(x),
                value_lo = minimum(x), value_hi = maximum(x), unit = "s", n_blocks = n,
                cols..., variant = k, note = "median and range of $n processes"
            )
        end
        med(k) = PaperBench.median(samples[k])
        total = med("using") + med("problem") + med("first_solve")
        row!(
            run; metric = "ttfx_total_s", unit = "s", cols..., variant = "total",
            value = total
        )
        # what a scan costs that starts Julia for each point
        for N in (SMOKE ? (1, 3) : (1, 10, 100, 1000))
            row!(
                run; status = "projected", metric = "scan_wall_s", unit = "s", cols...,
                FIG..., panel = "remake", variant = "new process per point",
                trajectories = N,
                value = total * N, note = "$N times the time to the first solution"
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Numbers and checks

# The mean of a site variable over the lattice (D-429). `x` is 0.1 everywhere, so the exact
# mean is known, and nothing changes it
@potts_model PopulationMean begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @variables begin
        x(site) = 0.1
        m(model) = 0.0
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @after_mcs m ~ mean(x[s] for s in sites)
    @sweep Metropolis(; temperature = 5.0)
end

function panel_precision(run)
    alg = CheckerboardCPM()
    cols0 = (; FIG_S..., panel = "precision")
    scale = SMOKE ? 1 : 4
    for F in (Float32, Float64)
        cols = (;
            cols0..., case = "GranerGlazier_$(72scale)", model = "GranerGlazier",
            variant = string(F),
        )
        if F === Float64 && run.backend_name == "metal"
            row!(run; status = "unsupported", cols..., note = "Metal has no Float64")
            continue
        end
        guarded(run; cols...) do
            bench_solo!(run, graner(F, scale; run.seed), alg; cols...)
        end
    end
    sides = SMOKE ? (32,) : (1024, 4096)
    for L in sides
        cols = (;
            cols0..., case = "population_mean_$L", model = "PopulationMean",
            dims = (L, L), sites = L^2, float_type = "Float32",
        )
        guarded(run; cols...) do
            sys = PopulationMean(; name = :mean, lattice = (L, L))
            prob = PottsProblem(
                sys, colony_state((L, L), 5, 4), FOREVER; T = Float32, run.seed
            )
            integ = init(prob, alg; NOSAVE..., backend_kw(run)...)
            steps!(integ, 1, run.backend)
            m = only(Array(CP.current_state(integ).model.m))
            exact = Float64(0.1f0)
            err(x) = abs(Float64(x) / exact - 1)
            row!(
                run; metric = "rel_error", unit = "1", value = err(m), cols...,
                variant = "double-single fold"
            )
            plain = foldl(+, Iterators.repeated(0.1f0, L^2)) / Float32(L^2)
            row!(
                run; metric = "rel_error", unit = "1", value = err(plain), cols...,
                variant = "plain Float32 sum", note = "computed on the host",
                (isgpu(run) ? PaperBench.host_columns() : (;))...
            )
        end
    end
    checks(run, alg, cols0)
    return nothing
end

warm_bytes(integ) = @allocated step!(integ)
function checks(run, alg, cols0)
    cases = [
        ("GranerGlazier_72", "GranerGlazier", () -> graner(T, 1; run.seed)),
        ("WortelAct_40", "WortelAct", () -> wortel(T, 40; run.seed)),
    ]
    for (case, model, build) in cases, a in (isgpu(run) ? (alg,) : (SequentialCPM(), alg))
        cols = (; cols0..., case, model, algorithm = alg_name(a), float_type = string(T))
        guarded(run; cols...) do
            integ = init(build(), a; NOSAVE..., backend_kw(run)...)
            steps!(integ, 20, run.backend)
            # `@allocated` is the growth of the whole process' Julia heap counter during the
            # call: also what other tasks allocate, and nothing that a driver or the device
            # allocates. So the least of 50 calls is an upper bound of the bytes of a
            # `step!`
            b = minimum(warm_bytes(integ) for _ in 1:50)
            row!(
                run; metric = "warm_step_bytes", value = b, unit = "B", cols...,
                note = "Julia heap of the host, least of 50 calls" *
                    (isgpu(run) ? ", with the launches of the GPU package" : "")
            )
            s0 = integ.stats.syncs
            steps!(integ, 100, run.backend)
            row!(
                run; metric = "syncs_per_quiet_mcs", unit = "1", cols...,
                value = (integ.stats.syncs - s0) / 100
            )
        end
    end
    guarded(run; cols0...) do
        double_row!(run, alg; cols0..., case = "GranerGlazier_72", model = "GranerGlazier")
    end
    return nothing
end

# The lines with `double` in the optimized IR of the kernels that one MCS of a Float32 run
# launches. The device suites check every kernel (`test/shared/device_ir_scan.jl`).
function double_row!(run, alg; cols...)
    m = isgpu(run) ? run.package : KA.POCL
    integ = init(graner(Float32, 1; run.seed), alg; NOSAVE..., backend_kw(run)...)
    steps!(integ, 1, run.backend)
    io = IOBuffer()
    step1 = () -> steps!(integ, 1, run.backend)
    m.eval(
        Expr(
            :macrocall, Symbol("@device_code_llvm"), LineNumberNode(@__LINE__),
            Expr(:(=), :io, io), Expr(:call, step1)
        )
    )
    ir = String(take!(io))
    kernels = count(l -> startswith(l, "define "), eachline(IOBuffer(ir)))
    kernels > 0 || error("no kernel was compiled: the count would mean nothing")
    row!(
        run; metric = "double_lines", value = length(doubles(ir)), unit = "1",
        float_type = "Float32", algorithm = alg_name(alg), cols...,
        note = "$kernels functions in the IR of one MCS"
    )
    return nothing
end

function main(run)
    run_panel(panel_waterfall, run, "waterfall"; FIG...)
    run_panel(panel_remake, run, "remake"; FIG...)
    run_panel(panel_precision, run, "precision"; FIG_S...)
    run_panel(panel_cuda, run, "cuda"; FIG_S...)
    # Last: its child processes use the GPU too, and when such a process ends, the clock of
    # an AMD GPU falls (D-291). No timed panel may follow
    run_panel(panel_ttfx, run, "ttfx"; FIG_S...)
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
