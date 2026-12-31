# Supplementary Figure S3: what it costs to write frames, tables and checkpoints during a
# run, alone and in an ensemble.
#
# Panels:
#   solo         one run that writes a frame every 10 MCS: `FrameFile`, `ZarrFrames`
#                (D-421), `TiffFrames`, `VTKFrames` (D-426) and `region` (D-422)
#   batch        the same in an ensemble: `EnsembleBatched` on a device, `EnsembleThreads`
#                on the CPU
#   tables       `table_reduction` (D-420) against outputs that stay in memory
#   checkpoint   `checkpoint(sol)` (D-428), `save_checkpoint` and `load_checkpoint`
#   pinned       CUDA only: frame buffers in pinned against pageable memory (D-425)
#
# A timed block is one whole `solve` (its `init` included) into a new directory of the
# system's temporary directory, which is then removed. `overhead_ms_per_frame` is the
# difference of the medians with and without the writer, per frame of one trajectory. The
# operating system's write cache takes most of these files, so this is the cost to the run,
# not the speed of the disk.
include("common.jl")
const RUN = PaperBench.start(ARGS; name = "05_streaming_io_and_checkpoints", pin = :work)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")
using JLD2, TiffImages, WriteVTK, ZarrCore, ZarrZstd
using PottsDynamics.CorePotts: FrameFile, FrameWritingCallback, TiffFrames, VTKFrames,
    ZarrFrames, checkpoint, load_checkpoint, save_checkpoint, table_reduction

const SMOKE = RUN.smoke
const T = float_type(RUN)
const FIG = (; figure = "S3")
const EVERY = SMOKE ? 2 : 10

const WRITERS = [
    ("FrameFile", path -> FrameFile(path)), ("ZarrFrames", path -> ZarrFrames(path)),
    ("TiffFrames", path -> TiffFrames(path)), ("VTKFrames", path -> VTKFrames(path)),
]
dir_bytes(dir) = sum(
    (filesize(joinpath(r, f)) for (r, _, fs) in walkdir(dir) for f in fs); init = 0
)

"""
    timed_solves(go!, run) -> (; blocks, bytes)

Times of `run.blocks` calls `go!(dir)`, each with a new directory, after one call to
compile, and the bytes that the last call left in its directory.
"""
function timed_solves(go!::F, run) where {F}
    bytes = 0
    once() = mktempdir() do dir
        t = @elapsed go!(dir)
        bytes = dir_bytes(dir)
        return t
    end
    once()
    GC.gc()
    return (; blocks = [once() for _ in 1:(run.blocks)], bytes)
end

# The row of an arm and, beside the arm without a writer (`base`), its overhead. The blocks
# are those of the arm's `trajectories`
function io_rows!(run, t, base, nmcs, nframes; columns...)
    columns = (; note = "a frame every $EVERY MCS", columns...)
    row!(run; t.blocks, mcs = nmcs, columns...)
    base === nothing && return nothing
    med = PaperBench.median
    row!(
        run; metric = "overhead_ms_per_frame", unit = "ms", columns...,
        value = 1.0e3 * (med(t.blocks) - med(base.blocks)) / nframes
    )
    row!(
        run; metric = "overhead_pct", unit = "%", columns...,
        value = 100 * (med(t.blocks) / med(base.blocks) - 1)
    )
    row!(
        run; metric = "bytes_per_frame", unit = "B", columns...,
        value = t.bytes / nframes
    )
    return nothing
end

# (name, writer, region) of the arms of a lattice
function arms(dims)
    coarse = map(n -> 1:4:n, dims)
    slices = Any[("FrameFile region 1:4", first(WRITERS)[2], coarse)]
    length(dims) == 3 &&
        push!(slices, ("FrameFile one plane", first(WRITERS)[2], (:, :, dims[3] ÷ 2)))
    return [[(n, w, nothing) for (n, w) in WRITERS]; slices]
end
frame_callback(w, region) = region === nothing ?
    FrameWritingCallback(w; saveat = EVERY, save_start = false) :
    FrameWritingCallback(w; saveat = EVERY, save_start = false, region)

function panel_solo(run)
    cases = SMOKE ? [("GranerGlazier_72", () -> graner(T, 1; run.seed))] : [
            ("GranerGlazier_288", () -> graner(T, 4; run.seed)),
            ("GranerGlazier_1152", () -> graner(T, 16; run.seed)),
            ("Tissue3D_128", () -> tissue3d(T, (128, 128, 128); run.seed)),
        ]
    alg = CheckerboardCPM()
    nmcs = SMOKE ? 4 : 200
    for (case, build) in cases
        wanted(run, case) || continue
        prob = guarded(run; FIG..., panel = "solo", case) do
            remake(build(); tspan = (0, nmcs))
        end
        prob === nothing && continue
        dims = size(prob.u0.ownership)
        cols = (;
            FIG..., panel = "solo", case, model = first(split(case, '_')), dims,
            sites = prod(dims), algorithm = alg_name(alg), trajectories = 1,
            float_type = string(T),
        )
        base = guarded(run; cols...) do
            t = timed_solves(_ -> solve(prob, alg; NOSAVE..., backend_kw(run)...), run)
            io_rows!(run, t, nothing, nmcs, 1; cols..., variant = "no frames")
            return t
        end
        base === nothing && continue
        for (name, writer, region) in arms(dims)
            guarded(run; cols..., variant = name) do
                t = timed_solves(run) do dir
                    cb = frame_callback(writer(joinpath(dir, "frames")), region)
                    solve(prob, alg; callback = cb, NOSAVE..., backend_kw(run)...)
                end
                io_rows!(run, t, base, nmcs, nmcs ÷ EVERY; cols..., variant = name)
            end
        end
    end
    return nothing
end

ensemble_of(run) = isgpu(run) ? EnsembleBatched() : EnsembleThreads()

function panel_batch(run)
    alg, ens = CheckerboardCPM(), ensemble_of(run)
    R = SMOKE ? 2 : 64
    nmcs = SMOKE ? 4 : 200
    prob = remake(graner(T, SMOKE ? 1 : 2; run.seed); tspan = (0, nmcs))
    dims = size(prob.u0.ownership)
    cols = (;
        FIG..., panel = "batch", case = "GranerGlazier_$(dims[1])", model = "GranerGlazier",
        dims, sites = prod(dims), algorithm = alg_name(alg), ensemble = alg_name(ens),
        trajectories = R, float_type = string(T),
    )
    out(sol, _) = (Symbol(sol.retcode), false)
    go(ep) = solve(ep, alg, ens; trajectories = R, NOSAVE..., backend_kw(run)...)
    base = guarded(run; cols...) do
        t = timed_solves(_ -> go(EnsembleProblem(prob; output_func = out)), run)
        io_rows!(run, t, nothing, nmcs, 1; cols..., variant = "no frames")
        return t
    end
    base === nothing && return nothing
    for (name, writer, region) in arms(dims)
        guarded(run; cols..., variant = name) do
            t = timed_solves(run) do dir
                with_frames(p, ctx) = remake(
                    p; callback = frame_callback(
                        writer(joinpath(dir, "frames_$(ctx.sim_id)")), region
                    )
                )
                go(EnsembleProblem(prob; prob_func = with_frames, output_func = out))
            end
            io_rows!(run, t, base, nmcs, R * (nmcs ÷ EVERY); cols..., variant = name)
        end
    end
    return nothing
end

# a plain CSV writer: the panel times `table_reduction`, not a table package
function write_table(path, table)
    open(path, "w") do io
        println(io, join(keys(table), ','))
        for r in zip(values(table)...)
            println(io, join(r, ','))
        end
    end
    return nothing
end

function panel_tables(run)
    alg, ens = CheckerboardCPM(), ensemble_of(run)
    R = SMOKE ? 4 : 256
    nmcs = SMOKE ? 4 : 100
    prob = remake(graner(T, 1; run.seed); tspan = (0, nmcs))
    dims = size(prob.u0.ownership)
    cols = (;
        FIG..., panel = "tables", case = "GranerGlazier_72", model = "GranerGlazier", dims,
        sites = prod(dims), algorithm = alg_name(alg), ensemble = alg_name(ens),
        trajectories = R, float_type = string(T),
    )
    function volumes(sol, _)
        v = Array(sol.u[end].cell.volume)
        return (; cells = (; cell = collect(1:length(v)), volume = v)), false
    end
    go(ep) = solve(
        ep, alg, ens; trajectories = R, batch_size = R ÷ 2, save_start = false,
        save_everystep = false, save_end = true, backend_kw(run)...
    )
    guarded(run; cols...) do
        base = timed_solves(_ -> go(EnsembleProblem(prob; output_func = volumes)), run)
        io_rows!(run, base, nothing, nmcs, 1; cols..., variant = "in memory", note = "")
        t = timed_solves(run) do dir
            reduction = table_reduction(write_table, joinpath(dir, "tables"); ext = "csv")
            go(EnsembleProblem(prob; output_func = volumes, reduction))
        end
        io_rows!(run, t, base, nmcs, R; cols..., variant = "table_reduction", note = "")
    end
    return nothing
end

function panel_checkpoint(run)
    alg = CheckerboardCPM()
    for scale in (SMOKE ? (1,) : (4, 16))
        case = "GranerGlazier_$(72scale)"
        prob = guarded(run; FIG..., panel = "checkpoint", case) do
            remake(graner(T, scale; run.seed); tspan = (0, 5))
        end
        prob === nothing && continue
        dims = size(prob.u0.ownership)
        cols = (;
            FIG..., panel = "checkpoint", case,
            model = "GranerGlazier", dims, sites = prod(dims), algorithm = alg_name(alg),
            float_type = string(T),
        )
        guarded(run; cols...) do
            sol = solve(prob, alg; save_everystep = false, backend_kw(run)...)
            ck = checkpoint(sol)
            mktempdir() do dir
                f = joinpath(dir, "state.jld2")
                actions = (
                    ("checkpoint(sol)", () -> checkpoint(sol)),
                    ("save_checkpoint", () -> save_checkpoint(f, ck)),
                    ("load_checkpoint", () -> load_checkpoint(f)),
                )
                for (name, go) in actions
                    go()
                    ms = [1.0e3 * @elapsed(go()) for _ in 1:(run.blocks)]
                    s = PaperBench.block_stats(ms)
                    row!(
                        run; metric = "checkpoint_ms", value = s.median, value_lo = s.q25,
                        value_hi = s.q75, unit = "ms", n_blocks = s.n, cols...,
                        variant = name
                    )
                end
                row!(
                    run; metric = "checkpoint_bytes_per_site", unit = "B", cols...,
                    value = filesize(f) / prod(dims), variant = "save_checkpoint"
                )
            end
        end
    end
    return nothing
end

function panel_pinned(run)
    cols = (;
        FIG..., panel = "pinned", case = "GranerGlazier_1152", model = "GranerGlazier",
        trajectories = 1,
    )
    if run.backend_name != "cuda"
        row!(run; status = "unsupported", cols..., note = "D-425 is about CUDA buffers")
        return nothing
    end
    alg, nmcs = CheckerboardCPM(), 200
    prob = remake(graner(T, 16; run.seed); tspan = (0, nmcs))
    go(dir) = solve(
        prob, alg; NOSAVE..., run.backend,
        callback = frame_callback(FrameFile(joinpath(dir, "frames")), nothing)
    )
    guarded(run; cols...) do
        base = timed_solves(_ -> solve(prob, alg; NOSAVE..., run.backend), run)
        pinned = timed_solves(go, run)
        # from here on this process leaves its frame buffers pageable: the last panel
        B = typeof(run.backend)
        @eval CorePotts._pin!(::$B, ::Array) = nothing
        pageable = Base.invokelatest(timed_solves, go, run)
        for (variant, t) in (("pinned", pinned), ("pageable", pageable))
            io_rows!(run, t, base, nmcs, nmcs ÷ EVERY; cols..., variant)
        end
    end
    return nothing
end

function main(run)
    run_panel(panel_solo, run, "solo"; FIG...)
    run_panel(panel_batch, run, "batch"; FIG...)
    run_panel(panel_tables, run, "tables"; FIG...)
    run_panel(panel_checkpoint, run, "checkpoint"; FIG...)
    run_panel(panel_pinned, run, "pinned"; FIG...)
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
