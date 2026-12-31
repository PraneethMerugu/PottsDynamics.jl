# Figure 4B: the throughput of ensembles against the number of trajectories.
#
#     julia -t 16 benchmark/paper/02_ensemble_batched.jl --backend rocm --require-gpu
#     julia -t 16 benchmark/paper/02_ensemble_batched.jl --backend rocm --hw-queues 4 \
#         --tag hwq4 --panels threads            # EnsembleThreads on 4 hardware queues
#
# Panels:
#   batched   `EnsembleBatched` for R = 1 to 512
#   threads   `EnsembleThreads` on the device (one task per trajectory)
#   cpu       `EnsembleThreads` on the CPU's threads, SequentialCPM and CheckerboardCPM
#   devices   (S4) `EnsembleBatched` on several devices (`devices`, D-418), when there are
#             more than one
#
# The class of a case (`variant`) is `fused` for a lattice of at most 1024 blocks, whose
# batch runs a whole MCS in one launch, and `per-phase` above.
include("common.jl")
const RUN = PaperBench.start(ARGS; name = "02_ensemble_batched", pin = :work)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")

const SMOKE = RUN.smoke
const FIG = (; figure = "4B")

function cases(T, seed)
    if SMOKE
        return [
            ("GranerGlazier", "72²", () -> graner(T, 1; seed)),
            ("WortelAct", "40²", () -> wortel(T, 40; seed)),
            ("Mulberry2020 ODE", "48²", () -> mulberry(T, 48; seed)),
        ]
    end
    l = [
        ("GranerGlazier", "72²", () -> graner(T, 1; seed)),
        ("GranerGlazier", "144²", () -> graner(T, 2; seed)),
        ("WortelAct", "200²", () -> wortel(T, 200; seed)),
        ("FortunaMigration", "R = 6", () -> fortuna(T, 6; seed)),
        ("Mulberry2020 ODE", "100²", () -> mulberry(T, 100; seed)),
        (
            "Mulberry2020 SSA", "100²",
            () -> mulberry(T, 100; seed, dynamics = :ssa, solver = SSA()),
        ),
        ("SeifertVesicle", "100²", () -> vesicle(T, 100; seed)),
        ("GranerGlazier", "576²", () -> graner(T, 8; seed)),
        ("GranerGlazier", "1008²", () -> graner(T, 14; seed)),
        ("Tissue3D", "128³", () -> tissue3d(T, (128, 128, 128); seed)),
        ("OpenVTGrowingMonolayer", "400²", () -> monolayer(T, 400; seed)),
        ("Merks2008", "576²", () -> merks2008(T, 576; seed)),
    ]
    has_heldring() && push!(l, ("Heldring2022", "published", () -> heldring(T; seed)))
    return l
end

blocks_of(prob, alg) = CP.nblocks(init(prob, alg; NOSAVE...).cache.layout)

# A batch that the engine refuses is a fact about the model, not an error of the benchmark
function ensemble_row!(run, prob, alg, ens, R; columns...)
    try
        return bench_ensemble!(run, prob, alg, ens, R; columns...)
    catch err
        note = PaperBench.clean(first(sprint(showerror, err), 300))
        cols = (;
            algorithm = alg_name(alg), ensemble = alg_name(ens), trajectories = R,
            dims = size(prob.u0.ownership),
            Base.structdiff(values(columns), (; backend = 0, solve_kw = 0))...,
        )
        if is_oom(err)
            row!(run; status = "oom_skip", note, cols...)
        elseif err isa ArgumentError && ens isa EnsembleBatched
            row!(run; status = "unsupported", note, cols...)
        else
            rethrow()
        end
        release!(run)
        return nothing
    end
end

function main(run)
    host = KA.CPU()
    sizes = SMOKE ? [1, 2] : [2^k for k in 0:9]
    n = Threads.nthreads()
    # a device runs at most its hardware queues at once, and the CPU its threads: above a
    # few times that number the time per trajectory is flat
    threads = filter(<=(64), sizes)
    cpus = SMOKE ? [2] : unique([1, 2, 4, n, 2n, 4n])
    for (model, label, build) in cases(float_type(run), run.seed)
        wanted(run, model) || continue
        cb = CheckerboardCPM()
        cols0 = (; FIG..., case = "$model $label", model)
        guarded(run; cols0...) do
            prob = build()
            nb = blocks_of(prob, cb)
            variant = nb <= CP.BATCH_GROUP_MAX ? "fused" : "per-phase"
            cols = (; cols0..., variant)
            for R in (isgpu(run) ? sizes : sizes[1:1])
                panel_on(run, "batched") || break
                t = ensemble_row!(
                    run, prob, cb, EnsembleBatched(), R; cols..., panel = "batched"
                )
                t === nothing && break
            end
            for R in threads
                (isgpu(run) && panel_on(run, "threads")) || break
                ensemble_row!(
                    run, prob, cb, EnsembleThreads(), R; cols..., panel = "threads",
                    note = run.backend_name == "rocm" ?
                        "$(run.hw_queues) hardware queues" : ""
                )
            end
            for alg in (SequentialCPM(), cb), R in cpus
                (!isgpu(run) && panel_on(run, "cpu")) || break
                ensemble_row!(
                    run, prob, alg, EnsembleThreads(), R; backend = host, cols...,
                    panel = "cpu"
                )
            end
        end
        release!(run)
    end
    panel_on(run, "batched") && wanted(run, "Heldring2022") && !has_heldring() && row!(
        run; status = "not_available", FIG..., panel = "batched", case = "Heldring2022",
        model = "Heldring2022",
        note = "PottsModels has no Heldring2022 yet"
    )
    run_panel(devices, run, "devices"; figure = "S4")
    return nothing
end

function devices(run)
    D = isgpu(run) ? KA.ndevices(run.backend) : 0
    cols = (; figure = "S4", panel = "devices", model = "GranerGlazier")
    if D < 2
        row!(
            run; status = "not_available", cols..., case = "GranerGlazier",
            note = "needs more than one device, there are $D"
        )
        return nothing
    end
    T = float_type(run)
    for (scale, R) in ((2, 512), (8, 64)), d in unique([1, 2, D])
        prob = graner(T, scale; run.seed)
        guarded(run; cols...) do
            ensemble_row!(
                run, prob, CheckerboardCPM(), EnsembleBatched(), R; cols...,
                case = "GranerGlazier $(72scale)²",
                variant = d == 1 ? "1 device" : "$d devices",
                solve_kw = (; devices = 1:d)
            )
        end
    end
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
