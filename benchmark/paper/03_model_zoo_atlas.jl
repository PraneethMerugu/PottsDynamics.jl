# Figure 4C and the supplementary atlas: every model of Figures 2 and 3 at its published
# size, from its published start or, without one, a synthetic start.
#
#     julia benchmark/paper/03_model_zoo_atlas.jl --backend rocm --require-gpu
#
# Rows per model and algorithm: the time per MCS; the peak memory of the device
# (`peak_device_bytes`, only where the package can tell); and the length of a full run
# (`full_run_h`), the time per MCS times the MCS of the published run. That length has the
# status `projected`: the time is measured at the start of the run, and a model whose cells
# grow in number becomes slower later. The column `basis` says whether the start is
# published or synthetic, and for `full_run_h` whether the length is the paper's, our
# reproduction's or pilot's, or that of the example in the model's documentation (`atlas` in
# cases.jl).
include("common.jl")
const RUN = PaperBench.start(ARGS; name = "03_model_zoo_atlas", pin = :single)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")

const FIG = (; figure = "4C", panel = "atlas")

# The device's free memory without the pool of freed arrays, so that its fall during a case
# is the most that the case ever held
function raw_free(run)
    run.backend_name in ("rocm", "cuda") || return nothing
    return CP._device_free_memory(run.backend)
end

function atlas_case(run, e, alg)
    T = float_type(run)
    cols = (; FIG..., case = "$(e.id) $(e.model)", model = e.model, variant = e.id)
    release!(run)
    free0 = raw_free(run)
    r = guarded(run; cols..., algorithm = alg_name(alg)) do
        prob = (run.smoke ? e.small : e.full)(T, run.seed)
        bench_solo!(
            run, prob, alg; cols..., basis = e.start,
            note = run.smoke ? "small lattice" : ""
        )
    end
    r === nothing && return nothing
    e_cols = (; r.cols..., basis = something(e.length, ""))
    if free0 !== nothing
        row!(
            run; r.cols..., metric = "peak_device_bytes", unit = "B",
            value = max(free0 - raw_free(run), 0),
            note = "fall of the device's free memory, with the pool of its package"
        )
    end
    if e.mcs === nothing
        row!(
            run; e_cols..., status = "not_available", metric = "full_run_h", value = NaN,
            unit = "h", note = "no published run length for this start"
        )
    else
        row!(
            run; e_cols..., status = "projected", metric = "full_run_h", unit = "h",
            value = r.ms * e.mcs / 3.6e6,
            note = "$(e.mcs) MCS ($(e.source)) at the speed of the start" *
                (run.smoke ? " of a small lattice" : "")
        )
    end
    return nothing
end

function main(run)
    entries = Any[atlas()...]
    if has_heldring()
        push!(
            entries, (;
                id = "16", model = "Heldring2022", mcs = HELDRING_MCS,
                start = :published, length = :paper, source = "the paper's run",
                full = (T, seed) -> heldring(T; seed),
                small = (T, seed) -> heldring(T; seed),
            )
        )
    else
        wanted(run, "Heldring2022") && row!(
            run; status = "not_available", FIG..., case = "16 Heldring2022", variant = "16",
            model = "Heldring2022", note = "PottsModels has no Heldring2022 yet"
        )
    end
    for e in entries, alg in sweeps(run)
        wanted(run, "$(e.id) $(e.model)") && atlas_case(run, e, alg)
    end
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
