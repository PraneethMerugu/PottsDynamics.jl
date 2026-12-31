# Figure 4A: the time of one run against the lattice, in 2D and 3D, and what
# `SequentialCPM(; skip_interior = true)` saves on the CPU.
#
#     julia benchmark/paper/01_single_run_scaling.jl --backend cpu
#     julia benchmark/paper/01_single_run_scaling.jl --backend rocm --require-gpu
#
# Panels: `2d`, `3d`, `skip_interior`. A case that needs more memory than there is gives a
# row with the status `oom_skip`. On the CPU the 3D tissue stops at 256³, because a block of
# a larger lattice takes minutes.
include("common.jl")
const RUN = PaperBench.start(ARGS; name = "01_single_run_scaling", pin = :single)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")

const SMOKE = RUN.smoke
const T = float_type(RUN)
const FIG = (; figure = "4A")

function panel_2d(run)
    seed = run.seed
    scales = SMOKE ? (1, 2) : (1, 2, 4, 8, 16)
    arms = [
        ("GranerGlazier", "", s -> graner(T, s; seed)),
        ("Merks2008", "", s -> merks2008(T, 72s; seed)),
        ("Vesicles", "bending reach 5", s -> vesicles(T, 72s, 5; seed)),
        ("Vesicles", "bending reach 6", s -> vesicles(T, 72s, 6; seed)),
    ]
    for (model, variant, build) in arms, alg in sweeps(run)
        wanted(run, model) || continue
        bytes = 200.0               # an upper estimate for the first size
        for s in scales
            cols = (; FIG..., panel = "2d", case = "$(model)_$(72s)", model, variant)
            guarded(run; cols...) do
                r = bench_sized!(
                    () -> build(s), run, alg; sites = (72s)^2,
                    bytes_per_site = bytes, cols...
                )
                r === nothing || (bytes = r.cols.vram_bytes_per_site)
            end
        end
    end
    return nothing
end

function panel_3d(run)
    seed = run.seed
    sides = SMOKE ? (24, 1024) :
        isgpu(run) ? (64, 128, 256, 512, 768, 1024) : (64, 128, 256)
    for alg in sweeps(run)
        wanted(run, "Tissue3D") || continue
        bytes = 200.0
        for L in sides
            dims = (L, L, L)
            cols = (;
                FIG..., panel = "3d", case = "Tissue3D_$L", model = "Tissue3D", dims,
                cells = tissue3d_cells(dims),
            )
            # a smoke run only shows that the guard refuses 1024³
            if SMOKE && L == 1024
                row!(
                    run; status = "oom_skip", sites = L^3, algorithm = alg_name(alg),
                    trajectories = 1, note = something(
                        fits(run, L^3, bytes), "a smoke run does not run this size"
                    ), cols...
                )
                continue
            end
            guarded(run; cols...) do
                r = bench_sized!(
                    () -> tissue3d(T, dims; seed), run, alg; sites = L^3,
                    bytes_per_site = bytes, max_mcs = 500, cols...
                )
                # the next size keeps the bytes per site: the cells scale with the lattice
                r === nothing || (bytes = r.cols.vram_bytes_per_site)
            end
        end
    end
    radii = SMOKE ? (6,) : (6, 10, 15, 20)
    for (model, dims, build) in (
                (
                    "FortunaMigration", R -> fortuna_dims(R, 0.1),
                    R -> fortuna(T, R; seed, φ_l = 0.1),
                ),
                (
                    "DalCastelChemotaxis", R -> dalcastel_dims(R, 0.05),
                    R -> dalcastel(T, R; seed),
                ),
            ),
            alg in sweeps(run)

        wanted(run, model) || continue
        for R in radii
            cols = (; FIG..., panel = "3d", case = "$(model)_R$R", model)
            guarded(run; cols...) do
                bench_sized!(
                    () -> build(R), run, alg; sites = prod(dims(R)), bytes_per_site = 400.0,
                    cols...
                )
            end
        end
    end
    return nothing
end

function panel_skip(run)
    cols0 = (; figure = "S4", panel = "skip_interior")
    if isgpu(run)
        row!(
            run; status = "unsupported", case = "skip_interior", cols0...,
            note = "SequentialCPM runs on the CPU: see the run with --backend cpu"
        )
        return nothing
    end
    seed = run.seed
    cases = [
        ("ShearedFoam", SMOKE ? (32,) : (64, 128, 256), L -> foam(T, L; seed)),
        (
            "OpenVTGrowingMonolayer", SMOKE ? (40,) : (100, 200, 400),
            L -> monolayer(T, L; seed),
        ),
    ]
    for (model, Ls, build) in cases, L in Ls
        wanted(run, model) || continue
        cols = (; cols0..., case = "$(model)_$L", model)
        ms = map((false, true)) do skip_interior
            guarded(run; cols...) do
                bench_solo!(
                    run, build(L), SequentialCPM(; skip_interior); cols...,
                    variant = skip_interior ? "skip_interior" : "all sites"
                )
            end
        end
        any(isnothing, ms) || row!(
            run; metric = "speedup", value = ms[1].ms / ms[2].ms, unit = "x", cols...,
            variant = "skip_interior", note = "ratio of the medians"
        )
    end
    return nothing
end

function main(run)
    run_panel(panel_2d, run, "2d"; FIG...)
    run_panel(panel_3d, run, "3d"; FIG...)
    run_panel(panel_skip, run, "skip_interior"; figure = "S4")
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
