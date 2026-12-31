# Supplementary Figure S2: the cost of fields, intracellular dynamics and site ODEs.
#
# Panels:
#   pde    the steppers of LatticePDE on one stiff linear field (D = 50, decay 1, a square
#          source), and the flux form `DivKGrad(:face)`. A window is one MCS (dt = 1). The
#          field starts again from zero every 10 windows: an implicit solver that starts
#          from the steady state would have nothing to do.
#          `substeps` gives each stepper's substeps and `rel_error` its error after the
#          first window (one decay time) against `ExplicitEuler` in Float64 with four times
#          its stable substeps. The steppers differ in accuracy, so read the two together.
#          `QuasiSteady` solves another problem (the steady state) and has no error here.
#   cell   ODEs, SDEs and jumps in every cell, beside the same model without them
#   site   `CellSitePhase`: one ODE per site whose rate reads a live sum over its cell
#          (D-440, D-446), and a field with live sums
include("common.jl")
const RUN = PaperBench.start(ARGS; name = "04_subcellular_and_pde_solvers", pin = :single)
using PottsDynamics, PottsModels
PaperBench.load_device!(RUN)
include("measure.jl")
include("cases.jl")
using LatticePDE: LatticePDE, BDF2, CrankNicolson, DivKGrad, Grid, LatticeDiscretization,
    QuasiSteady, discretize, laplacian, lattice_domain, substep_counts
using OrdinaryDiffEqRosenbrock: OrdinaryDiffEqRosenbrock
using OrdinaryDiffEqTsit5: Tsit5
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, ConstantRateJump, JumpSystem,
    MassActionJump, PDESystem, Pre, @named, t_nounits, D_nounits

const SMOKE = RUN.smoke
const T = float_type(RUN)
const FIG = (; figure = "S2")

# ---------------------------------------------------------------------------------------
# Fields

function stiff_field(dims; T, backend, form = :laplacian)
    t, D = t_nounits, D_nounits
    ModelingToolkitBase.@parameters x y Dc = 50.0 k = 1.0 s = 1.0
    ModelingToolkitBase.@variables c(..) src(..)::Bool [input = true]
    C, S = c(t, x, y), src(t, x, y)
    flux = form === :laplacian ? Dc * laplacian(C) : DivKGrad(:face)(Dc, C)
    @named stiff = PDESystem(
        D(C) ~ flux - k * C + s * S, [c(0, x, y) ~ 0.0],
        lattice_domain(t, (x, y), dims; tspan = (0.0, 1.0e7)), [t, x, y], [C, S], [Dc, k, s]
    )
    source = falses(dims)
    w = dims[1] ÷ 8
    lo = (dims[1] - w) ÷ 2
    source[lo:(lo + w), lo:(lo + w)] .= true
    return discretize(
        stiff, LatticeDiscretization(Grid(dims); T, backend); inputs = [src => source]
    )
end

field_of(integ) = Float64.(vec(Array(integ.u)))
function panel_pde(run)
    sides = SMOKE ? (32,) : (128, 512, 1024)
    algs = [
        ("ExplicitEuler", ExplicitEuler()), ("BackwardEuler", BackwardEuler()),
        ("CrankNicolson", CrankNicolson()), ("BDF2", BDF2()),
        ("QuasiSteady", QuasiSteady()),
    ]
    for L in sides
        dims = (L, L)
        ref = nothing
        for form in (:laplacian, :face), (name, alg) in algs
            (form === :face && name ∉ ("ExplicitEuler", "BackwardEuler")) && continue
            wanted(run, name) || continue
            cols = (;
                FIG..., panel = "pde", case = "stiff_$L", model = "stiff field",
                variant = form === :face ? "$name DivKGrad(:face)" : name, algorithm = name,
                dims, sites = L^2, float_type = string(T), trajectories = 1,
            )
            guarded(run; cols...) do
                integ = init(
                    stiff_field(dims; T, run.backend, form), alg; dt = 1.0, NOSAVE...
                )
                function go!(n)
                    for i in 1:n
                        i % 10 == 1 && CP.reinit!(integ)
                        step!(integ)
                    end
                    KA.synchronize(run.backend)
                    return nothing
                end
                go!(1)
                u1 = field_of(integ)
                t = time_blocks(go!, run)
                row!(run; t.blocks, t.mcs, cols..., note = "one window (dt = 1) per MCS")
                n = first(substep_counts(integ))
                row!(run; metric = "substeps", value = n, unit = "1/window", cols...)
                name == "QuasiSteady" && return nothing
                L == first(sides) || return nothing
                if ref === nothing
                    p = stiff_field(dims; T = Float64, backend = KA.CPU())
                    stable = init(p, ExplicitEuler(); dt = 1.0, NOSAVE...)
                    steps!(stable, 1, KA.CPU())
                    n4 = 4 * first(substep_counts(stable))
                    i = init(p, ExplicitEuler(; substeps = n4); dt = 1.0, NOSAVE...)
                    steps!(i, 1, KA.CPU())
                    ref = field_of(i)
                end
                row!(
                    run; metric = "rel_error", unit = "1", cols...,
                    value = sqrt(sum(abs2, u1 .- ref) / sum(abs2, ref)),
                    note = "after 1 window, 2-norm, against ExplicitEuler in Float64"
                )
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Intracellular dynamics

# FitzHugh–Nagumo in every cell, plain, with noise and absent
@potts_model Quiet begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @sweep Metropolis(; temperature = 5.0)
end
@potts_model Excitable begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @parameters begin
        ε = 0.08
        a₀ = 0.7
        b₀ = 0.8
        I₀ = 0.5
    end
    @variables begin
        v(cell) = 0.0
        w(cell) = 0.0
    end
    @equations begin
        D(v) ~ v - v^3 / 3 - w + I₀
        D(w) ~ ε * (v + a₀ - b₀ * w)
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @sweep Metropolis(; temperature = 5.0)
end
@potts_model NoisyExcitable begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @parameters begin
        ε = 0.08
        a₀ = 0.7
        b₀ = 0.8
        I₀ = 0.5
        s = 0.1
    end
    @variables begin
        v(cell) = 0.0
        w(cell) = 0.0
    end
    @brownians W
    @equations begin
        D(v) ~ v - v^3 / 3 - w + I₀ + s * W
        D(w) ~ ε * (v + a₀ - b₀ * w)
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @sweep Metropolis(; temperature = 5.0)
end

# a gene that switches on and off, and its product (docs, "Jumps")
function gene_system()
    t = t_nounits
    ModelingToolkitBase.@variables N(t) = 0.0 active(t) = 0.0
    ModelingToolkitBase.@parameters k = 2.0 γ = 0.1
    return JumpSystem(
        [
            ConstantRateJump(ifelse(active > 0.5, 0.1, 0.2), [active ~ 1 - Pre(active)]),
            MassActionJump(k * active, [0 => 1], [N => 1]; scale_rates = false),
            MassActionJump(γ, [N => 1], [N => -1]; scale_rates = false),
        ], t, [N, active], [k, γ]; name = :gene
    )
end
const GENE = gene_system()
@potts_model Expressing begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @components cells(cell) gene = GENE
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @sweep Metropolis(; temperature = 5.0)
end

function cells_prob(model, L; seed, kw...)
    sys = model(; name = :cells, lattice = (L, L))
    return PottsProblem(sys, colony_state((L, L), 5, L), FOREVER; T, seed, kw...)
end

function panel_cell(run)
    sides = SMOKE ? (24,) : (128, 512)
    host(alg) = PottsDynamics.Adaptive(alg; reltol = 1.0e-3, abstol = 1.0e-6)
    arms = [
        ("no ODE", Quiet, nothing, false),
        ("ExplicitEuler(20)", Excitable, ExplicitEuler(; substeps = 20), false),
        ("RK4(5)", Excitable, PottsDynamics.RK4(; substeps = 5), false),
        ("Rosenbrock23", Excitable, Rosenbrock23(), false),
        (
            "EulerMaruyama(20)", NoisyExcitable,
            PottsDynamics.EulerMaruyama(; substeps = 20), false,
        ),
        ("SSA", Expressing, SSA(), false),
        ("OrdinaryDiffEq Tsit5", Excitable, host(Tsit5()), true),
        (
            "OrdinaryDiffEq Rosenbrock23", Excitable,
            host(OrdinaryDiffEqRosenbrock.Rosenbrock23()), true,
        ),
    ]
    alg = CheckerboardCPM()
    for L in sides, (name, model, solver, hostonly) in arms
        wanted(run, name) || continue
        cols = (;
            FIG..., panel = "cell", case = "cells_$L", model = string(nameof(model)),
            variant = name,
        )
        if hostonly && isgpu(run)
            row!(
                run; status = "unsupported", cols...,
                note = "OrdinaryDiffEq solves the cell equations on the CPU only"
            )
            continue
        end
        guarded(run; cols...) do
            kw = solver === nothing ? (;) : (; ode_solver = solver)
            bench_solo!(run, cells_prob(model, L; run.seed, kw...), alg; cols...)
        end
    end
    for (name, dynamics, solver) in (("ODE", :ode, Rosenbrock23()), ("SSA", :ssa, SSA()))
        wanted(run, "Mulberry2020") || continue
        L = SMOKE ? 48 : 300
        cols = (;
            FIG..., panel = "cell", case = "Mulberry2020_$L", model = "Mulberry2020",
            variant = name,
        )
        guarded(run; cols...) do
            bench_solo!(run, mulberry(T, L; run.seed, dynamics, solver), alg; cols...)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Site ODEs

# Molecules of a cell's pool `P` bind at its sites (docs, "Site ODEs"). `free` is algebraic,
# so its sum is live: it is computed again at every stage of the solver. `HeldBinding` holds
# the sum over the MCS, the scheme that D-440 replaced. (The rates are such that a bound
# molecule leaves again, so the timed state is steady, not empty.)
@potts_model LiveBinding begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @parameters begin
        k = 0.01
        r = 0.1
        P = 100.0
    end
    @variables begin
        N(site) = 0.0
        free(cell)
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @equations begin
        free ~ P - integral(N)
        D(N) ~ k * free[owner] - r * N
    end
    @sweep Metropolis(; temperature = 5.0)
end
@potts_model HeldBinding begin
    @structural_parameters lattice = (64, 64)
    @kinds medium cell
    @parameters begin
        k = 0.01
        r = 0.1
        P = 100.0
    end
    @variables begin
        N(site) = 0.0
        S(cell) = 0.0
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @after_mcs S ~ integral(N)
    @equations D(N) ~ k * (P - S[owner]) - r * N
    @sweep Metropolis(; temperature = 5.0)
end

function panel_site(run)
    sides = SMOKE ? (24,) : (128, 512)
    ros = Rosenbrock23(; reltol = 1.0e-3, abstol = 1.0e-3)
    arms = [
        ("live sum, Rosenbrock23", LiveBinding, ros, 0.01),
        ("live sum, Rosenbrock23, stiff", LiveBinding, ros, 100.0),
        ("live sum, RK4(5)", LiveBinding, PottsDynamics.RK4(; substeps = 5), 0.01),
        ("live sum, ExplicitEuler(20)", LiveBinding, ExplicitEuler(; substeps = 20), 0.01),
        ("held sum, Rosenbrock23", HeldBinding, ros, 0.01),
    ]
    alg = CheckerboardCPM()
    for L in sides, (name, model, solver, k) in arms
        wanted(run, name) || continue
        cols = (;
            FIG..., panel = "site", case = "binding_$L", model = string(nameof(model)),
            variant = name,
        )
        guarded(run; cols...) do
            sys = model(; name = :binding, lattice = (L, L))
            prob = PottsProblem(
                sys, [colony_state((L, L), 5, L); :k => k], FOREVER; T, run.seed,
                solvers = [:N => solver]
            )
            bench_solo!(run, prob, alg; cols...)
        end
    end
    if wanted(run, "MoriWavePinning")
        cols = (;
            FIG..., panel = "site", case = "MoriWavePinning_56", model = "MoriWavePinning",
            variant = "@fields live sum, ExplicitEuler(100)",
        )
        guarded(run; cols...) do
            bench_solo!(run, mori(T; run.seed), alg; cols...)
        end
    end
    return nothing
end

function main(run)
    run_panel(panel_pde, run, "pde"; FIG...)
    run_panel(panel_cell, run, "cell"; FIG...)
    run_panel(panel_site, run, "site"; FIG...)
    return nothing
end
main(RUN)
exit(PaperBench.finish(RUN))
