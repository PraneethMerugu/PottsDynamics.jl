# The ensembles of the page docs/models/mulberry2020.jl: every circuit with the rate
# equations, with their jump twin at two noise levels, and without cadherin adhesion. Writes
# `OUT/<circuit>_<arm>.tsv`, one row per run and saved time, with the measures of
# `mulberry2020_observables`; ../ensembles.tsv is these files joined under one header.
#
#   julia -t 4 --project=lib/PottsModels/test run.jl OUT BACKEND RUNS MCS [CIRCUIT_ARM…]
#
# BACKEND is `rocm` (CheckerboardCPM in Float32, all runs of an arm in one
# `EnsembleBatched`) or `cpu` (SequentialCPM on boundary sites, one thread per run). Run k
# has the start and the seed k in every arm. Every problem is built serially, before the
# threads start: building problems on several threads at once can give wrong code without an
# error, because `Symbolics.derivative` is not thread-safe. A system that is compiled once
# does not avoid this, since `PottsProblem` generates code too.
using PottsDynamics, PottsModels

# arm => (dynamics, Ω, s_E)
const ARMS = [
    "ode" => (:ode, 1.0, 1.6), "ssa" => (:ssa, 1.0, 1.6), "ssa_noisy" => (:ssa, 0.1, 1.6),
    "no_adhesion" => (:ode, 1.0, 0.0),
]
const CIRCUITS = (:two_layer, :three_layer, :single_genotype)

function ensemble(backend, circuit, (dynamics, Ω, s_E), runs, mcs)
    @named layers = Mulberry2020(; circuit, dynamics)
    start(k) = [mulberry2020_state(; circuit, seed = k, Ω); :s_E => s_E]
    T = backend === nothing ? Float64 : Float32
    prob = PottsProblem(
        layers, start(1), (0, mcs); seed = 0, T, ode_solver = PottsDynamics.Rosenbrock23()
    )
    # no run has the seed 0 of the ensemble's own problem: its random stream would then
    # differ from that of a run alone
    states = [remake(prob; u0 = start(k), seed = k) for k in 1:runs]
    ens = EnsembleProblem(prob; prob_func = (_, ctx) -> states[ctx.sim_id])
    kw = (; trajectories = runs, saveat = 0:(mcs ÷ 10):mcs)
    if backend === nothing
        return solve(ens, SequentialCPM(; skip_interior = true), EnsembleThreads(); kw...)
    end
    return solve(ens, CheckerboardCPM(), EnsembleBatched(); backend, kw...)
end

show_value(x) = x isa AbstractFloat ? string(round(x; digits = 5)) : string(x)

function write_rows(file, circuit, arm, sols)
    return open(file, "w") do io
        for (k, sol) in enumerate(sols.u), (t, u) in zip(sol.t, sol.u)
            t == 0 && continue
            o = mulberry2020_observables(u)
            k == 1 && t == sol.t[2] && println(
                io, join(["circuit"; "arm"; "seed"; "mcs"; "retcode"; keys(o)...], '\t')
            )
            row = Any[circuit, arm, k, t, sol.retcode, values(o)...]
            println(io, join(show_value.(row), '\t'))
        end
    end
end

function main(out, device, runs, mcs, wanted...)
    mkpath(out)
    for circuit in CIRCUITS, (arm, settings) in ARMS
        name = "$(circuit)_$arm"
        isempty(wanted) || name in wanted || continue
        backend = device == "rocm" ? Main.AMDGPU.ROCBackend() : nothing
        seconds = @elapsed begin
            sols = ensemble(backend, circuit, settings, parse(Int, runs), parse(Int, mcs))
        end
        write_rows(joinpath(out, name * ".tsv"), circuit, arm, sols)
        println(name, " ", round(seconds; digits = 1), " s")
        flush(stdout)
    end
    return nothing
end

ARGS[2] == "rocm" && @eval using AMDGPU
@eval main(ARGS...)
