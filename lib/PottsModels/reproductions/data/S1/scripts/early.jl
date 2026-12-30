# How fast the mixture of the two-layer circuit rounds up without cadherin adhesion: 8 runs
# with SequentialCPM on boundary sites. Writes ../early.tsv to OUT.
#
#   julia -t 4 --project=lib/PottsModels/test early.jl OUT [MCS]
#
# With `s_E = 0` the signals do not change the motion of the cells, so the shapes depend on
# the number of MCS only and not on the clock of the equations. The paper's Fig. 5 shows
# this case at 1, 4, 15 and 200 h, so it tells how many MCS are in one hour there. MCS
# (default 40 000) ends the runs sooner; the rows that remain are the same.
using PottsDynamics, PottsModels

function main(out, mcs = 40_000)
    times = filter(<=(mcs), [1000, 4000, 10_000, 15_000, 40_000])
    @named layers = Mulberry2020()
    start(k) = [mulberry2020_state(; seed = k); :s_E => 0.0]
    prob = PottsProblem(
        layers, start(1), (0, mcs); seed = 0, ode_solver = PottsDynamics.Rosenbrock23()
    )
    states = [remake(prob; u0 = start(k), seed = k) for k in 1:8]
    ens = EnsembleProblem(prob; prob_func = (_, ctx) -> states[ctx.sim_id])
    sols = solve(
        ens, SequentialCPM(; skip_interior = true), EnsembleThreads(); trajectories = 8,
        saveat = times, save_start = false
    )
    return open(out, "w") do io
        println(io, "seed\tmcs\tretcode\taggregates\troundness")
        for (k, sol) in enumerate(sols.u), (t, u) in zip(sol.t, sol.u)
            o = mulberry2020_observables(u)
            row = (k, t, sol.retcode, o.aggregates, round(o.roundness; digits = 3))
            println(io, join(row, '\t'))
        end
    end
end

main(ARGS[1], parse.(Int, ARGS[2:end])...)
