# A batch in which a stop rule ends some trajectories and a `TerminatePhase` others
# (terminate_phase_tests.jl). No volume term, so a run does not depend on the order of the
# work items, and each trajectory equals its solo run.
"""
Problems of 24 MCS, one per pair `(tstop, tend)` of `ends`: `stop_rule` ends trajectory r at
MCS `tstop`, and its `TerminatePhase` at MCS `tend`.
"""
function terminate_problems(ends; T = Float64, every = 1)
    d = (60, 60)
    σ, kinds = blocks(d, 5)
    phases = Phases(;
        end_mcs = (
            CorePotts.TerminatePhase((st, p, ctx, key, mcs) -> mcs + 1 >= p.tend; every),
        )
    )
    f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases)
    model = NamedTuple{(CorePotts.TERMINATE,)}((zeros(Int32, 1),))
    st = initial_state(σ, kinds; model)
    return map(enumerate(ends)) do (r, (tstop, tend))
        p = merge(gg_params(T), (; λ = T(0), tstop = T(tstop), tend = T(tend)))
        PottsProblem(f, st, Lattice(d), (0, 24), p; seed = 9, replica = r)
    end
end
stop_rule(v, p, mcs) = mcs >= p.tstop
terminate_medium() = CorePotts.BatchObservable{Int32}(
    (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0); over = :sites
)
const NEVER = 99
# (tstop, tend): the rule alone; the phase alone, later, so that it shortens the list of
# running trajectories after the rule ended the first; neither; both, either one first
const TERMINATE_ENDS = (
    (3, NEVER), (NEVER, 5), (NEVER, NEVER), (NEVER, 11), (7, 9), (14, 6),
)
const TERMINATE_AT = [3, 5, 24, 11, 7, 6]

"""Whether batch `B`, solved, ended each trajectory at its MCS with its solo state."""
function terminate_batch_wrong(B, probs, alg; kw...)
    sols = CorePotts._batch_solve!(B)
    return filter(eachindex(probs)) do r
        e, b = TERMINATE_AT[r], B.integs[r]
        p = probs[r].p
        solo = remake(probs[r]; p = merge(p, (; tend = oftype(p.tend, NEVER))))
        s = init(
            solo, alg; save_start = false, save_everystep = false, save_end = false, kw...
        )
        foreach(_ -> step!(s), 1:e)
        code = e == 24 ? ReturnCode.Success : ReturnCode.Terminated
        !(
            b.t == b.stats.mcs == e && b.stats.attempts == s.stats.attempts &&
                sols[r].retcode == code && sols[r].observables.t == 1:e &&
                Array(b.state.ownership) == Array(s.state.ownership)
        )
    end
end
