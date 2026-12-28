# The field phases of `EnsembleBatched`: the hooks of ensembles.jl (`_batch_trait`,
# `_batch_phase`, `_brun_phase!`) for `FieldPhase`. The phase of an explicit algorithm runs
# as one launch per field kernel for all running replicas (`batched_field_cache`). An
# implicit algorithm runs once per replica.

# read from the types, before a batch exists
function _batch_trait(ph::FieldPhase)
    explicit = ph.alg isa Union{Problems.ExplicitEuler, Problems.ExplicitMap}
    return _BatchTrait(ph, explicit ? :batched : :replica)
end
_batch_trait(c::BatchedFieldCache) = _BatchTrait(c, :batched)

function _batch_phase(ph::FieldPhase, ros)
    igs = ros.integs
    try
        return batched_field_cache(
            ph, [ig.state for ig in igs], [ig.p for ig in igs], [ig.ctx for ig in igs],
            ros.backend; record = ros.m.S
        )
    catch err
        err isa Problems.BatchRefusal || rethrow()
        @debug "EnsembleBatched: a field phase runs once per trajectory: $(err.msg)"
        return _ReplicaPhase(ph)
    end
end

# A batch runs an implicit or steady field solve once per trajectory, one after another: a
# notice, once per session. Returns whether the model has such a phase.
function _unbatched_field_notice(phases::Phases)
    _has_implicit_field_phase(phases) || return false
    names = unique!(
        [
            string(nameof(typeof(ph.alg))) for ph in _field_phases(phases)
                if ph.alg isa Problems.AbstractImplicitFieldAlgorithm
        ]
    )
    @info string(
        "EnsembleBatched: the field solver ", join(("`$n`" for n in names), ", "),
        " has no batched form, so it runs once per trajectory, one after another. \
            `EnsembleThreads()` runs whole trajectories at once and can be faster for \
            this model: `solve(ens, alg, EnsembleThreads(); …)`"
    ) maxlog = 1
    return true
end

function _brun_phase!(B::_EnsembleBatch, c::BatchedFieldCache, part)
    # a trajectory that ended leaves the batch: `running` only shrinks
    b = c.batch
    b.nactive == length(B.running) ||
        Problems.set_active!(b, [r in B.running for r in eachindex(B.integs)])
    n = batched_field_step!(c, _batch_mcs(B), part, _batch_ended(B.observer))
    _count_launches!(B, n)
    return nothing
end
# The MCS at which the stop rule ended each trajectory (-1: it runs). The device writes it;
# the host drops the trajectory from `running` some samples later.
_batch_ended(::Nothing) = nothing
_batch_ended(ob::_BatchObserver) = ob.stop === nothing ? nothing : ob.ended
