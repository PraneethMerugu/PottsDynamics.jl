# The field phases of `EnsembleBatched`: the hooks of ensembles.jl (`_batch_phase_kind`,
# `_batch_phase`, `_brun_phase!`) for `FieldPhase`. The phase of an explicit algorithm runs
# as one launch per field kernel for all running replicas (`batched_field_cache`). An
# implicit algorithm runs once per replica.

# read from the types, before a batch exists
function _batch_phase_kind(ph::FieldPhase)
    explicit = ph.alg isa Union{Problems.ExplicitEuler, Problems.ExplicitMap}
    return explicit ? :batched : :replica
end
_batch_phase_kind(::BatchedFieldCache) = :batched

"""A field phase that a batch runs once per replica, since its runtimes do not batch."""
struct _ReplicaFieldPhase{P <: FieldPhase}
    phase::P
end
_batch_phase_kind(::_ReplicaFieldPhase) = :replica

function _batch_phase(ph::FieldPhase, integs, m, kernel)
    try
        return batched_field_cache(
            ph, [ig.state for ig in integs], [ig.p for ig in integs],
            [ig.ctx for ig in integs], first(integs).backend; record = m.S
        )
    catch err
        err isa Problems.BatchRefusal || rethrow()
        @debug "EnsembleBatched: a field phase runs once per trajectory: $(err.msg)"
        return _ReplicaFieldPhase(ph)
    end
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
_brun_phase!(B::_EnsembleBatch, ph::_ReplicaFieldPhase, part) =
    _brun_replicas!(B, ph.phase, part)
