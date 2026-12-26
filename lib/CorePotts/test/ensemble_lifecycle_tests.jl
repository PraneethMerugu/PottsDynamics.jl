# Batched lifecycle and conversion rounds (`_PipelineBatch`, lifecycle_pipeline.jl): R
# replicas of one arena step through one set of launches and must equal their solo runs
# bitwise: every state array (ids, generations, serials, kinds, σ, trackers, links, model
# variables), the lifecycle statistics, the launch counts and the event logs, after every
# MCS. The random models are those of the solo pipelines' tests, which compare the solo
# runs with serial references. Most run under frozen dynamics, so that only the lifecycle
# changes the state; one model also copies, without a volume term, so that its sweeps are
# repeatable. On the CPU a batch is only built here (`solve` refuses it).

@testsetup module CP_ensemble_lifecycle
using CorePotts
using CorePotts: KernelAbstractions, EVENT_DIVIDE, EVENT_NONE, EVENT_REMOVE,
    EVENT_TRANSITION, draw, uniform, stream_id, cell_entity
using SciMLBase: init, step!, remake
const CP = CorePotts

# an arena in host memory whose records are plain `Array`s (the batch keeps it alive); their
# kernel form is PoCL's device array, moved by a byte offset (as ensemble_batched_tests.jl)
struct ElArena
    bytes::Vector{UInt8}
end
function CP._arena_slice_array(a::ElArena, ::Type{T}, dims::Dims, off::Int) where {T}
    return unsafe_wrap(Array, Ptr{T}(pointer(a.bytes) + off), dims)
end
const ElCLArray = KernelAbstractions.POCL.CLDeviceArray
@inline function CP._slice_device_array(
        a::ElCLArray{T, N, A}, off::Int
    ) where {T, N, A}
    return ElCLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end

const EL_NOSAVE = (; save_start = false, save_everystep = false, save_end = false)
el_solo(q, alg, backend) = init(q, alg; backend, EL_NOSAVE...)
# R replicas of `prob`, replica r with the parameters `p(r)`
el_replicas(prob, R, p = r -> prob.p) =
    [remake(prob; replica = prob.replica + UInt32(r), p = p(r)) for r in 1:R]

"""The batch of `probs`: `(B, P)`, its `_EnsembleBatch` and its `_PipelineBatch`, as
`_batch_build` makes them once `ensembles.jl` calls `_arena_pipelines`."""
function el_batch(probs, alg, backend; groups = identity)
    cpu = backend isa KernelAbstractions.CPU
    plan = CP._ArenaAlloc(nothing, 0, 0)
    sizing = init(first(probs), alg; backend, EL_NOSAVE..., _rng_seeds = false, _arena = plan)
    CP._arena_pipelines(sizing, plan; groups)
    S = CP._arena_record(plan)
    n = S * length(probs)
    arena = cpu ? ElArena(zeros(UInt8, n)) : KernelAbstractions.zeros(backend, UInt8, n)
    integs = map(enumerate(probs)) do (r, q)
        al = CP._ArenaAlloc(arena, (r - 1) * S, S)
        CP._arena_pipelines(init(q, alg; backend, EL_NOSAVE..., _arena = al), al; groups)
    end
    B = CP._batch_check([integs...], arena, S, backend)
    return B, CP._pipeline_batch(B.integs, B.m, B.keys, B.ps)
end

"""One MCS of the batch (`_bstep!` with the batched lifecycle and conversion passes); with
`sweeps = false` without the sweeps and the other phases, which run for every replica."""
function el_step!(B, P; sweeps = true)
    order = first(B.integs).f.phases.mcs
    attempts = [ig.nmobile * ig.f.attempts for ig in B.integs]
    foreach(e -> el_entry!(B, P, e, sweeps), order)
    for (r, ig) in enumerate(B.integs)
        P.on[r] && CP._after_mcs!(ig, attempts[r])
    end
    return nothing
end
el_entry!(B, P, ::CP.LifecyclePhase, sweeps) = CP._brun_lifecycle!(P)
el_entry!(B, P, e, sweeps) = (sweeps && CP._brun_entry!(B, e, (1, 1)); nothing)
function el_entry!(B, P, e::Tuple, sweeps)
    for ph in e
        if ph isa CP.ConvertPass
            CP._brun_convert!(P, ph)
        elseif sweeps
            CP._brun_phase!(B, ph, (1, 1))
        end
    end
    return nothing
end

el_arrays(u) = (;
    ownership = Array(u.ownership), cell = map(Array, u.cell), site = map(Array, u.site),
    model = map(Array, u.model),
)
"""The names of the arrays in which two host states differ (`isequal`, so bitwise up to
the sign of NaN)."""
function el_diff(a, b)
    d = a.ownership == b.ownership ? Symbol[] : [:ownership]
    for part in (:cell, :site, :model), k in keys(getfield(a, part))
        isequal(getfield(a, part)[k], getfield(b, part)[k]) || push!(d, k)
    end
    return d
end
el_counts(s) = NamedTuple(f => getfield(s, f) for f in fieldnames(typeof(s)))

"""Step `probs` as a batch and alone for `rounds` MCS. `on(t)` gives the replicas that step
in MCS `t` (all by default; then without sweeps). Returns `(; diff, stats, launches, logs,
total, B, P, solos)`: the arrays that differed after any MCS, whether the lifecycle
statistics, the launch counts and the event logs agree, and the statistics summed over
the replicas."""
function el_compare(
        probs, rounds; alg = CheckerboardCPM(), backend = CP.CPU(), groups = identity,
        on = nothing
    )
    B, P = el_batch(probs, alg, backend; groups)
    solos = [el_solo(q, alg, backend) for q in probs]
    diff = Set{Symbol}()
    for t in 1:rounds
        on === nothing || CP._set_active!(P, on(t))
        el_step!(B, P; sweeps = on === nothing)
        for (r, s) in enumerate(solos)
            P.on[r] && step!(s)
            union!(diff, el_diff(el_arrays(B.integs[r].state), el_arrays(s.state)))
        end
    end
    foreach(CP._fold_all!, B.integs)
    foreach(CP._fold_all!, solos)
    pairs = collect(zip(B.integs, solos))
    stats = all(((b, s),) -> isequal(
        el_counts(b.stats.lifecycle), el_counts(s.stats.lifecycle)), pairs)
    # a sweepless step does not count the sweep's launches
    launches = on !== nothing || all(((b, s),) -> b.stats.launches == s.stats.launches, pairs)
    logs = all(((b, s),) -> CP._division_records(b) == CP._division_records(s), pairs)
    total = mapreduce(b -> el_counts(b.stats.lifecycle), (a, b) -> map(+, a, b), B.integs)
    return (; diff, stats, launches, logs, total, B, P, solos)
end
el_ok(x) = isempty(x.diff) && x.stats && x.launches && x.logs

# events whose rates are parameters, so that each replica has its own
const EL_EVENT = stream_id("el.event")
function el_trigger(st, p, ctx, key, mcs, c)
    x = uniform(Float32, draw(key, mcs, cell_entity(c, st.cell.generation[c]), EL_EVENT)[1])
    x < p.dies && return EVENT_REMOVE
    st.cell.volume[c] >= 4 || return EVENT_NONE
    x < p.dies + p.divides && return EVENT_DIVIDE
    return x < p.dies + p.divides + 0.05f0 ? EVENT_TRANSITION : EVENT_NONE
end
el_kind(st, p, ctx, key, mcs, c) = Int32(st.cell.kind[c] % 3 + 1)

"""`prob` with the events of `el_trigger`, the division side `side` and, with `live`, with
copies (`prob` must then hold no volume term: λ = 0)."""
function el_rates(prob, side, live, delta_H, commit!, temperature, frozen)
    lc = Lifecycle(el_trigger; kind = el_kind, normal = SidedPlane(AlongMinorAxis(), side))
    kw = live ? (;) : (; constraint = frozen)
    f = CPMFunction(delta_H; commit!, temperature, lifecycle = lc, kw...)
    return remake(prob; f)
end
for n in names(@__MODULE__; all = true)
    startswith(string(n), r"el_|EL_") && @eval export $n
end
end

@testitem "batched lifecycle: random models equal their solo runs" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :sciml] begin
    include("shared/ensemble_lifecycle_cases.jl")
    el_lifecycle_cases(CorePotts.CPU(), Float64)
end

@testitem "batched lifecycle: random models on the device" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        el_lifecycle_cases(PottsDevices.device_backend(), Float32)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end

@testitem "batched lifecycle: compartment clusters equal their solo runs" setup = [
    CP_lifecycle_clusters, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :sciml] begin
    include("shared/ensemble_lifecycle_cases.jl")
    el_cluster_cases(CorePotts.CPU(), Float64)
end

@testitem "batched lifecycle: compartment clusters on the device" setup = [
    CP_lifecycle_clusters, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        el_cluster_cases(PottsDevices.device_backend(), Float32)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end

@testitem "batched conversion passes equal their solo runs" setup = [
    CP_convert_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :convert, :sciml] begin
    include("shared/ensemble_lifecycle_cases.jl")
    el_convert_cases(CorePotts.CPU(), Float64)
end

@testitem "batched conversion passes on the device" setup = [
    CP_convert_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :convert, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        el_convert_cases(PottsDevices.device_backend(), Float32)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end
