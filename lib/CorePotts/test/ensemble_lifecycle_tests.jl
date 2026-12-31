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
using SciMLBase: SciMLBase, init, step!, remake
const CP = CorePotts

# an arena in host memory whose records are plain `Array`s (the batch keeps it alive); their
# kernel form is PoCL's device array, moved by a byte offset (as ensemble_batched_tests.jl)
struct ElArena
    bytes::Vector{UInt8}
end
@inline function CP.Exec.replica_array(a::Array, off::Int)
    return off == 0 ? a : unsafe_wrap(Array, pointer(a) + off, size(a))
end
function CP._arena_slice_array(a::ElArena, ::Type{T}, dims::Dims, off::Int) where {T}
    return unsafe_wrap(Array, Ptr{T}(pointer(a.bytes) + off), dims)
end
const ElCLArray = KernelAbstractions.POCL.CLDeviceArray
@inline function CP.Exec.replica_array(
        a::ElCLArray{T, N, A}, off::Int
    ) where {T, N, A}
    return ElCLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end

const EL_NOSAVE = (; save_start = false, save_everystep = false, save_end = false)
el_solo(q, alg, backend) = init(q, alg; backend, EL_NOSAVE...)
# R replicas of `prob`, replica r with the parameters `p(r)`
el_replicas(prob, R, p = r -> prob.p) =
    [remake(prob; replica = prob.replica + UInt32(r), p = p(r)) for r in 1:R]

"""The batch of `probs`, with the walks of at most `chunks` workgroups per replica."""
function el_batch(probs, alg, backend; chunks = typemax(Int), kw...)
    return Base.ScopedValues.with(CP._BATCH_CHUNKS => chunks) do
        backend isa KernelAbstractions.CPU ? el_host_batch(probs, alg; kw...) :
            CP._batch_build(probs, alg; backend, EL_NOSAVE..., kw...)
    end
end
# `_batch_build` on the CPU, whose arena is host memory
function el_host_batch(probs, alg; kw...)
    plan = CP._ArenaAlloc(nothing, 0, 0)
    CP._arena_init(first(probs), alg, plan; EL_NOSAVE..., _rng_seeds = false)
    S = CP._arena_record(plan)
    arena = ElArena(zeros(UInt8, S * length(probs)))
    recs = CP._arena_records(arena, length(probs), S, first(probs).lattice)
    integs = [CP._arena_init(q, alg, a; EL_NOSAVE...) for (a, q) in zip(recs, probs)]
    return CP._batch_check(integs, arena, S, CP.CPU(); kw...)
end
# end the runs of the replicas outside `on`, as a stop rule does
function el_end!(B, on)
    for r in B.running
        on[r] || (B.integs[r].retcode = SciMLBase.ReturnCode.Terminated)
    end
    return CP._drop_ended!(B)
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

"""Step `probs` as a batch and alone for `rounds` MCS. `on(t)` gives the replicas that still
run in MCS `t` (all by default). `group` is the batch's (0: a launch per phase, -1: its own
choice); by default the launches of the solo runs, which the CPU makes per phase.

Returns `(; diff, stats, launches, logs, whole, total, B, solos)`: the arrays that differed
after any MCS; whether the lifecycle statistics, the launch counts (when both launch their
sweeps alike) and the event logs agree; whether every entry of the MCS order ran in batched
launches; and the statistics summed over the replicas."""
function el_compare(
        probs, rounds; alg = CheckerboardCPM(), backend = CP.CPU(), chunks = typemax(Int),
        on = nothing, group = backend isa KernelAbstractions.CPU ? 0 : -1
    )
    B = el_batch(probs, alg, backend; chunks, group)
    whole = B.whole
    solos = [el_solo(q, alg, backend) for q in probs]
    diff = Set{Symbol}()
    for t in 1:rounds
        on === nothing || el_end!(B, on(t))
        running = copy(B.running)
        isempty(running) || CP._bstep!(B)
        foreach(r -> step!(solos[r]), running)
        for (r, s) in enumerate(solos)
            union!(diff, el_diff(el_arrays(B.integs[r].state), el_arrays(s.state)))
        end
    end
    foreach(CP._fold_all!, B.integs)
    foreach(CP._fold_all!, solos)
    pairs = collect(zip(B.integs, solos))
    stats = all(
        ((b, s),) -> isequal(
            el_counts(b.stats.lifecycle), el_counts(s.stats.lifecycle)
        ), pairs
    )
    alike = (B.G > 0) == (first(solos).cache.group > 0)
    launches = !alike || all(((b, s),) -> b.stats.launches == s.stats.launches, pairs)
    logs = all(((b, s),) -> CP._division_records(b) == CP._division_records(s), pairs)
    total = mapreduce(b -> el_counts(b.stats.lifecycle), (a, b) -> map(+, a, b), B.integs)
    return (; diff, stats, launches, logs, whole, total, B, solos)
end
el_ok(x) = isempty(x.diff) && x.stats && x.launches && x.logs && x.whole
# the batched lifecycle of a batch's MCS order
el_lifecycle(B) = only(e for e in B.order if e isa CP.BatchedLifecycle).pipes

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

@testitem "batched events with the contact pair store equal their solo runs" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :sciml] begin
    include("shared/ensemble_lifecycle_cases.jl")
    el_pairs_cases(CorePotts.CPU(), Float64; convert = false)
end

@testitem "batched events with the contact pair store on the device" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        el_pairs_cases(PottsDevices.device_backend(), Float32; convert = false)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end

@testitem "batched conversions with the contact pair store equal their solo runs" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :sciml] begin
    include("shared/ensemble_lifecycle_cases.jl")
    el_pairs_cases(CorePotts.CPU(), Float64; convert = true)
end

@testitem "batched conversions with the contact pair store on the device" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        el_pairs_cases(PottsDevices.device_backend(), Float32; convert = true)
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

@testitem "batched whole-cell connectivity equals its solo runs" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :pieces, :sciml] begin
    include("shared/ensemble_lifecycle_cases.jl")
    el_connectivity_cases(CorePotts.CPU(), Float64)
end

@testitem "batched whole-cell connectivity on the device" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :pieces, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        el_connectivity_cases(PottsDevices.device_backend(), Float32)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end

@testitem "batched lifecycle and conversion: no allocation of ours" setup = [
    CP_convert_pipeline, CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :convert] begin
    using AllocCheck: check_allocs
    const CP = CorePotts
    lat = Lattice((36, 36))
    # As in the solo pipelines' check: an allocation is ours when the innermost frame of
    # its backtrace outside Base is in CorePotts' source. Three paths are not warm: the
    # drain of a near-full event log into the host records, which grow (D-373), the text of
    # a warning, and a conversion of the launch arguments, which a changed object needs (a
    # warm one is measured below).
    src = joinpath("CorePotts", "src")
    cold = (:_drain_log!, :_warn_zero_normal, :_warn_capacity, :sync_launch!)
    function ours(alloc)
        any(sf -> sf.func in cold, alloc.backtrace) && return false
        for sf in alloc.backtrace
            file = string(sf.file)
            (sf.file === :unknown || startswith(file, "./")) && continue
            return occursin(src, file)
        end
        return false
    end
    lc = CP_lifecycle_pipeline.pl_problem(
        Xoshiro(81), lat; n = 24, spare = 6, r = (0.03, 0.2, 0.05, 0.05)
    )
    B = el_batch(el_replicas(lc, 4), CheckerboardCPM(), CP.CPU())
    P = el_lifecycle(B)
    foreach(_ -> CP._bstep!(B), 1:3)
    @test isempty(filter(ours, check_allocs(CP._brun_lifecycle!, (typeof(P),))))
    warm(ig) = @allocated CP.sync_launch!(ig.lcache.device, CP._lc_objects(ig))
    warm(P.ros.integs[1])
    @test warm(P.ros.integs[1]) == 0
    cv = CP_convert_pipeline.cv_problem(Xoshiro(82), lat; n = 24, spare = 6)
    C = el_batch(el_replicas(cv, 4), CheckerboardCPM(), CP.CPU())
    b = only(ph for e in C.order if e isa Tuple for ph in e)
    @test b isa CP.BatchedConvert
    foreach(_ -> CP._bstep!(C), 1:3)
    types = typeof.((b.pipes, b.pass))
    @test isempty(filter(ours, check_allocs(CP._brun_convert!, types)))
    D = CP._cv_pipeline(b.pipes.ros.integs[1].ctx, Val(:cvpass))
    warm(D, pass, ig) = @allocated CP.sync_launch!(D, pass, CP._cv_objects(ig))
    warm(D, b.pass, b.pipes.ros.integs[1])
    @test warm(D, b.pass, b.pipes.ros.integs[1]) == 0
end

@testitem "batched lifecycle and conversion: a warm MCS allocates nothing on the \
    device" setup = [
    CP_convert_pipeline, CP_lifecycle_pipeline, CP_ensemble_lifecycle,
] tags = [:corepotts, :lifecycle, :convert, :gpu, :device, :gpu_only] begin
    PD = CP_lifecycle_pipeline.PottsDevices
    if PD.on_device()
        include("shared/ensemble_lifecycle_cases.jl")
        backend = PD.device_backend()
        lat = Lattice((36, 36))
        lc = CP_lifecycle_pipeline.pl_problem(
            Xoshiro(81), lat; n = 24, spare = 6, r = (0.03, 0.2, 0.05, 0.05), T = Float32
        )
        n, B = el_step_bytes(lc, backend)
        @test PD.launches_only(n) && length(el_lifecycle(B).ros.running) == 4
        cv = CP_convert_pipeline.cv_problem(
            Xoshiro(82), lat; n = 24, spare = 6, T = Float32
        )
        n, _ = el_step_bytes(cv, backend)
        @test PD.launches_only(n)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end
