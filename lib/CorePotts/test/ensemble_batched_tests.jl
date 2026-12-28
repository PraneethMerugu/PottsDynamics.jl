# Batched device ensembles (`EnsembleBatched`) on the host: the arena layout and the
# replica slice, the refusals that name `EnsembleThreads()`, the default ensemble's choice,
# and the batched kernels on PoCL against solo runs. The device runs are in
# gpu_ensemble_tests.jl.

@testsetup module CP_batched
using Test, CorePotts, StaticArrays
using SciMLBase: SciMLBase, ReturnCode, solve, remake
using CorePotts: KernelAbstractions
include("shared/gg_model.jl")
# an element of 12 bytes: its arena slot is aligned to lcm(256, 12) = 768 bytes
struct Twelve
    a::Int32
    b::Int32
    c::Int32
end
# a device backend for the default ensemble's choice (no kernel runs on it), and one with
# an arena whose batches are untested (as Metal): only an explicit EnsembleBatched()
struct BatchDevice <: KernelAbstractions.Backend end
CorePotts._arena_supported(::BatchDevice) = true
CorePotts._auto_batched_supported(::BatchDevice) = true
struct UntestedDevice <: KernelAbstractions.Backend end
CorePotts._arena_supported(::UntestedDevice) = true
# a backend with two devices, the chosen one kept per task as the GPU packages keep it
struct TwoDevices <: KernelAbstractions.Backend end
KernelAbstractions.ndevices(::TwoDevices) = 2
KernelAbstractions.device(::TwoDevices) = get(task_local_storage(), :two_devices, 1)
function KernelAbstractions.device!(::TwoDevices, id::Int)
    task_local_storage(:two_devices, id)
    return nothing
end
KernelAbstractions.synchronize(::TwoDevices) = nothing
# the same, on which the default ensemble may batch
struct TwoBatchDevices <: KernelAbstractions.Backend end
KernelAbstractions.ndevices(::TwoBatchDevices) = 2
KernelAbstractions.device(::TwoBatchDevices) = KernelAbstractions.device(TwoDevices())
function KernelAbstractions.device!(::TwoBatchDevices, id::Int)
    return KernelAbstractions.device!(TwoDevices(), id)
end
KernelAbstractions.synchronize(::TwoBatchDevices) = nothing
CorePotts._arena_supported(::TwoBatchDevices) = true
CorePotts._auto_batched_supported(::TwoBatchDevices) = true
# the same as `TwoDevices`, but device 2 cannot be chosen
struct BrokenDevice <: KernelAbstractions.Backend end
KernelAbstractions.ndevices(::BrokenDevice) = 2
KernelAbstractions.device(::BrokenDevice) = 1
function KernelAbstractions.device!(::BrokenDevice, id::Int)
    id == 2 && error("device 2 is broken")
    return nothing
end
KernelAbstractions.synchronize(::BrokenDevice) = nothing
# A trajectory without a kernel, for the scheduling of ensembles: its `solve` calls
# `f(ctx, kw)`. The seed is no problem's, so `EnsembleProblem` leaves the replica alone.
struct MockRun{F, C}
    f::F
    ctx::C
    seed::Int
    replica::Int
end
SciMLBase.solve(r::MockRun, ::CheckerboardCPM; kw...) = r.f(r.ctx, NamedTuple(kw))
function mock_ensemble(f::F, prob; kw...) where {F}
    return EnsembleProblem(prob; prob_func = (q, ctx) -> MockRun(f, ctx, -1, -1), kw...)
end
# the exception at the root of nested `TaskFailedException`s
root_cause(e) = e isa TaskFailedException ? root_cause(e.task.exception) : e
# A batch on the CPU, which `solve` refuses: an arena in host memory whose records are
# plain `Array`s (`unsafe_wrap`; the batch keeps the memory alive), so their kernel form is
# PoCL's device array, moved by a byte offset as the device extensions move theirs.
struct HostArena
    bytes::Vector{UInt8}
end
function CorePotts._arena_slice_array(
        a::HostArena, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    return unsafe_wrap(Array, Ptr{T}(pointer(a.bytes) + off), dims)
end
CorePotts._arena_offset(a::HostArena, x::Array) = Int(pointer(x)) - Int(pointer(a.bytes))
const CLArray = KernelAbstractions.POCL.CLDeviceArray
@inline function CorePotts.Exec.replica_array(
        a::CLArray{T, N, A}, off::Int
    ) where {T, N, A}
    return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end
# the host executor runs the batched phases on the `Array`s themselves
@inline function CorePotts.Exec.replica_array(a::Array, off::Int)
    return off == 0 ? a : unsafe_wrap(Array, pointer(a) + off, size(a))
end
# `kw`: the launch and the observables of `_batch_check`; `run`: more keywords of `init`.
# A `solve` keyword that a problem holds itself wins over the saves that are off here.
function host_batch(probs, alg; run = (;), kw...)
    cpu = KernelAbstractions.CPU()
    nosave = (; save_start = false, save_everystep = false, save_end = false, run...)
    plan = CorePotts._ArenaAlloc(nothing, 0, 0)
    CorePotts._arena_init(first(probs), alg, plan; nosave..., _rng_seeds = false)
    S = CorePotts._arena_record(plan)
    arena = HostArena(zeros(UInt8, S * length(probs)))
    recs = [CorePotts._ArenaAlloc(arena, (r - 1) * S, S) for r in eachindex(probs)]
    integs = [
        CorePotts._arena_init(q, alg, a; Base.structdiff(nosave, NamedTuple(q.kwargs))...)
            for (a, q) in zip(recs, probs)
    ]
    callbacks = Any[a.callback for a in recs]
    return CorePotts._batch_check(integs, arena, S, cpu; callbacks, kw...)
end
# a field phase for the default's choice of MCS order (never run: placeholder plans)
function stub_field_phase()
    return CorePotts.FieldPhase{
        :stub, Nothing, Nothing, Tuple{}, Nothing, Nothing, Nothing,
    }(
        nothing, nothing, nothing, nothing, nothing, (), Pair{Int, Symbol}[], Symbol[],
        nothing, 1.0, 1.0, false, false, false, Pair{String, Symbol}[], nothing, Float32
    )
end
include("shared/export_all.jl")
end

@testitem "EnsembleBatched: the arena layout and the replica slice" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    @testset "EnsembleBatched: the arena layout and the replica slice" begin
        CP = CorePotts
        cpu = KernelAbstractions.CPU()
        @test CP._arena_align(Float32) == 256 && CP._arena_align(Int64) == 256
        @test CP._arena_align(Twelve) == 768
        @test CP._esize(Twelve) == 12 && CP._esize(Float64) == 8
        # the rounds of an ensemble: `(n, q)`, n trajectories at once in q batches
        plan(R, blocks; kw...) = CP._batch_plan(R, blocks; queues = 4, kw...)
        # one workgroup per replica, on one queue: at most 512 replicas or 2^18 blocks
        @test plan(64, 256) == (64, 1) && plan(600, 256) == (300, 1)
        @test plan(256, 1024) == (256, 1) && plan(257, 1024) == (129, 1)
        # one launch per phase: at most 2^17 blocks at once, on four queues, in equal rounds
        @test plan(4, 1025) == (4, 4) && plan(3, 4096) == (3, 3)
        @test plan(33, 9216) == (11, 4) && plan(10, 16384) == (5, 4)
        @test plan(64, 32768) == (4, 4) && plan(5, 2^20) == (1, 1)
        @test CP._batch_plan(10, 16384) == (5, 1)
        # every round holds its limit, and the rounds differ by one trajectory at most
        for blocks in (300, 1024, 1100, 9216, 16384), R in 1:130
            left, sizes = R, Int[]
            while left > 0
                n, q = plan(left, blocks)
                push!(sizes, n)
                left -= n
                @test 1 <= q <= n
                @test n * blocks <= (blocks <= 1024 ? 2^18 : 2^17)
                parts = [length(CP._even_part(n, q, j)) for j in 1:q]
                @test sum(parts) == n && maximum(parts) - minimum(parts) <= 1
            end
            @test sum(sizes) == R && maximum(sizes) - minimum(sizes) <= 1
        end
        # the serial pass launches per phase on any lattice
        @test plan(200, 1024; serial = true) == (100, 1)
        # half the free device memory, the private cap, 32-bit work items; at least one
        @test plan(10, 100; S = 1000, free = 10_000) == (5, 1)
        @test plan(10, 100; S = 1000, free = 100) == (1, 1)
        @test plan(16, 100; cap = 5) == (4, 1)
        @test plan(200, 100; cells = 2^24) == (100, 1)
        @test CP._device_free_memory(cpu) === nothing
        @test !CP._arena_supported(cpu)
        # the sizing run: plain arrays, the record's offsets aligned per element type
        plan = CP._ArenaAlloc(nothing, 0, 0)
        x1 = CP._arena_zeros!(plan, cpu, Int32, (10,))
        @test x1 isa Vector{Int32} && length(x1) == 10 && plan.used == 40
        t12 = fill(Twelve(1, 2, 3), 5)
        @test CP._arena_copy!(plan, cpu, t12) == t12
        @test plan.used == 768 + 60
        CP._arena_zeros!(plan, cpu, Float64, (3, 2))
        @test plan.used == 1024 + 48 && plan.align == 768
        S = CP._arena_record(plan)
        @test S == 1536 && S % 768 == 0
        # the arena: replica r's record at (r - 1)·S, each array at its planned offset
        R = 3
        arena = zeros(UInt8, R * S)
        for r in 1:R
            a = CP._ArenaAlloc(arena, (r - 1) * S, S)
            x = CP._arena_zeros!(a, cpu, Int32, (10,))
            y = CP._arena_zeros!(a, cpu, Twelve, (5,))
            z = CP._arena_copy!(a, cpu, fill(Float64(r), 3, 2))
            x .= r
            y .= Ref(Twelve(r, 2r, 3r))
            @test size(z) == (3, 2) && all(==(r), z)
            o = (r - 1) * S
            @test reinterpret(Int32, arena[o .+ (1:40)]) == fill(Int32(r), 10)
            @test reinterpret(Twelve, arena[o + 768 .+ (1:60)]) ==
                fill(Twelve(r, 2r, 3r), 5)
            @test reinterpret(Float64, arena[o + 1024 .+ (1:48)]) == fill(Float64(r), 6)
            # a replica that needs more than the record is refused, not overrun
            @test_throws CP._BatchIneligible CP._arena_zeros!(a, cpu, UInt8, (S,))
        end
        # a union element type has selector bytes past its data: refused
        @test_throws CP._BatchIneligible CP._arena_zeros!(
            CP._ArenaAlloc(nothing, 0, 0), cpu, Union{Int32, Nothing}, (4,)
        )
        # replica r's offset is (r - 1)·S
        @test CP._roff(3, CP._ArenaSlice(S)) == 2S
        @test CP._rp(nothing, 1.5, 5) === 1.5 && CP._rp([1.0, 2.0], 1.5, 2) === 2.0
        # a non-device leaf passes through the arena slice unchanged
        @test CP._rs((; s = SVector(1, 2), n = 3), 2, CP._ArenaSlice(S)) ===
            (; s = SVector(1, 2), n = 3)
    end
end

@testitem "EnsembleBatched: refusals name EnsembleThreads(); the default" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    @testset "EnsembleBatched: refusals name EnsembleThreads(); the default" begin
        CP = CorePotts
        cpu = KernelAbstractions.CPU()
        σ, kinds = blocks((40, 40), 5)
        prob = PottsProblem(
            GG, initial_state(σ, kinds), Lattice((40, 40)), (0, 5), gg_params(); seed = 3
        )
        ens = EnsembleProblem(prob)
        @test EnsembleBatched() isa SciMLBase.BasicEnsembleAlgorithm
        @test !EnsembleBatched().fallback && EnsembleBatched(; fallback = true).fallback
        @test !EnsembleBatched().auto && EnsembleBatched().cap == 0
        # explicit on an ineligible run: an ArgumentError that names the alternative
        for alg in (CheckerboardCPM(), SequentialCPM())
            err = try
                solve(ens, alg, EnsembleBatched(); trajectories = 2)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("EnsembleThreads()", sprint(showerror, err))
        end
        # with `fallback = true` the run is an EnsembleThreads run
        alg = SequentialCPM(; proposal = Moore(1))
        a = solve(ens, alg, EnsembleBatched(; fallback = true); trajectories = 3)
        b = solve(ens, alg, EnsembleSerial(); trajectories = 3)
        @test all(i -> a.u[i].u[end].ownership == b.u[i].u[end].ownership, 1:3)
        # one predicate per refusal
        @test occursin("CPU", CP._batch_backend_refusal(cpu))
        @test CP._batch_backend_refusal(BatchDevice()) === nothing
        site = SitePhase((st, p, ctx, key, mcs, i) -> nothing)
        host = HostPhase((cell, st, p, ctx, mcs) -> nothing)
        @test CP._batch_phase_refusal(Phases(; after_mcs = (site,))) === nothing
        @test occursin("HostPhase", CP._batch_phase_refusal(Phases(; after_mcs = (host,))))
        rep = Phases(; mcs = ((), Repeat(2, ((host,), SweepPhase())), LifecyclePhase()))
        @test CP._batch_phase_refusal(rep) !== nothing
        cb = DiscreteCallback((u, t, i) -> false, i -> nothing)
        @test CP._batch_kwargs_refusal((; saveat = 2)) === nothing
        @test occursin("callback", CP._batch_kwargs_refusal((; callback = cb)))
        @test CP._batch_kwargs_refusal((; callback = nothing)) === nothing
        # frames are the one callback that batches, also alone in a `CallbackSet`
        fcb = FrameWritingCallback(FrameFile("unused"))
        for ok in (fcb, CallbackSet(fcb), CallbackSet())
            @test CP._batch_kwargs_refusal((; callback = ok)) === nothing
        end
        for bad in (CallbackSet(fcb, cb), CallbackSet(cb, fcb))
            why = CP._batch_kwargs_refusal((; callback = bad))
            @test occursin("FrameWritingCallback", why)
        end
        @test CP._batch_kwargs_refusal((; checkpoint = 1)) !== nothing
        # a batch writes whole arrays: a `region` is refused, never ignored, and the message
        # names the ensemble that writes it
        rcb = FrameWritingCallback(FrameFile("unused"); region = (:, 3))
        for bad in (rcb, CallbackSet(fcb, rcb))
            @test occursin("region", CP._batch_kwargs_refusal((; callback = bad)))
        end
        err = try
            solve(
                ens, CheckerboardCPM(), EnsembleBatched(); trajectories = 2,
                backend = BatchDevice(), callback = rcb
            )
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("region", err.msg) && occursin("EnsembleThreads()", err.msg)
        @test !ispath("unused")
        # the default ensemble: EnsembleThreads on the CPU, on a device whose batches are
        # untested, for one trajectory, for a SequentialCPM, and for a model whose MCS
        # order does not batch whole (a host phase, an implicit field phase), and for fewer
        # than 16 trajectories of a model with a lifecycle or another heavy phase; else
        # batched, `auto`, with the fallback
        cb_alg = CheckerboardCPM()
        def(alg, backend, kw) = CP._default_ensemble(ens, alg, backend, kw)
        @test def(cb_alg, cpu, (; trajectories = 4)) isa EnsembleThreads
        @test def(cb_alg, BatchDevice(), (; trajectories = 1)) isa EnsembleThreads
        @test def(cb_alg, UntestedDevice(), (; trajectories = 4)) isa EnsembleThreads
        @test !CP._auto_batched_supported(cpu)
        @test def(alg, BatchDevice(), (; trajectories = 4)) isa EnsembleThreads
        @test def(cb_alg, BatchDevice(), (; trajectories = 4, callback = cb)) isa
            EnsembleThreads
        @test def(cb_alg, BatchDevice(), (; trajectories = 4, callback = fcb)) isa
            EnsembleBatched
        @test def(cb_alg, BatchDevice(), (; trajectories = 4, callback = rcb)) isa
            EnsembleThreads
        e = def(cb_alg, BatchDevice(), (; trajectories = 4))
        @test e isa EnsembleBatched && e.fallback && e.auto
        @test CP._auto_order_refusal(prob.f) === nothing
        model(; kw...) = remake(
            prob; f = CPMFunction(gg_delta_H; temperature = gg_temperature, kw...)
        )
        ddef(q, R = 4) = CP._default_ensemble(
            EnsembleProblem(q), cb_alg, BatchDevice(), (; trajectories = R)
        )
        field = Phases(; after_mcs = (stub_field_phase(),))
        @test CP._batch_phase_refusal(field) === nothing      # explicit: permissive
        lc = Lifecycle((st, p, ctx, key, mcs, c) -> EVENT_NONE)
        batched = Phases(; mcs = (Repeat(2, ((site,), SweepPhase())), LifecyclePhase()))
        for (name, q) in (
                "host phase" => model(; phases = Phases(; after_mcs = (host,))),
                "field phase" => model(; phases = field),
            )
            @testset "$name" begin
                @test CP._auto_order_refusal(q.f) !== nothing
                @test ddef(q) isa EnsembleThreads && ddef(q, 64) isa EnsembleThreads
            end
        end
        @test occursin("FieldPhase", CP._auto_order_refusal(model(; phases = field).f))
        @test ddef(model(; phases = batched)) isa EnsembleBatched
        # the limits of the default: a heavy phase or a lifecycle needs 16 trajectories and
        # at most 1024 blocks
        count_cells = CP.CellReduce((:cell, :k), (st, p, ctx, key, mcs, i) -> 1)
        passes = Repeat(2, ((count_cells,), SweepPhase()))
        heavy = Phases(; mcs = (passes, LifecyclePhase()))
        for q in (model(; lifecycle = lc), model(; phases = heavy))
            @test CP._auto_order_refusal(q.f) === nothing
            @test ddef(q, 15) isa EnsembleThreads && ddef(q, 16) isa EnsembleBatched
            @test CP._auto_replicas(q.f, 1024) == 16
            @test CP._auto_replicas(q.f, 1025) == typemax(Int)
        end
        fewest(blocks) = CP._auto_replicas(model(; phases = batched).f, blocks)
        @test fewest(1024) == 2 && fewest(1025) == fewest(32768) == 16
        @test fewest(32769) == typemax(Int)
        # two phases that both run: the kind that batches less, the higher cost
        t = CP._order_trait(batched.mcs, lc)
        @test t.kind === :batched && t.cost == 2 && t.polls
        t = CP._order_trait((Repeat(2, ((site, host), SweepPhase())),), nothing)
        @test t.kind === :refuse && t.name === :HostPhase
    end
end

# The batch's launches on PoCL against solo runs: one launch per phase, one launch per MCS
# with every block in the workgroup or strided over it, and several MCS in one launch. As
# for the fused MCS (checkerboard_passes_tests.jl): on one Julia thread every model equals
# its solo runs bitwise when a workgroup runs its blocks in order (all of them but the
# strided one, whose order differs); otherwise only the models whose copies read nothing
# that another work item writes (no volume term), and the others by their invariants.
@testitem "EnsembleBatched: every launch form equals solo runs" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    @testset "EnsembleBatched: every launch form equals solo runs" begin
        CP = CorePotts
        ordered = Threads.nthreads() == 1
        d = (60, 60)
        lat = Lattice(d)
        σ, kinds = blocks(d, 5)
        n = length(kinds)
        gg = CPMFunction(gg_delta_H; temperature = gg_temperature)
        mm = CPMFunction(gg_delta_H; temperature = gg_temperature, commit! = gg_commit!)
        u0 = initial_state(σ, kinds)
        um = initial_state(σ, kinds; cell = CP.init_moments(σ, lat, n))
        free = merge(gg_params(), (; λ = 0.0))
        fz = falses(d)
        fz[1:6, :] .= σ[1:6, :] .== 0
        temps(r) = merge(free, (; T = 5.0 * r))
        recount(u) = [count(==(c), u.ownership) for c in 1:n]
        # (name, function, state, parameters of replica r, mask, bitwise in any order)
        models = (
            ("no volume term", gg, u0, r -> free, nothing, true),
            ("parameters per replica", gg, u0, temps, nothing, true),
            ("a frozen mask", gg, u0, r -> free, fz, true),
            ("Graner–Glazier", gg, u0, r -> gg_params(), nothing, false),
            ("moments re-centered", mm, um, r -> gg_params(), nothing, false),
        )
        alg = CheckerboardCPM()
        # 49 blocks: per phase, in one workgroup, strided over one of 16
        for (name, f, u, p, frozen, free_order) in models, G in (0, 64, 16)
            R, N = 5, 8
            prob = PottsProblem(f, u, lat, (0, N), p(1); seed = 3, frozen)
            probs = [
                remake(prob; replica = prob.replica + UInt32(r), p = p(r)) for r in 1:R
            ]
            solos = map(probs) do q
                s = init(q, alg; save_start = false, save_everystep = false)
                foreach(_ -> step!(s), 1:N)
                s
            end
            # taken before any read of `stats`, which folds the counters and zeroes them
            counts = [copy(s.cache.cnt) for s in solos]
            for K in (G == 0 ? (1,) : (1, 3, 8))
                @testset "$name, workgroup $G, $K MCS per launch" begin
                    B = host_batch(probs, alg; group = G, fuse = K)
                    c = B.integs[1].cache
                    @test CP.nblocks(c.layout) == 49 && B.G == G
                    @test (B.kargs.ps === nothing) == (name != "parameters per replica")
                    rec = CP._recenters(c.args.st.cell, c.args.ctx)
                    @test rec == (name == "moments re-centered")
                    launches = 0
                    while B.integs[1].t < N
                        k = CP._fuse_count(B)
                        @test k == min(K, N - B.integs[1].t)
                        CP._bstep!(B, k)
                        launches += G == 0 ? length(c.order) + rec : 1
                    end
                    for (b, s, cnt) in zip(B.integs, solos, counts)
                        own = copy(b.cache.cnt)
                        @test sum(own) > 0
                        @test b.cache.status == [0]
                        @test b.t == N && b.stats.launches == launches
                        @test b.stats.committed == sum(own)
                        @test b.stats.mcs == s.stats.mcs
                        @test b.stats.attempts == s.stats.attempts
                        @test b.state.cell.volume == recount(b.state)
                        (free_order || (ordered && G != 16)) || continue
                        @test b.state.ownership == s.state.ownership
                        @test own == cnt
                        for k in keys(b.state.cell)
                            @test getfield(b.state.cell, k) == getfield(s.state.cell, k)
                        end
                    end
                    @test allunique([b.state.ownership for b in B.integs])
                end
            end
        end
    end
end

@testitem "EnsembleBatched: batched phases, saves and early ends" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    using CorePotts: CellReduce, reduce_scratch, history_buffer, draw, uniform, HistoryFill,
        ContactPhase, empty_contacts
    @testset "EnsembleBatched: batched phases, saves and early ends" begin
        CP = CorePotts
        d = (60, 60)
        lat = Lattice(d)
        σ, kinds = blocks(d, 5)
        n = length(kinds)
        alg = CheckerboardCPM()
        free = merge(gg_params(), (; λ = 0.0))
        reps(prob, R; p = r -> prob.p) = [
            remake(prob; replica = prob.replica + UInt32(r), p = p(r)) for r in 1:R
        ]
        solve1(q; kw...) = solve(q, alg; kw...)

        @testset "site, cell, model, copy, history and reduction phases" begin
            stream = UInt32(7)
            function noise!(st, p, ctx, key, mcs, i)
                r, _, _, _ = draw(key, mcs, i, stream, 0)
                @inbounds st.site.w[i] = uniform(Float64, r) + 0.5 * st.site.v[i]
                return nothing
            end
            grow!(st, p, ctx, key, mcs, c) = (@inbounds st.cell.g[c] += p.T + mcs; nothing)
            total!(st, p, ctx, key, mcs) =
                (@inbounds st.model.m[1] += st.cell.g[1]; nothing)
            site(st, p, ctx, key, mcs, i) = @inbounds st.site.v[i] * p.T + mcs
            phases = Phases(;
                after_mcs = (
                    SitePhase(noise!), CopyPhase((:site, :v) => (:site, :w)),
                    CellPhase(grow!), ModelPhase(total!),
                    # a float sum (four launches), an integer count and a maximum
                    CellReduce((:cell, :x), site),
                    CellReduce((:cell, :k), (st, p, ctx, key, mcs, i) -> 1),
                    CellReduce((:cell, :hi), site; op = max), ContactPhase(),
                    # every stamp starts stale, so the first fill writes every slot
                    HistoryFill(:g_hist => (:cell, :g); filled = :filled),
                ),
                end_mcs = (HistoryPush(:v_hist => (:site, :v)),),
            )
            v = zeros(d)
            sc = reduce_scratch(n)
            gen = initial_state(σ, kinds).cell.generation
            st0 = initial_state(
                σ, kinds; site = (; v, w = copy(v)),
                cell = (;
                    g = zeros(n), x = zeros(n), k = zeros(Int32, n), hi = zeros(n),
                    sc.cell...,
                    empty_contacts(12, n)...,
                ),
                model = (; m = zeros(1), sc.model...),
                history = (;
                    v_hist = history_buffer(v, 3), g_hist = history_buffer(zeros(n), 2),
                    filled = gen .+ one(eltype(gen)),
                )
            )
            f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases)
            prob = PottsProblem(f, st0, lat, (0, 5), free; seed = 9)
            probs = reps(prob, 4; p = r -> merge(free, (; T = 4.0 + r)))
            for G in (0, 64)
                B = host_batch(probs, alg; group = G, fuse = 4)
                @test B.phases && B.whole && B.fuse == 1
                foreach(_ -> CP._bstep!(B), 1:5)
                for (r, q) in enumerate(probs)
                    s = init(q, alg; save_start = false, save_everystep = false)
                    foreach(_ -> step!(s), 1:5)
                    b, h = B.integs[r].state, s.state
                    @test b.ownership == h.ownership && b.site.v == h.site.v != v
                    @test keys(b.cell) == keys(h.cell)
                    for k in keys(b.cell)
                        @test getfield(b.cell, k) == getfield(h.cell, k)
                    end
                    @test any(!=(0), b.cell.contact_nbr) && any(!=(0), b.history.g_hist)
                    @test b.cell.k == b.cell.volume
                    @test b.model.m == h.model.m && b.history == h.history
                    G == 0 && @test B.integs[r].stats.launches == s.stats.launches
                end
            end
        end

        prob = PottsProblem(
            CPMFunction(gg_delta_H; temperature = gg_temperature),
            initial_state(σ, kinds), lat, (0, 24), free; seed = 7
        )
        medium = CP.BatchObservable{Int32}(
            (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0);
            over = :sites
        )
        largest = CP.BatchObservable{Int32}(
            (st, p, ctx, key, mcs, c) -> @inbounds(st.cell.volume[c]); op = max
        )

        @testset "observables: the values of the solo runs" begin
            probs = reps(prob, 3)
            for (G, K, every) in ((0, 1, 5), (64, 8, 5), (16, 8, 1))
                B = host_batch(
                    probs, alg; group = G, fuse = K, every, observe = (; medium, largest)
                )
                sols = CP._batch_solve!(B)
                for (q, sol) in zip(probs, sols)
                    ref = solve1(q; saveat = every)
                    o = sol.observables
                    @test o.t == every:every:24
                    us = ref.u[2:(1 + length(o.t))]
                    @test o.medium == [count(==(0), u.ownership) for u in us]
                    @test o.largest == [maximum(u.cell.volume) for u in us]
                    @test sol.retcode == ReturnCode.Success
                end
            end
        end

        @testset "a stop rule ends each trajectory at its own MCS" begin
            R = 6
            # the temperature sets how fast the medium shrinks or grows
            probs = reps(prob, R; p = r -> merge(free, (; T = 3.0 * r)))
            refs = [solve1(q; saveat = 1) for q in probs]
            med(u) = count(==(0), u.ownership)
            limit = sort([minimum(med, s.u) for s in refs])[R ÷ 2] + 5
            rule(v, p, mcs) = v.medium < limit
            stops = map(refs) do s
                i = findfirst(u -> med(u) < limit, s.u[2:end])
                i === nothing ? 24 : i
            end
            @test length(unique(stops)) > 2 && 24 in stops
            for (G, K) in ((0, 1), (64, 8), (16, 4))
                B = host_batch(
                    probs, alg; group = G, fuse = K, observe = (; medium), stop = rule
                )
                sols = CP._batch_solve!(B)
                for r in 1:R
                    b, e = B.integs[r], stops[r]
                    @test b.t == b.stats.mcs == e
                    @test b.stats.attempts == e * 3600
                    @test b.state.ownership == refs[r].u[e + 1].ownership
                    @test sols[r].retcode ==
                        (
                        med(refs[r].u[e + 1]) < limit ? ReturnCode.Terminated :
                            ReturnCode.Success
                    )
                    @test sols[r].observables.t == 1:e
                    @test sols[r].observables.medium == med.(refs[r].u[2:(e + 1)])
                end
            end
        end

        @testset "each trajectory's own save times, with several MCS per launch" begin
            at = ([24], [3, 5, 11, 24], Int[], [4])
            probs = [remake(q; saveat = s) for (q, s) in zip(reps(prob, 4), at)]
            for (G, K) in ((0, 1), (64, 8), (16, 8))
                sols = CP._batch_solve!(host_batch(probs, alg; group = G, fuse = K))
                for (q, sol, s) in zip(probs, sols, at)
                    ref = solve1(
                        q; save_start = false, save_everystep = false, save_end = false
                    )
                    @test sol.t == ref.t == s
                    @test [u.ownership for u in sol.u] == [u.ownership for u in ref.u]
                end
            end
            # one replica that saves every MCS allows no fusion, on either side of the first
            every = [probs[1], remake(probs[3]; save_everystep = true)]
            for (qs, k) in ((every, 1), (reverse(every), 1), (probs[[1, 3]], 8))
                B = host_batch(qs, alg; group = 64, fuse = 8)
                @test [ig.opts.save_everystep for ig in B.integs] ==
                    [haskey(q.kwargs, :save_everystep) for q in qs]
                @test B.fuse == 8 && CP._fuse_count(B) == k
                k == 1 || continue
                for (q, sol) in zip(qs, CP._batch_solve!(B))
                    all_t = haskey(q.kwargs, :save_everystep)
                    @test sol.t == (all_t ? (1:24) : [24])
                    ref = solve1(q; save_start = false, save_end = false)
                    at = [findfirst(==(t), ref.t) for t in sol.t]
                    @test [u.ownership for u in sol.u] == [ref.u[i].ownership for i in at]
                end
            end
        end

        @testset "observables end where the trajectory ends" begin
            # a NaN energy, which the save at MCS 6 finds
            bad = merge(free, (; λ = NaN))
            par(r) = r == 2 ? bad : free
            probs = [remake(q; saveat = [6]) for q in reps(prob, 3; p = par)]
            B = host_batch(probs, alg; group = 64, fuse = 8, observe = (; medium))
            sols = CP._batch_solve!(B)
            @test [s.retcode for s in sols] ==
                [ReturnCode.Success, ReturnCode.Unstable, ReturnCode.Success]
            @test [s.observables.t for s in sols] == [1:24, 1:6, 1:24]
            @test all(s -> length(s.observables.medium) == length(s.observables.t), sols)
            @test all(>(0), sols[2].observables.medium)
        end

        @testset "`maxiters` does not hide an earlier stop" begin
            rule(v, p, mcs) = p.T > 15 && mcs >= 3
            probs = reps(prob, 2; p = r -> merge(free, (; T = 10.0 * r)))
            for K in (1, 8)
                B = host_batch(
                    probs, alg; run = (; maxiters = 7, verbose = false), group = 64,
                    fuse = K, observe = (; medium), stop = rule
                )
                sols = CP._batch_solve!(B)
                @test [s.retcode for s in sols] ==
                    [ReturnCode.MaxIters, ReturnCode.Terminated]
                @test [ig.t for ig in B.integs] == [7, 3]
                @test [s.observables.t for s in sols] == [1:7, 1:3]
                s = init(probs[2], alg; save_start = false, save_everystep = false)
                foreach(_ -> step!(s), 1:3)
                @test B.integs[2].state.ownership == s.state.ownership
            end
        end

        @testset "a Repeat of the sweep re-centers after each pass, as a solo run" begin
            # no volume term, so the run does not depend on the order of the work items; the
            # moments and their anchor depend on when they are re-centered
            um = initial_state(σ, kinds; cell = CP.init_moments(σ, lat, n))
            mm = CPMFunction(
                gg_delta_H; temperature = gg_temperature, commit! = gg_commit!,
                phases = Phases(; mcs = (Repeat(2, (SweepPhase(),)), LifecyclePhase()))
            )
            probs = reps(PottsProblem(mm, um, lat, (0, 24), free; seed = 7), 3)
            for G in (0, 64, 16)
                B = host_batch(probs, alg; group = G, fuse = 8)
                @test B.whole && B.fuse == 1 && CP._fuse_count(B) == 1
                CP._batch_solve!(B)
                for (q, b) in zip(probs, B.integs)
                    s = init(q, alg; save_start = false, save_everystep = false)
                    foreach(_ -> step!(s), 1:24)
                    @test b.state.ownership == s.state.ownership != σ
                    for k in (:volume, :anchor, :m1, :m2)
                        @test getfield(b.state.cell, k) == getfield(s.state.cell, k)
                    end
                    # one launch per pass in a workgroup, else those of the solo run
                    @test b.stats.launches == (G == 0 ? s.stats.launches : 2 * 24)
                end
            end
        end

        @testset "batches at once: the solo runs, in order" begin
            probs = reps(prob, 5)
            for (G, K) in ((0, 1), (64, 8))
                Bs = map([1:2, 3:4, 5:5]) do i
                    host_batch(probs[i], alg; group = G, fuse = K)
                end
                sols = CP._batch_solve!(Bs)
                @test length(sols) == 5
                for (q, b) in zip(probs, reduce(vcat, [B.integs for B in Bs]))
                    s = init(q, alg; save_start = false, save_everystep = false)
                    foreach(_ -> step!(s), 1:24)
                    @test b.t == 24 && b.state.ownership == s.state.ownership != σ
                end
            end
        end

        @testset "batches at once: an interrupt of the caller stops them" begin
            long = reps(remake(prob; tspan = (0, 10^7)), 2)
            Bs = [host_batch([q], alg; group = 0) for q in long]
            t = Threads.@spawn CP._batch_solve!(Bs)
            running() = all(B -> B.integs[1].t > 2, Bs)
            @test timedwait(running, 120) === :ok
            schedule(t, InterruptException(); error = true)
            @test timedwait(() -> istaskdone(t), 120) === :ok
            @test istaskfailed(t) && t.result isa InterruptException
            # both ended with it, long before their last MCS
            ends = [B.integs[1].t for B in Bs]
            sleep(0.2)
            @test ends == [B.integs[1].t for B in Bs] && all(<(10^7), ends)
        end

        @testset "the task of a batch runs on the caller's device" begin
            dev = TwoDevices()
            KernelAbstractions.device!(dev, 2)
            @test fetch(Threads.@spawn KernelAbstractions.device(dev)) == 1
            mine() = KernelAbstractions.device(dev)
            run(devices...) =
                CP._run_tasks([mine, mine], dev, Threads.Atomic{Bool}(false), devices...)
            @test run() == [2, 2]
            @test run([1, 2]) == [1, 2] && mine() == 2
        end

        @testset "a state of more than 31 cell columns" begin
            # Base's `map` over so many entries is no device code (`_rs`)
            cols = NamedTuple{ntuple(i -> Symbol(:x, i), 40)}(ntuple(_ -> zeros(n), 40))
            wide = remake(prob; u0 = initial_state(σ, kinds; cell = cols))
            probs = reps(wide, 2)
            for G in (0, 64)
                B = host_batch(probs, alg; group = G, fuse = 4)
                foreach(_ -> CP._bstep!(B), 1:3)
                for (q, b) in zip(probs, B.integs)
                    s = init(q, alg; save_start = false, save_everystep = false)
                    foreach(_ -> step!(s), 1:3)
                    @test b.state.ownership == s.state.ownership != σ
                end
            end
        end

        @testset "a trajectory that ends early leaves the batch" begin
            probs = reps(prob, 4)
            B = host_batch(probs, alg; group = 16, fuse = 4)
            foreach(_ -> CP._bstep!(B), 1:5)
            B.integs[2].retcode = ReturnCode.MaxIters
            sols = CP._batch_solve!(B)
            @test B.running == [1, 3, 4]
            @test [s.retcode == ReturnCode.Success for s in sols] == [1, 0, 1, 1]
            for r in 1:4
                s = init(probs[r], alg; save_start = false, save_everystep = false)
                e = r == 2 ? 5 : 24
                foreach(_ -> step!(s), 1:e)
                @test B.integs[r].t == e && B.integs[r].state.ownership == s.state.ownership
            end
        end

        @testset "arguments" begin
            @test_throws ArgumentError EnsembleBatched(;
                fallback = true, observe = (; medium)
            )
            @test_throws ArgumentError CP.BatchObservable{Int32}(identity; over = :links)
            @test_throws ArgumentError CP.BatchObservable{Int32}(identity; op = -)
            @test_throws ArgumentError host_batch(
                reps(prob, 2), alg; stop = (v, p, t) -> true
            )
            @test_throws ArgumentError host_batch(
                reps(prob, 2), alg; observe = (; medium), every = 0
            )
        end
    end
end

# A CUDA kernel holds a launch argument that it indexes at run time on the stack of each
# work item, unless GPUCompiler reads it in place (`read_byval_in_place!`: the parameter is
# then `byval`). A use of the whole argument, such as LLVM's `freeze`, prevents that. The
# body of each phase kernel is compiled to the LLVM IR of its PTX, with the GPUCompiler that
# KernelAbstractions loads: no GPU and no CUDA.jl. The work item's index is an argument
# here, since the index functions are CUDA.jl's.
# Scope: these are copies of the kernels' bodies, compiled with `always_inline = true`, and
# the check counts the `alloca`s of the IR. The real kernels and the `__local_depot` of
# their PTX are in docs/design/research/v05/ensemble-multiwg/ptx_stack.jl, which needs
# CUDA.jl.
@testsetup module CP_ptx_ir
using CorePotts: CorePotts, KernelAbstractions
const GPUCompiler = KernelAbstractions.POCL.GPUCompiler
module Runtime
    signal_exception() = return
    malloc(sz) = C_NULL
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end
struct Params <: GPUCompiler.AbstractCompilerParams end
GPUCompiler.runtime_module(::GPUCompiler.CompilerJob{<:Any, Params}) = Runtime
# the device methods of the arrays (`CLDeviceArray`): on the host their reads only throw
GPUCompiler.method_table(::GPUCompiler.CompilerJob{<:Any, Params}) =
    KernelAbstractions.POCL.method_table

function solo_phase(a, i::Int)
    CorePotts.block_stay!(
        CorePotts.block_coords(a.layout, i), CorePotts._stay_args(a)...
    )
    return nothing
end
function batched_phase(a, blk::Int, g::Int)
    r = CorePotts._run_slot(a.slots, g)
    if blk <= CorePotts.nblocks(a.layout) && r != 0
        key = CorePotts._rk(a.keys, r)
        off = CorePotts._drawn_offset(a.layout, key, a.mcs, a.q, a.kN)
        CorePotts.block_stay!(
            CorePotts.block_coords(a.layout, blk),
            CorePotts._replica_stay_args(a, a.q, off, r, key, a.mcs)...
        )
    end
    return nothing
end
"""Of a kernel's IR: whether an argument is `byval`, and the numbers of freezes of a whole
aggregate and of stack slots, and whether it commits copies (the body is compiled whole)."""
function facts(ir)
    sig = only(filter(startswith("define ptx_kernel"), split(ir, '\n')))
    return (;
        byval = occursin("byval(", sig), freezes = count(r"= freeze [\[{]", ir),
        slots = count(" = alloca ", ir), commits = occursin("atomicrmw", ir),
    )
end
# the IR of a kernel that copies its argument, as the phase kernels did (shortened): one
# freeze of the whole argument, and one of an integer, which does not count
const COPIED = """
define ptx_kernel void @k({ [2 x i64], i64 } %"a::Args", i64 signext %"i::Int64") {
  %0 = alloca { [2 x i64], i64 }, align 8
  %"a::Args.fr" = freeze { [2 x i64], i64 } %"a::Args"
  %"a::Args.fca.1.extract" = extractvalue { [2 x i64], i64 } %"a::Args.fr", 1
  %.fr = freeze i64 %"i::Int64"
  ret void
}
"""
"""The `facts` of the kernel `f(args...)`."""
function ptx_facts(f, args...)
    src = GPUCompiler.methodinstance(typeof(f), Tuple{map(typeof, args)...})
    target = GPUCompiler.PTXCompilerTarget(; cap = v"8.9", ptx = v"8.0")
    # inlined, as the generated functions of a model are: a call of the hand-written ones
    # takes its arguments through the stack
    config = GPUCompiler.CompilerConfig(
        target, Params(); kernel = true, always_inline = true
    )
    job = GPUCompiler.CompilerJob(src, config)
    ir = GPUCompiler.JuliaContext() do _
        string(first(GPUCompiler.compile(:llvm, job)))
    end
    return facts(ir)
end
end

@testitem "phase kernels on CUDA read their launch arguments in place" setup = [
    CP_batched, CP_ptx_ir,
] tags = [:corepotts, :sciml] begin
    @testset "phase kernels on CUDA read their launch arguments in place" begin
        CP = CorePotts
        # the check sees a copied argument
        @test CP_ptx_ir.facts(CP_ptx_ir.COPIED) ==
            (; byval = false, freezes = 1, slots = 1, commits = false)

        σ, kinds = blocks((64, 64), 5)
        p = gg_params(Float32)
        prob = PottsProblem(GG, initial_state(σ, kinds), Lattice((64, 64)), (0, 4), p)
        probs = [remake(prob; replica = UInt32(r)) for r in 1:2]
        B = host_batch(probs, CheckerboardCPM(); group = 0)
        ig = first(B.integs)
        c = ig.cache
        solo = CP._with_round(
            c.args, (; ig.p, mcs = 0, off = CP.phase_offset(c.layout, 1), q = 1)
        )
        kN = c.layout.k^2
        batched = CP._with_round(c.args, (; ig.p, mcs = 0, q = 1, kN, B.m, B.kargs...))
        for (f, args) in (
                (CP_ptx_ir.solo_phase, (solo, 1)),
                (CP_ptx_ir.batched_phase, (batched, 1, 1)),
            )
            # with `--check-bounds=yes` the calls of the bounds errors have stack slots of
            # their own
            @test CP_ptx_ir.ptx_facts(f, args...) ==
                (; byval = true, freezes = 0, slots = 0, commits = true) skip =
                Base.JLOptions().check_bounds == 1
        end
    end
end

# The scheduling of device ensembles without a device: `MockRun` trajectories on a backend
# with two mock devices.
@testitem "EnsembleThreads on a device: at most `_device_tasks` runs at once" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    KA = KernelAbstractions
    dev = TwoDevices()
    alg = CheckerboardCPM()
    σ, kinds = blocks((64, 64), 5)
    gg = CPMFunction(gg_delta_H; temperature = gg_temperature)
    prob = PottsProblem(
        gg, initial_state(σ, kinds), Lattice((64, 64)), (0, 3),
        merge(gg_params(), (; λ = 0.0)); seed = 3
    )
    nt = Threads.nthreads()

    @testset "the limit by lattice" begin
        for (dims, n) in (
                (256, 256) => 16, (384, 384) => 16, (512, 512) => 16, (768, 768) => 14,
                (1024, 1024) => 8, (1448, 1448) => 4, (128, 128, 128) => 4,
                (2048, 2048) => 2, (160, 160, 160) => 2, (256, 256, 256) => 1,
                (2048, 2048, 2048) => 1, (4, 4) => 16,
            )
            layout = CP.BlockLayout(dims, 1, CP.default_parts(length(dims)))
            @test CP._device_tasks(CP.nblocks(layout)) == n
        end
        @test CP._device_tasks(EnsembleProblem(prob), alg) == 16
    end
    @testset "the blocks are those of the run, $N-D, $kw" for N in (2, 3), kw in (
                (;), (; region = 3), (; parts = 2), (; region = 3, parts = 2),
                (; proposal = Moore(1)),
            )
        # a contact range and a declared footprint past the default `region`
        d = N == 2 ? (96, 80) : (32, 24, 24)
        s0, k0 = blocks(d, 6)
        for (contact, read) in ((Moore(1), 1), (Moore(2), 1), (Moore(1), 5))
            f = CPMFunction(
                gg_delta_H; temperature = gg_temperature,
                footprint = CP.Footprint(; read)
            )
            q = PottsProblem(
                f, initial_state(s0, k0), Lattice(d), (0, 1), gg_params(); contact
            )
            a = CheckerboardCPM(; kw...)
            run = try
                init(q, a; save_start = false)
            catch err
                err
            end
            if run isa ArgumentError       # a region too small for the model
                @test_throws run.msg CP._solo_blocks(q, a)
            else
                @test CP._solo_blocks(q, a) == CP.nblocks(run.cache.layout)
            end
        end
    end

    # `R` runs that each wait until `n` runs are going at once; returns the most that were
    function most_at_once(ens_alg, backend, alg, prob, n, R; kw...)
        now, most = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
        function run(ctx, kw)
            Threads.atomic_max!(most, Threads.atomic_add!(now, 1) + 1)
            timedwait(() -> most[] >= n, 30; pollint = 0.001)
            sleep(0.005)        # one run too many would start here
            Threads.atomic_sub!(now, 1)
            return ctx.sim_id
        end
        e = mock_ensemble(run, prob)
        sol = solve(e, alg, ens_alg; backend, trajectories = R, kw...)
        @test sol.u == 1:R && now[] == 0
        return most[]
    end
    @testset "never more runs at once" begin
        lat = Lattice((512, 512))
        lσ, lk = blocks((512, 512), 60)
        large = PottsProblem(gg, initial_state(lσ, lk), lat, (0, 3), gg_params())
        two = CheckerboardCPM(; region = 1, parts = 2)
        @test CP._device_tasks(EnsembleProblem(large), two) == 2
        n = min(2, nt)
        @test most_at_once(EnsembleThreads(), dev, two, large, n, 12) == n
        # an `EnsembleBatched` that falls back has the same limit
        fb = EnsembleBatched(; fallback = true)
        @test most_at_once(fb, dev, two, large, n, 12) == n
        # a small lattice: the Julia threads are the limit; and the number of runs
        n = min(16, nt)
        @test most_at_once(EnsembleThreads(), dev, alg, prob, n, 40) == n
        @test most_at_once(EnsembleThreads(), dev, alg, prob, 1, 1) == 1
        # each of two devices has half of the threads
        n = 2 * max(1, nt ÷ 2)
        @test most_at_once(EnsembleThreads(), dev, alg, prob, n, 40; devices = 1:2) == n
        # the host has no such limit: SciMLBase's own method
        cpu = KA.CPU()
        @test most_at_once(EnsembleThreads(), cpu, two, large, nt, 4nt) == nt
    end

    @testset "outputs, seeds and reruns as EnsembleSerial" begin
        seen(ctx, kw) = (ctx.sim_id, ctx.repeat, ctx.sim_seed, rand(ctx.rng, UInt64))
        again(sol, ctx) = (sol, ctx.sim_id == 3 && ctx.repeat == 1)
        e = mock_ensemble(seen, prob; output_func = again)
        kw = (; backend = dev, trajectories = 9, seed = 5)
        ref = solve(e, alg, EnsembleSerial(); kw...)
        @test ref.u[3][2] == 2 && allunique(ref.u)
        @test solve(e, alg, EnsembleThreads(); kw...).u == ref.u
        @test solve(e, alg, EnsembleThreads(); kw..., devices = 1:2).u == ref.u
        # outputs of different types are not converted to one
        mixed = mock_ensemble((c, kw) -> c.sim_id <= 4 ? c.sim_id : c.sim_id / 2, prob)
        for devices in (nothing, 1:2)
            u = solve(mixed, alg, EnsembleThreads(); kw..., devices).u
            @test all(i -> u[i] === (i <= 4 ? i : i / 2), 1:9)
        end
    end

    @testset "the runs use the caller's device" begin
        e = mock_ensemble((ctx, kw) -> KA.device(kw.backend), prob)
        for id in (2, 1)
            KA.device!(dev, id)
            sol = solve(e, alg, EnsembleThreads(); backend = dev, trajectories = 9)
            @test sol.u == fill(id, 9)
        end
    end

    @testset "a failure stops the others and is thrown when they ended" begin
        now, runs = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
        function run(ctx, kw)
            Threads.atomic_add!(now, 1)
            Threads.atomic_add!(runs, 1)
            ctx.sim_id == 1 || sleep(0.1)
            Threads.atomic_sub!(now, 1)
            ctx.sim_id == 1 && error("run 1 failed")
            return ctx.sim_id
        end
        err = try
            solve(
                mock_ensemble(run, prob), alg, EnsembleThreads(); backend = dev,
                trajectories = 100
            )
        catch e
            e
        end
        @test root_cause(err) == ErrorException("run 1 failed")
        @test now[] == 0 && runs[] <= 2nt
    end

    @testset "the host: EnsembleThreads equals EnsembleSerial" begin
        e = EnsembleProblem(prob)
        kw = (; trajectories = 5, seed = 2)
        a = solve(e, SequentialCPM(), EnsembleThreads(); kw...)
        b = solve(e, SequentialCPM(), EnsembleSerial(); kw...)
        c = solve(e, alg, EnsembleThreads(); kw...)
        d = solve(e, alg, EnsembleSerial(); kw...)
        own(s) = [u.u[end].ownership for u in s.u]
        @test own(a) == own(b) && own(c) == own(d)
    end
end

@testitem "Ensembles on several devices: `solve(ens, alg; devices)`" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    KA = KernelAbstractions
    dev = TwoDevices()
    alg = CheckerboardCPM()
    σ, kinds = blocks((40, 40), 5)
    prob = PottsProblem(
        CPMFunction(gg_delta_H; temperature = gg_temperature), initial_state(σ, kinds),
        Lattice((40, 40)), (0, 5), merge(gg_params(), (; λ = 0.0)); seed = 3
    )
    where_run(ctx, kw) = (ctx.sim_id, KA.device(kw.backend), haskey(kw, :devices))
    fallback = EnsembleBatched(; fallback = true)

    @testset "each part on its device; the caller keeps its own" begin
        e = mock_ensemble(where_run, prob)
        for ens in (EnsembleThreads(), fallback), mine in 1:2
            KA.device!(dev, mine)
            run(R, devices) = solve(e, alg, ens; backend = dev, trajectories = R, devices).u
            @test run(7, 1:2) == [(i, i <= 3 ? 1 : 2, false) for i in 1:7]
            @test run(7, (2, 1)) == [(i, i <= 3 ? 2 : 1, false) for i in 1:7]
            @test run(4, [2]) == [(i, 2, false) for i in 1:4]
            # fewer trajectories than devices
            @test run(1, [2, 1]) == [(1, 2, false)]
            @test run(3, nothing) == [(i, mine, false) for i in 1:3]
            @test KA.device(dev) == mine
        end
        KA.device!(dev, 1)
        # without an ensemble algorithm
        sol = solve(e, alg; backend = dev, trajectories = 4, devices = 1:2)
        @test sol.u == [(i, i <= 2 ? 1 : 2, false) for i in 1:4]
        # the default's rule counts per device: 3 trajectories on two devices are 1 each at
        # least, which is no batch (a batch would read `MockRun`'s model, and fail)
        sol = solve(
            e, alg; backend = TwoBatchDevices(), trajectories = 3, devices = 1:2
        )
        @test sol.u == [(i, i <= 1 ? 1 : 2, false) for i in 1:3]
        three = (; trajectories = 3)
        @test CP._default_ensemble(EnsembleProblem(prob), alg, TwoBatchDevices(), three) isa
            EnsembleBatched
    end

    @testset "the parts cover the trajectories once, in order" begin
        e = mock_ensemble(where_run, prob)
        for n in 1:9, D in 1:4
            parts = [CP._even_part(n, D, j) for j in 1:D]
            @test reduce(vcat, parts) == 1:n
            @test maximum(length, parts) - minimum(length, parts) <= 1
            # the wrapper itself takes a device twice (`solve` refuses it)
            ens = CP._Sharded(EnsembleThreads(), [1, 2, 1, 2][1:D])
            u = solve(e, alg, ens; backend = dev, trajectories = n).u
            @test first.(u) == 1:n
            Dn = min(D, n)
            ids = [fill(isodd(j) ? 1 : 2, length(CP._even_part(n, Dn, j))) for j in 1:Dn]
            @test [x[2] for x in u] == reduce(vcat, ids)
        end
    end

    @testset "global `sim_id` with `batch_size` and a reduction" begin
        Is = UnitRange{Int}[]
        keep(u, data, I) = (push!(Is, I); (append!(u, data), false))
        e = mock_ensemble(where_run, prob; reduction = keep, u_init = Any[])
        for ens in (EnsembleThreads(), fallback)
            empty!(Is)
            empty!(e.u_init)
            sol = solve(
                e, alg, ens; backend = dev, trajectories = 10, batch_size = 4,
                devices = 1:2
            )
            @test Is == [1:4, 5:8, 9:10]
            @test first.(sol.u) == 1:10
            @test [x[2] for x in sol.u] == [1, 1, 2, 2, 1, 1, 2, 2, 1, 2]
        end
    end

    @testset "a failure on one device stops the other" begin
        for ens in (EnsembleThreads(), fallback)
            now, runs = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
            started, failed = Base.Event(), Base.Event()
            function run(ctx, kw)
                if ctx.sim_id > 20
                    wait(started)
                    notify(failed)
                    error("trajectory $(ctx.sim_id) failed")
                end
                Threads.atomic_add!(now, 1)
                Threads.atomic_add!(runs, 1)
                notify(started)
                wait(failed)
                sleep(0.2)      # the flag is set before this run ends
                Threads.atomic_sub!(now, 1)
                return ctx.sim_id
            end
            err = try
                solve(
                    mock_ensemble(run, prob), alg, ens; backend = dev,
                    trajectories = 40, devices = 1:2
                )
            catch e
                e
            end
            @test err isa TaskFailedException
            @test root_cause(err) isa ErrorException
            # every task ended before the throw, after its current run
            @test now[] == 0
            @test 1 <= runs[] <= max(1, Threads.nthreads() ÷ 2)
        end
    end

    @testset "a device that cannot be chosen stops the other" begin
        runs = Threads.Atomic{Int}(0)
        run(ctx, kw) = (Threads.atomic_add!(runs, 1); sleep(0.05); ctx.sim_id)
        err = try
            solve(
                mock_ensemble(run, prob), alg, EnsembleThreads();
                backend = BrokenDevice(), trajectories = 400, devices = 1:2
            )
        catch e
            e
        end
        @test err isa TaskFailedException
        @test root_cause(err) == ErrorException("device 2 is broken")
        @test runs[] < 100          # of the 200 of device 1
    end

    @testset "an `ArgumentError` reaches the caller as it is" begin
        thrown(e, a, ens; kw...) = try
            solve(e, a, ens; backend = dev, trajectories = 4, kw...)
        catch err
            err
        end
        real = EnsembleProblem(prob)
        bad = mock_ensemble((ctx, kw) -> throw(ArgumentError("bad run")), prob)
        for kw in ((;), (; devices = [1]), (; devices = 1:2))
            # a refusal of `EnsembleBatched` names the alternative
            err = thrown(real, alg, EnsembleBatched(); kw...)
            @test err isa ArgumentError && occursin("EnsembleThreads()", err.msg)
            # a `region` that the model's range refuses
            wide = remake(
                prob; f = CPMFunction(
                    gg_delta_H; temperature = gg_temperature,
                    footprint = CP.Footprint(; read = 40)
                )
            )
            err = thrown(
                EnsembleProblem(wide), CheckerboardCPM(; region = 1), EnsembleThreads();
                kw...
            )
            @test err isa ArgumentError && occursin("region = 1", err.msg)
            # from a trajectory, through the tasks of a device and of the solo runs
            @test thrown(bad, alg, EnsembleThreads(); kw...) == ArgumentError("bad run")
        end
    end

    @testset "no more reruns when another device failed" begin
        abort = Threads.Atomic{Bool}(false)
        e = EnsembleProblem(prob; output_func = (sol, ctx) -> (abort[] = true; (sol, true)))
        ctx = SciMLBase.EnsembleContext(1, 1, 0, nothing, nothing, nothing)
        # a rerun would solve a problem on `dev`, which has no arrays
        out = CP._batch_output(
            e, alg, EnsembleBatched(), :sol, ctx, nothing, Val(:rng), abort,
            (; backend = dev)
        )
        @test out === :sol
    end

    @testset "a failure on one device stops the batches of the other" begin
        long = [
            remake(prob; tspan = (0, 10^7), replica = prob.replica + UInt32(r)) for r in 1:2
        ]
        for single in (true, false)
            Bs = single ? [host_batch(long, alg; group = 0)] :
                [host_batch([q], alg; group = 0) for q in long]
            ts() = [ig.t for B in Bs for ig in B.integs]
            abort = Threads.Atomic{Bool}(false)
            done = Ref(false)
            function batches()
                sols = CP._batch_solve!(Bs, abort)
                done[] = isempty(sols)
                return sols
            end
            function fails()
                timedwait(() -> all(>(2), ts()), 120)
                error("the other device failed")
            end
            err = try
                CP._run_tasks([batches, fails], dev, abort, [1, 2])
            catch e
                e
            end
            @test root_cause(err) == ErrorException("the other device failed")
            @test done[] && all(t -> 2 < t < 10^7, ts())
        end
    end

    @testset "an interrupt of the caller stops every device" begin
        now = Threads.Atomic{Int}(0)
        run(ctx, kw) = (
            Threads.atomic_add!(now, 1); sleep(0.05); Threads.atomic_sub!(now, 1);
            ctx.sim_id
        )
        t = Threads.@spawn solve(
            mock_ensemble(run, prob), alg, EnsembleThreads(); backend = dev,
            trajectories = 10^5, devices = 1:2
        )
        @test timedwait(() -> now[] >= 2, 120) === :ok
        schedule(t, InterruptException(); error = true)
        @test timedwait(() -> istaskdone(t), 120) === :ok
        @test istaskfailed(t) && root_cause(t.result) isa InterruptException && now[] == 0
    end

    @testset "invalid `devices`" begin
        e = mock_ensemble(where_run, prob)
        function message(devices; backend = dev, ens = (EnsembleThreads(),))
            err = try
                solve(e, alg, ens...; backend, trajectories = 4, devices)
                nothing
            catch x
                x
            end
            @test err isa ArgumentError
            return err isa ArgumentError ? err.msg : ""
        end
        for ens in ((), (EnsembleThreads(),), (EnsembleBatched(),))
            @test occursin("at least one", message(Int[]; ens))
            @test occursin("1:2", message(1:3; ens))
            @test occursin("1:2", message([0, 1]; ens))
            @test occursin("repeated", message([1, 1]; ens))
            @test occursin("collection", message(2; ens))
            @test occursin("integers", message([1.0]; ens))
            @test occursin("CPU", message([1]; ens, backend = KA.CPU()))
        end
        @test occursin("EnsembleSerial", message(1:2; ens = (EnsembleSerial(),)))
        dist = (SciMLBase.EnsembleDistributed(),)
        @test occursin("EnsembleDistributed", message([1]; ens = dist))
        # one run has no `devices`
        @test_throws ArgumentError solve(prob, alg; devices = [1])
    end
end
