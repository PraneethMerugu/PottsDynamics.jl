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
const CLArray = KernelAbstractions.POCL.CLDeviceArray
@inline function CorePotts._slice_device_array(
        a::CLArray{T, N, A}, off::Int
    ) where {T, N, A}
    return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end
function host_batch(probs, alg)
    cpu = KernelAbstractions.CPU()
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    plan = CorePotts._ArenaAlloc(nothing, 0, 0)
    init(first(probs), alg; nosave..., _rng_seeds = false, _arena = plan)
    S = CorePotts._arena_record(plan)
    arena = HostArena(zeros(UInt8, S * length(probs)))
    integs = [
        init(q, alg; nosave..., _arena = CorePotts._ArenaAlloc(arena, (r - 1) * S, S))
            for (r, q) in enumerate(probs)
    ]
    return CorePotts._batch_check(integs, arena, S, cpu)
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
        # the replicas of one batch: the cap, else BATCH_REPLICA_MAX, and half the free
        # device memory when it is known; at least one
        @test CP._batch_replica_max(nothing, 1000, 0) == CP.BATCH_REPLICA_MAX
        @test CP._batch_replica_max(10_000, 1000, 0) == 5
        @test CP._batch_replica_max(10_000, 1000, 3) == 3
        @test CP._batch_replica_max(100, 1000, 0) == 1
        # past one workgroup, at most BATCH_ITEMS_MAX work items in a phase launch, unless
        # `cap` says otherwise; the packed work items of a launch stay in 32 bits
        @test CP._batch_replica_max(nothing, 1000, 0, 1024) == CP.BATCH_ITEMS_MAX ÷ 1024
        @test CP._batch_replica_max(nothing, 1000, 0, 2^20) == 1
        @test CP._batch_replica_max(nothing, 1000, 300, 1024) == 300
        @test CP._batch_replica_max(nothing, 1000, 500, 2^24) == 127
        @test CP._batch_replica_max(nothing, 1000, 0, 0, 2^24) == 127
        @test CP._batch_replica_max(2^30, 2^28, 0, 4096) == 2
        for (i, x) in ((1, (1, 1)), (7, (7, 1)), (8, (1, 2)), (21, (7, 3)))
            @test CP._replica_item(i, 7) == x
        end
        @test CP._replica_item(127 * 2^24, 2^24) == (2^24, 127)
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
        # the slice markers: the solo marker is the identity, the arena's offset is (r-1)·S
        st = (; a = [1, 2], b = (; c = 3))
        @test CP._rs(st, 5, CP._NoSlice()) === st
        @test CP._roff(3, CP._ArenaSlice(S)) == 2S
        key = CP.RNGKey(1, 2, 3)
        @test CP._rk(nothing, key, 5) === key && CP._rp(nothing, 1.5, 5) === 1.5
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
        @test CP._batch_kwargs_refusal((; checkpoint = 1)) !== nothing
        # the default ensemble: EnsembleThreads on the CPU, on a device whose batches are
        # untested, for one trajectory, for a SequentialCPM, and for a model whose MCS
        # order does not batch whole (a host phase, a field phase, a lifecycle); else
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
        e = def(cb_alg, BatchDevice(), (; trajectories = 4))
        @test e isa EnsembleBatched && e.fallback && e.auto
        @test CP._auto_order_refusal(prob.f) === nothing
        model(; kw...) = remake(
            prob; f = CPMFunction(gg_delta_H; temperature = gg_temperature, kw...)
        )
        ddef(q) = CP._default_ensemble(
            EnsembleProblem(q), cb_alg, BatchDevice(), (; trajectories = 4)
        )
        field = Phases(; after_mcs = (stub_field_phase(),))
        @test CP._batch_phase_refusal(field) === nothing      # explicit: permissive
        lc = Lifecycle((st, p, ctx, key, mcs, c) -> EVENT_NONE)
        batched = Phases(; mcs = (Repeat(2, ((site,), SweepPhase())), LifecyclePhase()))
        for (name, q) in (
                "host phase" => model(; phases = Phases(; after_mcs = (host,))),
                "field phase" => model(; phases = field),
                "lifecycle" => model(; lifecycle = lc),
            )
            @testset "$name" begin
                @test CP._auto_order_refusal(q.f) !== nothing
                @test ddef(q) isa EnsembleThreads
            end
        end
        @test occursin("FieldPhase", CP._auto_order_refusal(model(; phases = field).f))
        @test occursin("lifecycle", CP._auto_order_refusal(model(; lifecycle = lc).f))
        @test ddef(model(; phases = batched)) isa EnsembleBatched
    end
end

# The per-phase batched kernels (`batched_phase_kernel!`, `batched_recenter_kernel!`), which
# a device runs past `FUSED_GROUP_MAX` blocks, here on PoCL. As for the fused MCS
# (checkerboard_passes_tests.jl): on one Julia thread every model equals its solo runs
# bitwise; with more threads only the model whose copies read nothing that another work
# item writes (no volume term), and the others by their invariants.
@testitem "EnsembleBatched: batched phase launches equal solo runs" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    @testset "EnsembleBatched: batched phase launches equal solo runs" begin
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
        # (name, function, state, parameters of replica r, frozen mask, bitwise)
        models = (
            ("no volume term", gg, u0, r -> free, nothing, true),
            ("parameters per replica", gg, u0, temps, nothing, true),
            ("a frozen mask", gg, u0, r -> free, fz, true),
            ("Graner–Glazier", gg, u0, r -> gg_params(), nothing, ordered),
            ("moments re-centered", mm, um, r -> gg_params(), nothing, ordered),
        )
        for (name, f, u, p, frozen, bitwise) in models, passes in (1, 4)
            @testset "$name, $passes passes per MCS" begin
                R = 5
                prob = PottsProblem(f, u, lat, (0, 10), p(1); seed = 3, frozen)
                probs = [
                    remake(prob; replica = prob.replica + UInt32(r), p = p(r)) for r in 1:R
                ]
                alg = CheckerboardCPM()
                B = host_batch(probs, alg)
                c = B.integs[1].cache
                # R replicas do not share whole workgroups: the items are packed
                @test B.G == 0 && CP.nblocks(c.layout) == 49
                @test (B.ps === nothing) == (name != "parameters per replica")
                rec = CP._recenters(c.args.st.cell, c.args.ctx)
                @test rec == (name == "moments re-centered")
                solos = [
                    init(q, alg; save_start = false, save_everystep = false) for q in probs
                ]
                for t in 0:5, j in 1:passes
                    part = (j, passes)
                    l = CP._batch_phases!(B, c, B.integs[1].p, t, part)
                    @test l == length(c.order) ÷ passes + rec
                    for s in solos
                        @test CP.checkerboard_mcs!(s.cache, s.p, t, part) == l
                    end
                end
                for (b, s) in zip(B.integs, solos)
                    @test b.state.cell.volume == recount(b.state)
                    @test sum(b.cache.cnt) > 0 && b.cache.status == [0]
                    bitwise || continue
                    @test b.state.ownership == s.state.ownership
                    @test b.cache.cnt == s.cache.cnt
                    for k in keys(b.state.cell)
                        @test getfield(b.state.cell, k) == getfield(s.state.cell, k)
                    end
                end
                @test allunique([b.state.ownership for b in B.integs])
            end
        end
        @testset "the batch's step" begin
            prob = PottsProblem(gg, u0, lat, (0, 6), free; seed = 7)
            probs = [remake(prob; replica = prob.replica + UInt32(r)) for r in 1:3]
            B = host_batch(probs, CheckerboardCPM())
            sols = CP._batch_solve!(B)
            for (r, q) in enumerate(probs)
                s = init(q, CheckerboardCPM(); save_start = false, save_everystep = false)
                foreach(_ -> step!(s), 1:6)
                b = B.integs[r]
                @test sols[r].retcode == ReturnCode.Success && b.t == 6
                @test b.state.ownership == s.state.ownership
                @test b.stats.launches == s.stats.launches
            end
        end
    end
end
