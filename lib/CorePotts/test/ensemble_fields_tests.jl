# The field phases of batched ensembles (`batched_field_cache`, ensemble_fields.jl):
# chemotaxis with a secreted field (shared/ensemble_fields.jl). Each trajectory of a batch
# equals its solo run bit for bit (the cells and the field), with one parameter set and with
# a diffusion constant, decay, secretion and substep count per trajectory, and when
# trajectories end early. On the CPU the batch comes from `host_batch`
# (ensemble_batched_tests.jl); the batched field kernels run there through PoCL.

@testitem "EnsembleBatched: field phases equal the solo runs (host)" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    include(joinpath(pkgdir(CorePotts), "test", "shared", "ensemble_fields.jl"))
    CP = CorePotts
    KA = KernelAbstractions
    alg = CheckerboardCPM(; proposal = Moore(1))
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    solo(q, n) = (s = init(q, alg; nosave...); foreach(_ -> step!(s), 1:n); s)
    dims, R, N = (30, 30), 4, 6
    @testset "$name" for (name, kw) in (
            "one parameter set" => (; vary = false), "parameters per replica" => (;),
            "a masked frame" => (; masked = true), "two passes per MCS" => (; passes = 2),
        )
        probs = [first(chemo_problem(dims, r; kw...)) for r in 1:R]
        B = host_batch(probs, alg)
        @test B.phases && CP._batch_whole(B)
        foreach(_ -> CP._bstep!(B), 1:N)
        for (r, q) in enumerate(probs)
            s, b = solo(q, N), B.integs[r]
            @test b.state.ownership == s.state.ownership != q.u0.ownership
            @test bits(b.state.site.c) == bits(s.state.site.c)
            @test any(!iszero, b.state.site.c)
            @test b.stats.committed == s.stats.committed
        end
    end
    @testset "trajectories that end early" begin
        probs = [first(chemo_problem(dims, r)) for r in 1:R]
        medium = CP.BatchObservable{Int32}(
            (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0);
            over = :sites
        )
        rule(v, p, mcs) = Float32(mcs) * p.γ >= 0.0999f0        # at 10, 5, 4 and 3 MCS
        B = host_batch(probs, alg; observe = (; medium), stop = rule)
        CP._batch_solve!(B)
        @test [ig.t for ig in B.integs] == [10, 5, 4, 3]
        for (r, q) in enumerate(probs)
            s, b = solo(q, B.integs[r].t), B.integs[r]
            @test b.state.ownership == s.state.ownership
            @test bits(b.state.site.c) == bits(s.state.site.c)
        end
    end
end

@testitem "batched_field_step!: the batched kernels on the CPU" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    include(joinpath(pkgdir(CorePotts), "test", "shared", "ensemble_fields.jl"))
    CP, KA = CorePotts, KernelAbstractions
    @inline function LatticeFields.Exec.replica_array(
            a::CLArray{T, N, A}, off::Int
        ) where {T, N, A}
        return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
    end
    alg = CheckerboardCPM(; proposal = Moore(1))
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    dims, R = (24, 20), 5
    @testset "masked = $masked" for masked in (false, true)
        qs = [chemo_problem(dims, r; masked) for r in 1:R]
        probs, field = first.(qs), last(first(qs))
        B = host_batch(probs, alg)
        c = batched_field_cache(
            field, [ig.state for ig in B.integs], [ig.p for ig in B.integs],
            [ig.ctx for ig in B.integs], KA.CPU(); record = B.m.S, device = true
        )
        solos = [init(q, alg; nosave...) for q in probs]
        # the cells' input and a start field, the same in the batch and in the solo runs
        for (r, ig) in enumerate(B.integs), st in (ig.state, solos[r].state)
            vec(st.site.cell) .= vec(st.ownership) .!= 0
            vec(st.site.c) .= Float32.(1:prod(dims)) ./ (100.0f0 * r)
            st.site.c[1:3] .= 0.0f0
            haskey(st.site, :c__mask) && copyto!(st.site.frame, probs[r].u0.site.frame)
        end
        GC.@preserve B begin
            for mcs in 0:2
                n = batched_field_step!(c, mcs)
                # one launch per substep of the replica with the most, the masks (and on the
                # CPU their clamp) and the copy of the odd counts, whatever R
                @test n == maximum(chemo_ns(R)) + 1 + 2masked
                KA.synchronize(KA.CPU())
            end
        end
        for (r, s) in enumerate(solos)
            foreach(mcs -> field(s.state, s.p, s.ctx, s.key, mcs, s.backend), 0:2)
            @test bits(B.integs[r].state.site.c) == bits(s.state.site.c)
        end
        # an inactive trajectory keeps its field
        before = [copy(ig.state.site.c) for ig in B.integs]
        GC.@preserve B begin
            LFP.set_active!(c.batch, [r != 2 for r in 1:R])
            batched_field_step!(c, 3)
            KA.synchronize(KA.CPU())
        end
        @test [ig.state.site.c == b for (ig, b) in zip(B.integs, before)] ==
            [r == 2 for r in 1:R]
    end
    @testset "refusals" begin
        prob, field = chemo_problem(dims, 1)
        igs = [init(prob, alg; nosave...) for _ in 1:3]
        get(f) = [f(ig) for ig in igs]
        args = (get(ig -> ig.state), get(ig -> ig.p), get(ig -> ig.ctx), KA.CPU())
        # solo states lie anywhere
        @test_throws LFP.BatchRefusal batched_field_cache(field, args...; device = true)
        @test_throws LFP.BatchRefusal batched_field_cache(CP.field_clamp(field), args...)
        # the kinds are read from the types; an implicit algorithm runs once per replica
        @test CP._batch_phase_kind(field) === :batched
        @test CP._batch_phase_kind(stub_field_phase()) === :replica
        @test CP._batch_phase_kind(CP._ReplicaFieldPhase(field)) === :replica
        # the fallback of runtimes that do not batch
        m = CP._ArenaSlice(256)
        igs[2].ctx.__fields1.ref[].store.cur[1] = 2
        @test CP._batch_phase(field, igs, m, nothing) isa CP._ReplicaFieldPhase
    end
    @testset "a warm batched field step allocates nothing (host)" begin
        probs = [first(chemo_problem(dims, r)) for r in 1:R]
        B = host_batch(probs, alg)
        c = B.order[2][2]
        @test c isa BatchedFieldCache
        stepped(c, mcs) = @allocated batched_field_step!(c, mcs)
        foreach(mcs -> stepped(c, mcs), 0:2)
        @test stepped(c, 3) == 0
    end
end

@testitem "EnsembleBatched on the device: field phases equal the solo runs" setup = [
    CP_gpu,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    include(joinpath(pkgdir(CorePotts), "test", "shared", "ensemble_fields.jl"))
    CP = CorePotts
    backend = PottsDevices.device_backend()
    float64_ok = LatticeFields.Exec.supports(backend, Float64)
    alg = CheckerboardCPM(; proposal = Moore(1))
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    function solo(q, n)
        s = init(q, alg; backend, nosave...)
        foreach(_ -> step!(s), 1:n)
        return s
    end
    R, N = 8, 12
    # a lattice that fuses, and one past a workgroup
    @testset "$name, $dims" for dims in ((64, 60), (160, 150)), (name, kw) in (
                "one parameter set" => (; vary = false), "parameters per replica" => (;),
                "a masked frame" => (; masked = true), "two passes per MCS" => (; passes = 2),
            )
        probs = [first(chemo_problem(dims, r; float64_ok, kw...)) for r in 1:R]
        B = CP._batch_build(probs, alg; backend, nosave...)
        @test B.phases && CP._batch_whole(B)
        foreach(_ -> CP._bstep!(B), 1:N)
        same = map(enumerate(probs)) do (r, q)
            s, b = solo(q, N), B.integs[r]
            Array(b.state.ownership) == Array(s.state.ownership) &&
                bits(b.state.site.c) == bits(s.state.site.c) && any(!iszero, bits(b.state.site.c))
        end
        @test all(same)
        stepped(B) = @allocated CP._bstep!(B)
        foreach(_ -> stepped(B), 1:3)
        @test stepped(B) == 0
    end
    @testset "trajectories that end early" begin
        probs = [first(chemo_problem((64, 60), r; float64_ok)) for r in 1:R]
        medium = CP.BatchObservable{Int32}(
            (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0);
            over = :sites
        )
        rule(v, p, mcs) = Float32(mcs) * p.γ >= 0.0999f0
        B = CP._batch_build(
            probs, alg; backend, nosave..., observe = (; medium), stop = rule
        )
        CP._batch_solve!(B)
        ends = [ig.t for ig in B.integs]
        @test ends == [10, 5, 4, 3, 2, 2, 2, 2]
        for (r, q) in enumerate(probs)
            s, b = solo(q, ends[r]), B.integs[r]
            @test Array(b.state.ownership) == Array(s.state.ownership)
            @test bits(b.state.site.c) == bits(s.state.site.c)
        end
    end
end
