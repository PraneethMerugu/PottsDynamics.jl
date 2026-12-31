# `EnsembleBatched` on a lattice with a domain (test/masked_batch_testsetup.jl): the
# trajectories of a batch share the device copy of the domain mask, and the fields, the
# stiff components, the lifecycle and the observables of a masked model run in batched
# launches. The batch is a host batch here (`solve` refuses the CPU); the device item is in
# test/gpu_acceptance_tests.jl, and the sweeps alone are in lib/CorePotts/test.

@testitem "a batch on a masked domain: a multiscale model equals its solo runs" setup = [
    MaskedBatchSetup,
] tags = [:potts, :symbolic, :stiff] begin
    using PottsDynamics.CorePotts: KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    CP = CorePotts
    @testset "$(nameof(typeof(geometry))), $T, workgroup $G" for (geometry, T, G) in (
            (Square(), Float32, -1), (Square(), Float64, 0), (Hexagonal(), Float32, 0),
        )
        prob = mb_problem(; geometry, T)
        domain = prob.lattice.mask
        probs = mb_replicas(prob, 4)
        N = 30
        B = host_batch(probs, MB_CB; group = G, observe = MB_OBSERVE)
        # one mask for all, a frozen mask for each; and nothing runs once per trajectory
        lattice = B.integs[1].ctx.lattice
        @test all(ig -> ig.ctx.lattice.mask === lattice.mask, B.integs)
        @test allunique([pointer(ig.ctx.mobility.frozen) for ig in B.integs])
        @test B.phases && B.whole
        entries = mb_entries(B.order)
        @test !any(e -> e isa CP._ReplicaPhase, entries)
        @test count(e -> e isa CP.BatchedFieldCache, entries) == 1
        @test count(e -> e isa CP.BatchedLifecycle, entries) == 1
        solos = [host_solo(q, MB_CB; MB_NOSAVE...) for q in probs]
        folds = [NamedTuple[] for _ in probs]
        differ = Set{String}()
        for _ in 1:N
            CP._bstep!(B)
            for (r, s) in enumerate(solos)
                step!(s)
                union!(differ, mb_differ(B.integs[r].state, s.state))
                push!(folds[r], mb_folds(s.state.ownership, s.state.cell.volume, domain))
            end
        end
        @test isempty(differ)
        values = CP._batch_observed(B.observer, B.integs)
        for (r, (b, s)) in enumerate(zip(B.integs, solos))
            o = values(r)
            @test o.t == 1:N
            @test o.medium == [f.medium for f in folds[r]]
            @test o.alive == [f.alive for f in folds[r]]
            foreach(CP._fold_all!, (b, s))
            @test mb_counts(b) == mb_counts(s)
            @test b.stats.committed == s.stats.committed > 0
            @test b.ctx.mobility.frozen == s.ctx.mobility.frozen
            @test all(b.state.ownership[.!domain] .== 0)
        end
        # the runs did what the test is for: every event, new frozen sites, four fields
        # and components that are not at rest
        total = mapreduce(mb_counts, (a, b) -> map(+, a, b), solos)
        @test total.divisions > 0 && total.removals > 0
        @test total.transitions > 0 && total.creations > 0
        masks = [ig.ctx.mobility.frozen for ig in B.integs]
        @test !allequal(masks) && all(m -> count(m) > count(!, domain), masks)
        for ig in B.integs, k in (:u, :v, :w, :z)
            c = getfield(ig.state.site, k)
            @test any(>(0), c) && all(iszero, c[.!domain])
        end
        @test allunique([ig.state.cell.net₊p for ig in B.integs])
    end
end

@testitem "a batch on a masked domain: another domain is refused" setup = [
    MaskedBatchSetup,
] tags = [:potts, :symbolic, :stiff] begin
    using PottsDynamics.CorePotts: KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    dims = (32, 28)
    a = mb_problem(; T = Float32)
    # one site of the domain less, far from every cell
    less = mb_domain(dims, 12)
    less[findfirst(less)] = false
    b = remake(mb_problem(; T = Float32, domain = less); replica = 2)
    @test a.lattice != b.lattice && size(a.lattice) == size(b.lattice)
    @test_throws "a trajectory's lattice differs from the first's" host_batch([a, b], MB_CB)
    # the same domain in an array of its own is the same lattice
    c = remake(mb_problem(; T = Float32); replica = 2)
    @test c.lattice.mask !== a.lattice.mask
    @test host_batch([a, c], MB_CB).whole
end

@testitem "a masked domain: warm steps allocate nothing" setup = [
    MaskedBatchSetup,
] tags = [:potts, :symbolic, :stiff] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    @testset "$T" for T in (Float64, Float32)
        integ = init(mb_problem(; T, tspan = (0, 1000)), MB_CB; MB_NOSAVE...)
        foreach(_ -> step!(integ), 1:6)
        @test minimum(call_allocated(step!, integ) for _ in 1:9) == 0
    end
end
