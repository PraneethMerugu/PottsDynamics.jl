# `CellSitePhase` on the device (src/cell_sites.jl): the lists, the sums and whole solvers
# against the CPU and against the unfused launches, the transfers, and batches. Uses CP_gpu.

@testsetup module CP_gpu_cell_sites
using Test, CorePotts, StaticArrays, Statistics, Random
using CorePotts: KernelAbstractions
using SciMLBase: SciMLBase, ReturnCode, remake
include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "devices.jl"))
include("shared/gg_model.jl")
include("shared/lifecycle.jl")
include("shared/cell_sums.jl")
include("shared/cell_sites.jl")
on_backend(b, st) = CorePotts._to_backend(b, st)
on_host(st) = CorePotts.Adapt.adapt(Array, st)
include("shared/export_all.jl")
end

@testitem "device: cell sites: the lists, the sums and a solver" setup = [
    CP_gpu_cell_sites,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    CP, cpu, T = CorePotts, CPU(), Float32
    b = PottsDevices.device_backend()
    @testset "$dims" for dims in ((64, 50), (36, 30, 36))
        σ, nc = cs_cells(dims)
        s = cs_census_state(dims, nc)
        u = on_backend(b, initial_state(σ, ones(Int32, nc); s...))
        cs_run_phase!(cs_census_phase(), u, nothing, b)
        h = on_host(u)
        @test cs_census_ok(h) && h.cell.len == [count(==(c), σ) for c in 1:nc]

        p = cs_params(T)
        ctx = (; lattice = Lattice(dims))
        state() = cs_ode_state(T, σ, nc)
        ref = cs_unfused!(state(), p, ctx, cpu)
        un = on_host(cs_unfused!(on_backend(b, state()), p, ctx, b))
        fu = on_backend(b, state())
        cs_run_phase!(cs_euler_phase(), fu, p, b)
        fu = on_host(fu)
        @test fu.site.N == un.site.N && fu.cell.S == un.cell.S
        @test fu.site.N == ref.site.N && fu.cell.S == ref.cell.S
        for N in (64, 256), order! in (cs_reverse, cs_shuffle(N))
            q = cs_run_lanes!(cs_euler_phase(), on_backend(b, state()), p, b, N; order!)
            @test on_host(q).site.N == fu.site.N
        end

        # adaptive steps, a different number in each cell
        stiff() = cs_ode_state(T, σ, nc; stiff = 1000.0)
        a = stiff()
        cs_run_phase!(cs_ros_phase(), a, p, cpu)
        d = on_backend(b, stiff())
        cs_run_phase!(cs_ros_phase(), d, p, b)
        d = on_host(d)
        @test length(unique(filter(>(0), d.cell.n))) > 5
        @test d.site.N == a.site.N && d.cell.n == a.cell.n
        @test getfield(d.model, CSITE_STATUS) == [0]
    end

    # values over 12 decades, NaN and infinities
    dims = (96, 80)
    σ = cs_owners(dims)
    σ[1:40, 1:40] .= 1
    n = Int(maximum(σ))
    v = T.(cs_values(dims))
    v[findall(==(12), σ)[3]] = NaN32
    v[findall(==(13), σ)[3]] = Inf32
    v[findall(==(14), σ)[1]] = -Inf32
    ref = cs_reduce_state(σ, v, n, T)
    cs_run!(ref)
    h = on_host(
        cs_run_lanes!(
            cs_reduce_phase(), on_backend(b, cs_reduce_state(σ, v, n, T)), nothing, b,
            CP.CELL_LANES; order! = cs_shuffle(9)
        )
    )
    own = [any(==(c), σ) for c in 1:n]
    @test isequal(h.cell.y[own], ref.cell.x[own]) && all(==(1), h.cell.same)
    @test isequal(h.cell.hi[own], [maximum(v[σ .== c]) for c in 1:n if own[c]])
end

@testitem "device: cell sites: no transfer, no allocation, and a failure" setup = [
    CP_gpu_cell_sites,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    CP, T, alg = CorePotts, Float32, CheckerboardCPM()
    b = PottsDevices.device_backend()
    prob = cs_ode_problem(T, (64, 50), cs_ros_phase(); stiff = 100.0, tspan = (0, 60))
    ig = init(prob, alg; backend = b, save_start = false, save_everystep = false)
    foreach(_ -> step!(ig), 1:5)
    s = ig.stats
    counts() = (s.syncs, s.transfers, s.transfer_bytes)
    before, launches = counts(), s.launches
    foreach(_ -> step!(ig), 1:20)
    @test counts() == before && s.launches > launches
    bytes(ig) = @allocated step!(ig)
    bytes(ig)
    @test PottsDevices.launches_only(minimum(_ -> bytes(ig), 1:8))

    few = remake(prob; p = merge(prob.p, (; maxiters = 3)))
    sol = @test_logs (:warn, r"error-controlled ODE step") match_mode = :any solve(
        few, alg; backend = b, save_start = false, save_everystep = false
    )
    @test sol.retcode == ReturnCode.Failure
end

@testitem "device: cell sites: the lists after removals, divisions and a creation" setup = [
    CP_gpu_cell_sites,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    @test cs_lifecycle_ok(Float32, CheckerboardCPM(), PottsDevices.device_backend())
end

@testitem "device: cell sites: a batch equals its solo runs" setup = [
    CP_gpu_cell_sites,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    CP, T, alg, R = CorePotts, Float32, CheckerboardCPM(), 16
    b = PottsDevices.device_backend()
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    prob = cs_ode_problem(T, (64, 50), cs_ros_phase(); stiff = 100.0, seed = 5)
    # each trajectory has a pool of its own; two fail in their first MCS
    fails(r) = r in (3, 11)
    par(r) = merge(prob.p, (; P = 50.0f0 * r, maxiters = fails(r) ? 3 : 2000))
    probs = [remake(prob; replica = UInt32(r), p = par(r)) for r in 1:R]
    solos = [init(q, alg; backend = b, nosave...) for q in probs]
    batch(; kw...) = CP._batch_build(
        [remake(q; kw...) for q in probs], alg; backend = b, nosave...
    )
    word(ig) = CP._model_status(nothing, ig.state.model)
    function same(B, r)
        x, y = on_host(B.integs[r].state), on_host(solos[r].state)
        return x.ownership == y.ownership && x.site == y.site && x.cell == y.cell
    end
    B = batch()
    @test B.phases && B.whole && length(B.integs) == R
    before = [(ig.stats.syncs, ig.stats.transfers) for ig in B.integs]
    foreach(_ -> CP._bstep!(B), 1:2)
    @test [(ig.stats.syncs, ig.stats.transfers) for ig in B.integs] == before
    foreach(s -> foreach(_ -> step!(s), 1:2), solos)
    @test all(r -> same(B, r), 1:R)
    @test word.(B.integs) == word.(solos) ==
        [fails(r) ? STATUS_ODE_STEPS : UInt32(0) for r in 1:R]
    # the failed ones and one more leave the batch
    foreach(r -> fails(r) && (B.integs[r].retcode = ReturnCode.Failure), 1:R)
    B.integs[8].retcode = ReturnCode.Terminated
    CP._drop_ended!(B)
    @test length(B.running) == R - 3
    for _ in 1:3
        CP._bstep!(B)
        foreach(r -> step!(solos[r]), B.running)
    end
    @test all(r -> same(B, r), 1:R)
    # a warm MCS of the batch
    long = batch(; tspan = (0, 40))
    bytes(B) = @allocated CP._bstep!(B)
    foreach(_ -> bytes(long), 1:4)
    @test PottsDevices.launches_only(minimum(_ -> bytes(long), 1:8))

    # `solve`, with a stop rule that ends the trajectories on the device at their own MCS
    ens = EnsembleProblem(prob; prob_func = (q, ctx) -> probs[ctx.sim_id])
    count_medium = CP.BatchObservable{Int32}(
        (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0); over = :sites
    )
    rule(v, p, mcs) = mcs >= 2 && p.P > 600.0f0
    sols = solve(
        ens, alg, EnsembleBatched(; observe = (; m = count_medium), stop = rule);
        trajectories = R, backend = b, save_start = false, save_everystep = false
    ).u
    for r in 1:R
        code = fails(r) ? ReturnCode.Failure : r > 12 ? ReturnCode.Terminated :
            ReturnCode.Success
        @test sols[r].retcode == code
        fails(r) && continue
        ig = init(probs[r], alg; backend = b, nosave...)
        foreach(_ -> step!(ig), 1:(r > 12 ? 2 : 6))
        @test sols[r].u[end].site.N == Array(ig.state.site.N)
    end
end
