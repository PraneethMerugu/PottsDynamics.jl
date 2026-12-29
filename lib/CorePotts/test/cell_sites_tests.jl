# The sites of each cell and the phase over them (`CellSitePhase`, src/cell_sites.jl). The
# oracles: the ownership itself for the lists, `CellReduce` for the sums, and a launch of a
# `CellReduce` and of a `SitePhase` per step for a whole solver. The device kernel runs
# here through PoCL, in workgroups of several sizes; a device runs it in
# gpu_cell_sites_tests.jl.

@testsetup module CP_cell_sites
using Test, CorePotts, StaticArrays, Statistics, Random
using CorePotts: KernelAbstractions
using SciMLBase: SciMLBase, ReturnCode, remake
include("shared/gg_model.jl")
include("shared/lifecycle.jl")
include("shared/cell_sums.jl")
include("shared/cell_sites.jl")
include("shared/host_batch.jl")
# functions generated at run time, as PottsDynamics makes them
const RGF = CorePotts.Exec.RuntimeGeneratedFunctions
RGF.init(@__MODULE__)
generated(ex) = RGF.drop_expr(RGF.@RuntimeGeneratedFunction(ex))
include("shared/export_all.jl")
end

@testitem "cell sites: the lists hold each cell's sites" setup = [CP_cell_sites] tags = [
    :corepotts, :cell_sites,
] begin
    CP, cpu = CorePotts, CPU()
    function check(σ, nc)
        for wide in (false, true)
            CP._FORCE_WIDE_SITES[] = wide
            try
                st = initial_state(σ, ones(Int32, nc))
                l = CP._cell_site_lists(cpu, st)
                @test eltype(l.sites) === eltype(l.offsets) === (wide ? Int64 : Int32)
                # a second build starts from the lists of another ownership
                for s in (reverse(vec(σ)), σ)
                    @test CP._build_cell_sites!(cpu, l, s) == 6
                    @test l.offsets[1] == 1 && l.offsets[end] == count(!=(0), s) + 1
                    @test all(
                        c -> sort(l.sites[l.offsets[c]:(l.offsets[c + 1] - 1)]) ==
                            findall(==(c), vec(s)), 1:nc
                    )
                end
            finally
                CP._FORCE_WIDE_SITES[] = false
            end
        end
    end
    @testset "$(size(σ)), $nc slots" for (σ, nc) in (
            cs_cells((64, 50)), cs_cells((36, 30, 36)),
            # each site its own cell, more tiles than one, a partial last tile
            (reshape(shuffle!(Xoshiro(3), collect(Int32, 1:1200)), 30, 40), 1250),
            # one cell, all of the lattice; no cell with sites
            (ones(Int32, 20, 20), 1), (zeros(Int32, 20, 20), 7),
            (rand(Xoshiro(4), Int32(0):Int32(9), 70, 70), 11),
        )
        check(σ, nc)
    end

    # the phase visits each owned site once and no other, and skips the empty slots
    @testset "the census of the phase, $dims" for dims in ((64, 50), (36, 30, 36))
        σ, nc = cs_cells(dims)
        s = cs_census_state(dims, nc)
        state() = initial_state(σ, ones(Int32, nc); deepcopy(s)...)
        a = state()
        cs_run_phase!(cs_census_phase(), a, nothing, cpu)
        @test cs_census_ok(a) && 3 ∉ σ && a.cell.len[3] == 0
        @test all(==(-1), a.site.seen[σ .== 0]) && count(==(0), a.cell.len) >= 6
        for N in (2, 16, 256)
            b = cs_run_lanes!(cs_census_phase(), state(), nothing, cpu, N)
            @test cs_census_ok(b) && b.cell.len == a.cell.len
        end
    end

    # the largest launch, which `init` checks: the runs of sites, or the lanes of the slots
    items(σ, nc) = CP._site_items(
        cs_census_phase(), initial_state(σ, ones(Int32, nc)), CS_NoAtomic64()
    )
    @test items(zeros(Int32, 100, 100), 3) == 100 * 100 ÷ CP._CR_RUN_DEVICE[]
    @test items(zeros(Int32, 100, 100), 50) == 256 * 50

    # no cell slot: no launch; another capacity than that of the context: refused
    none = initial_state(zeros(Int32, 5, 5), Int32[])
    ph = cs_census_phase()
    ctx0 = CP.phase_context(ph, none, nothing, cpu)
    @test ph(none, nothing, ctx0, RNGKey(0), 0, cpu) == 0
    two = initial_state(ones(Int32, 5, 5), Int32[1, 1])
    @test_throws DimensionMismatch ph(two, nothing, ctx0, RNGKey(0), 0, cpu)
end

@testitem "cell sites: sums and maxima equal CellReduce in any order" setup = [
    CP_cell_sites,
] tags = [:corepotts, :cell_sites, :cell_sums] begin
    using ForwardDiff: ForwardDiff
    CP, cpu = CorePotts, CPU()
    dims = (96, 80)
    σ = cs_owners(dims)
    σ[1:40, 1:40] .= 1                           # one cell of many sites
    n = Int(maximum(σ))
    bits(x) = reinterpret(UInt8, x)
    # `x` from CellReduce, `y` and `hi` from the phase; `N = 0`: the host's form
    function check(v, T)
        ref = cs_reduce_state(σ, v, n, T)
        cs_run!(ref, CP.CellReduce((:cell, :x), (st, p, ctx, key, mcs, i) -> st.site.v[i]))
        for N in (0, 2, 7, 16, 40, 256), order! in (nothing, cs_reverse, cs_shuffle(N))
            st = cs_run_lanes!(
                cs_reduce_phase(), cs_reduce_state(σ, v, n, T), nothing, cpu, N; order!
            )
            for c in 1:n
                any(==(c), σ) || continue
                # (a NaN has the same bits too: both paths make it with `T(NaN)`)
                bits([st.cell.y[c]]) == bits([ref.cell.x[c]]) || return false
                isequal(st.cell.hi[c], maximum(v[σ .== c])) || return false
            end
            all(==(1), st.cell.same) || return false
        end
        return true
    end
    v = cs_values(dims)
    @testset "$T" for T in (Float64, Float32, Float16)
        @test check(T.(clamp.(v, -6.0e4, 6.0e4)), T)
        # NaN, both infinities, each infinity, zeros of both signs, a sum out of range
        w = T.(clamp.(v, -6.0e4, 6.0e4))
        # (cells of at least 8 sites, the first the large one)
        ids = filter(c -> count(==(c), σ) >= 8, 1:n)
        at(k) = findall(==(ids[k]), σ)
        w[at(1)[7]] = T(NaN)
        w[at(2)[1]] = T(Inf)
        w[at(2)[3]] = T(-Inf)
        w[at(3)[2]] = T(Inf)
        w[at(4)[2]] = T(-Inf)
        w[at(5)] .= T(0)
        w[at(5)[2]] = -T(0)
        w[at(6)] .= -T(0)
        w[at(7)] .= floatmax(T)
        w[at(8)] .= nextfloat(T(0))
        @test check(w, T)
    end
    @test check(rand(Xoshiro(1), Int32(-1000):Int32(1000), dims), Int32)
    @test check(rand(Xoshiro(1), (Int64(-10)^12):(Int64(10)^12), dims), Int64)
    # negative control: a float sum in list order does depend on the order
    x = Float32.(v[σ .== 1])
    @test foldl(+, x) != foldl(+, reverse(x))

    # a dual number, part by part (the largest value of the primal)
    D = ForwardDiff.Dual{Nothing, Float64, 2}
    vd = map(x -> D(x, ForwardDiff.Partials((2x, -x / 3))), v)
    function dual!(w, st, p, ctx, key, mcs, c)
        y = cell_sum(AtSite(st.site.v), w, eltype(st.cell.y))
        lead_lane(w) && @inbounds(st.cell.y[c] = y)
        return nothing
    end
    sc = reduce_scratch(n)
    state() = initial_state(
        σ, ones(Int32, n); site = (; v = vd),
        cell = (; x = zeros(D, n), y = zeros(D, n), sc.cell...), model = sc.model
    )
    ref = state()
    cs_run!(ref, CP.CellReduce((:cell, :x), (st, p, ctx, key, mcs, i) -> st.site.v[i]))
    for N in (0, 16, 256)
        st = cs_run_lanes!(
            CellSitePhase(:dual, dual!), state(), nothing, cpu, N; order! = cs_shuffle(1)
        )
        @test bits(st.cell.y) == bits(ref.cell.x)
    end
end

@testitem "cell sites: a solver in the phase equals its launches" setup = [
    CP_cell_sites,
] tags = [:corepotts, :cell_sites] begin
    CP, cpu = CorePotts, CPU()
    @testset "$T, $dims" for T in (Float32, Float64), dims in ((64, 50), (36, 30, 36))
        σ, nc = cs_cells(dims)
        p = cs_params(T)
        ctx = (; lattice = Lattice(dims))
        N0 = cs_ode_state(T, σ, nc).site.N
        ref = cs_unfused!(cs_ode_state(T, σ, nc), p, ctx, cpu)
        @test ref.site.N != N0 && all(isfinite, ref.site.N)
        a = cs_ode_state(T, σ, nc)
        cs_run_phase!(cs_euler_phase(), a, p, cpu)
        @test a.site.N == ref.site.N && a.cell.S == ref.cell.S
        @test a.site.N[σ .== 0] == N0[σ .== 0]
        for N in (0, 2, 64, 256), order! in (cs_reverse, cs_shuffle(N))
            b = cs_run_lanes!(cs_euler_phase(), cs_ode_state(T, σ, nc), p, cpu, N; order!)
            @test b.site.N == ref.site.N && b.cell.S == ref.cell.S
        end
    end

    # Adaptive steps: the cells take different numbers of steps, so the workgroups pass
    # their barriers different numbers of times
    @testset "adaptive steps, $T" for T in (Float32, Float64)
        σ, nc = cs_cells((64, 50))
        p = cs_params(T)
        state() = cs_ode_state(T, σ, nc; stiff = 1000.0)
        a = state()
        cs_run_phase!(cs_ros_phase(), a, p, cpu)
        steps = filter(>(0), a.cell.n)
        @test length(unique(steps)) > 5 && maximum(steps) > 3 * minimum(steps)
        @test getfield(a.model, CSITE_STATUS) == [0]
        for N in (2, 256)
            b = cs_run_lanes!(cs_ros_phase(), state(), p, cpu, N; order! = cs_shuffle(N))
            @test b.site.N == a.site.N && b.cell.n == a.cell.n
        end
        # against RK4 in Float64 with steps 10 times below its stability limit
        q = cs_params(Float64; h = 1 / 20000, steps = 20000)
        r = cs_ode_state(Float64, σ, nc; stiff = 1000.0)
        cs_run_phase!(cs_rk4_phase(), r, q, cpu)
        err = maximum(abs, a.site.N .- r.site.N) / maximum(abs, r.site.N)
        @test err < 2.0e-3
    end

    # dN/dt = 0.01 (100 - ΣN) on 25 sites from N = 1: N(1) = 4 - 3 exp(-1/4) = 1.6636.
    # A pool that is frozen over the MCS gives 1.75.
    @testset "the linear pool, $T" for T in (Float32, Float64)
        σ = zeros(Int32, 9, 9)
        σ[3:7, 3:7] .= 1
        exact = 4 - 3 * exp(-0.25)
        @test round(exact; digits = 4) == 1.6636
        p = cs_params(
            T; a = T(0.01), P = T(100), h = T(0.05), steps = 20,
            reltol = T(1.0e-6), abstol = T(1.0e-6)
        )
        for ph in (cs_rk4_phase(), cs_ros_phase()), N in (0, 256)
            st = cs_ode_state(T, σ, 1)
            fill!(st.site.N, 1)
            fill!(st.site.d, 0)
            cs_run_lanes!(ph, st, p, cpu, N)
            @test all(==(st.site.N[3, 3]), st.site.N[3:7, 3:7])
            @test round(st.site.N[3, 3]; digits = 4) ≈ 1.6636
            @test all(==(1), st.site.N[σ .== 0])
        end
    end

    # a function without closures
    @testset "a runtime-generated function" begin
        f = generated(
            :(
                function (w, st, p, ctx, key, mcs, c)
                    N, T = st.site.N, eltype(st.site.N)
                    for _ in 1:p.steps
                        S = $cell_sum($AtSite(N), w, T)
                        for j in $cell_positions(w)
                            i = $cell_site(w, j)
                            @inbounds N[i] = $cs_euler_next(N[i], S, st.site.d[i], p)
                        end
                    end
                    return nothing
                end
            )
        )
        σ, nc = cs_cells((64, 50))
        p = cs_params(Float64)
        ref = cs_ode_state(Float64, σ, nc)
        cs_run_phase!(cs_euler_phase(), ref, p, cpu)
        for N in (0, 256)
            st = cs_ode_state(Float64, σ, nc)
            cs_run_lanes!(CellSitePhase(:rgf, f), st, p, cpu, N)
            @test st.site.N == ref.site.N
        end
    end
end

@testitem "cell sites: a run, a failed solver, and the lifecycle" setup = [
    CP_cell_sites,
] tags = [:corepotts, :cell_sites, :lifecycle] begin
    CP = CorePotts
    nosave = (; save_start = false, save_everystep = false)
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        prob = cs_ode_problem(Float64, (64, 50), cs_ros_phase(); stiff = 100.0)
        sol = solve(prob, alg; nosave...)
        @test sol.retcode == ReturnCode.Success && all(isfinite, sol.u[end].site.N)
        # too few attempts: the run fails and says why
        few = remake(prob; p = merge(prob.p, (; maxiters = 3)))
        sol = @test_logs (:warn, r"error-controlled ODE step") match_mode = :any solve(
            few, alg; nosave...
        )
        @test sol.retcode == ReturnCode.Failure
        # a rate that is not finite
        nan = remake(prob; p = merge(prob.p, (; P = NaN)))
        ig = init(nan, alg; nosave...)
        @test_logs (:warn, r"error-controlled ODE step") match_mode = :any step!(ig)
        @test ig.retcode == ReturnCode.Failure
        @test CP._model_status(nothing, ig.state.model) == STATUS_ODE_STEPS

        # the lists after a removal, a creation and divisions, at the end of the same MCS
        @test cs_lifecycle_ok(Float64, alg, CPU())
    end
end

@testitem "cell sites: two phases of one name are refused" setup = [
    CP_cell_sites,
] tags = [:corepotts, :cell_sites] begin
    σ, nc = cs_cells((64, 50))
    function start(phases)
        prob = cs_ode_problem(Float64, (64, 50), cs_rk4_phase())
        f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases)
        ig = init(remake(prob; f), SequentialCPM(); save_start = false)
        step!(ig)
        return ig
    end
    passes(a, b) = Phases(;
        mcs = (Repeat(2, ((a,), SweepPhase())), (b,), LifecyclePhase())
    )
    N = (:site, :N)
    a = CellSitePhase(:x, cs_euler!)
    others = (
        CellSitePhase(:x, cs_rk4!; scratch = (; x = N, k = N)),      # another scratch
        CellSitePhase(:x, (w, st, p, ctx, key, mcs, c) -> nothing),  # another function
    )
    for b in others
        for phases in (
                Phases(; after_mcs = (a, b)), Phases(; before_mcs = (a,), end_mcs = (b,)),
                Phases(; after_mcs = (a,), at_init = (b,)),
            )
            @test_throws "have the name `:x`" start(phases)
            @test_throws ArgumentError start(phases)
        end
        @test_throws ArgumentError CorePotts._check_cell_site_names(passes(a, b))
    end
    # the check itself, on an order whose tuples Julia 1.13.4 cannot loop over
    plain = CellPhase((st, p, ctx, key, mcs, c) -> nothing)
    @test CorePotts._check_cell_site_names(passes(a, a)) === nothing
    @test CorePotts._check_cell_site_names(passes(plain, a)) === nothing
    # one phase listed twice, and two names, each with its own scratch
    rk4, ros = cs_rk4_phase(), cs_ros_phase()
    ig = start(Phases(; after_mcs = (rk4, ros, rk4), at_init = (ros,)))
    st = cs_ode_state(Float64, σ, nc)
    @test ig.retcode == ReturnCode.Default && all(isfinite, ig.state.site.N)
    @test keys(CorePotts.phase_contexts(ig.f.phases, st, ig.p, CPU())) ==
        (Symbol("#cell_sites_rk4"), Symbol("#cell_sites_ros"))
end

@testitem "cell sites: a batch equals its solo runs" setup = [CP_cell_sites] tags = [
    :corepotts, :cell_sites, :sciml,
] begin
    CP, alg = CorePotts, CheckerboardCPM()
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    @testset "$T" for T in (Float32, Float64)
        prob = cs_ode_problem(T, (64, 50), cs_ros_phase(); stiff = 100.0, seed = 5)
        R = 5
        # each trajectory has a pool of its own; the third fails in its first MCS
        par(r) = merge(prob.p, (; P = T(100r), maxiters = r == 3 ? 3 : 2000))
        probs = [remake(prob; replica = UInt32(r), p = par(r)) for r in 1:R]
        B = host_batch(probs, alg; group = 0)
        @test B.phases && B.whole && !B.polls
        @test only(ph for e in B.order if e isa Tuple for ph in e) isa CP.BatchedCellSites
        solos = [init(q, alg; nosave...) for q in probs]
        same(r) = all(
            k -> getfield(B.integs[r].state.site, k) == getfield(solos[r].state.site, k),
            (:N, :d)
        ) && B.integs[r].state.cell == solos[r].state.cell &&
            B.integs[r].state.ownership == solos[r].state.ownership
        CP._bstep!(B)
        for s in solos
            CP._run_mcs!(s, s.f.phases.mcs)
            CP._after_mcs!(s, 1, false)
        end
        @test all(same, 1:R)
        word(ig) = CP._model_status(nothing, ig.state.model)
        @test word.(B.integs) == [r == 3 ? STATUS_ODE_STEPS : UInt32(0) for r in 1:R]
        @test B.integs[1].stats.launches == solos[1].stats.launches
        # the failed one and another leave the batch, and keep their states
        B.integs[3].retcode = ReturnCode.Failure
        B.integs[4].retcode = ReturnCode.Terminated
        CP._drop_ended!(B)
        @test B.running == [1, 2, 5]
        kept = deepcopy(B.integs[4].state.site.N)
        for _ in 1:3
            CP._bstep!(B)
            for r in (1, 2, 5)
                CP._run_mcs!(solos[r], solos[r].f.phases.mcs)
                CP._after_mcs!(solos[r], 1, false)
            end
        end
        @test all(same, 1:R) && B.integs[4].state.site.N == kept
        @test word.(B.integs) == [r == 3 ? STATUS_ODE_STEPS : UInt32(0) for r in 1:R]
        # `solve`'s form: the retcodes of the trajectories
        C = host_batch(probs, alg; group = 0)
        warning = (:warn, r"error-controlled ODE step")
        sols = @test_logs warning match_mode = :any CP._batch_solve!(C)
        @test [s.retcode for s in sols] ==
            [r == 3 ? ReturnCode.Failure : ReturnCode.Success for r in 1:R]

        # the batched device kernel on PoCL, with an ended trajectory in the middle
        b = host_batch(probs, alg; group = 0)
        ph = only(ph for e in b.order if e isa Tuple for ph in e)
        CP._build_cell_sites!(b, ph.cache.lists, CP._batch_st(b).ownership)
        nc = length(ph.cache.lists.cursor)
        args = (
            ph.phase.f!, ph.cache.lists.offsets, ph.cache.lists.sites, ph.cache.scratch,
            CP._reduce_bits(64 * 50), CP._batch_st(b),
            CP._PerReplica(CP._batch_p(b).x, b.kargs.ps), CP._batch_ctx(b),
            CP._PerReplica(CP._batch_key(b).x, b.kargs.keys), 0,
        )
        slots = Int32[1, 0, 4, 5]
        N0 = copy(b.integs[2].state.site.N)
        CP.batched_cell_sites_kernel!(CPU())(
            args, slots, b.m, Val(16); ndrange = (16nc, 4), workgroupsize = (16, 1)
        )
        for r in (1, 4, 5)
            st = cs_ode_state(T, cs_cells((64, 50))...; stiff = 100.0)
            cs_run_phase!(cs_ros_phase(), st, probs[r].p, CPU())
            @test b.integs[r].state.site.N == st.site.N != N0
        end
        @test b.integs[2].state.site.N == N0
    end
end

@testitem "cell sites: no allocation, and heavy cells share the threads" setup = [
    CP_cell_sites,
] tags = [:corepotts, :cell_sites] begin
    using AllocCheck: check_allocs
    include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "call_allocs.jl"))
    CP, cpu = CorePotts, CPU()
    σ, nc = cs_cells((90, 90))
    st = cs_ode_state(Float64, σ, nc; stiff = 100.0)
    p = cs_params(Float64)
    # (scratch given by a number type, too)
    typed = CellSitePhase(:rk4, cs_rk4!; scratch = (; x = Float64, k = Float64))
    for ph in (cs_ros_phase(), cs_euler_phase(), typed)
        ctx = CP.phase_context(ph, st, p, cpu)
        args = (st, p, ctx, RNGKey(0), 0, cpu)
        run(ph, args) = @allocated ph(args...)
        run(ph, args)
        @test run(ph, args) == 0
        # one cell on the host, and the builds of the lists
        cache = only(values(ctx))
        cell = (
            1, ph.f!, cache.lists.offsets, cache.lists.sites, cache.scratch, 13, st, p, ctx,
            RNGKey(0), 0,
        )
        @test isempty(check_allocs(CP._cell_host_body!, typeof.(cell)))
        l = cache.lists
        k, S = 256, st.ownership
        for (f, a) in (
                (CP._cs_count_body!, (1, k, l.cursor, S)),
                (CP._cs_tile_body!, (1, 5, l.tiles, l.cursor)),
                (CP._cs_spine_body!, (1, l.tiles)),
                (CP._cs_offsets_body!, (1, 5, l.offsets, l.tiles, l.cursor)),
                (CP._cs_fill_body!, (1, k, l.sites, l.cursor, S)),
            )
            @test isempty(check_allocs(f, typeof.(a)))
        end
    end
    # a warm `step!` of a run
    for alg in (SequentialCPM(), CheckerboardCPM()), ph in (cs_ros_phase(), typed)
        prob = cs_ode_problem(Float64, (64, 50), ph; tspan = (0, 50))
        ig = init(prob, alg; save_start = false, save_everystep = false)
        foreach(_ -> step!(ig), 1:3)
        call_allocated(step!, ig)
        @test call_allocated(step!, ig) == 0
    end

    # 36 cells are far fewer than `HOST_GRAIN` items, and still run on several threads
    function who!(w, st, p, ctx, key, mcs, c)
        t = time_ns()
        while time_ns() - t < 1_000_000           # 1 ms of work per cell
        end
        @inbounds st.cell.n[c] = Threads.threadid() % Int32
        return nothing
    end
    @test nc < CP.Exec.HOST_GRAIN
    cs_run_phase!(CellSitePhase(:who, who!), st, p, cpu)
    on = unique(filter(!=(0), st.cell.n))
    Threads.nthreads() == 1 ? (@test on == [1]) :
        @test length(on) > 1
end
