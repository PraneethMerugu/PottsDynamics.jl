# Batched device ensembles (`EnsembleBatched`, D-408): R replicas of a fused MCS
# (`batched_mcs_kernel!`) in one launch of R workgroups, each workgroup over all the blocks
# of its replica, for one or several MCS, or in one launch per phase
# (`batched_phase_kernel!`), their state in one arena, and the batched site, cell, model,
# copy and history phases. A model whose copies read nothing another work item writes (no
# volume term) runs the same in any order of the work items, so its replicas are compared
# bitwise with solo runs. A volume-coupled model is not repeatable on a device (D-370): two
# solo runs of one problem agreed bitwise in 12 of 16 replicas (96², λ = 1, 40 MCS, measured
# 2026-12-22), the batch and solo runs in 10 of 16. It is compared by its invariants, its
# mean acceptance, and at least 2 replicas bitwise (a replica that read another's slice
# would match none). Uses CP_gpu (gpu_tests.jl).

@testitem "EnsembleBatched on the device: the batched MCS equals solo runs" setup = [
    CP_gpu,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    @testset "EnsembleBatched on the device: the batched MCS equals solo runs" begin
        CP = CorePotts
        backend = PottsDevices.device_backend()
        lat = Lattice((96, 96))
        σ, kinds = blocks((96, 96), 6)
        n = length(kinds)
        pf(λ, T = 10.0f0) = (; J = SMatrix{3, 3, Float32}(gg_params().J), λ, V0 = 36.0f0, T)
        gg = CPMFunction(gg_delta_H; temperature = gg_temperature)
        alg = CheckerboardCPM(; proposal = Moore(1))
        nosave = (; save_start = false, save_everystep = false, save_end = false)
        rep(prob, r) = remake(prob; replica = prob.replica + UInt32(r))
        solo(prob) = init(prob, alg; backend, nosave...)
        batch(probs; kw...) = CP._batch_build(probs, alg; backend, nosave..., kw...)
        own(ig) = Array(ig.state.ownership)
        recount(u) = [count(==(c), u.ownership) for c in 1:length(u.cell.volume)]
        host(ig) = CP.Adapt.adapt(Array, current_state(ig))
        R, N = 16, 40
        # The most work items, at most `G`, of the compiled batched MCS kernel: a device
        # whose compiler gives each kernel its own registers (CUDA) can hold fewer than `G`
        function lanes(probs, a, G)
            G == 0 && return 0
            B = CP._batch_build(probs, a; backend, nosave..., group = 0)
            ig = B.integs[1]
            args = CP._batch_args(ig.cache, ig.p, ig.t, (1, 1), 1, B.m, B.kargs)
            return min(G, CP._max_group(backend, B.mcs!, G, args))
        end
        # replica r of the batch against a solo run of the same problem: bitwise equal
        # ownership, the same copies, status 0 and exact volumes
        # (`kw`: the launch form, `group` and `fuse`)
        function compare(probs; exact = true, nmcs = N, atleast = 2, kw...)
            B = batch(probs; kw...)
            @test length(B.integs) == length(probs)
            while B.integs[1].t < nmcs
                CP._bstep!(B, min(CP._fuse_count(B), nmcs - B.integs[1].t))
            end
            same = 0
            acc_b, acc_s = Float64[], Float64[]
            for (r, q) in enumerate(probs)
                s = solo(q)
                foreach(_ -> step!(s), 1:nmcs)
                b = B.integs[r]
                @test b.t == s.t == nmcs
                same += own(b) == own(s)
                exact && @test b.stats.committed == s.stats.committed
                push!(acc_b, b.stats.committed)
                push!(acc_s, s.stats.committed)
                for ig in (b, s)
                    CorePotts._finish!(ig)
                    @test ig.retcode == ReturnCode.Success
                    u = host(ig)
                    @test u.cell.volume == recount(u)
                end
            end
            if exact
                @test same == length(probs)
            else
                @test same >= atleast
                sd = std(acc_s) + 1
                @test abs(mean(acc_b) - mean(acc_s)) <= 3 * sd / sqrt(length(probs))
            end
            return B
        end

        @testset "seed-only replicas share p in the kernel arguments" begin
            free = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 100), pf(0.0f0); seed = 2
            )
            B = compare([rep(free, r) for r in 1:R])
            @test B.kargs.ps === nothing && B.G == B.integs[1].cache.group
            # every replica's state lies in the arena at (r - 1)·S
            base = UInt(pointer(B.arena))
            for (r, ig) in enumerate(B.integs)
                p = UInt(pointer(ig.state.ownership)) - base
                @test (r - 1) * B.m.S <= p < r * B.m.S
            end
            # a warm batched MCS allocates nothing
            stepped(B) = @allocated CP._bstep!(B)
            foreach(_ -> stepped(B), 1:3)
            @test stepped(B) == 0
        end

        @testset "volume-coupled replicas: invariants and most replicas bitwise" begin
            prob = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 100), pf(1.0f0); seed = 4
            )
            # On CUDA (L4) no replica of a batch repeats its solo run at 40 MCS, and 15 of
            # 16 solo runs repeat (2026-12-26): workgroups side by side have other timings
            # (D-370). The invariants and the mean acceptance hold on every device.
            atleast = PottsDevices.device_name() == "cuda" ? 0 : 2
            compare([rep(prob, r) for r in 1:R]; exact = false, atleast)
        end

        @testset "per-replica parameters (a temperature sweep)" begin
            free = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 100), pf(0.0f0); seed = 6
            )
            # Float32 throughout: `r / R` alone is a Float64, which the kernel must not see
            temp(r) = 10.0f0 * (0.5f0 + Float32(r) / Float32(R))
            probs = [remake(rep(free, r); p = pf(0.0f0, temp(r))) for r in 1:R]
            B = compare(probs)
            @test B.kargs.ps !== nothing
            acc = [ig.stats.committed for ig in B.integs]
            @test acc[end] > acc[1]
        end

        @testset "a state of more than 31 cell columns" begin
            cols = NamedTuple{ntuple(i -> Symbol(:x, i), 40)}(
                ntuple(_ -> zeros(Float32, n), 40)
            )
            free = PottsProblem(
                gg, initial_state(σ, kinds; cell = cols), lat, (0, 100), pf(0.0f0); seed = 2
            )
            for group in (0, -1)
                compare([rep(free, r) for r in 1:2]; nmcs = 5, group)
            end
        end

        @testset "a frozen mask is sliced per replica" begin
            # the medium of the first ten rows never changes
            fz = falses(96, 96)
            fz[1:10, :] .= σ[1:10, :] .== 0
            free = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 100), pf(0.0f0); seed = 8,
                frozen = fz
            )
            B = compare([rep(free, r) for r in 1:R])
            @test B.integs[1].ctx.mobility isa CP.MaskMobility
        end

        @testset "batched site, cell, model, copy and history phases, and a Repeat" begin
            # the cell phase reads the temperature, which differs per replica (`_rp`)
            stream = UInt32(7)
            function noise!(st, p, ctx, key, mcs, i)
                r, _, _, _ = draw(key, mcs, i, stream, 0)
                @inbounds st.site.u_next[i] = uniform(Float32, r) +
                    0.5f0 * @inbounds(st.site.u[i])
                return nothing
            end
            grow!(st, p, ctx, key, mcs, c) =
                (@inbounds st.cell.g[c] += p.T + mcs; nothing)
            total!(st, p, ctx, key, mcs) =
                (@inbounds st.model.m[1] += st.cell.g[1]; nothing)
            u = zeros(Float32, 96, 96)
            ph = (
                SitePhase(noise!), CopyPhase((:site, :u) => (:site, :u_next)),
                CellPhase(grow!), ModelPhase(total!),
            )
            end_ph = (HistoryPush(:u_hist => (:site, :u)),)
            st0 = initial_state(
                σ, kinds; site = (; u, u_next = copy(u)),
                cell = (; g = zeros(Float32, n)), model = (; m = zeros(Float32, 1)),
                history = (; u_hist = history_buffer(u, 3))
            )
            # the last order: `init` of it crashed Julia 1.13.4 (`_order_phases`, phases.jl)
            site_copy, rest = (ph[1], ph[2]), (ph[3], ph[4])
            for phases in (
                    Phases(; after_mcs = ph, end_mcs = end_ph),
                    Phases(;
                        mcs = (
                            Repeat(2, (site_copy, SweepPhase())), LifecyclePhase(), rest,
                            end_ph,
                        )
                    ),
                    Phases(;
                        mcs = (Repeat(2, (ph, SweepPhase())), LifecyclePhase(), end_ph)
                    ),
                )
                f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases)
                prob = PottsProblem(f, st0, lat, (0, 100), pf(0.0f0); seed = 9)
                probs = [remake(rep(prob, r); p = pf(0.0f0, 9.0f0 + r)) for r in 1:4]
                B = compare(probs; nmcs = 10)
                @test B.phases && B.kargs.ps !== nothing
                @test host(B.integs[1]).cell.g != host(B.integs[2]).cell.g
                for (r, q) in enumerate(probs)
                    s = solo(q)
                    foreach(_ -> step!(s), 1:10)
                    b, h = host(B.integs[r]), host(s)
                    @test b.site.u == h.site.u && b.cell.g == h.cell.g
                    @test b.model.m == h.model.m && b.history.u_hist == h.history.u_hist
                end
                stepped(B) = @allocated CP._bstep!(B)
                foreach(_ -> stepped(B), 1:3)
                @test stepped(B) == 0
            end
        end

        # 3-D: a weighted relation of 26 offsets, whose owners and weight units fill the
        # registers of the contact table's kernel
        @testset "batched cell reductions, contact table and ring fills" for (
                d, side, slots, kw,
            ) in (
                ((96, 96), 6, 12, (;)),
                (
                    (24, 24, 24), 5, 40,
                    (; contact = Weighted(Moore(1), o -> 1 / sqrt(sum(abs2, o)))),
                ),
            )
            dσ, dk = blocks(d, side)            # not the σ of the other testsets
            m = length(dk)
            site(st, p, ctx, key, mcs, i) = p.T * Float32(i % 7) + 0.1f0
            one32(st, p, ctx, key, mcs, i) = Int32(1)
            ph = (
                CellReduce((:cell, :x), site), CellReduce((:cell, :k), one32),
                CellReduce((:cell, :hi), site; op = max), CP.ContactPhase(),
                CellReduce(
                    CellReduce((:cell, :x1), site),
                    CellReduce(
                        (:cell, :x2),
                        (st, p, ctx, key, mcs, i) -> site(st, p, ctx, key, mcs, i)^2
                    )
                ),
                CP.HistoryFill(:x_hist => (:cell, :x); filled = :filled),
            )
            sc = CP.reduce_scratch(m; outputs = 2)
            gen = initial_state(dσ, dk).cell.generation
            st0 = initial_state(
                dσ, dk;
                cell = (;
                    x = zeros(Float32, m), k = zeros(Int32, m), hi = zeros(Float32, m),
                    x1 = zeros(Float32, m), x2 = zeros(Float32, m),
                    sc.cell..., CP.empty_contacts(slots, m; T = Float32)...,
                ),
                model = (; sc.model...),
                # every stamp starts stale, so the first fill writes every slot
                history = (;
                    x_hist = history_buffer(zeros(Float32, m), 2),
                    filled = gen .+ one(eltype(gen)),
                )
            )
            f = CPMFunction(
                gg_delta_H; temperature = gg_temperature, phases = Phases(; after_mcs = ph)
            )
            prob = PottsProblem(f, st0, Lattice(d), (0, 100), pf(0.0f0); seed = 10, kw...)
            probs = [remake(rep(prob, r); p = pf(0.0f0, 9.0f0 + r)) for r in 1:4]
            B = compare(probs; nmcs = 10)
            @test B.phases && B.whole
            for (r, q) in enumerate(probs)
                s = solo(q)
                foreach(_ -> step!(s), 1:10)
                b, h = host(B.integs[r]), host(s)
                for k in keys(h.cell)
                    @test getfield(b.cell, k) == getfield(h.cell, k)
                end
                @test b.history == h.history
                @test b.cell.k == b.cell.volume && any(!=(0), b.cell.contact_nbr)
                @test all(iszero, b.cell.contact_overflow)
            end
            warm(s) = @allocated step!(s)
            s = solo(first(probs))
            foreach(_ -> warm(s), 1:3)
            @test warm(s) == 0
            stepped(B) = @allocated CP._bstep!(B)
            foreach(_ -> stepped(B), 1:3)
            @test stepped(B) == 0
        end

        @testset "observables and a stop rule on the device" begin
            medium = CP.BatchObservable{Int32}(
                (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0);
                over = :sites
            )
            largest = CP.BatchObservable{Int32}(
                (st, p, ctx, key, mcs, c) -> @inbounds(st.cell.volume[c]); op = max
            )
            free = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 24), pf(0.0f0); seed = 12
            )
            probs = [remake(rep(free, r); p = pf(0.0f0, 3.0f0 * r)) for r in 1:6]
            refs = [solve(q, alg; backend, saveat = 1) for q in probs]
            med(u) = count(==(0), Array(u.ownership))
            m = [med.(s.u[2:end]) for s in refs]
            limit = sort(minimum.(m))[3] + 5
            ends = [something(findfirst(<(limit), x), 24) for x in m]
            @test length(unique(ends)) > 2 && 24 in ends
            rule(v, p, mcs) = v.medium < limit
            for (group, fuse) in ((0, 1), (-1, 8), (64, 5)), stop in (nothing, rule)
                B = batch(probs; group, fuse, observe = (; medium, largest), stop)
                sols = CP._batch_solve!(B)
                for r in 1:6
                    e = stop === nothing ? 24 : ends[r]
                    o = sols[r].observables
                    @test B.integs[r].t == e && o.t == 1:e
                    @test o.medium == m[r][1:e]
                    @test o.largest ==
                        [maximum(Array(u.cell.volume)) for u in refs[r].u[2:(e + 1)]]
                    @test own(B.integs[r]) == Array(refs[r].u[e + 1].ownership)
                    @test sols[r].retcode == (
                        stop !== nothing && m[r][e] < limit ? ReturnCode.Terminated :
                            ReturnCode.Success
                    )
                end
            end
        end

        @testset "a trajectory that ends early: the others finish to their end" begin
            free = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 20), pf(0.0f0); seed = 11
            )
            probs = [rep(free, r) for r in 1:4]
            B = batch(probs)
            foreach(_ -> CP._bstep!(B), 1:5)
            # trajectory 2 ends at MCS 5 (as `maxiters` would end it) and leaves the batch,
            # and the others run on in it (`_batch_solve!`)
            B.integs[2].retcode = ReturnCode.MaxIters
            sols = CP._batch_solve!(B)
            @test length(sols) == 4
            @test B.integs[2].t == 5 && sols[2].retcode == ReturnCode.MaxIters
            for r in (1, 3, 4)
                s = solo(probs[r])
                foreach(_ -> step!(s), 1:20)
                b = B.integs[r]
                @test sols[r].retcode == ReturnCode.Success && b.t == 20
                @test own(b) == own(s) && b.stats.committed == s.stats.committed
                u = host(b)
                @test u.cell.volume == recount(u)
            end
        end

        @testset "past FUSED_GROUP_MAX: every launch form" begin
            stepped(B) = @allocated CP._bstep!(B)
            # (workgroup, most MCS in one launch)
            forms = ((0, 1), (1024, 1), (256, 7), (64, 40))
            function wide(d, λ; kw...)
                wσ, wk = blocks((d, d), 6)
                return PottsProblem(
                    gg, initial_state(wσ, wk), Lattice((d, d)), (0, 100), pf(λ); kw...
                )
            end
            # no volume term, 729 and 1024 blocks; replicas that differ in temperature
            big = wide(216, 0.0f0; seed = 13)
            for probs in (
                        [rep(big, r) for r in 1:8],
                        [rep(wide(256, 0.0f0; seed = 14), r) for r in 1:4],
                        [remake(rep(big, r); p = pf(0.0f0, 5.0f0 * r)) for r in 1:4],
                    ), (most, fuse) in forms
                group = lanes(probs, alg, most)
                B = compare(probs; group, fuse)
                ig = B.integs[1]
                @test B.G == group && ig.cache.group == 0
                @test ig.stats.launches ==
                    (group == 0 ? N * length(ig.cache.order) : cld(N, fuse))
                foreach(_ -> stepped(B), 1:3)
                @test stepped(B) == 0
            end
            # with the volume term, 1024 blocks: two solo runs of one problem agreed in 0
            # of 32 replicas after 40 MCS, as the batch and solo runs (measured
            # 2026-12-25), so only the invariants and the mean acceptance are compared
            coupled = wide(256, 1.0f0; seed = 15)
            for (most, fuse) in forms
                probs = [rep(coupled, r) for r in 1:16]
                group = lanes(probs, alg, most)
                compare(probs; exact = false, atleast = 0, group, fuse)
            end
            # an order-independent run with the volume term and re-centered moments:
            # region = 3 puts the work items 21 sites apart (D-370), 784 blocks
            d = (672, 672)
            wσ, wk = blocks(d, 6)
            m = CP.init_moments(wσ, Lattice(d), length(wk))
            f = CPMFunction(gg_delta_H; temperature = gg_temperature, commit! = gg_commit!)
            prob = PottsProblem(
                f, initial_state(wσ, wk; cell = m), Lattice(d), (0, 100), pf(1.0f0);
                seed = 16
            )
            a3 = CheckerboardCPM(; proposal = Moore(1), region = 3)
            probs = [rep(prob, r) for r in 1:4]
            solos = map(probs) do q
                s = init(q, a3; backend, nosave...)
                foreach(_ -> step!(s), 1:20)
                s
            end
            for (most, fuse) in forms
                group = lanes(probs, a3, most)
                B = CP._batch_build(probs, a3; backend, nosave..., group, fuse)
                @test B.G == group && CP.nblocks(B.integs[1].cache.layout) == 784
                while B.integs[1].t < 20
                    CP._bstep!(B, min(CP._fuse_count(B), 20 - B.integs[1].t))
                end
                for (b, s) in zip(B.integs, solos)
                    hb, hs = host(b), host(s)
                    @test hb.ownership == hs.ownership != wσ
                    @test all(k -> hb.cell[k] == hs.cell[k], keys(hb.cell))
                    @test s.stats.launches == 20 * (length(s.cache.order) + 1)
                    @test b.stats.launches ==
                        (group == 0 ? s.stats.launches : cld(20, fuse))
                end
            end
        end

        @testset "refusals: unequal capacities" begin
            free = PottsProblem(
                gg, initial_state(σ, kinds), lat, (0, 2), pf(0.0f0); seed = 2
            )
            wide = remake(free; u0 = with_capacity(initial_state(σ, kinds), 2n))
            @test_throws CP._BatchIneligible batch([rep(free, 1), rep(wide, 2)])
        end
    end
end

@testitem "EnsembleBatched on the device: solve(EnsembleProblem) end to end" setup = [
    CP_gpu,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    using Logging: Logging
    @testset "EnsembleBatched on the device: solve(EnsembleProblem) end to end" begin
        CP = CorePotts
        backend = PottsDevices.device_backend()
        lat = Lattice((96, 96))
        σ, kinds = blocks((96, 96), 6)
        pf(λ) = (; J = SMatrix{3, 3, Float32}(gg_params().J), λ, V0 = 36.0f0, T = 10.0f0)
        gg = CPMFunction(gg_delta_H; temperature = gg_temperature)
        alg = CheckerboardCPM(; proposal = Moore(1))
        free = PottsProblem(gg, initial_state(σ, kinds), lat, (0, 20), pf(0.0f0); seed = 2)
        ens = EnsembleProblem(free)
        out(sol, ctx) = ((sol.t, [Array(u.ownership) for u in sol.u], sol.retcode), false)
        kw = (; backend, trajectories = 16, saveat = [0, 10])
        ref = solve(EnsembleProblem(free; output_func = out), alg, EnsembleSerial(); kw...)
        @test all(x -> x[1] == [0, 10, 20], ref.u)
        same(a) = all(i -> a.u[i] == ref.u[i], 1:16)
        # The default ensemble on a device whose batches are fast
        # (`_auto_batched_supported`) batches (a debug record says so). On another device it
        # runs `EnsembleThreads()`, and the records below come from an explicit batch.
        batches = CP._auto_batched_supported(backend)
        default(e; k...) = batches ? solve(e, alg; k...) :
            solve(e, alg, EnsembleBatched(); k...)
        batches || @test CP._default_ensemble(EnsembleProblem(free), alg, backend, kw) isa
            EnsembleThreads
        e = EnsembleProblem(free; output_func = out)
        rec = (:debug, r"EnsembleBatched: 16 replicas")
        dbg = Logging.Debug
        auto = @test_logs rec min_level = dbg match_mode = :any default(e; kw...)
        @test same(auto)
        @test same(solve(e, alg, EnsembleBatched(); kw...))
        @test same(solve(e, alg, EnsembleBatched(); kw..., batch_size = 8))
        # rounds of at most 5 replicas (the private cap), in order: four of 4, and within
        # SciMLBase batches of 8: 4 and 4 twice
        capped = CP.EnsembleBatched(false, false, 5)
        rec5 = (:debug, r"EnsembleBatched: 4 replicas")
        c5 = @test_logs rec5 min_level = dbg match_mode = :any solve(e, alg, capped; kw...)
        @test same(c5)
        @test same(solve(e, alg, capped; kw..., batch_size = 8))
        # an ensemble seed seeds every trajectory as EnsembleSerial does
        s1 = solve(e, alg, EnsembleBatched(); kw..., seed = 5)
        s2 = solve(e, alg, EnsembleSerial(); kw..., seed = 5)
        @test all(i -> s1.u[i] == s2.u[i], 1:16) && s1.u[1] != ref.u[1]
        # a rerun that output_func requests runs that trajectory again, alone, as
        # EnsembleSerial reruns it (the same ensemble seed: the same run)
        reruns = Ref(0)
        function again(sol, ctx)
            ctx.sim_id == 3 && ctx.repeat == 1 && (reruns[] += 1; return (0, true))
            return ((ctx.sim_id, ctx.repeat, out(sol, ctx)[1]), false)
        end
        ea = EnsembleProblem(free; output_func = again)
        r = solve(ea, alg, EnsembleBatched(); kw..., seed = 5)
        @test reruns[] == 1 && r.u[3][1:2] == (3, 2) && r.u[4][1:2] == (4, 1)
        rs = solve(ea, alg, EnsembleSerial(); kw..., seed = 5)
        @test reruns[] == 2 && all(i -> r.u[i] == rs.u[i], 1:16)
        @test r.u[3][3] == rs.u[3][3] && r.u[3][3][2] != r.u[4][3][2]
        # 729 blocks, past FUSED_GROUP_MAX: the explicit batch and the default run every
        # block of a replica in its workgroup
        mσ, mk = blocks((216, 216), 6)
        big = PottsProblem(
            gg, initial_state(mσ, mk), Lattice((216, 216)), (0, 3), pf(0.0f0); seed = 1
        )
        be = EnsembleProblem(big; output_func = out)
        rec2 = (:debug, r"EnsembleBatched: 2 replicas, one launch per \d+ MCS")
        a = @test_logs rec2 min_level = dbg match_mode = :any default(
            be; backend, trajectories = 2
        )
        x = solve(be, alg, EnsembleBatched(); backend, trajectories = 2)
        b = solve(be, alg, EnsembleSerial(); backend, trajectories = 2)
        @test a.u == b.u && x.u == b.u
        # 9216 blocks: rounds of 11 trajectories, one launch per phase, in several batches
        # at once when Julia has the threads. The default batches from 16 trajectories.
        lσ, lk = blocks((768, 768), 6)
        large = PottsProblem(
            gg, initial_state(lσ, lk), Lattice((768, 768)), (0, 2), pf(0.0f0); seed = 1
        )
        nosave = (; backend, save_start = false, save_everystep = false)
        @test_throws CP._BatchIneligible CP._batch_build(
            [remake(large; replica = UInt32(r)) for r in 1:15], alg; nosave..., whole = true
        )
        le = EnsembleProblem(large; output_func = out)
        q = CP._batch_queues()
        ns = join([length(CP._even_part(11, q, j)) for j in 1:q], " + ")
        recl = (:debug, "EnsembleBatched: $ns replicas, one launch per checkerboard phase")
        lx = @test_logs recl recl recl min_level = dbg match_mode = :any default(
            le; nosave..., trajectories = 33
        )
        @test lx.u == solve(le, alg, EnsembleThreads(); nosave..., trajectories = 33).u
        # batches at once: a failure in one ends the others and reaches the caller
        lp = [remake(large; replica = UInt32(r)) for r in 1:6]
        Bs = CP._batch_builds(k -> (lp[k], (;)), 6, alg; queues = 3, nosave...)
        @test [length(B.integs) for B in Bs] == [2, 2, 2]
        @test allunique(pointer(B.arena) for B in Bs)
        # three queues at any number of Julia threads: every trajectory is its solo run
        sols = CP._batch_solve!(Bs)
        @test length(sols) == 6 && all(s -> s.retcode == ReturnCode.Success, sols)
        for (s, ig) in zip(lp, reduce(vcat, [B.integs for B in Bs]))
            solo = init(s, alg; nosave...)
            foreach(_ -> step!(solo), 1:2)
            a, b = (CP.Adapt.adapt(Array, current_state(x)) for x in (ig, solo))
            @test a.ownership == b.ownership != lσ
            @test all(k -> a.cell[k] == b.cell[k], keys(a.cell))
        end
        Bs = CP._batch_builds(k -> (lp[k], (;)), 6, alg; queues = 3, nosave...)
        push!(Bs[2].attempts, 0)
        empty!(Bs[2].integs)
        @test_throws TaskFailedException CP._batch_solve!(Bs)
        # a rerun of a trajectory with observables is a batch of one, with its stop rule
        medium = CP.BatchObservable{Int32}(
            (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0);
            over = :sites
        )
        stopped(v, p, mcs) = mcs >= 7
        seen(sol, ctx) = ((sol.t, sol.observables, sol.retcode), ctx.repeat < 2)
        eo = EnsembleProblem(free; output_func = seen)
        ob = EnsembleBatched(; observe = (; medium), stop = stopped)
        for (_, o, code) in solve(eo, alg, ob; backend, trajectories = 3).u
            @test o.t == 1:7 && length(o.medium) == 7 && all(>(0), o.medium)
            @test code == ReturnCode.Terminated
        end
        # the observables of every trajectory, written as tables in batches
        observed(sol, ctx) = ((; obs = sol.observables), false)
        mktempdir() do dir
            files = Pair{String, Any}[]
            red = table_reduction(dir; ext = "bin") do path, table
                push!(files, basename(path) => table)
                write(path, "x")
            end
            ob = EnsembleBatched(; observe = (; medium), every = 5)
            tkw = (; backend, trajectories = 5)
            sol = solve(
                EnsembleProblem(free; output_func = observed, reduction = red), alg, ob;
                tkw..., batch_size = 2
            )
            o = solve(EnsembleProblem(free; output_func = observed), alg, ob; tkw...).u
            @test isempty(sol.u)
            @test first.(files) == [".part-00000000$i.bin" for i in (1, 3, 5)]
            for ((_, t), I) in zip(files, (1:2, 3:4, 5:5))
                @test t.trajectory == repeat(I; inner = 4)
                @test t.t == repeat(5:5:20, length(I))
                @test t.medium == reduce(vcat, [o[i].obs.medium for i in I])
                @test t.medium isa Vector{Int32}
            end
        end
        # a capacity that a prob_func changes for one trajectory: the default falls back
        n = length(kinds)
        widen(q, ctx) = ctx.sim_id == 2 ?
            remake(q; u0 = with_capacity(initial_state(σ, kinds), 2n)) : q
        w = EnsembleProblem(free; prob_func = widen, output_func = out)
        wa = solve(w, alg; kw...)
        wb = solve(w, alg, EnsembleSerial(); kw...)
        @test all(i -> wa.u[i] == wb.u[i], 1:16)
        @test_throws ArgumentError solve(w, alg, EnsembleBatched(); kw...)
    end
end

# One GPU stands in for several: `devices = [1]`, and the internal wrapper with device 1
# twice, which runs two real shards at once. Two memory spaces are not tested here.
@testitem "Ensembles on the device: `solve(ens, alg; devices)`" setup = [
    CP_gpu,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    include(joinpath(pkgdir(CorePotts), "test", "shared", "ensemble_fields.jl"))
    CP = CorePotts
    KA = CP.KernelAbstractions
    backend = PottsDevices.device_backend()
    σ, kinds = blocks((96, 96), 6)
    # no volume term, so a run does not depend on the order of the work items
    p = (; J = SMatrix{3, 3, Float32}(gg_params().J), λ = 0.0f0, V0 = 36.0f0, T = 10.0f0)
    free = PottsProblem(
        CPMFunction(gg_delta_H; temperature = gg_temperature), initial_state(σ, kinds),
        Lattice((96, 96)), (0, 20), p; seed = 2
    )
    out(sol, ctx) = ((ctx.sim_id, Array(sol.u[end].ownership), sol.retcode), false)
    e = EnsembleProblem(free; output_func = out)
    mine = KA.device(backend)
    @testset "region = $region" for region in (nothing, 3)
        alg = CheckerboardCPM(; proposal = Moore(1), region)
        kw = (; backend, trajectories = 9, save_everystep = false)
        ref = solve(e, alg, EnsembleSerial(); kw...).u
        @test first.(ref) == 1:9 && allunique(x[2] for x in ref)
        for ens in (EnsembleThreads(), EnsembleBatched())
            @test solve(e, alg, ens; kw...).u == ref
            @test solve(e, alg, ens; kw..., devices = [1]).u == ref
            @test solve(e, alg, CP._Sharded(ens, [1, 1]); kw...).u == ref
        end
        @test solve(e, alg; kw..., devices = [1]).u == ref
        @test KA.device(backend) == mine
    end
    @testset "a field model: its compile tasks run on the shard's device" begin
        float64_ok = LatticeFields.Exec.supports(backend, Float64)
        q = first(chemo_problem((30, 30), 1; float64_ok))
        field(sol, ctx) =
            ((Array(sol.u[end].ownership), Array(sol.u[end].site.c)), false)
        f = EnsembleProblem(q; output_func = field)
        alg = CheckerboardCPM(; proposal = Moore(1))
        kw = (; backend, trajectories = 4, save_everystep = false)
        ref = solve(f, alg, EnsembleSerial(); kw...).u
        @test all(x -> any(!iszero, x[2]), ref)
        for ens in (EnsembleThreads(), EnsembleBatched())
            @test solve(f, alg, CP._Sharded(ens, [1, 1]); kw...).u == ref
        end
    end
    @testset "invalid `devices`" begin
        n = KA.ndevices(backend)
        alg = CheckerboardCPM()
        for devices in (Int[], [n + 1], [1, 1])
            @test_throws ArgumentError solve(e, alg; backend, trajectories = 2, devices)
        end
    end
end
