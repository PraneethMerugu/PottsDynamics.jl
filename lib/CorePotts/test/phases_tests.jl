# Synchronous phases, state validation, history and accepted-copy affects.

# Jacobi step of u on the periodic lattice into u_next (bulk-synchronous: reads only u).

@testsetup module CP_phases
using Test, CorePotts, StaticArrays, Statistics, Random
using CorePotts: contact_delta, volume_delta, history_buffer, history_slot, commit_volume!,
    clear_on_copy!
using SciMLBase: SciMLBase, ReturnCode, remake
using CorePotts: RNGKey, draw, uniform, bounded, stream_id, cell_entity, coordinates,
    linear_index, shift
include("shared/gg_model.jl")
include("shared/phases.jl")
include("shared/export_all.jl")
end

@testitem "phases" setup = [CP_phases] tags = [:corepotts, :phases] begin
    @testset "phases" begin
        σ, kinds = blocks((24, 24), 4)
        lat = Lattice((24, 24))

        @testset "state validation" begin
            @test_throws ArgumentError initial_state(σ, kinds; site = (; u = zeros(3, 3)))
            @test_throws ArgumentError initial_state(σ, kinds; cell = (; a = zeros(2)))
            @test_throws ArgumentError initial_state(σ, kinds; model = (; m = 1.0))
            # kernels take isbits values only: a BigFloat column is refused by name
            err = @test_throws ArgumentError initial_state(
                σ, kinds; cell = (; w = zeros(BigFloat, length(kinds)))
            )
            @test occursin("`w`", sprint(showerror, err.value))
            @test initial_state(σ, kinds; cell = (; M = zeros(2, length(kinds)))) isa
                CPMState
        end

        @testset "bulk-synchronous site update matches host \
            ($(nameof(typeof(alg))))" for alg in (
                SequentialCPM(), CheckerboardCPM(),
            )
            u0 = [sin(2π * i / 24) + cos(2π * j / 12) for i in 1:24, j in 1:24]
            st = initial_state(σ, kinds; site = (; u = copy(u0), u_next = zero(u0)))
            ph = Phases(
                after_mcs = (
                    SitePhase(jacobi!), CopyPhase((:site, :u) => (:site, :u_next)),
                )
            )
            f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases = ph)
            p = merge(gg_params(), (; D = 0.05))
            sol = solve(PottsProblem(f, st, lat, (0, 6), p), alg)
            ref = u0
            for _ in 1:6
                ref = host_jacobi(ref, lat, relation(Moore(1), lat), 0.05)
            end
            # same arithmetic order: exact
            @test sol.u[end].site.u == ref
            @test sol.stats.launches >= 12
        end

        @testset "randomness in phases is address-keyed" begin
            const_stream = CorePotts.stream_id("test.noise")
            function noise!(st, p, ctx, key, mcs, i)
                @inbounds st.site.u[i] = CorePotts.uniform(
                    Float64, CorePotts.draw(key, mcs, i, const_stream)[1]
                )
                return nothing
            end
            st = initial_state(σ, kinds; site = (; u = zeros(24, 24)))
            f = CPMFunction(
                gg_delta_H; temperature = gg_temperature,
                phases = Phases(after_mcs = (SitePhase(noise!),))
            )
            prob = PottsProblem(f, st, lat, (0, 3), gg_params(); seed = 11)
            u = solve(prob, CheckerboardCPM()).u[end].site.u
            key = CorePotts.RNGKey(11)
            @test vec(u) ==
                [
                CorePotts.uniform(Float64, CorePotts.draw(key, 2, i, const_stream)[1])
                    for i in 1:nsites(lat)
            ]
        end

        @testset "cell phase drives growth" begin
            function grow!(st, p, ctx, key, mcs, c)
                @inbounds st.cell.target[c] += p.rate
                return nothing
            end
            function dH(st, p, prop, ctx)
                J(a, b) = @inbounds p.J[kindidx(st, a), kindidx(st, b)]
                E(v, c) = p.λ * (v - @inbounds(st.cell.target[c]))^2
                return contact_delta(st.ownership, ctx, prop, J) +
                    volume_delta(st.cell.volume, prop, E)
            end
            st = initial_state(σ, kinds; cell = (; target = fill(16.0, length(kinds))))
            f = CPMFunction(
                dH; temperature = gg_temperature,
                phases = Phases(before_mcs = (CellPhase(grow!),))
            )
            u = solve(
                PottsProblem(f, st, lat, (0, 20), merge(gg_params(), (; rate = 0.5))),
                CheckerboardCPM()
            ).u[end]
            @test all(u.cell.target .== 26.0)
            @test sum(u.cell.volume) / length(kinds) > 20
        end

        @testset "history ring buffer" begin
            stamp!(st, p, ctx, key, mcs, i) = (@inbounds st.site.u[i] = mcs; nothing)
            u0 = zeros(24, 24)
            st = initial_state(
                σ, kinds; site = (; u = u0), history = (;
                    u = history_buffer(u0, 3),
                )
            )
            f = CPMFunction(
                gg_delta_H; temperature = gg_temperature,
                phases = Phases(
                    after_mcs = (SitePhase(stamp!), HistoryPush(:u => (:site, :u)))
                )
            )
            h = solve(
                PottsProblem(f, st, lat, (0, 7), gg_params()),
                SequentialCPM()
            ).u[end].history.u
            last_mcs = 6                                        # MCS 0…6 ran
            for lag in 0:2
                @test all(h[:, :, history_slot(3, last_mcs, lag)] .== last_mcs - lag)
            end
        end

        @testset "history ring of a cell quantity with birth stamps" begin
            # two entries per cell slot (the cell is the last axis); the stamp of cell 2
            # differs from its generation, as for a cell made since the last push
            nc = length(kinds)
            M0 = zeros(2, nc)
            set!(st, p, ctx, key, mcs, c) = (st.cell.M[:, c] .= (mcs + c, -c); nothing)
            stamp = Int32[(c == 2 ? 0 : 1) for c in 1:nc]
            st = initial_state(
                σ, kinds; cell = (; M = M0),
                history = (; Mh = history_buffer(M0, 3), born = stamp)
            )
            f = CPMFunction(
                gg_delta_H; temperature = gg_temperature,
                phases = Phases(
                    after_mcs = (CellPhase(set!),),
                    end_mcs = (HistoryPush(:Mh => (:cell, :M); births = :born),)
                )
            )
            u = solve(PottsProblem(f, st, lat, (0, 1), gg_params()), SequentialCPM()).u[end]
            h, now = u.history.Mh, u.cell.M
            @test now[:, 2] == [2, -2] && now[:, 3] == [3, -3]
            # the new cell fills its whole ring; the others write the slot of MCS 0 only
            @test all(h[:, 2, s] == now[:, 2] for s in 1:3)
            s0 = history_slot(3, 0, 0)
            @test h[:, 3, s0] == now[:, 3] &&
                all(h[:, 3, s] == [0, 0] for s in 1:3 if s != s0)
            @test u.history.born == u.cell.generation
        end

        @testset "HistoryFill: the ring of each new cell" begin
            # two entries per cell slot; the fill stamp of cell 2 differs from its
            # generation, as for a cell made since the last fill. No push runs, so the ring
            # shows the fill alone: cell 2's whole ring, no slot of the others
            nc = length(kinds)
            M0 = zeros(2, nc)
            set!(st, p, ctx, key, mcs, c) = (st.cell.M[:, c] .= (mcs + c, -c); nothing)
            gen = initial_state(σ, kinds).cell.generation
            filled = Int32.(gen)
            filled[2] -= 1
            ring0 = fill!(history_buffer(M0, 3), -7)
            st = initial_state(
                σ, kinds; cell = (; M = M0), history = (; Mh = ring0, filled)
            )
            f = CPMFunction(
                gg_delta_H; temperature = gg_temperature,
                phases = Phases(
                    after_mcs = (
                        CellPhase(set!),
                        CorePotts.HistoryFill(:Mh => (:cell, :M); filled = :filled),
                    )
                )
            )
            u = solve(PottsProblem(f, st, lat, (0, 1), gg_params()), SequentialCPM()).u[end]
            h = u.history.Mh
            @test u.cell.M[:, 2] == [2, -2]
            @test all(h[:, 2, s] == [2, -2] for s in 1:3)
            @test all(h[:, [1; 3:nc], :] .== -7)
            # the stamp copies the generations
            @test u.history.filled == u.cell.generation
            # a later fill: cell 2 is no longer new and keeps its ring; slot 3 now holds a
            # new cell (its generation changed), which fills its whole ring
            v = deepcopy(u)
            v.cell.generation[3] += 1
            w = solve(PottsProblem(f, v, lat, (1, 2), gg_params()), SequentialCPM()).u[end]
            @test w.cell.M[:, 2] == [3, -2] && w.cell.M[:, 3] == [4, -3]
            @test all(w.history.Mh[:, 2, s] == [2, -2] for s in 1:3)
            @test all(w.history.Mh[:, 3, s] == [4, -3] for s in 1:3)
            @test all(w.history.Mh[:, [1; 4:nc], :] .== -7)
            @test w.history.filled == w.cell.generation
        end

        @testset "accepted-copy affect: clear on ownership change" begin
            age!(st, p, ctx, key, mcs, i) = (@inbounds st.site.age[i] += 1; nothing)
            function commit!(st, p, prop, ctx)
                commit_volume!(st, p, prop, ctx)
                clear_on_copy!(st.site.age, prop, 0)
                @inbounds(st.site.copies[prop.target] += 1)
                return nothing
            end
            st = initial_state(
                σ, kinds; site = (;
                    age = zeros(Int32, 24, 24), copies = zeros(Int32, 24, 24),
                )
            )
            f = CPMFunction(
                gg_delta_H; commit!, temperature = gg_temperature,
                phases = Phases(after_mcs = (SitePhase(age!),))
            )
            sol = solve(
                PottsProblem(f, st, lat, (0, 8), gg_params()), SequentialCPM();
                saveat = 0:8
            )
            u = sol.u[end]
            a, n = u.site.age, u.site.copies
            @test any(n .> 0) && any(n .== 0)
            # never copied: aged every MCS
            @test all(a[n .== 0] .== 8)
            # cleared in a sweep, aged after it
            @test all(1 .<= a[n .> 0] .<= 8)
            changed_last = sol.u[end - 1].ownership .!= u.ownership
            @test any(changed_last) && all(a[changed_last] .== 1)
        end
    end
end

# D-145: the MCS order is one static tuple with the sweep and the lifecycle as
# entries; a field step may carry a masked clamp.
@testitem "MCS order and field clamps" setup = [CP_phases] tags = [
    :corepotts,
    :phases,
] begin
    @testset "MCS order and field clamps" begin
        σ, kinds = blocks((24, 24), 4)
        lat = Lattice((24, 24))
        @test Phases().mcs == ((), SweepPhase(), (), LifecyclePhase(), ())
        ph = Phases(after_mcs = (CopyPhase((:site, :u) => (:site, :v)),))
        @test ph.mcs == ((), SweepPhase(), ph.after_mcs, LifecyclePhase(), ())
        @test Phases((), ph.after_mcs, (), ()).mcs == ph.mcs
        # no sweep
        @test_throws ArgumentError Phases(; mcs = ((), LifecyclePhase()))
        @test_throws ArgumentError Phases(;
            mcs = (SweepPhase(), SweepPhase(), LifecyclePhase())
        )
        # at most 31 entries: `_run_mcs!` folds the order with `Base.afoldl`, unrolled only
        # that far
        @test Phases(;
            mcs = (SweepPhase(), LifecyclePhase(), ntuple(_ -> (), 29)...)
        ).mcs isa
            NTuple{31, Any}
        @test_throws ArgumentError Phases(;
            mcs = (SweepPhase(), LifecyclePhase(), ntuple(_ -> (), 30)...)
        )
        @test_throws ArgumentError Phases(;
            mcs = (SweepPhase(), LifecyclePhase(), CopyPhase((:site, :u) => (:site, :v)))
        )

        # the same phase after the sweep (default) or before it (an explicit order)
        age!(st, p, ctx, key, mcs, i) = (@inbounds st.site.age[i] += 1; nothing)
        function commit!(st, p, prop, ctx)
            commit_volume!(st, p, prop, ctx)
            clear_on_copy!(st.site.age, prop, 0)
            return nothing
        end
        aged = (SitePhase(age!),)
        for (phases, fresh) in (
                (Phases(after_mcs = aged), 1),
                (
                    Phases(;
                        before_mcs = aged, mcs = (
                            aged, SweepPhase(), (), LifecyclePhase(), (),
                        )
                    ),
                    0,
                ),
            )
            st = initial_state(σ, kinds; site = (; age = zeros(Int32, 24, 24)))
            f = CPMFunction(gg_delta_H; commit!, temperature = gg_temperature, phases)
            sol = solve(
                PottsProblem(f, st, lat, (0, 8), gg_params()), SequentialCPM();
                saveat = 0:8
            )
            changed = sol.u[end - 1].ownership .!= sol.u[end].ownership
            @test any(changed) && all(sol.u[end].site.age[changed] .== fresh)
        end
    end
end

# On Julia 1.13.4, a walk over the phases of a mixed order written as nested loops over the
# tuples reached an `unreachable` (SIGILL). A regression kills the worker of this item.
@testitem "mixed Repeat orders: setup, solve and a warm step" setup = [CP_phases] tags = [
    :corepotts,
    :phases,
] begin
    include(joinpath(@__DIR__, "shared", "ensemble_fields.jl"))
    include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "call_allocs.jl"))
    using AllocCheck: check_allocs
    CP, KA = CorePotts, CorePotts.KernelAbstractions
    S, L = SweepPhase(), LifecyclePhase()
    # a stand-in for a device that takes at most `n` work items per launch
    struct LimitedBackend <: KA.GPU
        n::Int
    end
    CP.Exec.launch_limit(b::LimitedBackend) = b.n
    CP.Exec.backend_name(::LimitedBackend) = "limited"
    grow!(st, p, ctx, key, mcs, c) = (@inbounds st.cell.g[c] += 1; nothing)
    # bounds: a cell phase runs over 1:ncells
    mix!(st, p, ctx, key, mcs, c) =
        (@inbounds st.cell.h[c] = 2 * st.cell.h[c] + st.cell.g[c]; nothing)
    grow, mix = (CellPhase(grow!),), (CellPhase(mix!),)
    model, field = chemo_problem((30, 30), 1; passes = 2)
    # `(fill, field)`: a site phase and a field phase of two passes per MCS
    fields = model.f.phases.mcs[1].entries[2]
    ncell = length(model.u0.cell.volume)
    function problem(mcs, at_init = ())
        f = CPMFunction(
            chemo_delta_H; temperature = gg_temperature, phases = Phases(; mcs, at_init)
        )
        st = initial_state(
            copy(model.u0.ownership), copy(model.u0.cell.kind);
            site = map(copy, model.u0.site),
            cell = (; g = zeros(Float32, ncell), h = zeros(Float32, ncell))
        )
        return PottsProblem(f, st, model.lattice, (0, 6), model.p; seed = 11)
    end
    # the values of `g` and `h` after `n` MCS: the order replayed for one cell
    function replay(mcs, at_init, n)
        g, h = 0.0f0, 0.0f0
        run(e) = nothing
        function run(e::Tuple)
            for ph in Any[e...]
                ph === grow[1] && (g += 1)
                ph === mix[1] && (h = 2h + g)
            end
            return nothing
        end
        run(r::CP.Repeat) = foreach(_ -> foreach(run, Any[r.entries...]), 1:r.n)
        run(at_init)
        foreach(_ -> foreach(run, Any[mcs...]), 1:n)
        return g, h
    end
    R(entries...) = CP.Repeat(2, entries)
    orders = (
        # the reported order, then the ones that crashed the other walks
        ((R(grow, S), mix, L), ()), ((R((fields[1], mix[1]), S), L), ()),
        ((R(grow, S, fields), mix, L), ()), ((R(grow, S, fields), mix, L), grow),
        ((grow, R(mix, S, fields), L), ()), ((R(S, fields, mix), L, grow), mix),
    )
    # the same sweeps and field steps without the cell phases, which no copy reads
    plain = solve(problem((R(S), L)), SequentialCPM()).u[end]
    stepped = solve(problem((R(S, fields), L)), SequentialCPM()).u[end]
    @test stepped.ownership != model.u0.ownership && any(!iszero, stepped.site.c)
    @testset "order $i" for (i, (mcs, at_init)) in enumerate(orders)
        prob = problem(mcs, at_init)
        phases = prob.f.phases
        has_field = any(e -> e isa CP.Repeat && fields in e.entries, mcs)
        @test CP._field_phases(phases) == (has_field ? [field] : [])
        @test CP._bound_phases(phases) == CP._field_phases(phases)
        sol = solve(prob, SequentialCPM())
        @test SciMLBase.successful_retcode(sol)
        u, ref = sol.u[end], has_field ? stepped : plain
        @test u.ownership == ref.ownership && bits(u.site.c) == bits(ref.site.c)
        g, h = replay(mcs, at_init, 6)
        live = u.cell.volume .> 0
        @test any(live) && all(u.cell.g[live] .== g) && all(u.cell.h[live] .== h)
        # the walk runs at `init` only: a warm step allocates nothing
        for alg in (SequentialCPM(), CheckerboardCPM())
            integ = init(prob, alg; save_start = false, save_everystep = false)
            step!(integ)
            @test minimum(_ -> (step!(integ); call_allocated(step!, integ)), 1:3) == 0
        end
    end
    @testset "the walk" begin
        order = (R(grow, S, fields), mix, L)
        @test CP._order_phases(order) == Any[grow..., fields..., mix...]
        @test CP._all_phases(Phases(; mcs = order, at_init = grow)) ==
            Any[grow..., fields..., mix..., grow...]
        @test isempty(CP._all_phases(CP.NO_PHASES))
        # a `Repeat` holds no `Repeat`
        @test_throws ArgumentError R(R(S), grow)
    end
    @testset "a backend with a launch limit" begin
        for (mcs, at_init) in orders
            f = problem(mcs, at_init).f
            sites = any(ph -> ph isa SitePhase, CP._all_phases(f.phases))
            check(b) = CP._check_site_launches(b, f, model.u0, nothing)
            @test check(LimitedBackend(900)) === nothing
            sites ? (@test_throws ArgumentError check(LimitedBackend(899))) :
                (@test check(LimitedBackend(899)) === nothing)
        end
    end
    @testset "no allocation of ours in the MCS loop" begin
        # (without the field phase: it has cold branches, for new parameters or arrays, that
        # the static check counts; the steps above measure its warm path)
        src = joinpath("CorePotts", "src")
        ours(a) = any(sf -> occursin(src, string(sf.file)), first(a.backtrace, 1))
        integ = init(problem(orders[1]...), SequentialCPM(); save_everystep = false)
        types = (typeof(integ), typeof(integ.f.phases.mcs))
        @test isempty(filter(ours, check_allocs(CP._run_mcs!, types)))
        # negative control: the walk of `init` allocates its vector
        control = check_allocs(CP._all_phases, (typeof(integ.f.phases),))
        @test !isempty(filter(ours, control))
    end
end

# D-085: the counted transfer helpers. On host arrays they copy as before and count
# nothing; the counters add under `merge` and survive `_restore_stats!` (checkpoints).
@testitem "transfer counters: host arrays count nothing; merge and restore" setup = [
    CP_phases,
] tags = [
    :corepotts, :phases,
] begin
    @testset "transfer counters: host arrays count nothing; merge and restore" begin
        s = CorePotts.PottsStats()
        h = Int32[1, 2, 3]
        g = CorePotts.to_host(s, h)
        @test g == h && g !== h                                   # a copy, as `Array(a)`
        @test CorePotts.counted_copy!(s, zeros(Int32, 3), h) == h
        @test CorePotts._readback(s, h) == 1
        st = initial_state(Int32[1 0; 0 2], Int32[1, 1])
        snap = CorePotts.snapshot(s, CorePotts.CPU(), st)
        # independent (deepcopy)
        @test snap.ownership == st.ownership && snap.ownership !== st.ownership
        # host leaves kept, as `adapt(Array, …)`
        @test CorePotts.adapt_host(s, (; a = h)).a === h
        CorePotts.sync!(s, CorePotts.CPU())
        @test (s.syncs, s.transfers, s.transfer_bytes) == (0, 0, 0)
        # the one counter (what a device copy calls)
        CorePotts._count_transfer!(s, 1, 2, 12)
        @test (s.syncs, s.transfers, s.transfer_bytes) == (1, 2, 12)
        # outside an integrator: no-op
        CorePotts._count_transfer!(nothing, 1, 1, 4)
        m = merge(s, CorePotts.PottsStats(; syncs = 2, transfers = 3, transfer_bytes = 5))
        @test (m.syncs, m.transfers, m.transfer_bytes) == (3, 5, 17)
        r = CorePotts._restore_stats!(CorePotts.PottsStats(), m)
        @test (r.syncs, r.transfers, r.transfer_bytes) == (3, 5, 17)
    end
end
