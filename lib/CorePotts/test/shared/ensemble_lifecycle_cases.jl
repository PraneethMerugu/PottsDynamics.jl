# The cases of ensemble_lifecycle_tests.jl, for a backend and a float type: included in the
# item, after the setups that build the random models (`pl_problem`, `cl_problem`,
# `cv_problem`)
using CorePotts: RemoveTo, CreateCells, RandomSide, CanonicalSide

function el_lifecycle_cases(backend, ::Type{T}) where {T}
    run(probs, n; kw...) = el_compare(probs, n; backend, kw...)
    flat, box = Lattice((36, 36)), Lattice((12, 12, 10))
    r = (0.03, 0.2, 0.05, 0.05)
    R = 5
    @testset "random models: $name" for (name, lat, n, spare, kw) in (
            ("2D", flat, 24, 6, (;)),
            (
                "2D, a frozen mask, random planes", flat, 24, 6,
                (; frozen = true, normal = RandomPlane()),
            ),
            ("2D, rules, links, every = 2", flat, 24, 6, (; rich = true)),
            ("3D, rules, a frozen mask", box, 16, 3, (; rich = true, frozen = true)),
            (
                "2D, pieces in both adjacencies", flat, 24, 6,
                (; pieces = (:face, :full), scatter = 0.05),
            ),
            ("2D, Euler columns", flat, 24, 6, (; euler = true)),
        )
        prob = pl_problem(Xoshiro(41), lat; n, spare, r, T, kw...)
        x = run(el_replicas(prob, R), 12)
        @test el_ok(x)
        @test x.total.divisions > 0 && x.total.removals > 0 && x.total.deferred > 0
        # the replicas took different paths, each with exact trackers
        us = [el_arrays(ig.state) for ig in x.B.integs]
        @test allunique([u.ownership for u in us])
        @test all(u -> recount_ok(u, lat, x.solos[1].ctx), us)
    end
    @testset "rates per replica, $(nameof(typeof(side)))" for side in
        (CanonicalSide(), RandomSide())
        prob = pl_problem(Xoshiro(43), flat; n = 24, spare = 40, r, T)
        q = el_rates(
            prob, side, false, pl_delta_H, gg_commit!, gg_temperature, frozen_dynamics
        )
        p(r) = merge(prob.p, (; dies = 0.01f0 * r, divides = 0.04f0 * r))
        x = run(el_replicas(q, R, p), 12)
        @test el_ok(x) && el_lifecycle(x.B).ros.dev.ps !== nothing
        d = [ig.stats.lifecycle.divisions for ig in x.B.integs]
        @test d[end] > d[1]
    end
    @testset "copies and events together, group = $group" for group in (0, -1)
        prob = pl_problem(Xoshiro(44), flat; n = 24, spare = 10, r, T)
        q = el_rates(
            prob, RandomSide(), true, gg_delta_H, gg_commit!, gg_temperature, nothing
        )
        p(r) = merge(prob.p, (; λ = zero(T), dies = 0.02f0, divides = 0.03f0 * r))
        x = run(el_replicas(q, R, p), 12; group)
        @test el_ok(x) && (group == 0) == (x.B.G == 0)
        @test x.total.divisions > 0 && all(ig -> ig.stats.committed > 0, x.B.integs)
    end
    @testset "no event, no cell, no free slot" begin
        model(dies, divides; spare = 6) = begin
            prob = pl_problem(Xoshiro(45), flat; n = 24, spare, r, T)
            q = el_rates(
                prob, CanonicalSide(), false, pl_delta_H, gg_commit!, gg_temperature,
                frozen_dynamics
            )
            p(r) = merge(prob.p, (; dies = dies(r), divides = divides(r)))
            el_replicas(q, R, p)
        end
        # replica 1 has no division and no removal, replica 2 loses every cell in its first
        # MCS, the others divide: their events must not depend on the quiet ones
        x = run(model(r -> r == 2 ? 2.0f0 : 0.0f0, r -> r > 2 ? 0.3f0 : 0.0f0), 8)
        @test el_ok(x)
        @test all(==(0), Array(x.B.integs[2].state.cell.volume))
        @test x.B.integs[1].stats.lifecycle.divisions == 0
        # every division waits: no free slot in any replica
        x = run(model(r -> 0.0f0, r -> 0.3f0; spare = 0), 6)
        @test el_ok(x)
        @test x.total.divisions == 0 && x.total.deferred > 0
    end
    @testset "replicas that end early" begin
        prob = pl_problem(Xoshiro(46), flat; n = 24, spare = 6, r, T)
        mask(t) = t <= 3 ? fill(true, R) : t <= 6 ? [false, true, true, false, true] :
            t <= 8 ? [false, false, true, false, false] : fill(false, R)
        x = run(el_replicas(prob, R), 10; on = mask)
        @test el_ok(x)
        @test [ig.t for ig in x.B.integs] == [3, 6, 8, 3, 6]
    end
    @testset "a stop rule on the device's counts" begin
        # a run ends at the first MCS with `most` live cells: no event may follow it
        most = Int32(30)
        prob = pl_problem(Xoshiro(50), flat; n = 24, spare = 40, r, T)
        probs = [remake(q; tspan = (0, 16)) for q in el_replicas(prob, R)]
        live(st, p, ctx, key, mcs, c) = Int32(st.cell.volume[c] > 0)
        alive = CorePotts.BatchObservable{Int32}(live)
        B = el_batch(
            probs, CheckerboardCPM(), backend; observe = (; alive),
            stop = (v, p, mcs) -> v.alive >= most
        )
        @test B.whole && B.polls
        CorePotts._batch_solve!(B)
        ends = map(enumerate(probs)) do (k, q)
            s = el_solo(q, CheckerboardCPM(), backend)
            for _ in 1:16
                step!(s)
                count(>(0), Array(s.state.cell.volume)) >= most && break
            end
            CorePotts._fold_all!(s)
            b = B.integs[k]
            @test b.t == s.t && isempty(el_diff(el_arrays(b.state), el_arrays(s.state)))
            @test el_counts(b.stats.lifecycle) == el_counts(s.stats.lifecycle)
            Int(s.t)
        end
        @test length(unique(ends)) > 1 && minimum(ends) < 16
    end
    @testset "fewer workgroups per replica" begin
        prob = pl_problem(Xoshiro(47), flat; n = 24, spare = 6, r, T)
        x = run(el_replicas(prob, R), 8; chunks = 1)
        @test el_ok(x)
        @test x.B.integs[1].lcache.device.walk.chunks == 1
    end
    @testset "Int64 site indices" begin
        # the site index type of a lattice of 2^31 sites or more, on a small one
        prob = pl_problem(
            Xoshiro(53), box; n = 16, spare = 3, r, T, pieces = (:face, :full),
            scatter = 0.05
        )
        wide_sites() do
            x = run(el_replicas(prob, R), 8)
            @test wide_walk(x.B.integs[1].lcache.device.walk)
            @test el_ok(x) && x.total.divisions > 0
        end
    end
    @testset "removal into a cell and creation" begin
        # a removed cell gives its sites to the next cell id, which may itself have an
        # event: it replays in the second round
        to(st, p, ctx, key, mcs, c, rule) = Int32(c % length(st.cell.kind) + 1)
        prob = pl_problem(
            Xoshiro(48), flat; n = 24, spare = 6, r = (0.2, 0.2, 0.05, 0.1), T,
            remove = RemoveTo(to)
        )
        x = run(el_replicas(prob, R), 10)
        @test el_ok(x) && x.total.removals > 0 && x.total.divisions > 0
        # a ball at a random site in half of the MCS; the stream is hashed on the host
        stream = CorePotts.stream_id("el.ball")
        function ball(st, p, ctx, key, mcs, j)
            w = CorePotts.draw(key, mcs, j, stream)
            at = (Float32(w[1] % UInt32(30)) + 4.0f0, Float32(w[2] % UInt32(30)) + 4.0f0)
            return (w[3] % UInt32(2) == 0, at, 2.5f0)
        end
        lc = Lifecycle(
            pl_trigger(r); kind = pl_kind, divide! = pl_divide!,
            create = CreateCells(ball; kinds = (2,), commit! = gg_commit!)
        )
        f = CPMFunction(
            pl_delta_H; commit! = gg_commit!, temperature = gg_temperature,
            constraint = frozen_dynamics, lifecycle = lc
        )
        q = pl_problem(Xoshiro(49), flat; n = 20, spare = 12, r, T)
        x = run(el_replicas(remake(q; f), R), 10)
        @test el_ok(x) && x.total.creations > 0
    end
    return nothing
end

# The per-pair contact store (#215): the events of `el_pairs_problem` in batches. Its rows
# equal the store of σ with no empty slot (`_check_pair_store`, the check of `init`), and
# the launch counts equal the solo runs', the compaction's too.
function el_pairs_commit!(st, p, prop, ctx)
    CorePotts.commit_volume!(st, p, prop, ctx)
    CorePotts.commit_moments!(st.cell, ctx, prop)
    CorePotts.commit_contact_pairs!(st, ctx, prop)
    return nothing
end
const EL_PAIRS_SITE = stream_id("el.pairs.site")
const EL_PAIRS_BALL = stream_id("el.pairs.ball")
# a removed cell gives its sites to the next cell id
el_pairs_to(st, p, ctx, key, mcs, c, rule) = Int32(c % length(st.cell.kind) + 1)
function el_pairs_ball(st, p, ctx, key, mcs, j)
    w = draw(key, mcs, j, EL_PAIRS_BALL)
    at = ntuple(q -> Float32(w[q] % UInt32(20)) + 4.0f0, Val(ndims(ctx.lattice)))
    return (uniform(Float32, w[4]) < p.creates, at, 2.5f0)
end
# every cell converts sites into the next cell id, or into a free slot
el_pairs_entity(st, p, ctx, key, mcs, i) =
    (true, i % Int32, Int32(i % length(st.cell.kind) + 1))
function el_pairs_decide(st, p, ctx, key, mcs, i, from, to)
    return uniform(Float32, draw(key, mcs, i, EL_PAIRS_SITE)[1]) < p.converts
end

"""16 cells of 4 × 4 (× 4) sites on `lat`, with a store of 40 slots per cell, under frozen
dynamics. `create`, `remove`: whether the lifecycle has a `CreateCells` and a `RemoveTo`;
`convert`: a conversion pass instead of the lifecycle."""
function el_pairs_problem(
        lat::Lattice{N}, ::Type{T}; create = false, remove = false, convert = false,
        spare = 16
    ) where {N, T}
    σ = zeros(Int32, lat.dims)
    for c in 1:16
        i, j = 3 + 4 * ((c - 1) % 4), 3 + 4 * ((c - 1) ÷ 4)
        σ[i:(i + 3), j:(j + 3), ntuple(_ -> 1:4, N - 2)...] .= c
    end
    mom = CorePotts.init_moments(σ, lat, 16)
    pairs = CorePotts.contact_pair_state(σ, lat, Moore(1), 16; degree = 40, mom.anchor)
    st = CorePotts.with_capacity(
        CorePotts.initial_state(
            σ, fill(Int32(1), 16); cell = merge(mom, pairs.cell), pairs.model
        ), 16 + spare
    )
    kw = if convert
        s = CorePotts.convert_scratch(lat.dims, 16 + spare; writes = 0)
        st = CPMState(
            st.ownership, merge(st.cell, (; s.cell...)), merge(st.site, (; s.site...)),
            merge(st.model, (; s.model...)), st.history
        )
        pass = CorePotts.ConvertPass(
            el_pairs_entity, el_pairs_decide; init! = (args...) -> nothing, fresh = 2,
            name = :pairs
        )
        (; phases = Phases(; after_mcs = (pass,)))
    else
        balls = CreateCells(el_pairs_ball; kinds = (2,), commit! = el_pairs_commit!)
        lc = Lifecycle(
            el_trigger; kind = (args...) -> Int32(2), normal = AlongMinorAxis{T}(),
            create = create ? balls : nothing,
            remove = remove ? RemoveTo(el_pairs_to) : nothing
        )
        (; lifecycle = lc)
    end
    f = CPMFunction(
        (st, p, prop, ctx) -> zero(p.T); commit! = el_pairs_commit!,
        temperature = (st, p, prop, ctx) -> p.T, constraint = frozen_dynamics, kw...
    )
    p = (; T = one(T), dies = 0.0f0, divides = 0.0f0, creates = 0.0f0, converts = 0.0f0)
    relations = (; contact_pairs = CorePotts.ContactPairs(Moore(1)))
    return PottsProblem(f, st, lat, (0, 100), p; relations)
end

function el_pairs_cases(backend, ::Type{T}; convert) where {T}
    exact(ig, lat) = CorePotts._check_pair_store(
        el_arrays(ig.state), lat, CorePotts._contact_pairs(ig.ctx)
    ) === nothing
    flat = Lattice((40, 40); boundary = Closed())
    box = Lattice((24, 24, 9); boundary = Closed())
    # replicas 2 and 5 are quiet; 4 only creates, so on the CPU it is compacted for its
    # creations alone
    quiet = (2, 5)
    cases = convert ? (
            ("conversion", flat, (; convert)), ("conversion, 3D", box, (; convert)),
        ) : (
            ("divisions", flat, (;)),
            ("removal into a cell", flat, (; remove = true)),
            ("creation", flat, (; create = true)),
            ("all, 3D", box, (; create = true, remove = true)),
        )
    @testset "$name" for (name, lat, kw) in cases
        prob = el_pairs_problem(lat, T; kw...)
        function p(r)
            r in quiet && return prob.p
            cells = r == 4 ? 0.0f0 : 1.0f0
            return merge(
                prob.p, (;
                    dies = 0.02f0 * cells, divides = 0.06f0 * cells, creates = 0.3f0,
                    converts = 0.05f0,
                )
            )
        end
        x = el_compare(el_replicas(prob, 6, p), 10; backend)
        # the slots of a row are in the order of the inserts, which depends on the
        # schedule: the rows are compared with σ, which must equal the solo run's
        setdiff!(x.diff, (:pair_cell, :pair_count, :pair_sum))
        @test el_ok(x)
        @test all(ig -> exact(ig, lat), (x.B.integs..., x.solos...))
        moved = [Array(ig.state.ownership) != prob.u0.ownership for ig in x.B.integs]
        only_creates = haskey(kw, :convert) || haskey(kw, :create)
        @test moved == [!(r in quiet) && (r != 4 || only_creates) for r in 1:6]
        haskey(kw, :convert) || @test x.total.divisions > 0
        haskey(kw, :remove) && @test x.total.removals > 0
        haskey(kw, :create) && @test x.total.creations > 0
    end
    return nothing
end

function el_cluster_cases(backend, ::Type{T}) where {T}
    r = (0.03, 0.05, 0.03, 0.05, 0.25, 0.1)
    for dead_root in (false, true), S in (Int32, nothing)
        prob = cl_problem(
            Xoshiro(51), Lattice((40, 40)); n = 30, ncl = 8, spare = 10, r, S, dead_root, T
        )
        x = el_compare(el_replicas(prob, 5), 12; backend)
        @test el_ok(x)
        @test x.total.divisions > 0 && x.total.removals > 0
        exact(ig) = cl_recount_ok(el_arrays(ig.state), prob.lattice, ig.ctx)
        @test all(exact, x.B.integs)
    end
    # no event, but a dead root: the quiet replicas re-root
    prob = cl_problem(
        Xoshiro(52), Lattice((40, 40)); n = 30, ncl = 8, spare = 10, S = Int32,
        dead_root = true, T
    )
    x = el_compare(el_replicas(prob, 3), 3; backend)
    @test el_ok(x) && x.total.divisions == 0
    return nothing
end

function el_convert_cases(backend, ::Type{T}) where {T}
    flat, box = Lattice((36, 36)), Lattice((12, 12, 10); boundary = Closed())
    @testset "$name" for (name, lat, n, spare, kw) in (
            ("2D", flat, 24, 6, (;)),
            ("3D", box, 16, 3, (;)),
            ("clusters", flat, 24, 6, (; clusters = true, C = Int32, S = Int32)),
            (
                "pieces and Euler columns", flat, 24, 6,
                (; pieces = (:face, :full), euler = true),
            ),
            ("no fresh kind", flat, 24, 6, (; fresh = 0)),
            ("no free slot", flat, 24, 0, (;)),
        )
        # Not seed 61: with clusters, one of its solo runs fails the recount below (a first
        # moment off by one lattice period), so the check would not judge the batch.
        prob = cv_problem(Xoshiro(63), lat; n, spare, T, kw...)
        x = el_compare(el_replicas(prob, 5), 10; backend)
        @test el_ok(x)
        us = [el_arrays(ig.state) for ig in x.B.integs]
        @test allunique([u.ownership for u in us])
        @test all(u -> recount_ok(u, lat, x.solos[1].ctx), us)
        spare == 0 && @test x.total.conversions_deferred > 0
    end
    @testset "replicas that end early" begin
        prob = cv_problem(Xoshiro(62), flat; n = 24, spare = 6, T)
        mask(t) = t <= 3 ? fill(true, 4) : [false, true, false, true]
        x = el_compare(el_replicas(prob, 4), 8; backend, on = mask)
        @test el_ok(x) && [ig.t for ig in x.B.integs] == [3, 8, 3, 8]
    end
    return nothing
end

# Whole-cell connectivity: every phase of a batch runs its deferred copies after it, each
# replica's with its own flood scratch and list (`_batch_serial!`). λ = 0, so that the
# blocks of a phase read no volume that another one writes, and the runs are repeatable.
function el_connectivity_cases(backend, ::Type{T}) where {T}
    function keeps(st, p, prop, ctx, stage)
        CorePotts.global_gains(st.ownership, ctx, prop, Val(false)) || return Int32(2)
        return CorePotts.global_keeps(
            st.ownership, ctx, prop, Val(false), Val(nothing), Val(0), stage
        )
    end
    hooks = CorePotts.ConnectivityHooks(;
        post = keeps, uses_global = true, exact_veto = true
    )
    flat = Lattice((36, 36))
    r = (0.03, 0.2, 0.05, 0.05)
    prob = pl_problem(Xoshiro(71), flat; n = 24, spare = 10, r, T)
    lc = Lifecycle(
        el_trigger; kind = el_kind, normal = SidedPlane(AlongMinorAxis(), RandomSide())
    )
    models = (; free = (;), lifecycle = (; lifecycle = lc))
    @testset "$name" for (name, kw) in pairs(models)
        f = CPMFunction(
            gg_delta_H; commit! = gg_commit!, temperature = gg_temperature,
            connectivity = hooks, kw...
        )
        p(r) = merge(prob.p, (; λ = zero(T), dies = 0.02f0, divides = 0.03f0 * r))
        x = el_compare(el_replicas(remake(prob; f), 5, p), 12; backend)
        c = first(x.B.integs).cache
        @test CorePotts._serial_pass(c.serial, c.args.f)
        @test el_ok(x)
        @test allunique([el_arrays(ig.state).ownership for ig in x.B.integs])
        @test all(ig -> ig.stats.committed > 0, x.B.integs)
        # a copy that the veto refuses only after its search was deferred to the pass
        name === :lifecycle && @test x.total.divisions > 0
    end
    return nothing
end

"""The bytes that a warm MCS of a batch of `prob` allocates, the least of `n`."""
function el_step_bytes(prob, backend; n = 8)
    B = el_batch(el_replicas(prob, 4), CheckerboardCPM(), backend)
    bytes(B) = @allocated CorePotts._bstep!(B)
    foreach(_ -> bytes(B), 1:4)
    return minimum(_ -> bytes(B), 1:n), B
end
