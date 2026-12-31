# States with 32 or more copied cell columns (`kind` and 31 or more variables): the
# lifecycle copies every column of a parent to its daughter in the site walk's fold
# (`_lc_fold!`), and clears the links of a cell in every relationship's column. Base's
# `map` over a tuple of 32 or more entries builds a `Vector{Any}`, which is not device
# code, so models of that size did not compile. The random models of the pipelines' tests
# get extra columns of several element types and shapes, or extra relationships, and are
# compared with the serial reference after every MCS.

@testsetup module CP_many_columns
using CorePotts, SciMLBase, Random
"""The extra column `j` for `cap` cells: a value of its own for every column and cell
(`Bool`: a pattern), in a type and shape that `j` chooses."""
function mc_column(j, cap, ::Type{T}) where {T}
    q = mod(j, 6)
    q == 0 && return Bool[isodd(count_ones(j * c)) for c in 1:cap]
    q == 1 && return Int32[1000j + c for c in 1:cap]
    q == 2 && return T[1000j + c + 10e for e in 1:2, c in 1:cap]
    q == 3 && return T[1000j + c + 10e + 100f for e in 1:2, f in 1:3, c in 1:cap]
    q == 4 && return Int8[mod(7j + c, 100) for c in 1:cap]
    return T[1000j + c for c in 1:cap]
end
"""`prob` with `n` extra cell columns `x1`, `x2`, …"""
function mc_widen(prob, n; T = Float64)
    st = prob.u0
    cap = length(st.cell.kind)
    extra = NamedTuple(Symbol(:x, j) => mc_column(j, cap, T) for j in 1:n)
    return remake(prob; u0 = mc_state(st, extra))
end
"""The columns the lifecycle copies in the state `u`."""
mc_copied(u) = count(CorePotts._lc_copied, keys(u.cell))
"""The adjacency columns of `n` relationships over `m` cell slots, with the links `first`
(pairs of slots) and random ones."""
function mc_links(rng, n, m; first = ())
    cell = (;)
    for j in 1:n
        links = CorePotts.empty_links(3, m)
        foreach(((a, b),) -> CorePotts.add_link!(links, a, b), first)
        for _ in 1:m
            CorePotts.add_link!(links, rand(rng, 1:m), rand(rng, 1:m))
        end
        name = CorePotts.adjacency_name(Symbol(:r, j))
        cell = merge(cell, NamedTuple{(name,)}((links.links,)))
    end
    return cell
end
"""The state `st` with the cell columns `cell` added."""
function mc_state(st, cell)
    return CPMState(
        st.ownership, merge(st.cell, cell); st.site, st.model, st.history
    )
end
export mc_widen, mc_copied, mc_links, mc_state
end

@testitem "many cell columns: the lifecycle equals the serial reference" setup = [
    CP_lifecycle_pipeline, CP_many_columns,
] tags = [:corepotts, :lifecycle] begin
    lat = Lattice((36, 36))
    r = (0.03, 0.2, 0.05, 0.05)
    # 26 and 27 extra columns are 31 and 32 copied columns: both sides of `map`'s limit
    @testset "$n extra columns, $(nameof(typeof(alg))), rich = $rich" for
        (n, alg, rich) in (
            (26, SequentialCPM(), false), (27, SequentialCPM(), false),
            (48, SequentialCPM(), true),
            (48, CheckerboardCPM(), false),
        )
        prob = pl_problem(Xoshiro(61), lat; n = 24, spare = 12, r, rich)
        wide = mc_widen(prob, n)
        x = pl_compare(wide, 10; alg)
        @test x.same && x.recount && x.stats == x.rstats
        @test x.stats.divisions > 0 && x.stats.removals > 0
        @test mc_copied(wide.u0) == n + (rich ? 7 : 5)
        # the extra columns change nothing else
        y = pl_compare(prob, 10; alg)
        a, b = host(x.integ.state), host(y.integ.state)
        @test a.ownership == b.ownership
        @test all(k -> a.cell[k] == b.cell[k], keys(b.cell))
    end
end

@testitem "many cell columns: 33 relationships lose a dead cell's links" setup = [
    CP_lifecycle_pipeline, CP_convert_pipeline, CP_many_columns,
] tags = [:corepotts, :lifecycle, :convert] begin
    lat = Lattice((36, 36))
    links(u) = [u.cell[k] for k in keys(u.cell) if CorePotts._is_adjacency(k)]
    prob = pl_problem(Xoshiro(64), lat; n = 24, spare = 12, r = (0.05, 0.2, 0.05, 0.05))
    u0 = mc_state(prob.u0, mc_links(Xoshiro(65), 33, length(prob.u0.cell.kind)))
    x = pl_compare(remake(prob; u0), 10)
    @test x.same && x.recount && x.stats.removals > 0 && x.stats.divisions > 0
    @test length(links(x.integ.state)) == 33
    @test links(x.integ.state) != links(u0)
    # the same clearing when a conversion pass takes a free slot: every free slot starts
    # with a link in every relationship, so a slot that is not cleared shows. The pass
    # clears the relationships it names
    free = 12
    CV = CP_convert_pipeline
    names = Tuple(CorePotts.adjacency_name(Symbol(:r, j)) for j in 1:33)
    pass = CV.cv_pass(CV.CV_FRESH; links = (:links, names...))
    @test length(pass.links) == 34
    conv = CV.cv_problem(Xoshiro(66), lat; n = 24, spare = free, pass)
    cap = length(conv.u0.cell.kind)
    stale = [(d, d - free) for d in (cap - free + 1):cap]
    old = mc_links(Xoshiro(67), 33, cap; first = stale)
    @test all(L -> all(!iszero, L[1, (cap - free + 1):cap]), old)
    y = CV.cv_compare(remake(conv; u0 = mc_state(conv.u0, old)), 8)
    @test y.same && y.recount && y.counts.used > 0
end

@testitem "many cell columns: @create with 33 relationships" setup = [
    CP_create, CP_many_columns,
] tags = [:corepotts, :lifecycle] begin
    # the free slot 3, which the new cell takes, starts with a link to cell 1 in every
    # relationship: both ends must go
    old = mc_links(Xoshiro(68), 33, 6; first = ((3, 1),))
    @test all(L -> 1 in L[:, 3] && 3 in L[:, 1], old)
    lat = Lattice((16, 16))
    st = lc_state(cc_blocks(), Int32[1, 1], lat; capacity = 6, cell = cc_cells())
    f = CPMFunction(
        gg_delta_H; commit! = gg_commit!, temperature = gg_temperature,
        constraint = frozen_dynamics,
        lifecycle = Lifecycle(cc_none; create = cc_create(3.0))
    )
    run(st) = solve(PottsProblem(f, st, lat, (0, 3), gg_params()), SequentialCPM()).u[end]
    u, v = run(mc_state(st, old)), run(st)
    @test u.ownership == v.ownership && u.cell.tag == v.cell.tag
    @test u.cell.volume[3] > 0
    @test all(k -> all(iszero, u.cell[k][:, 3]) && !(3 in u.cell[k]), keys(old))
end

@testitem "many cell columns: a batched lifecycle equals its solo runs" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle, CP_many_columns,
] tags = [:corepotts, :lifecycle, :sciml] begin
    prob = pl_problem(
        Xoshiro(62), Lattice((36, 36)); n = 24, spare = 12, r = (0.03, 0.2, 0.05, 0.05)
    )
    x = el_compare(el_replicas(mc_widen(prob, 48), 3), 8)
    @test el_ok(x) && x.total.divisions > 0
end

@testitem "many cell columns: no allocation of ours" setup = [
    CP_lifecycle_pipeline, CP_many_columns,
] tags = [:corepotts, :lifecycle] begin
    using AllocCheck: check_allocs
    prob = pl_problem(
        Xoshiro(63), Lattice((36, 36)); n = 24, spare = 12, r = (0.03, 0.2, 0.05, 0.05)
    )
    a = init(mc_widen(prob, 48), SequentialCPM(); save_start = false)
    D = a.lcache.device
    # the copy itself allocates nothing, neither does the pipeline (as in
    # lifecycle_pipeline_tests.jl: ours when the innermost frame outside Base is, apart
    # from the drain of the event log)
    cols = values(a.state.cell)
    @test isempty(
        check_allocs(
            CorePotts._map_entries, (CorePotts._CopyColumn{Int, Int32}, typeof(cols))
        )
    )
    src = joinpath("CorePotts", "src")
    function ours(alloc)
        any(sf -> sf.func === :_drain_log!, alloc.backtrace) && return false
        for sf in alloc.backtrace
            file = string(sf.file)
            (sf.file === :unknown || startswith(file, "./")) && continue
            return occursin(src, file)
        end
        return false
    end
    types = typeof.(
        (
            D, a.f.lifecycle, a.state, a.p, a.ctx, a.key, 1, CorePotts.CPU(),
            CorePotts._stats(a),
        )
    )
    @test isempty(filter(ours, check_allocs(CorePotts._run_pipeline!, types)))
end

@testitem "many cell columns: the serial reference on the device" setup = [
    CP_lifecycle_pipeline, CP_many_columns,
] tags = [:corepotts, :lifecycle, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        prob = pl_problem(
            Xoshiro(61), Lattice((36, 36)); n = 24, spare = 12, T = Float32,
            r = (0.03, 0.2, 0.05, 0.05)
        )
        x = pl_compare(
            mc_widen(prob, 48; T = Float32), 10; alg = CheckerboardCPM(),
            backend = PottsDevices.device_backend()
        )
        @test x.same && x.recount && x.stats == x.rstats
        @test x.stats.divisions > 0 && x.stats.removals > 0
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end
