# The per-pair contact store of `interfaces(…)` under the lifecycle and `@convert_sites`
# (#215), beyond the null-sweep fixtures of lifecycle_oracle_tests.jl:
#
# - joins that move the target's moment anchor (removal into a cell across a periodic seam,
#   conversion into a live cell), so its contact-point sums must shift with it;
# - random events under a live sweep, on periodic and closed lattices (two store types,
#   `ContactPairs{R, false}` and `{R, true}`), with slot reuse and with `@convert_sites`;
# - a row that overflows in an event round;
# - the allocations of a warm step;
# - batches on the device.
#
# The oracle is `same_store` (shared/lifecycle_oracle_recount.jl), which does not use the
# store's code; `store_accepted` is the check of `init`.

@testsetup module InterfacesLifecycleSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))
include(joinpath(@__DIR__, "shared", "lifecycle_oracle_recount.jl"))

const IL_ALGS = (SequentialCPM(), CheckerboardCPM(; proposal = Moore(1)))
const IL_NOSAVE = (; save_start = false, save_end = false, save_everystep = false)
# the lattices of the fuzz: each geometry periodic and closed
const IL_LATTICES = [
    ("$(nameof(typeof(g))), $(nameof(typeof(b)))", (; geometry = g, boundary = b))
        for g in (Square(), Hexagonal()) for b in (Periodic(), Closed())
]

# ---------------------------------------------------------------------------------------
# Large joins (null sweep)

@potts_model ILJoin begin
    @structural_parameters geometry = Square()
    @kinds medium A B
    @parameters mobile = 0.0
    @variables begin
        core(cell)::CellRef
        go(cell) = 0.0
    end
    @lattice Lattice((36, 36); geometry, boundary = Periodic(), neighborhood = Moore(1))
    @energy begin
        contacts => 4.0 * (kind != neighbor_kind)
        interfaces(A, B) => -1.0e-3 * common_surface_area
    end
    @constraint mobile > 0.5
    @remove cells(A, B) when = (mcs == 1) && (go > 0.5), sites => core
    @sweep Metropolis(; temperature = 1.0)
end

# `sub` sites of the cells to their `core` at MCS 1
@potts_model ILConvertJoin begin
    @structural_parameters geometry = Square()
    @kinds medium A B
    @parameters mobile = 0.0
    @variables begin
        core(cell)::CellRef
        sub(site) = 0.0
    end
    @lattice Lattice((36, 36); geometry, boundary = Periodic(), neighborhood = Moore(1))
    @energy begin
        contacts => 4.0 * (kind != neighbor_kind)
        interfaces(A, B) => -1.0e-3 * common_surface_area
    end
    @constraint mobile > 0.5
    @convert_sites hand cells(A) begin
        to = core
        at = sub > 0.5
        p = ifelse(mcs == 1, 1.0, 0.0)
    end
    @sweep Metropolis(; temperature = 1.0)
end

"""Six cells of 6 × 6 sites, three by two; the first of each row lies across the periodic
seam of axis 1."""
function il_tiles()
    σ = zeros(Int32, 36, 36)
    for c in 1:6
        i, j = (30:35) .+ 6 * ((c - 1) % 3), (5:10) .+ 6 * ((c - 1) ÷ 3)
        σ[mod1.(i, 36), j] .= c
    end
    return σ
end
const IL_KINDS = [:A, :B, :A, :B, :A, :A]

"""Cell 1 goes into 2 and cell 6 into 5, 36 sites each: every target doubles, and its
anchor moves by 3 sites."""
function il_join_problem(name, geometry; T = Float64)
    σ = il_tiles()
    core = [2, 0, 0, 0, 0, 5]
    if name === :remove
        u0 = [
            ownership => σ, kind => IL_KINDS, :core => core,
            :go => [1.0, 0, 0, 0, 0, 1.0],
        ]
        return PottsProblem(ILJoin(; name = :r, geometry), u0, (0, 4); T)
    end
    # all but one column of the two cells
    sub = zeros(36, 36)
    sub[mod1.(31:35, 36), 5:10] .= 1.0
    sub[mod1.(42:46, 36), 11:16] .= 1.0
    u0 = [ownership => σ, kind => IL_KINDS, :core => core, :sub => sub]
    return PottsProblem(ILConvertJoin(; name = :c, geometry), u0, (0, 4); T, capacity = 8)
end

# ---------------------------------------------------------------------------------------
# Random events under a live sweep

# `rate` scales the rates of the events (0: a run without events)
@potts_model ILFuzz begin
    @structural_parameters begin
        geometry = Square()
        boundary = Periodic()
    end
    @kinds medium A B
    @parameters begin
        V0 = 30.0
        rate = 1.0
    end
    @variables core(cell)::CellRef
    @lattice Lattice((48, 48); geometry, boundary, neighborhood = Moore(1))
    @energy begin
        contacts => 6.0 * (kind != neighbor_kind) + 3.0
        cells(A, B) => 1.0 * (volume - V0)^2
        interfaces(A, B; max_neighbors = 24) => -1.0e-2 * common_surface_area *
            axis_distance(a, interface_centroid)
    end
    @divide cells(A, B) when = volume > 24 && rand() < 0.08 * rate, along = minor_axis()
    @transition cells(A) => B when = rand() < 0.03 * rate
    @remove cells(B) when = rand() < 0.02 * rate
    @create A when = mcs % 7 == 3 && rate > 0.5, at = Sphere((24.0, 20.0), 3.0)
    @sweep Metropolis(; temperature = 10.0)
end

# Conversions with a live sweep: each A gives sites to its `core` at random, on every
# second MCS
@potts_model ILConvertFuzz begin
    @structural_parameters begin
        geometry = Square()
        boundary = Periodic()
    end
    @kinds medium A B
    @parameters begin
        V0 = 30.0
        rate = 1.0
    end
    @variables core(cell)::CellRef
    @lattice Lattice((48, 48); geometry, boundary, neighborhood = Moore(1))
    @energy begin
        contacts => 6.0 * (kind != neighbor_kind) + 3.0
        cells(A, B) => 1.0 * (volume - V0)^2
        interfaces(A, B; max_neighbors = 24) => -1.0e-2 * common_surface_area *
            axis_distance(a, interface_centroid)
    end
    @convert_sites hand cells(A) begin
        to = core
        at = true
        p = ifelse(mcs % 2 == 0, 0.1 * rate, 0.0)
    end
    @sweep Metropolis(; temperature = 10.0)
end

"""20 cells of 6 × 6 sites, five by four, across both seams of a periodic lattice."""
function il_blocks(periodic)
    σ = zeros(Int32, 48, 48)
    for c in 1:20
        i, j = 1 + 6 * ((c - 1) % 5), 1 + 6 * ((c - 1) ÷ 5)
        σ[i:(i + 5), j:(j + 5)] .= c
    end
    return periodic ? circshift(σ, (-3, -2)) : σ
end

"""The problem of `M` (`ILFuzz`, `ILConvertFuzz`) on the lattice keywords `kw`."""
function il_fuzz_problem(M, kw; T = Float64, capacity = 120, seed = 1, n = 30, kws...)
    # each odd cell converts into its neighbor on axis 1. Not into a far cell: a cell that
    # spans half of a periodic axis is past the limit of the contact-point sums (and of the
    # moments), and `init` refuses it
    core = [isodd(c) ? (c % 5 == 0 ? c - 1 : c + 1) : 0 for c in 1:20]
    u0 = [
        ownership => il_blocks(kw.boundary isa Periodic),
        kind => [isodd(c) ? :A : :B for c in 1:20], :core => core,
    ]
    return PottsProblem(M(; name = :f, kw..., kws...), u0, (0, n); T, capacity, seed)
end

"""
Step `prob` for `n` MCSs and check the store after each: `(; bad, empty, refused, status,
stats)`, the MCSs whose store differs from the store of σ, that leave an empty slot, and
whose state the check of `init` refuses, the status word and the lifecycle statistics.
"""
function il_fuzz(prob, alg, n; backend = nothing)
    kw = backend === nothing ? (;) : (; backend)
    ig = init(prob, alg; kw..., IL_NOSAVE...)
    g = geo(prob.lattice)
    bad, empty, refused = Int[], Int[], Int[]
    for t in 1:n
        step!(ig)
        u = current_state(ig)
        σ, cell = Array(u.ownership), map(Array, u.cell)
        same_store(cell, σ, g) || push!(bad, t)
        empty_slots(cell) == 0 || push!(empty, t)
        ok = try
            store_accepted(prob, σ, cell)
        catch err
            err isa ArgumentError || rethrow()
            false
        end
        ok || push!(refused, t)
    end
    CorePotts._fold_all!(ig)
    word = Array(getfield(ig.state.model, CorePotts.PAIR_STATUS))[1]
    return (; bad, empty, refused, status = word, stats = ig.stats.lifecycle, integ = ig)
end
il_exact(r) = isempty(r.bad) && isempty(r.empty) && isempty(r.refused) && r.status == 0

# ---------------------------------------------------------------------------------------
# Overflow and allocations (null sweep)

# cell 1 among four neighbors; it divides at MCS `at`
@potts_model ILFull begin
    @structural_parameters slots = 4
    @kinds medium A
    @parameters begin
        mobile = 0.0
        at = 2.0
    end
    @variables dv(cell) = 0.0
    @lattice Lattice((24, 24); neighborhood = Moore(1))
    @energy begin
        contacts => 4.0
        interfaces(A, A; max_neighbors = slots) => -1.0e-3 * common_surface_area
    end
    @constraint mobile > 0.5
    @divide cells(A) when = (mcs == at) && (dv > 0.5), along = minor_axis()
    @sweep Metropolis(; temperature = 1.0)
end
function il_full_problem(slots; at = 2.0, T = Float64)
    σ = zeros(Int32, 24, 24)
    σ[8:15, 8:13] .= 1
    σ[2:7, 8:13] .= 2
    σ[16:21, 8:13] .= 3
    σ[8:15, 2:7] .= 4
    σ[8:15, 14:19] .= 5
    u0 = [ownership => σ, kind => fill(:A, 5), :dv => [1.0, 0, 0, 0, 0]]
    sys = ILFull(; name = :o, slots, at)
    return PottsProblem(sys, u0, (0, 5); T, capacity = 8)
end

include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "interfaces under the lifecycle: a join that moves the target's anchor" setup = [
    InterfacesLifecycleSetup,
] tags = [:potts, :lifecycle_oracle] begin
    using PottsDynamics
    @testset "$name, $(nameof(typeof(g))), $(nameof(typeof(alg)))" for name in
            (:remove, :convert), g in (Square(), Hexagonal()), alg in IL_ALGS

        prob = il_join_problem(name, g)
        ig = init(prob, alg; IL_NOSAVE...)
        a0 = copy(ig.state.cell.anchor)
        v0 = copy(ig.state.cell.volume)
        foreach(_ -> step!(ig), 1:3)
        u = ig.state
        # the targets took the sites, and their anchors moved: the fixture sees the shift
        moved = name === :remove ? 36 : 30
        @test u.cell.volume[[2, 5]] == v0[[2, 5]] .+ moved
        @test all(c -> u.cell.anchor[:, c] != a0[:, c], (2, 5))
        @test same_store(u.cell, u.ownership, geo(prob.lattice))
        @test empty_slots(u.cell) == 0 && store_accepted(prob, u.ownership, u.cell)
    end
end

@testitem "interfaces under the lifecycle: random events with a live sweep" setup = [
    InterfacesLifecycleSetup,
] tags = [:potts, :lifecycle_oracle] begin
    using PottsDynamics
    @testset "$name, $(nameof(typeof(alg)))" for (name, kw) in IL_LATTICES, alg in IL_ALGS
        prob = il_fuzz_problem(ILFuzz, kw)
        # the store's type follows the boundary
        closed = kw.boundary isa Closed
        @test CorePotts._closed_pairs(prob.relations.contact_pairs) == closed
        r = il_fuzz(prob, alg, 30)
        @test il_exact(r)
        s = r.stats
        @test s.divisions > 0 && s.removals > 0 && s.transitions > 0 && s.creations > 0
        # `init` and `reinit!` take the state as it is, and the run goes on
        u = deepcopy(r.integ.state)
        ig = init(remake(prob; u0 = u), alg; IL_NOSAVE...)
        @test ig.state.ownership == u.ownership
        reinit!(r.integ, u)
        step!(r.integ)
        @test same_store(r.integ.state.cell, r.integ.state.ownership, geo(prob.lattice))
    end
    @testset "freed slots are used again, $name" for (name, kw) in IL_LATTICES[1:2]
        r = il_fuzz(il_fuzz_problem(ILFuzz, kw; capacity = 32), IL_ALGS[2], 40)
        @test il_exact(r)
        # more cells were born than the 12 free slots, and some waited
        s = r.stats
        @test s.divisions + s.creations > 12 && s.deferred > 0
    end
    @testset "@convert_sites, $name, $(nameof(typeof(alg)))" for (name, kw) in IL_LATTICES,
            alg in IL_ALGS

        prob = il_fuzz_problem(ILConvertFuzz, kw)
        @test il_exact(il_fuzz(prob, alg, 20))
        # the pass of MCS 0 did convert sites: the same sweep alone gives another σ
        after(q) = (ig = init(q, alg; IL_NOSAVE...); step!(ig); ig.state.ownership)
        @test after(prob) != after(il_fuzz_problem(ILConvertFuzz, kw; rate = 0.0))
    end
end

@testitem "interfaces under the lifecycle: a row that overflows in an event round" setup = [
    InterfacesLifecycleSetup,
] tags = [:potts, :lifecycle_oracle] begin
    using PottsDynamics
    using SciMLBase: ReturnCode
    # Cell 1 has four neighbors and divides: during the round its row holds the daughter
    # and the four, and then the daughter and three. Four slots hold the row before and
    # after, not in between: the word is set, and the run fails with the keyword's name.
    @testset "$(nameof(typeof(alg)))" for alg in IL_ALGS
        ig = init(il_full_problem(4), alg; IL_NOSAVE...)
        word() = ig.state.model[CorePotts.PAIR_STATUS][1]
        step!(ig)
        step!(ig)
        @test word() == 0
        step!(ig)
        @test word() == 1 && ig.stats.lifecycle.divisions == 1
        sol = @test_logs (:warn, r"max_neighbors") match_mode = :any solve(
            il_full_problem(4), alg; save_everystep = false
        )
        @test sol.retcode == ReturnCode.Failure
        # controls: one more slot, and no division
        for prob in (il_full_problem(5), il_full_problem(4; at = -1.0))
            @test solve(prob, alg; save_everystep = false).retcode == ReturnCode.Success
        end
        r = il_fuzz(il_full_problem(5), alg, 4)
        # the final row does fit four slots
        @test il_exact(r) && count(!=(0), r.integ.state.cell.pair_cell[:, 1]) <= 4
    end
end

@testitem "interfaces under the lifecycle: warm steps allocate as without a store" setup = [
    LifecycleOracleSetup,
] tags = [:potts, :qa] begin
    using PottsDynamics
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    nosave = (; save_start = false, save_end = false, save_everystep = false)
    algs = (SequentialCPM(), CheckerboardCPM(; proposal = Moore(1)))
    # the fixtures of the oracle, with and without the `interfaces` term: the same events
    # on the same σ, so every MCS must allocate the same bytes
    function warm_bytes(prob, alg, n)
        w = init(prob, alg; nosave...)
        foreach(_ -> step!(w), 1:n)
        ig = init(prob, alg; nosave...)
        return [call_allocated(step!, ig) for _ in 1:n], ig
    end
    lat = LATTICES[1]
    names = (:life, :retire, :create, :convert)
    @testset "$name, $(nameof(typeof(alg)))" for name in names, alg in algs
        with, plain = fixture(name, lat; store = true), fixture(name, lat)
        a, x = warm_bytes(with.prob, alg, with.n)
        b, y = warm_bytes(plain.prob, alg, plain.n)
        @test a == b
        @test x.state.ownership == y.state.ownership != with.prob.u0.ownership
        # a quiet MCS allocates nothing
        Base.JLOptions().check_bounds == 1 || @test a[end] == 0
    end
end

@testitem "interfaces under the lifecycle on the device" setup = [
    InterfacesLifecycleSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    using SciMLBase: ReturnCode
    backend = PottsDevices.device_backend()
    alg = IL_ALGS[2]
    T = Float32
    @testset "live sweep, $name" for (name, kw) in IL_LATTICES[1:2]
        r = il_fuzz(il_fuzz_problem(ILFuzz, kw; T), alg, 25; backend)
        @test il_exact(r) && r.stats.divisions > 0 && r.stats.removals > 0
        @test il_exact(il_fuzz(il_fuzz_problem(ILConvertFuzz, kw; T), alg, 12; backend))
    end
    @testset "a join that moves the target's anchor, $name" for name in (:remove, :convert)
        prob = il_join_problem(name, Square(); T)
        r = il_fuzz(prob, alg, 3; backend)
        @test il_exact(r)
        @test Array(r.integ.state.cell.volume)[2] == (name === :remove ? 72 : 66)
    end
    @testset "a row that overflows in an event round" begin
        sol = @test_logs (:warn, r"max_neighbors") match_mode = :any solve(
            il_full_problem(4; T), alg; backend, save_everystep = false
        )
        @test sol.retcode == ReturnCode.Failure
    end
    # Batches of 6: replicas 2 and 5 have no event (`rate = 0`). A device run of these
    # models is not repeatable (D-370), so each replica is checked against its own σ;
    # ensemble_lifecycle_tests.jl of CorePotts compares null sweeps with solo runs bitwise.
    @testset "EnsembleBatched, $(nameof(M))" for M in (ILFuzz, ILConvertFuzz)
        prob = il_fuzz_problem(M, last(IL_LATTICES[1]); T, n = 25)
        quiet = (2, 5)
        function each(p, c)
            rate = T(!(c.sim_id in quiet))
            return remake(p; seed = 100 + c.sim_id, p = [:rate => rate])
        end
        sols = solve(
            EnsembleProblem(prob; prob_func = each), alg,
            EnsembleBatched(; fallback = false); trajectories = 6, backend,
            save_everystep = false
        )
        for (r, sol) in enumerate(sols.u)
            @test sol.retcode == ReturnCode.Success
            u = sol.u[end]
            σ, cell = Array(u.ownership), map(Array, u.cell)
            @test same_store(cell, σ, geo(prob.lattice)) && empty_slots(cell) == 0
            @test store_accepted(prob, σ, cell)
            M === ILFuzz && @test (sol.stats.lifecycle.divisions > 0) == !(r in quiet)
        end
    end
end
