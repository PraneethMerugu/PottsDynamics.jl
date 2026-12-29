# The default layout of `CheckerboardCPM` (`_region_parts`): `region = 1`, with more `parts`
# where a copy reads and writes farther than the default parts cover. Before it, such a
# model got a wider `region`, and its relaxation was 19 % (2D) to 25 % (3D) slower than on
# `SequentialCPM`: the last CPU item measures that, with the old layout as the negative
# control.

@testsetup module CP_checkerboard_layout
using Test, CorePotts, StaticArrays, Statistics, LinearAlgebra
using SciMLBase: SciMLBase, ReturnCode, remake
using CorePotts: relation, _region_parts, default_parts
include("shared/gg_model.jl")
# PottsDevices: the device of the GPU group (test/shared/devices.jl)
include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "devices.jl"))

# the default (or given) layout `(region, parts)` of a model whose copies read `need` sites
function cl_layout(
        need, N; region = nothing, parts = nothing, switches = 1, attempts = 1,
        phases = Phases(), connectivity = nothing, min_read = 0
    )
    f = CPMFunction(
        gg_delta_H; temperature = gg_temperature, attempts, phases, connectivity,
        footprint = Footprint(; read = need)
    )
    proposal = relation(VonNeumann(1), Lattice(ntuple(_ -> 8, N)))
    b, k, n = _region_parts(f, proposal, N; region, parts, switches, min_read)
    @test n == need && (k - 1) * b >= need
    return b, k
end
cl_repeat(n) = Phases(; mcs = (Repeat(n, (SweepPhase(),)), LifecyclePhase()))

# A Graner–Glazier run whose footprint reads `need` sites. Without a volume term (λ = 0) the
# energy change reads nothing that another work item of the phase writes, so the tracked
# change is exact in any order of the work items.
function cl_problem(dims, need; T = Float64, λ = 0, kw...)
    σ, kinds = blocks(dims, 5)
    f = CPMFunction(
        gg_delta_H; temperature = gg_temperature, footprint = Footprint(; read = need),
        track = CorePotts.TrackEnergyChange{Float64}(), kw...
    )
    p = merge(gg_params(T), (; λ = T(λ), V0 = T(5^length(dims))))
    return PottsProblem(f, initial_state(σ, kinds), Lattice(dims), (0, 100), p; seed = 3)
end

# Elongated droplets on a periodic lattice, one per tile, and the mean number of MCS until
# their aspect ratio falls to about 2/3 of its start (2.08 in 2D, 1.65 in 3D): the
# relaxation half time of the shape
function cl_droplets(N)
    dims, tile = N == 2 ? ((384, 384), 48) : ((128, 128, 64), 32)
    semi = N == 2 ? (18.0, 6.0) : (13.5, 6.1, 6.1)
    σ = zeros(Int32, dims)
    ids = LinearIndices(dims .÷ tile)
    for I in CartesianIndices(σ)
        t = (Tuple(I) .- 1) .÷ tile
        x = (Tuple(I) .- 1) .- t .* tile .- (tile - 1) / 2
        sum(abs2, x ./ semi) <= 1 && (σ[I] = ids[(t .+ 1)...])
    end
    return σ
end
function cl_aspects(σ::Array{<:Integer, N}, n) where {N}
    L = size(σ)
    m, S1 = zeros(Int, n), zeros(N, n)
    S2, ref = zeros(N, N, n), fill(ntuple(_ -> 0, N), n)
    for I in CartesianIndices(σ)
        c = σ[I]
        c == 0 && continue
        m[c] == 0 && (ref[c] = Tuple(I))
        m[c] += 1
        # the minimum image from the droplet's first site
        d = ntuple(k -> mod(I[k] - ref[c][k] + L[k] ÷ 2, L[k]) - L[k] ÷ 2, N)
        for i in 1:N
            S1[i, c] += d[i]
            for j in 1:N
                S2[i, j, c] += d[i] * d[j]
            end
        end
    end
    return map(1:n) do c
        μ = S1[:, c] ./ m[c]
        l = eigvals(Symmetric(S2[:, :, c] ./ m[c] .- μ * μ'))
        sqrt(l[end] / l[1])
    end
end
function cl_half_times(alg, need, N, seeds; every = 2, tmax = 240)
    σ = cl_droplets(N)
    n = Int(maximum(σ))
    half = N == 2 ? 2.08 : 1.65
    dH(st, p, prop, ctx) = CorePotts.contact_delta(st.ownership, ctx, prop, (a, b) -> p.J) +
        CorePotts.volume_delta(st.cell.volume, prop, (v, c) -> p.λ * (v - p.V0)^2)
    f = CPMFunction(dH; temperature = gg_temperature, footprint = Footprint(; read = need))
    p = (; J = 1.0f0, λ = 1.0f0, V0 = Float32(count(>(0), σ) / n), T = 10.0f0)
    prob = PottsProblem(
        f, initial_state(σ, ones(Int32, n)), Lattice(size(σ); boundary = Periodic()),
        (0, tmax), p; contact = NeighborOrder(4)
    )
    ts = Float64[]
    for seed in seeds
        integ = init(remake(prob; seed), alg; save_start = false, save_everystep = false)
        t = fill(Float64(tmax), n)              # a droplet still long at `tmax` counts so
        while any(==(tmax), t) && integ.t < tmax
            step!(integ, every)
            a = cl_aspects(integ.state.ownership, n)
            for c in 1:n
                t[c] == tmax && a[c] <= half && (t[c] = integ.t)
            end
        end
        append!(ts, t)
    end
    return ts
end

include("shared/export_all.jl")
end

@testitem "checkerboard layout: region 1 with enough even parts" setup = [
    CP_checkerboard_layout,
] tags = [:corepotts, :checkerboard_layout] begin
    @testset "the default layout by distance" begin
        # The default parts cover 7 sites in 2D and 3 in 3D: no change there. The models of
        # the benchmark gate need 1 or 2.
        @test all(need -> cl_layout(need, 2) == (1, 8), 1:7)
        @test all(need -> cl_layout(need, 3) == (1, 4), 1:3)
        # past them: the smallest even number of parts above the distance
        @test [cl_layout(need, 2) for need in 8:16] ==
            [(1, k) for k in (10, 10, 12, 12, 14, 14, 16, 16, 18)]
        @test [cl_layout(need, 3) for need in 4:12] ==
            [(1, k) for k in (6, 6, 8, 8, 10, 10, 12, 12, 14)]
        @test cl_layout(63, 1) == (1, 64) && cl_layout(64, 1) == (1, 66)
        # the read distance of the copy step's relations and a search window count
        window = CorePotts.ConnectivityHooks(; uses_global = true, window = 9)
        f = CPMFunction(gg_delta_H; temperature = gg_temperature, connectivity = window)
        vn = relation(VonNeumann(1), Lattice((8, 8)))
        none = (; region = nothing, parts = nothing, switches = 1)
        @test _region_parts(f, vn, 2; none..., min_read = 0) == (1, 10, 9)
        @test _region_parts(GG, vn, 2; none..., min_read = 8) == (1, 10, 8)
    end

    @testset "the phases split into the passes of a Repeat" begin
        for (n, N, need, k) in (
                (1, 2, 8, 10), (2, 2, 8, 10), (4, 2, 8, 10), (16, 2, 8, 12), (3, 2, 8, 12),
                (64, 2, 8, 16), (8, 3, 4, 6), (16, 3, 4, 8),
            )
            @test cl_layout(need, N; phases = cl_repeat(n)) == (1, k)
            @test k^N % n == 0
        end
        # `switches` and `attempts` count as phases, as in the check at `init`: 300 phases of
        # 10 parts split in 3
        @test cl_layout(8, 2; phases = cl_repeat(3), switches = 3) == (1, 10)
        @test cl_layout(8, 2; phases = cl_repeat(3), attempts = 3) == (1, 10)
        integ = init(
            cl_problem((40, 40), 8; phases = cl_repeat(3)), CheckerboardCPM(; switches = 3);
            save_start = false
        )
        @test integ.cache.layout.k == 10 && length(integ.cache.order) == 300
        step!(integ)
        @test integ.stats.attempts == 1600
        # within the default parts nothing changes, whatever the count
        @test cl_layout(7, 2; phases = cl_repeat(3)) == (1, 8)
        # a Repeat without the sweep does not count
        idle = Phases(; mcs = (Repeat(16, ()), SweepPhase(), LifecyclePhase()))
        @test cl_layout(8, 2; phases = idle) == (1, 10)
        # a count that no layout under the phase limit fits: the previous rule, and `init`
        # refuses the count
        @test cl_layout(8, 2; phases = cl_repeat(257)) == (2, 8)
        @test_throws "must divide 64" init(
            cl_problem((40, 40), 8; phases = cl_repeat(257)), CheckerboardCPM()
        )
    end

    @testset "at 2^16 phases per MCS: the previous rule" begin
        @test cl_layout(253, 2) == (1, 254)                     # 64516 phases
        @test cl_layout(254, 2) == (37, 8)
        @test cl_layout(39, 3) == (1, 40)                       # 64000 phases
        @test cl_layout(40, 3) == (14, 4)
        # `switches` and `attempts` multiply the phases: 100 · 655 = 65500 < 2^16
        @test cl_layout(8, 2; switches = 655) == (1, 10)
        @test cl_layout(8, 2; switches = 656) == (2, 8)
        @test cl_layout(8, 2; attempts = 655) == (1, 10)
        @test cl_layout(8, 2; attempts = 656) == (2, 8)
        @test cl_layout(8, 2; switches = 8, attempts = 82) == (2, 8)
        # no overflow of the phases
        @test cl_layout(2^40, 3) == (cld(2^40, 3), 4)
        @test cl_layout(8, 2; switches = 2^62, attempts = 4) == (2, 8)
        # both fallbacks run, and `_solo_blocks` counts the blocks of the same layout
        for (alg, attempts) in (
                (CheckerboardCPM(; switches = 656), 1), (CheckerboardCPM(), 656),
            )
            prob = cl_problem((40, 40), 8; attempts)
            cache = init(prob, alg).cache
            @test (minimum(cache.layout.base), cache.layout.k) == (2, 8)
            @test CorePotts._solo_blocks(prob, alg) == CorePotts.nblocks(cache.layout)
        end
        prob = cl_problem((40, 40), 8)
        cache = init(prob, CheckerboardCPM()).cache
        @test cache.layout.k == 10
        @test CorePotts._solo_blocks(prob, CheckerboardCPM()) ==
            CorePotts.nblocks(cache.layout)
    end

    @testset "an explicit region or parts" begin
        for (N, k0) in ((2, 8), (3, 4)), need in (1, 4, 8, 11), b in 1:4, k in (2, 5, 10, 13)
            # `parts` alone: the smallest region
            @test cl_layout(need, N; parts = k) == (cld(need, k - 1), k)
            # `region` alone: the default parts, when they cover the distance
            if (k0 - 1) * b >= need
                @test cl_layout(need, N; region = b) == (b, k0)
            else
                @test_throws ArgumentError cl_layout(need, N; region = b)
            end
            # both
            if (k - 1) * b >= need
                @test cl_layout(need, N; region = b, parts = k) == (b, k)
            else
                @test_throws ArgumentError cl_layout(need, N; region = b, parts = k)
            end
        end
        # the error names both remedies, and each of them runs
        msg = r"\(parts - 1\) × region ≥ 8\. Pass `region = 2` or more, or `parts = 9` or"
        @test_throws msg cl_layout(8, 2; region = 1)
        @test cl_layout(8, 2; region = 2) == (2, 8)
        @test cl_layout(8, 2; region = 1, parts = 9) == (1, 9)
        @test_throws "`parts = 9` or more with `region = 1`" cl_layout(8, 2; region = 0)
    end
end

@testitem "checkerboard layout: exact runs, even attempts, no allocation" setup = [
    CP_checkerboard_layout,
] tags = [:corepotts, :checkerboard_layout, :alloc] begin
    include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "call_allocs.jl"))
    using Random: Xoshiro
    # (lattice, distance, passes of the Repeat, parts): the last two have more parts than
    # sites on an axis
    cases = (
        ((48, 48), 8, 1, 10), ((50, 47), 8, 4, 10), ((48, 48), 8, 16, 12),
        ((24, 24, 24), 4, 1, 6), ((30, 48), 48, 1, 50), ((30, 30), 30, 1, 32),
    )
    @testset "$dims, distance $need, $n passes" for (dims, need, n, k) in cases
        prob = cl_problem(dims, need; phases = cl_repeat(n))
        integ = init(prob, CheckerboardCPM(); save_start = false, save_everystep = false)
        l = integ.cache.layout
        N = length(dims)
        @test l.k == k && all(d -> l.nblocks[d] == max(1, dims[d] ÷ k), 1:N)
        @test length(integ.cache.order) == k^N
        # the phases of one MCS, each offset once, attempt every site once; phases drawn at
        # random give 1.00 attempts per site and MCS on average
        hits = zeros(Int, dims)
        visit!(a, ph) = for b in 1:CorePotts.nblocks(l)
            lo, side = CorePotts.block_region(l, b, ph)
            a[(range.(lo .+ 1, lo .+ side))...] .+= 1
        end
        foreach(ph -> visit!(hits, ph), 1:(k^N))
        @test all(==(1), hits)
        fill!(hits, 0)
        rng = Xoshiro(1)
        M = 40
        foreach(_ -> visit!(hits, rand(rng, 1:(k^N))), 1:(M * k^N))
        @test sum(hits) / (M * prod(dims)) ≈ 1 atol = 0.01
        # the tracked energy change of the run is the change of the energy
        H(u) = total_H(u, prob.lattice, prob.contact, prob.p)
        H0 = H(current_state(integ))
        step!(integ, 5)
        u = current_state(integ)
        @test integ.stats.accepted > 0
        @test integ.stats.accepted_energy_change ≈ H(u) - H0 atol = 1.0e-6
        @test u.cell.volume == [count(==(c), u.ownership) for c in eachindex(u.cell.volume)]
        @test minimum(_ -> (step!(integ); call_allocated(step!, integ)), 1:3) == 0
    end
end

@testitem "checkerboard layout: a wide footprint keeps the kinetics" setup = [
    CP_checkerboard_layout,
] tags = [:corepotts, :checkerboard_layout] begin
    # The half time of elongated droplets whose copies read `need` sites, against
    # `SequentialCPM`. The ratio's standard error is about 2 % (printed below), so the
    # bound of 10 % is about 5 of them. The previous default (`region = 2`) fails it.
    @testset "$N-D, distance $need" for (N, need, parts, seeds) in (
            (2, 8, 8, 1:16), (3, 4, 4, 1:8),
        )
        seq = cl_half_times(SequentialCPM(), need, N, seeds)
        new = cl_half_times(CheckerboardCPM(), need, N, seeds)
        old = cl_half_times(CheckerboardCPM(; region = 2, parts), need, N, seeds)
        se(x) = std(x) / sqrt(length(x)) / mean(x)
        ratio(x) = mean(x) / mean(seq)
        @info "droplet half time, $N-D, distance $need" SequentialCPM = mean(seq) ratio =
            ratio(new) standard_error = hypot(se(new), se(seq)) ratio_region_2 = ratio(old)
        @test abs(ratio(new) - 1) < 0.1
        @test ratio(old) > 1.1
    end
end

@testitem "device: a wide footprint gets region 1 and more parts" setup = [
    CP_checkerboard_layout,
] tags = [:corepotts, :checkerboard_layout, :gpu, :device, :gpu_only] begin
    backend = PottsDevices.device_backend()
    host(u) = CorePotts.Adapt.adapt(Array, u)
    recount(u) = [count(==(c), u.ownership) for c in eachindex(u.cell.volume)]
    # whether a solo run and a batch fuse the MCS in one launch: at most 640
    # (`FUSED_GROUP_MAX`) and 1024 blocks (`BATCH_GROUP_MAX`). 260² has 676 blocks, 400² 1600.
    @testset "$dims, distance $need" for (dims, need, k, fused, batch_fused) in (
            ((96, 96), 8, 10, true, true), ((36, 36, 36), 4, 6, true, true),
            ((260, 260), 8, 10, false, true), ((400, 400), 8, 10, false, false),
        )
        prob = cl_problem(dims, need; T = Float32, track = nothing)
        nosave = (; save_start = false, save_everystep = false)
        integ = init(prob, CheckerboardCPM(); backend, nosave...)
        c = integ.cache
        @test (minimum(c.layout.base), c.layout.k) == (1, k)
        @test fused ? c.group > 0 : c.group == 0
        foreach(_ -> step!(integ), 1:10)
        launches = integ.stats.launches
        step!(integ)
        @test integ.stats.launches - launches == (fused ? 1 : k^length(dims))
        stepped(i) = @allocated step!(i)
        @test PottsDevices.launches_only(minimum(_ -> stepped(integ), 1:3))
        u = host(current_state(integ))
        @test u.cell.volume == recount(u) && u.ownership != prob.u0.ownership
        @test integ.stats.attempts == integ.t * prod(dims)
        # without a volume term the run does not depend on the order of the work items: the
        # device gives the CPU's run
        cpu = init(prob, CheckerboardCPM(); nosave...)
        foreach(_ -> step!(cpu), 1:integ.t)
        @test u.ownership == cpu.state.ownership
        # a batch of replicas: each equals its solo run
        R = 4
        short = remake(prob; tspan = (0, 8))
        eprob = EnsembleProblem(
            short; prob_func = (p, ctx) -> remake(p; seed = 10 + ctx.sim_id)
        )
        B = CorePotts._batch_build(
            [remake(short; seed = 10 + r) for r in 1:R], CheckerboardCPM(); backend, nosave...,
            save_end = false
        )
        @test batch_fused ? B.G > 0 : B.G == 0
        sols = solve(
            eprob, CheckerboardCPM(), EnsembleBatched(); backend, trajectories = R,
            save_start = false
        )
        for r in 1:R
            solo = solve(
                remake(short; seed = 10 + r), CheckerboardCPM(); backend, save_start = false
            )
            v = host(sols.u[r].u[end])
            @test v.cell.volume == recount(v)
            @test v.ownership == host(solo.u[end]).ownership
        end
    end
end
