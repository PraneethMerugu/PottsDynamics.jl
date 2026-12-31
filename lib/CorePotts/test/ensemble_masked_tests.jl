# Batches on a lattice with a domain: the trajectories of an arena hold one device copy of
# the domain mask (`_SharedLattice`, ensembles.jl), their frozen masks stay their own, and a
# trajectory with another lattice is refused. On the host (`host_batch`) and on the device.
# The fields, components and lifecycle of a masked model are in test/masked_batch_tests.jl.

@testsetup module CP_masked
using CorePotts, StaticArrays
using CorePotts: BatchObservable
include("shared/gg_model.jl")

mk_disc(dims, r) =
    [sum(abs2, Tuple(i) .- (dims .+ 1) ./ 2) <= r^2 for i in CartesianIndices(dims)]
"""Cells of 5 × 5 sites in the domain `lat.mask`, without a volume term in their copies: a
run is the same in any order of the work items."""
function mk_problem(lat; T = Float64, frozen = nothing, tspan = (0, 100))
    σ, _ = blocks(size(lat), 5)
    lat.mask === nothing || (σ[.!lat.mask] .= 0)
    ids = sort!(unique(σ[σ .> 0]))
    σ = Int32[s == 0 ? 0 : searchsortedfirst(ids, s) for s in σ]
    kinds = Int32[isodd(c) ? 1 : 2 for c in eachindex(ids)]
    f = CPMFunction(gg_delta_H; temperature = gg_temperature)
    p = merge(gg_params(T), (; λ = zero(T)))
    return PottsProblem(f, initial_state(σ, kinds), lat, tspan, p; seed = 3, frozen)
end
mk_replicas(prob, R) = [
    remake(
        prob; replica = prob.replica + UInt32(r),
        p = merge(prob.p, (; T = oftype(prob.p.T, 4 + r)))
    ) for r in 1:R
]
# the sites of the medium: of the domain only
const MK_MEDIUM = BatchObservable{Int32}(
    (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0); over = :sites
)
include("shared/export_all.jl")
end

@testitem "EnsembleBatched: a masked domain equals solo runs (host)" setup = [
    CP_batched, CP_masked,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    alg = CheckerboardCPM()
    d = (60, 60)
    disc = mk_disc(d, 27)
    still = falses(d)                       # frozen sites of the user, inside the domain
    still[28:32, 20:40] .= true
    in_disc = OnIndices(x -> disc[x...])
    R, N = 5, 8
    lats = (
        "square" => Lattice(d; domain = disc),
        "closed" => Lattice(d; domain = disc, boundary = Closed()),
        "hexagonal" => Lattice(d; domain = in_disc, geometry = Hexagonal()),
    )
    @testset "$name, frozen = $(frozen !== nothing), workgroup $G" for (name, lat) in lats,
            frozen in (nothing, still), G in (0, 64, 16)

        probs = mk_replicas(mk_problem(lat; frozen), R)
        B = host_batch(probs, alg; group = G, fuse = 1, observe = (; medium = MK_MEDIUM))
        @test B.phases && B.whole
        mask = B.integs[1].ctx.lattice.mask
        @test mask == lat.mask && all(ig -> ig.ctx.lattice.mask === mask, B.integs)
        # the frozen masks lie in the records, S bytes apart
        base = UInt(pointer(B.integs[1].ctx.mobility.frozen))
        for (r, ig) in enumerate(B.integs)
            @test UInt(pointer(ig.ctx.mobility.frozen)) - base == (r - 1) * B.m.S
        end
        nosave = (; save_start = false, save_everystep = false)
        solos = [host_solo(q, alg; nosave...) for q in probs]
        medium = [Int[] for _ in probs]
        for _ in 1:N
            CP._bstep!(B)
            for (s, v) in zip(solos, medium)
                step!(s)
                push!(v, count(disc .& (s.state.ownership .== 0)))
            end
        end
        observed = CP._batch_observed(B.observer, B.integs)
        for (r, (b, s)) in enumerate(zip(B.integs, solos))
            @test b.state.ownership == s.state.ownership != probs[r].u0.ownership
            @test b.state.cell.volume == s.state.cell.volume
            @test b.stats.committed == s.stats.committed > 0
            @test all(b.state.ownership[.!disc] .== 0)
            @test observed(r).medium == medium[r]
        end
        @test allunique([b.state.ownership for b in B.integs])
    end
end

@testitem "EnsembleBatched: trajectories on other lattices are refused" setup = [
    CP_batched, CP_masked,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    cpu = KernelAbstractions.CPU()
    alg = CheckerboardCPM()
    d = (60, 60)
    disc = mk_disc(d, 27)
    less = copy(disc)
    less[findfirst(less)] = false
    first_ = mk_problem(Lattice(d; domain = disc))
    @testset "$name" for (name, lat) in (
            "one site of the domain" => Lattice(d; domain = less),
            "no domain" => Lattice(d),
            "another boundary" => Lattice(d; domain = disc, boundary = Closed()),
            "another geometry" =>
                Lattice(d; domain = OnIndices(x -> disc[x...]), geometry = Hexagonal()),
        )
        other = mk_problem(lat)
        for probs in ([first_, other], [other, first_], [first_, first_, other])
            err = try
                host_batch(probs, alg)
                nothing
            catch e
                e
            end
            @test err isa CP._BatchIneligible
            @test occursin("lattice differs from the first's", sprint(showerror, err))
        end
    end
    # an equal domain in an array of its own shares the first one's copy
    same = mk_problem(Lattice(d; domain = copy(disc)))
    @test same.lattice.mask !== first_.lattice.mask
    B = host_batch([first_, same], alg)
    @test B.integs[2].ctx.lattice.mask === B.integs[1].ctx.lattice.mask
    # one copy per arena; and no copy without a mask
    a, b = CP._arena_records(nothing, 2, 0, first_.lattice)
    dev = CP._alloc_lattice(a, cpu, first_.lattice)
    @test CP._alloc_lattice(b, cpu, same.lattice) === dev
    plain = Lattice(d)
    u = only(CP._arena_records(nothing, 1, 0, plain))
    @test CP._alloc_lattice(u, cpu, plain) === plain
    @test CP._alloc_lattice(nothing, cpu, plain) === plain
    # control: with a copy of the mask for each trajectory, the check of the launch
    # arguments refuses the batch
    S = B.m.S
    arena = HostArena(zeros(UInt8, 2S))
    igs = map(enumerate([first_, same])) do (r, q)
        CP._arena_init(
            q, alg, CP._ArenaAlloc(arena, (r - 1) * S, S);
            save_start = false, save_everystep = false, save_end = false
        )
    end
    @test igs[1].ctx.lattice.mask !== igs[2].ctx.lattice.mask
    @test_throws "outside the batch's arena" CP._batch_check(igs, arena, S, cpu)
end

@testitem "EnsembleBatched on the device: a masked domain equals solo runs" setup = [
    CP_gpu, CP_masked,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    CP = CorePotts
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM(; proposal = Moore(1))
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    # 96² in one workgroup; 288² (1296 blocks) with one launch per phase
    @testset "$(n)², workgroup $G" for (n, G) in ((96, -1), (96, 0), (288, -1))
        d = (n, n)
        disc = mk_disc(d, d[1] ÷ 2 - 4)
        lat = Lattice(d; domain = disc)
        probs = mk_replicas(mk_problem(lat; T = Float32), 8)
        B = CP._batch_build(
            probs, alg; backend, nosave..., group = G, observe = (; medium = MK_MEDIUM)
        )
        @test B.phases && B.whole && (B.G > 0) == (G == -1 && d[1] == 96)
        mask = B.integs[1].ctx.lattice.mask
        @test PottsDevices.on_device() && !(mask isa Array)
        @test all(ig -> ig.ctx.lattice.mask === mask, B.integs)
        N = 10
        foreach(_ -> CP._bstep!(B), 1:N)
        observed = CP._batch_observed(B.observer, B.integs)
        for (r, q) in enumerate(probs)
            s = init(q, alg; backend, nosave...)
            foreach(_ -> step!(s), 1:N)
            b = B.integs[r]
            σ = Array(b.state.ownership)
            @test σ == Array(s.state.ownership) != q.u0.ownership
            @test b.stats.committed == s.stats.committed
            @test observed(r).medium[N] == count(disc .& (σ .== 0))
            @test all(σ[.!disc] .== 0)
        end
        C = CP._batch_build(probs, alg; backend, nosave..., group = G)
        stepped(B) = @allocated CP._bstep!(B)
        foreach(_ -> stepped(C), 1:3)
        @test stepped(C) == 0
    end
    # through `solve`: batches at once (each arena with a mask of its own), the default
    # ensemble, and a trajectory with another domain
    d = (288, 288)
    disc = mk_disc(d, 140)
    prob = mk_problem(Lattice(d; domain = disc); T = Float32, tspan = (0, 6))
    last_sites(s, ctx) = (Array(s.u[end].ownership), false)
    ens = EnsembleProblem(prob; output_func = last_sites)
    kw = (; backend, trajectories = 6, save_everystep = false)
    ref = solve(ens, alg, EnsembleSerial(); kw...)
    @test solve(ens, alg, EnsembleBatched(); kw...).u == ref.u
    Bs = CP._batch_builds(
        k -> (remake(prob; replica = prob.replica + UInt32(k)), (;)), 6, alg; queues = 2,
        backend, nosave...
    )
    @test length(Bs) == 2
    @test Bs[1].integs[1].ctx.lattice.mask !== Bs[2].integs[1].ctx.lattice.mask
    less = copy(disc)
    less[findfirst(less)] = false
    other = mk_problem(Lattice(d; domain = less); T = Float32, tspan = (0, 6))
    mixed = EnsembleProblem(
        prob; prob_func = (q, ctx) -> ctx.sim_id == 5 ? other : q, ens.output_func
    )
    @test_throws "lattice differs from the first's" solve(
        mixed, alg, EnsembleBatched(); kw...
    )
    back = solve(mixed, alg, EnsembleBatched(; fallback = true); kw...)
    @test back.u == solve(mixed, alg, EnsembleSerial(); kw...).u
end
