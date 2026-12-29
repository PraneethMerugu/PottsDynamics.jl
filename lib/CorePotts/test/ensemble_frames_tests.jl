# Frames of a batch (`FrameWritingCallback` in `EnsembleBatched`, frames_batch.jl): each
# trajectory's file holds the frames of its solo run, whatever the launches, the layout of
# the host buffers and the trajectory's own times and leaves; a trajectory that ends early
# writes its last frame at its end; and a failure, a stop or an interrupt closes every
# writer. The batches run on the host (`host_batch` of CP_batched); the device runs are at
# the end.

@testsetup module CP_batch_frames
using CorePotts, JLD2
using SciMLBase: SciMLBase, remake

leaves(u::CPMState) = (
    u.ownership, values(u.cell)..., values(u.site)..., values(u.model)...,
    values(u.history)...,
)
same_state(a, b) = keys(a.cell) == keys(b.cell) && keys(a.site) == keys(b.site) &&
    keys(a.model) == keys(b.model) && all(map(isequal, leaves(a), leaves(b)))
# the frames of a directory: their MCS and their states
function frames_of(path)
    f = PottsFrames(path)
    x = (copy(f.t), collect(f))
    close(f)
    return x
end
same_frames(a, b) = a[1] == b[1] && all(map(same_state, a[2], b[2]))

# keeps copies of its frames, counts its openings and closings, and fails at MCS `fail_at`
mutable struct CountingFrames <: AbstractFrameWriter
    fail_at::Int
    delay::Float64
    t::Vector{Int}
    u::Vector{Any}
    kinds::Set{DataType}
    opened::Int
    closed::Int
end
function CountingFrames(; fail_at = -1, delay = 0.0)
    return CountingFrames(fail_at, delay, Int[], Any[], Set{DataType}(), 0, 0)
end
CorePotts.open_frames!(w::CountingFrames, u) = (w.opened += 1; nothing)
function CorePotts.write_frame!(w::CountingFrames, t, u)
    w.delay > 0 && sleep(w.delay)
    t == w.fail_at && error("disk full at MCS $t")
    push!(w.t, t)
    push!(w.u, deepcopy(u))
    foreach(a -> a === nothing || push!(w.kinds, typeof(a)), leaves(u))
    return nothing
end
Base.close(w::CountingFrames) = (w.closed += 1; nothing)

include("shared/export_all.jl")
end

@testitem "EnsembleBatched: each trajectory's frames are its solo run's" setup = [
    CP_batched, CP_batch_frames,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    d = (60, 60)
    σ, kinds = blocks(d, 5)
    free = merge(gg_params(), (; λ = 0.0))
    # site and model arrays that no kernel writes: a frame must carry them too
    u0(r) = initial_state(
        σ, kinds; site = (; c = fill(Float32(r), d)), model = (; m = [2.5 + r])
    )
    lat = Lattice(d)
    alg = CheckerboardCPM()
    prob(r) = PottsProblem(GG, u0(r), lat, (0, 24), free; seed = 7, replica = UInt32(r))
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    # own times and leaves per trajectory, and one that writes nothing
    sets = [
        (; saveat = 6), (; saveat = [3, 5, 11, 24]), nothing,
        (; saveat = [4], save_start = false, save_end = false), (;),
        (; saveat = 8, save_idxs = [:ownership, :volume]),
    ]
    same = [(; saveat = 5) for _ in 1:6]
    owns = [(; saveat = 5, save_idxs = [:ownership]) for _ in 1:6]
    late = [(; saveat = 5, save_idxs = [:m]) for _ in 1:6]
    mktempdir() do dir
        with_frames(kws, name) = map(enumerate(kws)) do (r, kw)
            kw === nothing && return prob(r)
            w = FrameFile(joinpath(dir, "$name$r"))
            return remake(prob(r); callback = FrameWritingCallback(w; kw...))
        end
        for (name, kws, whole) in (
                    ("own", sets, true), ("same", same, true), ("ownership", owns, false),
                    ("model", late, false),
                ), (G, K) in ((0, 1), (64, 8))
            @testset "$name, workgroup $G, $K MCS per launch" begin
                foreach(q -> solve(q, alg; nosave...), with_frames(kws, "solo"))
                B = host_batch(with_frames(kws, "batch"), alg; group = G, fuse = K)
                bf = B.frames
                @test all(ig -> isempty(ig.callbacks), B.integs)
                sols = CP._batch_solve!(B)
                @test all(s -> s.retcode == ReturnCode.Success, sols)
                @test (bf.stride == bf.S) == whole
                @test bf.session === nothing
                @test all(e -> e.fw.session === nothing, bf.entries)
                for r in eachindex(kws)
                    kws[r] === nothing && continue
                    a = frames_of(joinpath(dir, "batch$r"))
                    b = frames_of(joinpath(dir, "solo$r"))
                    @test same_frames(a, b) && !isempty(a[1])
                    :ownership in get(kws[r], :save_idxs, [:ownership]) &&
                        @test a[2][end].ownership isa Matrix{Int32}
                end
                # negative control: another trajectory's frames differ
                x, y = (frames_of(joinpath(dir, "batch$r")) for r in (1, 2))
                @test !same_frames(x, y)
            end
        end
    end
    # frames bound the MCS of one launch, and a slow writer sees no buffer reused
    ws = [CountingFrames(; delay = 0.005) for _ in 1:3]
    qs = [
        remake(prob(r); callback = FrameWritingCallback(w; saveat = 3 * r))
            for (r, w) in enumerate(ws)
    ]
    B = host_batch(qs, alg; group = 64, fuse = 8)
    CP._batch_solve!(B)
    for (r, w) in enumerate(ws)
        ref = solve(prob(r), alg; saveat = 3 * r)
        @test w.t == ref.t && all(map(same_state, w.u, ref.u))
        @test (w.opened, w.closed) == (1, 1)
        # plain arrays, which a file format stores as such
        @test Matrix{Int32} in w.kinds && all(T -> T <: Array, w.kinds)
    end
    # two writers of one trajectory
    a, b = CountingFrames(), CountingFrames()
    both = CallbackSet(
        FrameWritingCallback(a; saveat = 12), FrameWritingCallback(b; saveat = 8)
    )
    CP._batch_solve!(host_batch([remake(prob(1); callback = both)], alg; group = 64))
    @test a.t == [0, 12, 24] && b.t == [0, 8, 16, 24]
    # no leaves at all: empty frames at the right times, and empty buffers, never pinned
    w = CountingFrames()
    cb = FrameWritingCallback(w; saveat = 12, save_idxs = Symbol[])
    B = host_batch([remake(prob(1); callback = cb)], alg; group = 64)
    CP._batch_solve!(B)
    @test w.t == [0, 12, 24] && B.frames.span == B.frames.stride == 0
    @test all(u -> u.ownership === nothing && isempty(u.cell), w.u)
    # without frames, the batch has none
    @test host_batch([prob(1)], alg; group = 64).frames === nothing
end

# 2D and 3D, regions that are one run of memory and gathered ones, regions of whole and of
# selected leaves, and trajectories of one batch with different regions, with none and with
# two writers
@testitem "EnsembleBatched: the frames of a region are the solo run's" setup = [
    CP_batched, CP_batch_frames,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    alg = CheckerboardCPM(; proposal = Moore(1))
    function problem(d, side)
        σ, kinds = blocks(d, side)
        n = length(kinds)
        c = rand(Float32, d)
        u0 = initial_state(
            σ, kinds;
            site = (; c, coarse = rand(Float32, 4, 4)), shapes = (; coarse = (4, 4)),
            cell = (; w = rand(Float32, 2, n)), model = (; m = [2.5]),
            history = (; h = CP.history_buffer(c, 2))
        )
        # no volume term, so a run does not depend on the order of the work items
        p = merge(gg_params(), (; λ = 0.0))
        push = Phases(; end_mcs = (HistoryPush(:h => (:site, :c)),))
        f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases = push)
        return PottsProblem(f, u0, Lattice(d), (0, 6), p; contact = Moore(1), seed = 7)
    end
    cut(a, region) = collect(view(a, region...))
    # the sites `region` of a whole frame: the oracle
    function cut_state(u, region)
        σ = u.ownership === nothing ? nothing : cut(u.ownership, region)
        site = NamedTuple{keys(u.site)}(
            map(k -> k === :c ? cut(u.site.c, region) : u.site[k], keys(u.site))
        )
        history = map(h -> cut(h, (region..., :)), u.history)
        return CPMState(σ, u.cell; site, model = u.model, history)
    end
    same_type(a, b) = typeof(a) === typeof(b) && same_state(a, b)
    d2, d3 = (60, 60), (24, 24, 24)
    # (the lattice, its cells' side, each trajectory's callback keywords)
    cases = [
        (d2, 5, [(; region = (:, 7)) for _ in 1:3]),
        (d2, 5, [(; region = (1:3:60, 2:3:60), save_idxs = [:ownership]) for _ in 1:3]),
        (
            d2, 5, [
                (; region = (:, 7)), (;), (; region = (8, 3:9), save_idxs = [:c, :volume]),
                (; region = (8, 3:9)), (; save_idxs = [:ownership]), (; region = (5, 5)),
            ],
        ),
        (d3, 6, [(; region = (:, :, 12)) for _ in 1:3]),
        (d3, 6, [(; region = (1:4:24, 1:4:24, 1:4:24)), (; region = (:, 12, :))]),
    ]
    for (d, side, kws) in cases
        base = problem(d, side)
        for (G, K) in ((0, 1), (64, 8))
            ws = [CountingFrames() for _ in kws]
            qs = map(enumerate(kws)) do (r, kw)
                cb = FrameWritingCallback(ws[r]; saveat = r == 2 ? 3 : 2, kw...)
                return remake(base; replica = UInt32(r), callback = cb)
            end
            B = host_batch(qs, alg; group = G, fuse = K)
            CP._batch_solve!(B)
            bf = B.frames
            whole = count(kw -> !haskey(kw, :region), kws)
            @test length(bf.rs) == whole && (bf.span == 0) == (whole == 0)
            for (r, kw) in enumerate(kws)
                q = remake(qs[r]; callback = nothing)
                rest = Base.structdiff(kw, NamedTuple{(:region,)})
                ref = solve(q, alg; saveat = r == 2 ? 3 : 2, rest...)
                region = get(kw, :region, map(_ -> :, d))
                @test ws[r].t == ref.t && (ws[r].opened, ws[r].closed) == (1, 1)
                @test all(map((a, u) -> same_type(a, cut_state(u, region)), ws[r].u, ref.u))
                # the solo run's frames of the region
                w = CountingFrames()
                cb = FrameWritingCallback(w; saveat = r == 2 ? 3 : 2, kw...)
                solve(q, alg; save_everystep = false, callback = cb)
                @test w.t == ws[r].t && all(map(same_type, w.u, ws[r].u))
            end
            # negative control: another time's frame differs
            @test !same_state(ws[1].u[1], ws[1].u[end])
        end
    end
    # the host buffers hold the region only, not the arena
    q = problem(d3, 6)
    framed(; kw...) = map(1:3) do r
        cb = FrameWritingCallback(CountingFrames(); saveat = 3, kw...)
        return remake(q; replica = UInt32(r), callback = cb)
    end
    slab(; kw...) = (B = host_batch(framed(; kw...), alg); CP._batch_solve!(B); B.frames)
    bf = slab(; region = (:, :, 12), save_idxs = [:ownership])
    pad = 256
    @test 3 * 4 * 24^2 <= bf.nbytes <= 3 * (4 * 24^2 + pad)
    @test slab().nbytes > 20 * bf.nbytes
    # equal regions share their cuts
    @test allequal(map(e -> objectid(e.cuts), bf.entries))
    # two writers of one trajectory: a plane and the whole state
    a, b = CountingFrames(), CountingFrames()
    both = CallbackSet(
        FrameWritingCallback(a; saveat = 3, region = (:, :, 12)),
        FrameWritingCallback(b; saveat = 2)
    )
    CP._batch_solve!(host_batch([remake(q; callback = both)], alg; group = 64))
    @test a.t == [0, 3, 6] && b.t == [0, 2, 4, 6]
    @test same_type(a.u[3], cut_state(b.u[4], (:, :, 12)))
    # no leaves: empty frames and an empty buffer
    w = CountingFrames()
    cb = FrameWritingCallback(w; saveat = 3, region = (:, :, 12), save_idxs = Symbol[])
    B = host_batch([remake(q; callback = cb)], alg)
    CP._batch_solve!(B)
    @test w.t == [0, 3, 6] && B.frames.nbytes == 0
    # a region that does not fit: refused before a writer opens, and nothing stays claimed
    ws = [CountingFrames(), CountingFrames()]
    qs = map(ws, ((:, :, 12), (:, :, 25))) do w, region
        remake(q; callback = FrameWritingCallback(w; saveat = 3, region))
    end
    B = host_batch(qs, alg)
    @test_throws "outside" CP._batch_solve!(B)
    @test all(w -> w.opened == 0, ws)
    @test all(e -> e.fw.session === nothing, B.frames.entries)
end

@testitem "EnsembleBatched: a region of runs that end early or fail" setup = [
    CP_batched, CP_batch_frames,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    σ, kinds = blocks((60, 60), 5)
    p(T) = merge(gg_params(), (; λ = 0.0, T))
    base = PottsProblem(
        GG, initial_state(σ, kinds), Lattice((60, 60)), (0, 24), p(10.0); seed = 7
    )
    alg = CheckerboardCPM()
    medium = CP.BatchObservable{Int32}(
        (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0); over = :sites
    )
    # trajectory r ends at MCS 5r (r = 1, 2), the third at the end of the run
    rule(v, p, mcs) = mcs >= 5 * (p.T - 9)
    region = (2:3:60, 7)
    framed(ws) = map(enumerate(ws)) do (r, w)
        q = remake(base; replica = UInt32(r), p = p(r == 3 ? 100.0 : 9.0 + r))
        return remake(q; callback = FrameWritingCallback(w; saveat = 4, region))
    end
    ws = [CountingFrames() for _ in 1:3]
    qs = framed(ws)
    B = host_batch(qs, alg; group = 64, fuse = 8, observe = (; medium), stop = rule)
    CP._batch_solve!(B)
    @test [w.t for w in ws] == [[0, 4, 5], [0, 4, 8, 10], 0:4:24]
    for (q, w) in zip(qs, ws)
        ref = solve(remake(q; callback = nothing), alg; saveat = 1)
        @test all(map((t, u) -> u.ownership == ref(t).ownership[region...], w.t, w.u))
    end
    # a writer that fails, and a batch that is given up
    ws = [CountingFrames(; fail_at = r == 2 ? 8 : -1) for r in 1:3]
    B = host_batch(framed(ws), alg; group = 64, fuse = 4)
    @test_throws FrameWriteError CP._batch_solve!(B)
    @test all(w -> (w.opened, w.closed) == (1, 1), ws) && B.frames.session === nothing
    @test all(e -> e.fw.session === nothing, B.frames.entries)
    ws = [CountingFrames() for _ in 1:3]
    B = host_batch(framed(ws), alg)
    CP._start_batch_frames!(B.frames)
    CP._abort_batch_frames!(B.frames)
    @test all(w -> w.t == [0] && w.closed == 1, ws)
end

@testitem "EnsembleBatched: ZarrFrames of a batch are its solo runs'" setup = [
    CP_batched, CP_batch_frames,
] tags = [:corepotts, :sciml] begin
    using ZarrCore, ZarrZstd
    σ, kinds = blocks((60, 60), 5)
    free = merge(gg_params(), (; λ = 0.0))
    base = PottsProblem(
        GG, initial_state(σ, kinds), Lattice((60, 60)), (0, 24), free; seed = 7
    )
    alg = CheckerboardCPM()
    mktempdir() do dir
        for (k, region) in enumerate((nothing, (:, 7), (1:3:60, 1:3:60)))
            runs(name) = map(1:3) do r
                w = ZarrFrames(joinpath(dir, "$name$k-$r.zarr"))
                cb = FrameWritingCallback(w; saveat = 4 * r, region)
                return remake(base; replica = UInt32(r), callback = cb)
            end
            foreach(q -> solve(q, alg; save_everystep = false), runs("solo"))
            CorePotts._batch_solve!(host_batch(runs("batch"), alg; group = 64, fuse = 8))
            read(name) = [frames_of(joinpath(dir, "$name$k-$r.zarr")) for r in 1:3]
            xs, ys = read("batch"), read("solo")
            @test all(map(same_frames, xs, ys)) && [length(x[1]) for x in xs] == [7, 4, 3]
            @test !same_state(xs[1][2][end], xs[2][2][end])     # negative control
        end
    end
end

# A writer that keeps an array of a frame must read the slab's memory, not freed memory. The
# check is the memory itself: a freed slab is taken by the allocations that follow (the same
# size, other bytes).
@testitem "EnsembleBatched: a kept frame array keeps its buffer alive" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    d = (64, 64)
    nb = 4 * prod(d)
    # the slice of a slab whose bytes are all `k`, with nothing else that holds the slab
    @noinline function kept(keep::F, k) where {F}
        arena = HostArena(zeros(UInt8, nb))
        bytes = fill(UInt8(k), nb)
        src = CP._arena_slice_array(arena, Int32, d, 0)
        return keep(CP.Adapt.adapt(CP._SlabFrame(arena, bytes, 0), src))
    end
    value(k) = reinterpret(Int32, fill(UInt8(k), 4))[1]
    # the same for an array of a `region`, which is packed after byte 0
    @noinline function packed(keep::F, k) where {F}
        b = CP._SlabPack(fill(UInt8(k), nb), 0)
        return keep(CP._host_buffer(b, Int32, d))
    end
    for make in (kept, packed), keep in (identity, vec, h -> reshape(h, 32, 128))
        hs = [make(keep, k) for k in 1:100]
        @test all(h -> h isa Array{Int32}, hs)
        for _ in 1:3
            GC.gc()
            junk = [fill(0xff, nb) for _ in 1:200]
            @test all(k -> all(==(value(k)), hs[k]), 1:100)
            @test all(j -> j[1] == 0xff, junk)
        end
    end
end

@testitem "EnsembleBatched: frames of trajectories that end early" setup = [
    CP_batched, CP_batch_frames,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    σ, kinds = blocks((60, 60), 5)
    p(T, λ = 0.0) = merge(gg_params(), (; λ, T))
    base = PottsProblem(
        GG, initial_state(σ, kinds), Lattice((60, 60)), (0, 24), p(10.0); seed = 7
    )
    alg = CheckerboardCPM()
    medium = CP.BatchObservable{Int32}(
        (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0); over = :sites
    )
    # trajectory r ends at MCS 5r (r = 1, 2), the third at the end of the run
    rule(v, p, mcs) = mcs >= 5 * (p.T - 9)
    for K in (1, 8)
        ws = [CountingFrames() for _ in 1:3]
        qs = map(1:3) do r
            cb = FrameWritingCallback(ws[r]; saveat = 4)
            q = remake(base; replica = UInt32(r), p = p(r == 3 ? 100.0 : 9.0 + r))
            return remake(q; callback = cb)
        end
        B = host_batch(qs, alg; group = 64, fuse = K, observe = (; medium), stop = rule)
        sols = CP._batch_solve!(B)
        @test [s.retcode for s in sols] ==
            [ReturnCode.Terminated, ReturnCode.Terminated, ReturnCode.Success]
        # no frame past the end, and the last one at the end
        @test [w.t for w in ws] == [[0, 4, 5], [0, 4, 8, 10], 0:4:24]
        for (q, w) in zip(qs, ws)
            ref = solve(remake(q; callback = nothing), alg; saveat = 1)
            @test all(map((t, u) -> same_state(u, ref(t)), w.t, w.u))
        end
    end
    # a failed status and `maxiters`: the frames of the solo runs. A solo run on the CPU
    # finds the NaN energy after MCS 1 and a batch at its next save (#375): the save at
    # MCS 1 gives both the same end.
    for (λ, kw) in ((NaN, (;)), (0.0, (; maxiters = 7, verbose = false)))
        make() = CountingFrames()
        run(w, r) = remake(
            base; replica = UInt32(r), p = p(10.0, r == 2 ? λ : 0.0),
            callback = FrameWritingCallback(w; saveat = 5), saveat = [1, 6]
        )
        ws, vs = [make() for _ in 1:2], [make() for _ in 1:2]
        sols = CP._batch_solve!(
            host_batch([run(w, r) for (r, w) in enumerate(ws)], alg; run = kw, group = 64)
        )
        refs = [solve(run(v, r), alg; kw...) for (r, v) in enumerate(vs)]
        @test [s.retcode for s in sols] == [s.retcode for s in refs]
        @test sols[2].retcode != ReturnCode.Success
        for (w, v) in zip(ws, vs)
            @test w.t == v.t && all(map(same_state, w.u, v.u)) && w.closed == 1
        end
    end
end

@testitem "EnsembleBatched: a failure closes every frame writer" setup = [
    CP_batched, CP_batch_frames,
] tags = [:corepotts, :sciml] begin
    CP = CorePotts
    σ, kinds = blocks((60, 60), 5)
    free = merge(gg_params(), (; λ = 0.0))
    prob(r; tf = 24) = PottsProblem(
        GG, initial_state(σ, kinds), Lattice((60, 60)), (0, tf), free; seed = 7,
        replica = UInt32(r)
    )
    alg = CheckerboardCPM()
    framed(ws; kw...) = [
        remake(prob(r; kw...); callback = FrameWritingCallback(w; saveat = 5))
            for (r, w) in enumerate(ws)
    ]
    batch(qs; kw...) = host_batch(qs, alg; group = 64, fuse = 4, kw...)
    released(B) = B.frames.session === nothing &&
        all(e -> e.fw.session === nothing, B.frames.entries)
    @testset "a writer that fails stops the batch" begin
        ws = [CountingFrames(; fail_at = r == 2 ? 10 : -1) for r in 1:3]
        B = batch(framed(ws))
        err = try
            CP._batch_solve!(B)
        catch e
            e
        end
        @test err isa FrameWriteError
        @test occursin("disk full at MCS 10", sprint(showerror, err))
        @test all(w -> (w.opened, w.closed) == (1, 1), ws) && released(B)
        @test ws[2].t == [0, 5]
        @test ws[1].t[1:3] == [0, 5, 10]
    end
    thrown(f) = try
        f()
        nothing
    catch e
        e
    end
    @testset "a run that fails: the files are closed and can be written again" begin
        # a host phase, which `solve` refuses in a batch, throws in MCS 12
        boom = HostPhase((c, st, p, ctx, mcs) -> mcs == 11 && error("boom at MCS $mcs"))
        f = CPMFunction(
            gg_delta_H; temperature = gg_temperature, phases = Phases(; after_mcs = (boom,))
        )
        mktempdir() do dir
            files() = [FrameFile(joinpath(dir, "t$r"); checkpoint = 2) for r in 1:3]
            for (model, at) in ((f, [0, 5, 10]), (GG, [0, 5, 10, 15, 20, 24]))
                B = batch([remake(q; f = model) for q in framed(files())])
                err = thrown(() -> CP._batch_solve!(B))
                @test (err === nothing) == (model === GG)
                model === GG || @test occursin("boom", sprint(showerror, err))
                @test released(B)
                @test all(r -> frames_of(joinpath(dir, "t$r"))[1] == at, 1:3)
            end
        end
    end
    @testset "a start that fails opens nothing for good" begin
        mktempdir() do dir
            path(r) = joinpath(dir, "t$r")
            # two trajectories with one path: the second is refused, the first is closed
            B = batch(framed([FrameFile(path(1)), FrameFile(path(1))]))
            @test thrown(() -> CP._batch_solve!(B)) isa ArgumentError
            @test released(B)
            # one callback for two trajectories
            cb = FrameWritingCallback(FrameFile(path(1)); saveat = 5)
            B = batch([remake(prob(r); callback = cb) for r in 1:2])
            err = thrown(() -> CP._batch_solve!(B))
            @test err isa ArgumentError && occursin("its own callback", err.msg)
            @test released(B)
            # both are free again
            CP._batch_solve!(batch([remake(prob(1); callback = cb)]))
            @test frames_of(path(1))[1] == [0, 5, 10, 15, 20, 24]
        end
        # a solo run cannot take the callback of a batch that writes
        ws = [CountingFrames()]
        qs = framed(ws)
        B = batch(qs)
        CP._start_batch_frames!(B.frames)
        @test thrown(() -> init(only(qs), alg)) isa ArgumentError
        CP._abort_batch_frames!(B.frames)
        @test released(B) && ws[1].t == [0] && ws[1].closed == 1
    end
    @testset "a batch that another one stops" begin
        # stopped before its start: no writer is opened
        ws = [CountingFrames() for _ in 1:2]
        B = batch(framed(ws))
        @test isempty(CP._batch_solve!(B, Threads.Atomic{Bool}(true)))
        @test all(w -> w.opened == 0, ws) && released(B)
        # batches at once: a writer of one fails, and the other, a long run, stops
        long = [CountingFrames() for _ in 1:2]
        bad = [CountingFrames(; fail_at = 10)]
        Bs = [batch(framed(long; tf = 10^7)), batch(framed(bad; tf = 10^7))]
        err = thrown(() -> CP._batch_solve!(Bs))
        @test err isa TaskFailedException && root_cause(err) isa FrameWriteError
        @test all(w -> (w.opened, w.closed) == (1, 1), [long; bad]) && all(released, Bs)
    end
    @testset "an interrupt" begin
        ws = [CountingFrames() for _ in 1:2]
        Bs = [batch([q]) for q in framed(ws; tf = 10^7)]
        t = Threads.@spawn CP._batch_solve!(Bs)
        @test timedwait(() -> all(w -> length(w.t) > 2, ws), 120) === :ok
        schedule(t, InterruptException(); error = true)
        @test timedwait(() -> istaskdone(t), 120) === :ok
        @test istaskfailed(t) && t.result isa InterruptException
        @test all(w -> (w.opened, w.closed) == (1, 1), ws) && all(released, Bs)
    end
    @testset "another callback in a later trajectory" begin
        other = DiscreteCallback((u, t, i) -> false, i -> nothing)
        q = framed([CountingFrames()])
        err = thrown(() -> batch([q; remake(prob(2); callback = other)]))
        @test err isa CP._BatchIneligible && occursin("FrameWritingCallback", err.msg)
    end
end

@testitem "EnsembleBatched on the device: frames equal solo runs" setup = [
    CP_gpu, CP_batch_frames,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    using CorePotts: EVENT_DIVIDE, EVENT_REMOVE, EVENT_NONE
    CP = CorePotts
    backend = PottsDevices.device_backend()
    σ, kinds = blocks((96, 96), 6)
    # no volume term, so a run does not depend on the order of the work items
    p = (; J = SMatrix{3, 3, Float32}(gg_params().J), λ = 0.0f0, V0 = 36.0f0, T = 10.0f0)
    # divisions of the odd cells and removals, at two MCS each
    trigger(st, p, ctx, key, mcs, c) =
        mcs % 8 == 3 && isodd(c) && st.cell.volume[c] >= 4 ? EVENT_DIVIDE :
        mcs % 8 == 6 && c % 5 == 0 ? EVENT_REMOVE : EVENT_NONE
    lc = Lifecycle(trigger)
    gg(; kw...) = CPMFunction(
        gg_delta_H; temperature = gg_temperature, commit! = gg_commit!, kw...
    )
    lat = Lattice((96, 96))
    n = length(kinds)
    u0 = initial_state(
        σ, kinds; site = (; c = fill(1.5f0, 96, 96)), cell = CP.init_moments(σ, lat, n)
    )
    prob(f) = PottsProblem(f, with_capacity(u0, 3n), lat, (0, 20), p; seed = 2)
    alg = CheckerboardCPM(; proposal = Moore(1))
    kw = (; backend, trajectories = 9, saveat = [5])
    mktempdir() do dir
        # the same user code for every ensemble algorithm
        function run(f, name, ens; sets = (;), k...)
            function prob_func(q, ctx)
                w = FrameFile(joinpath(dir, "$name$(ctx.sim_id)"); checkpoint = 3)
                saveat = isodd(ctx.sim_id) ? 4 : [3, 10, 20]
                return remake(q; callback = FrameWritingCallback(w; saveat, sets...))
            end
            sol = solve(EnsembleProblem(prob(f); prob_func), alg, ens; kw..., k...)
            @test all(s -> s.t == [0, 5, 20] && s.retcode == ReturnCode.Success, sol.u)
            return [frames_of(joinpath(dir, "$name$r")) for r in 1:9], sol
        end
        equal(a, b) = all(map(same_frames, a, b))
        for (f, sets) in (
                (gg(), (;)), (gg(), (; save_idxs = [:volume])), (gg(; lifecycle = lc), (;)),
                # a direct copy and a gather
                (gg(), (; region = (:, 40))), (gg(; lifecycle = lc), (; region = (:, 40))),
                (gg(), (; region = (1:4:96, 2:4:96))),
                (
                    gg(; lifecycle = lc),
                    (; region = (8, 3:90), save_idxs = [:ownership, :c]),
                ),
            )
            ref, solo = run(f, "solo", EnsembleSerial(); sets)
            @test ref[1][1] == 0:4:20 && ref[2][1] == [0, 3, 10, 20]
            @test !same_frames(ref[1], ref[3])          # negative control
            f.lifecycle === nothing || @test all(solo.u) do s
                l = s.stats.lifecycle
                l.divisions > 0 && l.removals > 0
            end
            @test equal(run(f, "threads", EnsembleThreads(); sets)[1], ref)
            x, sol = run(f, "batch", EnsembleBatched(); sets)
            @test equal(x, ref)
            isempty(sets) && @test same_state(x[1][2][end], sol.u[1].u[end])
            @test equal(run(f, "one", EnsembleBatched(); sets, devices = [1])[1], ref)
            # rounds of a batch, and two shards with a writer task each
            @test equal(run(f, "rounds", CP.EnsembleBatched(false, false, 4); sets)[1], ref)
            two = CP._Sharded(EnsembleBatched(), [1, 1])
            @test equal(run(f, "shards", two; sets)[1], ref)
        end
        # no leaves: the empty host buffers are not pinned
        # (own names: a `w` here would be the `w` that `prob_func` sets on several tasks)
        bare = CountingFrames()
        none = FrameWritingCallback(bare; saveat = 10, save_idxs = Symbol[])
        q = remake(prob(gg()); callback = none)
        CP._batch_solve!(CP._batch_build([q], alg; backend))
        @test bare.t == [0, 10, 20] && bare.closed == 1
        # both layouts of the host buffers ran: whole records, and the state's range
        for (f, whole) in ((gg(), true), (gg(; lifecycle = lc), false))
            cb = FrameWritingCallback(CountingFrames(); saveat = 10)
            B = CP._batch_build([remake(prob(f); callback = cb)], alg; backend)
            CP._batch_solve!(B)
            @test (B.frames.stride == B.frames.S) == whole
        end
        # one launch per phase
        big = remake(prob(gg()); tspan = (0, 6))
        qs(name) = map(1:5) do r
            cb = FrameWritingCallback(FrameFile(joinpath(dir, "$name$r")); saveat = 2)
            return remake(big; replica = UInt32(r), callback = cb)
        end
        nosave = (; backend, save_start = false, save_everystep = false)
        foreach(q -> solve(q, alg; nosave...), qs("s"))
        ks = qs("b")
        Bs = CP._batch_builds(k -> (ks[k], (;)), 5, alg; queues = 1, group = 0, nosave...)
        CP._batch_solve!(Bs)
        @test all(1:5) do r
            same_frames(frames_of(joinpath(dir, "b$r")), frames_of(joinpath(dir, "s$r")))
        end
        # regions against the saves of the solution, through the default ensemble: a plane,
        # a strided one and the whole lattice in one batch
        regions = [(:, 40), (1:4:96, 2:4:96), nothing]
        function cut(q, ctx)
            file = FrameFile(joinpath(dir, "cut$(ctx.sim_id)"))
            region = regions[ctx.sim_id]
            return remake(q; callback = FrameWritingCallback(file; saveat = 10, region))
        end
        e = EnsembleProblem(prob(gg()); prob_func = cut)
        few = (; backend, trajectories = 3, saveat = [10])
        for (r, s) in enumerate(solve(e, alg; few...).u)
            t, u = frames_of(joinpath(dir, "cut$r"))
            at = something(regions[r], (:, :))
            @test t == s.t == [0, 10, 20]
            @test all(map((a, b) -> a.ownership == b.ownership[at...], u, s.u))
            @test all(map((a, b) -> a.site.c == b.site.c[at...], u, s.u))
        end
        # equal gathered regions share one device array per leaf, and only their sites are
        # copied: 2 launches (ownership, c) per trajectory and frame
        qr = map(1:4) do r
            w = CountingFrames()
            cb = FrameWritingCallback(
                w; saveat = 10, region = (1:4:96, 1:4:96), save_idxs = [:ownership, :c]
            )
            return remake(prob(gg()); replica = UInt32(r), callback = cb)
        end
        B = CP._batch_build(qr, alg; backend, save_everystep = false)
        CP._batch_solve!(B)
        cuts = [e.cuts for e in B.frames.entries]
        @test allequal(map(objectid, cuts))
        @test count(c -> c !== nothing && c.stage !== nothing, cuts[1]) == 2
        @test B.frames.nbytes <= 4 * 2 * (4 * 24^2 + 256)
        # another callback is refused, a writer failure stops the ensemble
        stop = DiscreteCallback((u, t, i) -> t == 3, terminate!)
        e = EnsembleProblem(prob(gg()))
        @test_throws ArgumentError solve(e, alg, EnsembleBatched(); kw..., callback = stop)
        ws = [CountingFrames(; fail_at = r == 4 ? 8 : -1) for r in 1:9]
        pf(q, ctx) = remake(q; callback = FrameWritingCallback(ws[ctx.sim_id]; saveat = 4))
        e = EnsembleProblem(prob(gg()); prob_func = pf)
        @test_throws FrameWriteError solve(e, alg, EnsembleBatched(); kw...)
        @test all(w -> (w.opened, w.closed) == (1, 1), ws)
    end
end
