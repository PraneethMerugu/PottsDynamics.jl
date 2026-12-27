# The index math of the conversion pass and the floods at real site
# indices above 2³¹ − 1 and 2³². The forced-width tests run on small lattices, where a
# reintroduced `% Int32` or `Int32(r)` cannot show; here the kernel bodies run on a 2³²- or
# 2³³-site lattice whose site arrays are sparse (only the touched entries are stored).

@testsetup module CP_site_index_math
using Test, CorePotts, StaticArrays, Statistics, Random
using SciMLBase: SciMLBase, ReturnCode, remake
using CorePotts: RNGKey, draw, uniform, bounded, stream_id, cell_entity, coordinates,
    linear_index, shift
using CorePotts: FloodScratch, GlobalExact, GlobalBoard, GlobalSearch, global_keeps,
    GLOBAL_REFUSED, Proposal

struct SparseSites{T} <: AbstractVector{T}
    n::Int
    d::Dict{Int, T}
    default::T
end
function sparse_sites(::Type{T}, n, pairs...) where {T}
    return SparseSites{T}(
        n, Dict{Int, T}(pairs...),
        zero(T)
    )
end
Base.size(a::SparseSites) = (a.n,)
Base.IndexStyle(::Type{<:SparseSites}) = IndexLinear()
Base.getindex(a::SparseSites, i::Int) = get(a.d, i, a.default)
Base.setindex!(a::SparseSites, v, i::Int) = (a.d[i] = v; a)
include("shared/export_all.jl")
end

@testitem "site index math above 2³¹ − 1 and 2³² sites" setup = [
    CP_site_index_math,
] tags = [
    :corepotts, :site_index_math,
] begin
    @testset "site index math above 2³¹ − 1 and 2³² sites" begin
        @testset "convert pipeline: the lowest converted site and `created`" begin
            # the pipeline's site hooks: decide, the low word's pass, the writes
            lat = Lattice((2^16, 2^17))                      # 2³³ sites, no mask
            n = nsites(lat)
            lo, i1, i2 = 10, 2^31 + 10, 2^32 + 10            # i2 ≡ lo (mod 2³²)
            c = Int32(1)
            # cell 1 converts into its own slot (`tgt` 0, so `created`), as kind 2
            function pass(sites)
                created = Int[]
                function w!(st, p, ctx, key, mcs, i, c, t, new, acc)
                    new && push!(created, i)
                    return nothing
                end
                cv = (;
                    tgt = Int32[0, 0], to = Int32[2, 0], events = Int32[2, 0], pc = nothing,
                    cnt = CorePotts._sum_zeros(CorePotts.CPU(), Int64, 2),
                    low = CorePotts._key_fill(CorePotts.CPU(), typemax(Int64), 2),
                )
                a = (;
                    cv, lat, decide = (st, p, ctx, key, mcs, i, c, t) -> true,
                    st = (; ownership = sparse_sites(Int32, n, (i => c for i in sites)...)),
                    p = nothing, ctx = (; lattice = lat), key = nothing, mcs = 0,
                    mark = sparse_sites(Int32, n), flag = zeros(Int64, 2), writes! = w!,
                )
                for i in sites
                    CorePotts._cv_decide!(a, i, nothing, c, c, nothing)
                end
                for i in sites
                    CorePotts._cv_low!(a, i, nothing, c, c, nothing)
                end
                for i in sites
                    CorePotts._cv_write_site!(a, i, c, nothing)
                end
                return a.cv.low[1], created, a.flag[CorePotts._FLAG_CONVERTED],
                    a.cv.cnt[1]
            end
            # the lowest is exact above 2³¹ − 1
            @test pass([i2, i1]) == (i1, [i1], 2, 2)
            # one `created`, not also at the wrapped i2
            @test pass([i2, lo]) == (lo, [lo], 2, 2)
            @test pass([i1, i2, lo]) == (lo, [lo], 3, 3)
        end

        @testset "the site index type at 2³¹ − 1 sites" begin
            m = Int(typemax(Int32))
            @test CorePotts.site_index_type(m - 1) === Int32
            @test CorePotts.site_index_type(m) === Int64
            @test CorePotts.site_index_type(m + 1) === Int64
            # every site index and the count of every site fit, and so does one past the
            # last site (an exclusive end)
            for k in (m - 2, m - 1, m, m + 1, 2^33)
                @test k + 1 <= typemax(CorePotts.site_index_type(k))
            end
            # the walk's sums saturate in their type and do not wrap
            @test CorePotts._sat_add(typemax(Int64) - 1, Int32(5)) === typemax(Int64)
            @test CorePotts._sat_add(typemin(Int64) + 1, Int32(-5)) === typemin(Int64)
            @test CorePotts._sat_add(Int64(m), Int32(1)) === Int64(m) + 1
            @test CorePotts._sat_add(typemax(Int32) - Int32(1), Int32(5)) ===
                typemax(Int32)
            @test CorePotts._add((Int64(m), Int64(2)), (Int32(1), Int32(3))) ===
                (Int64(m) + 1, Int64(5))
        end

        @testset "floods: the exact flood and the window's search" begin
            lat = Lattice((2^16, 2^16); boundary = Closed())  # 2³² sites
            n = nsites(lat)
            y = 40_000                                        # sites ≈ 2.6·10⁹ > 2³¹ − 1
            a, b, c = (CorePotts.linear_index(lat, (x, y)) for x in 100:102)
            @test a > typemax(Int32)
            σ = sparse_sites(Int32, n, a => Int32(1), b => Int32(1), c => Int32(1))
            function scratch(T)
                return FloodScratch(
                    sparse_sites(UInt32, n), sparse_sites(T, n),
                    UInt32[0], nothing
                )
            end
            # the exact flood reaches the three sites; with an Int32 stack it cannot store
            # them
            for (T, ok) in ((Int64, true), (Int32, false))
                fl = scratch(T)
                S = CorePotts._stamps!(fl, UInt32(2))
                fl.mark[a] = S
                function flood()
                    return CorePotts._flood!(
                        σ, lat, fl, a, Int32(1), 0, S, Val(false), 0, 0
                    )[1]
                end
                # negative control
                ok ? (@test flood() == 3) : (@test_throws InexactError flood())
            end
            # removing the middle site splits the cell: refused, exactly and in the window
            prop = Proposal(
                b, CorePotts.linear_index(lat, (101, y + 1)),
                (101, y), 1, Int32(1), Int32(0)
            )
            cap = Val(CorePotts._box_size(lat, 2))
            for mode in (GlobalExact(), GlobalBoard())
                ctx = (; lattice = lat, flood = scratch(Int64), global_mode = mode)
                @test global_keeps(σ, ctx, prop, Val(false), Val(2), cap, GlobalSearch()) ==
                    GLOBAL_REFUSED
            end
        end
    end
end

@testitem "a 2048³ lattice: sites, blocks, draws and one copy attempt" setup = [
    CP_site_index_math,
] tags = [
    :corepotts, :site_index_math,
] begin
    dims = (2048, 2048, 2048)
    lat = Lattice(dims)
    @testset "linear_index and coordinates are inverse" begin
        @test nsites(lat) == 2^33
        for i in (1, 2^31 - 1, 2^31, 2^32 + 10, 2^33)
            x = coordinates(lat, i)
            @test x === Tuple(CartesianIndices(dims)[i])
            @test linear_index(lat, x) === i
        end
    end
    l = CorePotts.BlockLayout(dims, 1, 4)
    nb = CorePotts.nblocks(l)
    @testset "blocks" begin
        @test nb == 2^27
        for blk in (1, 2, nb ÷ 2, nb ÷ 2 + 1, nb)
            bc = CorePotts.block_coords(l, blk)
            @test CorePotts.block_index(l, bc) === blk
            @test bc === Tuple(CartesianIndices(l.nblocks)[blk]) .- 1
        end
        # the last block's last phase holds the last site
        lo, side = CorePotts.block_region(l, nb, 4^3)
        @test linear_index(lat, lo .+ side) == 2^33
    end
    @testset "sites 2³² apart draw differently" begin
        key = RNGKey(1)
        for i in (1, 10, 2^31)
            @test draw(key, 3, i, stream_id("a")) != draw(key, 3, i + 2^32, stream_id("a"))
        end
    end
    @testset "block_attempt! near site 2³³" begin
        lo, side = CorePotts.block_region(l, nb, 4^3)
        t = linear_index(lat, lo .+ 1)
        @test t > 2^32
        # every other site is cell 2, so the copy gives `t` to it
        σ = SparseSites{Int32}(2^33, Dict(t => Int32(1)), Int32(2))
        seen = Any[]
        f = (;
            constraint = (st, p, prop, ctx) -> true, delta_H = (st, p, prop, ctx) -> -1.0,
            temperature = (st, p, prop, ctx) -> 1.0,
            commit! = (st, p, prop, ctx) -> (push!(seen, prop); nothing),
        )
        cpm = CPMFunction(f.delta_H; f.constraint, f.temperature, f.commit!)
        ctx = (;
            lattice = lat, proposal = relation(Moore(1), lat),
            mobility = CorePotts.AllMobile(),
        )
        cnt = zeros(Int32, 1)
        CorePotts.block_attempt!(
            1, (; ownership = σ), cpm, nothing, ctx, Metropolis(), RNGKey(1), 0, lo, side,
            1, nothing, cnt, UInt32[0], nothing, Val(false)
        )
        @test cnt == [1] && only(seen).target === t
        @test σ.d == Dict(t => Int32(2))
        @test only(seen).source ==
            linear_index(
            lat, shift(
                lat, coordinates(lat, t),
                ctx.proposal.offsets[only(seen).dir]
            )[2]
        )
    end
end

@testitem "volumes and launches past their limits are refused" setup = [
    CP_site_index_math,
] tags = [
    :corepotts, :site_index_math,
] begin
    @testset "volumes" begin
        big = Int64(typemax(Int32))
        @test CorePotts._volumes32([1, big]) == Int32[1, big]
        @test CorePotts._volumes32([1, big]) isa Vector{Int32}
        @test_throws ArgumentError CorePotts._volumes32([1, big + 1])
        @test_throws "cell (or cluster) 2 has 2147483648 sites" CorePotts._volumes32(
            [1, big + 1]
        )
        # the Int64 count is taken from 2³¹ − 1 sites on, and equals the Int32 one
        σ = rand(Xoshiro(1), Int32.(0:3), 20, 20)
        kinds = [1, 1, 1]
        v = initial_state(σ, kinds).cell.volume
        counts(V, σ, n) = (push!(widths, V); CorePotts._site_counts(V, σ, n))
        widths = DataType[]
        @test CorePotts._volumes(counts, σ, 3) == v
        CorePotts._FORCE_WIDE_SITES[] = true
        try
            @test CorePotts._volumes(counts, σ, 3) == v
            @test initial_state(σ, kinds).cell.volume == v
            @test initial_state(σ, kinds).cell.volume isa Vector{Int32}
            @test CorePotts.recompute_cluster_volume(σ, Int32[1, 1, 3]) ==
                [v[1] + v[2], 0, v[3]]
            # the largest piece is counted in the type of the flood's sites
            lat = Lattice((20, 20))
            pieces = CorePotts.recompute_pieces(σ, lat, Val(false), 3)
            fl = CorePotts.FloodScratch(CorePotts.CPU(), lat, 0)
            P = zeros(Int32, 3)
            L = CorePotts._recompute_pieces!(P, σ, lat, Val(false), fl)
            @test L isa Vector{Int64} && (P, L) == pieces
            @test pieces isa NTuple{2, Vector{Int32}}
            CorePotts._FORCE_WIDE_SITES[] = false
            @test CorePotts.recompute_pieces(σ, lat, Val(false), 3) == pieces
        finally
            CorePotts._FORCE_WIDE_SITES[] = false
        end
        @test widths == [Int32, Int64]
    end
    @testset "one work item per site" begin
        struct Mock32 <: CorePotts.KernelAbstractions.GPU end
        CorePotts.Exec.launch_limit(::Mock32) = Int(typemax(UInt32)) - 1023
        state(n) = (;
            ownership = sparse_sites(Int32, n), cell = (; s = zeros(2), k = zeros(Int, 2)),
            site = (; u = sparse_sites(Float32, n), v = sparse_sites(Float32, n)),
        )
        f(ph) = (; phases = CorePotts.Phases(; after_mcs = (ph,)), sys = nothing)
        check(ph, n; backend = Mock32()) =
            CorePotts._check_site_launches(backend, f(ph), state(n), nothing)
        n, fits = 1626^3, 1625^3
        noop(a...) = nothing
        for ph in (
                CorePotts.SitePhase(noop), CorePotts.CopyPhase((:site, :u) => (:site, :v)),
                CorePotts.CellReduce((:cell, :k), noop),
            )
            @test_throws ArgumentError check(ph, n)
            @test check(ph, fits) === nothing
            @test check(ph, n; backend = CorePotts.CPU()) === nothing
        end
        @test_throws "`SitePhase`" check(CorePotts.SitePhase(noop), n)
        # no launch over the sites, and a float sum's runs of sites
        @test check(CorePotts.CellPhase(noop), n) === nothing
        @test check(CorePotts.CellReduce((:cell, :s), noop), 2^33) === nothing
    end
    @testset "the site width of generated code" begin
        ctx(n) = CorePotts.site_width_ctx(n)
        @test ctx(2^31 - 2) === (;)
        @test CorePotts.site_int((; a = 1, ctx(1024^3)...)) === Int32
        @test CorePotts.site_int((; a = 1, ctx(2048^3)...)) === Int64
        @test @inferred(CorePotts.site_int(ctx(2048^3))) === Int64
    end
end
