# Membrane bins and the inputs of a membrane's ring grid (#217), against brute force.

@testsetup module CP_membrane
using Test, CorePotts, Random
using CorePotts: membrane_bin, membrane_value, MembraneFill, membrane_scratch, relation,
    init_moments, coordinates, REDUCE_STATUS
const KEY = CorePotts.RNGKey(1, 0, 0)

# the angle of site `x` at the exact centroid of cell `c`, in BigFloat: the offsets of the
# sites are taken from one site of the cell, which is exact for a cell that spans less than
# half of each axis
function oracle_bin(σ, lat, c, x, N; h = (1, 1))
    sites = [Tuple(I) for I in CartesianIndices(σ) if σ[I] == c]
    a = first(sites)
    off(y) = ntuple(2) do d
        δ = y[d] - a[d]
        n = lat.dims[d]
        lat.periodic[d] ? δ - n * round(Int, δ / n) : δ
    end
    mean = sum(s -> collect(big.(off(s))), sites) .// length(sites)
    u, v = (collect(off(x)) .- mean) .* h
    iszero(u) && iszero(v) && return 1
    # exact on the axes and the diagonals, where a rounded angle is not
    φ = if iszero(v)
        u > 0 ? big(0) // 1 : big(1) // 2
    elseif iszero(u)
        v > 0 ? big(1) // 4 : big(3) // 4
    elseif abs(u) == abs(v)
        (u > 0 ? (v > 0 ? 1 : 7) : (v > 0 ? 3 : 5)) // big(8)
    else
        mod(atan(big(float(v)), big(float(u))) / (2 * big(π)), 1)
    end
    return min(floor(Int, φ * N), N - 1) + 1
end
function ctx_of(dims; boundary = Periodic(), spacing = nothing)
    lat = Lattice(dims; boundary)
    c = (; lattice = lat, contact = relation(Moore(1), lat))
    return spacing === nothing ? c : (; c..., spacing)
end
function blob(rng, dims, center, r)
    σ = zeros(Int32, dims)
    for i in -r:r, j in -r:r
        i^2 + j^2 <= r^2 && rand(rng) < 0.85 || continue
        σ[mod1(center[1] + i, dims[1]), mod1(center[2] + j, dims[2])] = 1
    end
    return σ
end
"""A state with ring columns for `N` bins, `m`, the metric `g` and inputs `a`, `b`."""
function ring_state(σ, lat, ::Type{T}, N; cap = maximum(σ) + 1) where {T}
    n = Int(maximum(σ))
    st = CorePotts.with_capacity(
        initial_state(σ, ones(Int32, n); cell = init_moments(σ, lat, n)), cap
    )
    sc = membrane_scratch(T, N, cap, size(σ))
    cols = (; m = ones(T, N, cap), g = ones(T, N, cap), a = ones(T, N, cap), b = ones(T, N, cap))
    return CorePotts.CPMState(
        st.ownership, merge(st.cell, sc.cell, cols), sc.site, sc.model, (;)
    )
end
include("shared/export_all.jl")
end

@testitem "membrane_bin against the exact angle" setup = [CP_membrane] tags = [
    :corepotts, :spatial,
] begin
    rng = Random.Xoshiro(3)
    for T in (Float64, Float32), N in (3, 8, 16, 17),
            (boundary, center) in ((Periodic(), (1, 24)), (Closed(), (12, 12))),
            spacing in (nothing, (0.5, 2.0))
        ctx = ctx_of((26, 24); boundary, spacing)
        σ = blob(rng, (26, 24), center, 5)
        cell = initial_state(σ, [1]; cell = init_moments(σ, ctx.lattice, 1)).cell
        h = spacing === nothing ? (1, 1) : Rational{BigInt}.(spacing)
        near = [
            i for i in LinearIndices(σ) if maximum(
                    abs, CorePotts.min_image(
                        ctx.lattice, coordinates(ctx.lattice, i), center
                    )
                ) <= 8
        ]
        got = [membrane_bin(T, cell, ctx, 1, coordinates(ctx.lattice, i), Val(N)) for i in near]
        want = [
            oracle_bin(σ, ctx.lattice, 1, coordinates(ctx.lattice, i), N; h) for i in near
        ]
        @test got == want
        @test length(unique(got)) > N ÷ 2
    end
    # a symmetric cell: the sites on the axes and diagonals open bins 1, 3, 5, … of 8
    ctx = ctx_of((15, 15))
    σ = zeros(Int32, 15, 15)
    σ[6:10, 6:10] .= 1
    cell = initial_state(σ, [1]; cell = init_moments(σ, ctx.lattice, 1)).cell
    dirs = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    for T in (Float64, Float32), r in 1:4
        @test [membrane_bin(T, cell, ctx, 1, (8, 8) .+ r .* d, Val(8)) for d in dirs] == 1:8
        @test membrane_bin(T, cell, ctx, 1, (8, 8), Val(8)) == 1
    end
    # a read: 0 for the medium and an empty slot
    st = ring_state(σ, ctx.lattice, Float32, 8)
    st.cell.m .= 1:8
    i = CorePotts.linear_index(ctx.lattice, (8, 11))
    @test [membrane_value(Float32, st.cell.m, st, ctx, c, i, Val(8)) for c in 0:3] ==
        [0, 3, 0, 0]
end

@testitem "MembraneFill: the metric and the means of the rim" setup = [CP_membrane] tags = [
    :corepotts, :spatial,
] begin
    include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "call_allocs.jl"))
    # the mean over the rim sites of each bin; an empty bin takes the nearest one's, the
    # lower angle's on a tie
    function oracle_fill(f, σ, ctx, c, N, T)
        v = [T[] for _ in 1:N]
        for i in LinearIndices(σ)
            σ[i] == c && is_boundary_site(σ, ctx, i) || continue
            push!(v[oracle_bin(σ, ctx.lattice, c, coordinates(ctx.lattice, i), N)], f(i))
        end
        full = findall(!isempty, v)
        isempty(full) && return zeros(T, N)
        return [
            let d(k) = min(mod(b - k, N), mod(k - b, N) + 1 / 2)
                k = argmin(d, full)
                sum(v[k]) / length(v[k])
            end for b in 1:N
        ]
    end
    fa(st, p, ctx, key, mcs, i) = sin(0.37 * i)
    fb(st, p, ctx, key, mcs, i) = st.ownership[i] == 2
    rng = Random.Xoshiro(5)
    B = CorePotts.CPU()
    empties = 0
    for T in (Float64, Float32), N in (6, 16, 40), boundary in (Periodic(), Closed())
        ctx = ctx_of((30, 28); boundary)
        σ = blob(rng, (30, 28), (15, 14), 6)
        σ[20:24, 20:24] .= 2
        σ[1, 1] = 3
        st = ring_state(σ, ctx.lattice, T, N; cap = 5)
        ph = MembraneFill{N}((:m,), :g, (:a => fa, :b => fb))
        args = (st, nothing, ctx, KEY, 0, B)
        ph(args...)
        for c in 1:3
            V = count(==(c), σ)
            @test st.cell.g[:, c] ≈ fill(T(N^2 / (4π * V)), N)
            @test st.cell.a[:, c] ≈ oracle_fill(i -> T(sin(0.37 * i)), σ, ctx, c, N, T)
            @test st.cell.b[:, c] == fill(T(c == 2), N)
            n = getfield(st.cell, Symbol("#cr_ring", N, "_count"))[:, c]
            @test sum(n) == count(i -> σ[i] == c && is_boundary_site(σ, ctx, i), eachindex(σ))
            empties += count(iszero, n)
        end
        # an empty slot: no metric, no inputs, and its bins are 0
        for col in (st.cell.g, st.cell.a, st.cell.m)
            @test iszero(col[:, 4:5])
        end
        @test all(isone, st.cell.m[:, 1:3])
        # the sums are exact: another run gives the same bits
        a = copy(st.cell.a)
        ph(args...)
        @test st.cell.a == a
        @test minimum(_ -> call_allocated(ph, args...), 1:5) == 0
    end
    @test empties > 0                                       # the rule was used
    # a cell with no rim site (it fills a periodic lattice) has 0 in every bin
    ctx = ctx_of((8, 8))
    st = ring_state(ones(Int32, 8, 8), ctx.lattice, Float64, 6)
    MembraneFill{6}((), :g, (:a => fa,))(st, nothing, ctx, KEY, 0, B)
    @test iszero(st.cell.a[:, 1])
end

@testitem "MembraneFill on the device" setup = [CP_gpu, CP_membrane] tags = [
    :corepotts, :gpu, :device, :gpu_only,
] begin
    backend = PottsDevices.device_backend()
    dev(x::AbstractArray) = CorePotts.KernelAbstractions.adapt(backend, x)
    f(st, p, ctx, key, mcs, i) = Float32(i % 97)
    for N in (8, 16)
        ctx = ctx_of((48, 40))
        σ = blob(Random.Xoshiro(2), (48, 40), (1, 20), 9)
        σ[20:29, 5:15] .= 2
        st = ring_state(σ, ctx.lattice, Float32, N)
        dst = CorePotts.CPMState(
            dev(st.ownership), map(dev, st.cell), map(dev, st.site), map(dev, st.model), (;)
        )
        ph = MembraneFill{N}((:m,), :g, (:a => f,))
        ph(st, nothing, ctx, KEY, 0, CorePotts.CPU())
        ph(dst, nothing, ctx, KEY, 0, backend)
        CorePotts.KernelAbstractions.synchronize(backend)
        # the bins and the exact sums do not depend on the backend
        @test Array(dst.cell.a) == st.cell.a
        @test Array(dst.cell.g) ≈ st.cell.g
        @test Array(dst.cell.m) == st.cell.m
        s = Symbol("#cr_ring", N, "_site")
        @test Array(getfield(dst.site, s)) == getfield(st.site, s)
    end
end
