# `CorePotts.boundary_normal`: every site against a recount in exact integers written here,
# exact zeros, the angle to the normal of discs and balls, the spacing, a domain, and
# allocation freedom at 3D reach 3 and 4.

@testsetup module CP_normals
using Test, CorePotts
using Random: Xoshiro

const FACES_HEX = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
faces(N) = [ntuple(k -> k == d ? s : 0, N) for d in 1:N for s in (-1, 1)]
hexagonal(o) = (o[1] + o[2] / 2, o[2] * sqrt(3) / 2)
"The lattice offsets within `R`, by an exact test: `a² + ab + b²` is the squared length."
function offsets(N, R; hex = false)
    box = CartesianIndices(ntuple(_ -> (-2R):(2R), N))
    len2(o) = hex ? o[1]^2 + o[1] * o[2] + o[2]^2 : sum(abs2, o)
    return [Tuple(o) for o in box if 0 < len2(Tuple(o)) <= R^2]
end
"""
The normal at every site: the integer sum of the offsets to unlike sites, zero without an
unlike face neighbor, then embedded, divided by the spacing `h` and normalized in Float64.
Also the integer sums, and whether each site is a boundary site.
"""
function recount(σ, R; hex = false, closed = false, h = nothing, inside = trues(size(σ)))
    N = ndims(σ)
    ball, near = offsets(N, R; hex), hex ? FACES_HEX : faces(N)
    function other(I, o)
        J = Tuple(I) .+ o
        closed && !checkbounds(Bool, σ, J...) && return false
        K = CartesianIndex(mod1.(J, size(σ)))
        return inside[I] && inside[K] && σ[K] != σ[I]
    end
    boundary = [any(o -> other(I, o), near) for I in CartesianIndices(σ)]
    raw = map(CartesianIndices(σ)) do I
        reduce((a, o) -> other(I, o) ? a .+ o : a, ball; init = ntuple(_ -> 0, N))
    end
    n = map(raw, boundary) do g, b
        b && any(!=(0), g) || return ntuple(_ -> 0.0, N)
        e = hex ? hexagonal(g) : Float64.(g)
        h === nothing || (e = e ./ h)
        return e ./ sqrt(sum(abs2, e))
    end
    return n, raw, boundary
end
function normals(T, σ, lat, R; ctx = (; lattice = lat))
    r = relation(EuclideanBall(R), lat)
    return [
        CorePotts.boundary_normal(T, σ, ctx, r, i)
            for i in reshape(1:length(σ), size(σ))
    ]
end
"A tissue of irregular cells and medium: the nearest of `m` random points, by site."
function patches(dims, m; seed = 1)
    rng = Xoshiro(seed)
    c = [ntuple(d -> rand(rng) * dims[d], length(dims)) for _ in 1:m]
    d2(I, p) = sum(
        d -> (x = abs(I[d] - p[d]); min(x, dims[d] - x)^2), 1:length(dims)
    )
    return [Int32(argmin(p -> d2(I, c[p]), 1:m) - 1) for I in CartesianIndices(dims)]
end
degrees_between(a, b) = rad2deg(acos(clamp(sum(a .* b), -1.0, 1.0)))
rms(x) = sqrt(sum(abs2, x) / length(x))
include("shared/export_all.jl")
end

@testitem "boundary normal: an integer recount at every site" setup = [CP_normals] tags = [
    :corepotts,
] begin
    @testset "$name, reach $R" for (name, dims, geometry, m) in (
                ("square", (30, 26), Square(), 9), ("hexagonal", (30, 26), Hexagonal(), 9),
                ("cubic", (14, 12, 13), Square(), 8),
            ), R in 1:4
        length(dims) == 3 && R == 4 && continue
        hex = geometry isa Hexagonal
        for closed in (false, true), T in (Float64, Float32)
            lat = Lattice(dims; geometry, boundary = closed ? Closed() : Periodic())
            σ = patches(dims, m)
            want, raw, boundary = recount(σ, R; hex, closed)
            got = normals(T, σ, lat, R)
            @test eltype(got) === NTuple{length(dims), T}
            err = maximum(map((a, b) -> maximum(abs, a .- b), got, want))
            @test err <= 4 * eps(T)
            # zero exactly where the integers say so
            @test all(map((a, b) -> all(iszero, a) == all(iszero, b), got, want))
            @test all(all(iszero, got[I]) for I in eachindex(got) if !boundary[I])
            # controls: sites within the reach that are not boundary sites have a sum, and
            # medium sites have normals
            R > 1 && @test any(I -> !boundary[I] && any(!=(0), raw[I]), eachindex(σ))
            @test any(I -> σ[I] == 0 && any(!=(0), got[I]), eachindex(σ))
        end
    end
end

@testitem "boundary normal: sums that cancel are exactly zero" setup = [CP_normals] tags = [
    :corepotts, :hex,
] begin
    # a random hexagonal pattern has many boundary sites whose offsets cancel. The sum of
    # the embedded Float32 offsets does not always cancel: the reason for the integer fold
    lat = Lattice((48, 48); geometry = Hexagonal())
    σ = Int32.(rand(Xoshiro(3), 0:3, 48, 48))
    for R in (1, 2, 3)
        _, raw, boundary = recount(σ, R; hex = true)
        zeros_ = [I for I in eachindex(σ) if boundary[I] && all(iszero, raw[I])]
        @test length(zeros_) > 5
        got = normals(Float32, σ, lat, R)
        @test all(I -> got[I] === (0.0f0, 0.0f0), zeros_)
    end
    # arms one site wide have no normal, and an isolated site has none
    sq = zeros(Int32, 20, 20)
    sq[4:16, 10] .= 1
    sq[2, 2] = 2
    n = normals(Float32, sq, Lattice((20, 20)), 3)
    @test n[10, 10] === (0.0f0, 0.0f0) && n[2, 2] === (0.0f0, 0.0f0)
    @test n[16, 10] === (1.0f0, 0.0f0)
end

@testitem "boundary normal: discs and balls" setup = [CP_normals] tags = [
    :corepotts,
] begin
    rng = Xoshiro(11)
    function errors(dims, geometry, R, r, h, places)
        hex = geometry isa Hexagonal
        N = length(dims)
        lat = Lattice(dims; geometry, boundary = Closed())
        ctx = h === nothing ? (; lattice = lat) : (; lattice = lat, spacing = h)
        s = h === nothing ? ntuple(_ -> 1.0, N) : h
        out = Float64[]
        for _ in 1:places
            q = ntuple(d -> dims[d] / 2 + rand(rng), N)
            c = (hex ? hexagonal(q) : q) .* s
            at(I) = (hex ? hexagonal(Tuple(I)) : Float64.(Tuple(I))) .* s .- c
            σ = [Int32(sum(abs2, at(I)) <= r^2) for I in CartesianIndices(dims)]
            _, _, boundary = recount(σ, 1; hex, closed = true)
            n = normals(Float64, σ, lat, R; ctx)
            for I in CartesianIndices(σ)
                boundary[I] && σ[I] == 1 || continue
                u = at(I) ./ sqrt(sum(abs2, at(I)))
                push!(out, degrees_between(n[I], u))
            end
        end
        return out
    end
    @testset "$name" for (name, dims, geometry, R, r, h, places, limit) in (
            ("square, reach 3", (40, 40), Square(), 3, 10.0, nothing, 24, 5.0),
            ("hexagonal, reach 3", (48, 48), Hexagonal(), 3, 10.0, nothing, 24, 5.0),
            ("cubic, reach 3", (28, 28, 28), Square(), 3, 8.0, nothing, 2, 4.5),
            ("cubic, reach 2", (28, 28, 28), Square(), 2, 8.0, nothing, 2, 9.0),
        )
        e = errors(dims, geometry, R, r, h, places)
        @info "boundary normal: angle to the exact normal, degrees" name rms(e) maximum(e)
        @test length(e) > 500
        @test rms(e) < limit
    end
    # spacing (1, 2): the components are divided by the spacing.
    e = errors((60, 40), Square(), 3, 16.0, (1.0, 2.0), 24)
    @test rms(e) < 9.0
    σ = patches((30, 26), 9)
    lat = Lattice((30, 26))
    for T in (Float64, Float32), h in ((1.0, 2.0), (0.5, 0.5), (1.0e-25, 2.0e-25))
        want, _, _ = recount(σ, 3; h)
        got = normals(T, σ, lat, 3; ctx = (; lattice = lat, spacing = T.(h)))
        @test maximum(map((a, b) -> maximum(abs, a .- b), got, want)) <= 4 * eps(T)
    end
    @test normals(Float32, σ, lat, 3; ctx = (; lattice = lat, spacing = (0.5f0, 0.5f0))) ==
        normals(Float32, σ, lat, 3)
end

@testitem "boundary normal: a domain and closed walls" setup = [CP_normals] tags = [
    :corepotts,
] begin
    inside = [(a - 15.5)^2 + (b - 13.5)^2 < 120 for a in 1:30, b in 1:26]
    σ = Int32.(patches((30, 26), 9) .* inside)
    want, _, _ = recount(σ, 3; inside)
    got = normals(Float64, σ, Lattice((30, 26); domain = inside), 3)
    @test maximum(map((a, b) -> maximum(abs, a .- b), got, want)) <= 4 * eps()
    @test all(I -> got[I] === (0.0, 0.0), findall(!, inside))
    # a cell that fills the lattice up to the wall has no normal there
    full = ones(Int32, 12, 12)
    full[7:12, :] .= 0
    n = normals(Float64, full, Lattice((12, 12); boundary = Closed()), 3)
    @test n[1, 5] === (0.0, 0.0) && n[6, 5] === (1.0, 0.0)
end

@testitem "boundary normal: no allocation at 3D reach 3 and 4" setup = [CP_normals] tags = [
    :corepotts,
] begin
    using AllocCheck: check_allocs
    using JET: @test_opt
    σ = patches((16, 16, 16), 8)
    lat = Lattice((16, 16, 16))
    function total(::Type{T}, σ, ctx, r) where {T}
        s = zero(T)
        for i in eachindex(σ)
            s += abs(CorePotts.boundary_normal(T, σ, ctx, r, i)[3])
        end
        return s
    end
    for R in (2, 3, 4), T in (Float64, Float32)
        r = relation(EuclideanBall(R), lat)
        for ctx in ((; lattice = lat), (; lattice = lat, spacing = T.((1, 2, 3))))
            args = (T, σ, ctx, r)
            types = (Type{T}, typeof(σ), typeof(ctx), typeof(r))
            @test isempty(check_allocs(total, types))
            @test_opt target_modules = (CorePotts,) total(args...)
            total(args...)
            @test (@allocated total(args...)) <= 16      # the boxed result
        end
    end
end
