# `offset(n)` in neighborhood folds: the displacement from the fold's site to `n`, against
# sums over offsets written here, on square, hexagonal and cubic lattices, periodic, closed
# and with a domain, and with a spacing that differs between the axes.

@testsetup module OffsetFoldsSetup
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
using PottsDynamics
using PottsDynamics: PottsDynamics, CorePotts

hexagonal(o) = (o[1] + o[2] / 2, o[2] * sqrt(3) / 2)
"The offsets of `EuclideanBall(R)`, found by a search over a box."
function ball_offsets(N, R; hex = false)
    place = hex ? hexagonal : identity
    box = CartesianIndices(ntuple(_ -> (-2R):(2R), N))
    return [Tuple(o) for o in box if 0 < sum(abs2, place(Tuple(o))) <= R^2 + 1.0e-9]
end
"The neighbor of site `I` at the lattice offset `o`, or `nothing` past a closed face."
function neighbor_site(σ, I, o; closed = false)
    J = Tuple(I) .+ o
    closed && return checkbounds(Bool, σ, J...) ? CartesianIndex(J) : nothing
    return CartesianIndex(mod1.(J, size(σ)))
end

"One cell across the periodic faces of a lattice of size `dims`, and one beside it."
function two_blobs(dims, r = 6.0)
    σ = zeros(Int32, dims)
    for I in CartesianIndices(σ)
        d = ntuple(k -> mod(I[k] - 3 + dims[k] ÷ 2, dims[k]) - dims[k] ÷ 2, length(dims))
        sum(abs2, d) < r^2 && (σ[I] = d[1] > 2 ? 2 : 1)
    end
    return σ
end
start(σ) = [ownership => σ, PottsDynamics.kind => fill(:cell, maximum(σ))]

# the folds of `offset`, scalar and as a vector
@potts_model OFSums begin
    @structural_parameters begin
        dims = (24, 24)
        boundary = Periodic()
        geometry = Square()
        spacing = nothing
        domain = nothing
        reach = 3
    end
    @kinds medium cell
    @variables begin
        g(site)[1:length(dims)] = zeros(length(dims))
        w(site) = 0.0
        far(site) = 0.0
        ring(site) = 0.0
        nested(site) = 0.0
    end
    @lattice Lattice(
        dims; boundary, geometry, spacing, domain, neighborhood = NeighborOrder(1)
    )
    @neighborhoods begin
        ball = EuclideanBall(reach)
        wd = CorePotts.Weighted(EuclideanBall(reach), o -> 1 / (1 + sum(abs2, o)))
    end
    @energy cells => (volume - 60.0)^2
    @after_mcs begin
        g ~ [
            sum(offset(n)[k] for n in ball(site) if owner[n] != owner)
                for k in 1:length(dims)
        ]
        w ~ sum(weight * offset(n)[1] for n in wd(site) if owner[n] != owner)
        far ~ maximum(offset(n)[2] for n in ball(site) if offset(n)[1] > 0)
        ring ~ sum(offset(n)[1]^2 for n in shell(site))
        # the offset of the outer fold beside the one of the inner fold
        nested ~ sum(
            sum(offset(n)[1] - offset(m)[1] for m in ball(n) if owner[m] != owner[n])
                for n in ball(site)
        )
    end
    @sweep Metropolis(; temperature = 5.0)
end

"The exception of `f()`, unwrapped, or `nothing`."
function thrown(f::F) where {F}
    try
        f()
        return nothing
    catch e
        while e isa LoadError
            e = e.error
        end
        return e
    end
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "offset(n): sums against brute force" setup = [OffsetFoldsSetup] tags = [
    :potts,
] begin
    using PottsDynamics
    cases = (
        ("square", (24, 24), Periodic(), Square(), nothing),
        ("square, closed", (24, 24), Closed(), Square(), nothing),
        ("square, spacing (1, 2)", (24, 24), Periodic(), Square(), (1.0, 2.0)),
        ("square, spacing 0.5", (24, 24), Periodic(), Square(), (0.5, 0.5)),
        ("hexagonal", (24, 24), Periodic(), Hexagonal(), nothing),
        ("hexagonal, closed", (24, 24), Closed(), Hexagonal(), nothing),
        ("hexagonal, spacing 0.5", (24, 24), Periodic(), Hexagonal(), (0.5, 0.5)),
        ("cubic", (12, 12, 12), Periodic(), Square(), nothing),
        ("cubic, closed", (12, 12, 12), Closed(), Square(), nothing),
    )
    @testset "$name" for (name, dims, boundary, geometry, spacing) in cases
        N, hex, closed = length(dims), geometry isa Hexagonal, boundary isa Closed
        reach = N == 2 ? 3 : 2          # the nested fold reads reach^(2N) sites
        sys = OFSums(; name = :m, dims, boundary, geometry, spacing, reach)
        σ0 = two_blobs(dims, N == 2 ? 6.0 : 4.0)
        s = solve(
            PottsProblem(sys, start(σ0), (0, 2); seed = 2), SequentialCPM();
            save_everystep = false
        ).u[end]
        σ = Array(s.ownership)
        @test σ != σ0
        h = something(spacing, ntuple(_ -> 1.0, N))
        ball = ball_offsets(N, reach; hex)
        cart(o) = (hex ? hexagonal(o) : o) .* h
        at(I, o) = neighbor_site(σ, I, o; closed)
        near(I) = [(cart(o), at(I, o), o) for o in ball if at(I, o) !== nothing]
        g = [zeros(N) for _ in σ]
        w, far, nested = zeros(size(σ)), zeros(size(σ)), zeros(size(σ))
        unlike = zeros(Int, size(σ))
        for I in CartesianIndices(σ), (v, J, o) in near(I)
            σ[J] == σ[I] && continue
            g[I] .+= v
            unlike[I] += 1
            w[I] += v[1] / (1 + sum(abs2, hex ? hexagonal(o) : o))
        end
        for I in CartesianIndices(σ)
            vs = near(I)
            far[I] = maximum((v[2] for (v, _, _) in vs if v[1] > 0); init = -Inf)
            nested[I] = sum(v[1] * unlike[J] - g[J][1] for (v, J, _) in vs)
        end
        for k in 1:N
            got = Array(getproperty(s.site, Symbol(:g_, k)))
            @test got ≈ getindex.(g, k) atol = 1.0e-10
            # no net force: on a periodic lattice every pair cancels
            closed || @test abs(sum(got)) < 1.0e-9
        end
        @test any(v -> any(!=(0), v), g)
        @test Array(s.site.w) ≈ w atol = 1.0e-6
        @test Array(s.site.far) ≈ far atol = 1.0e-10
        @test Array(s.site.nested) ≈ nested atol = 1.0e-8
        if !closed
            # the shell: 8 sites (square), 6 (hexagonal) or 26 (cubic)
            ring = hex ? 3.0 : N == 2 ? 6.0 : 18.0
            @test all(≈(ring * h[1]^2), Array(s.site.ring))
        end
    end
end

@testitem "offset(n): a domain, drives and warm steps" setup = [OffsetFoldsSetup] tags = [
    :potts,
] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    # sites outside the domain are skipped
    inside = [(a - 12.5)^2 + (b - 12.5)^2 < 100 for a in 1:24, b in 1:24]
    σ0 = zeros(Int32, 24, 24)
    σ0[8:14, 4:11] .= Int32.(inside[8:14, 4:11])
    sys = OFSums(; name = :m, domain = inside)
    s = solve(
        PottsProblem(sys, start(σ0), (0, 1); seed = 2), SequentialCPM();
        save_everystep = false
    ).u[end]
    σ = Array(s.ownership)
    for I in CartesianIndices(σ)
        g = 0
        for o in ball_offsets(2, 3)
            J = neighbor_site(σ, I, o)
            inside[I] && inside[J] && σ[J] != σ[I] && (g += o[1])
        end
        inside[I] && @test s.site.g_1[I] == g
    end

    # a drive with folds at both sites of the copy, against the same sum here
    @potts_model OFDrive begin
        @kinds medium cell
        @parameters μ = 0.3
        @lattice Lattice((24, 24); neighborhood = Moore(1), spacing = (1.0, 2.0))
        @neighborhoods ball = EuclideanBall(3)
        @energy cells => (volume - 60.0)^2
        @drive copy => μ * (
            sum(offset(n)[2] for n in ball(source) if owner[n] == new) -
                sum(offset(n)[1] for n in ball(target) if owner[n] == old)
        )
        @sweep Metropolis(; temperature = 5.0)
    end
    prob = PottsProblem(OFDrive(; name = :m), start(two_blobs((24, 24))), (0, 5); seed = 1)
    free = remake(prob; p = [:μ => 0.0])
    σ = two_blobs((24, 24))
    L = LinearIndices(σ)
    ctx = PottsDynamics._host_ctx(prob)
    copies, worst = 0, 0.0
    for t in CartesianIndices(σ), d in ((1, 0), (0, 1), (-1, -1))
        s = neighbor_site(σ, t, d)
        old, new = σ[t], σ[s]
        old == new && continue
        prop = CorePotts.Proposal(L[t], L[s], Tuple(t), 1, old, new)
        total(I, c, k, h) = sum(
            o[k] * h * (σ[neighbor_site(σ, I, o)] == c) for o in ball_offsets(2, 3)
        )
        want = 0.3 * (total(s, new, 2, 2.0) - total(t, old, 1, 1.0))
        got = prob.f.delta_H(prob.u0, prob.p, prop, ctx) -
            prob.f.delta_H(prob.u0, free.p, prop, ctx)
        worst = max(worst, abs(got - want))
        copies += 1
    end
    @test copies > 50
    @test worst < 1.0e-10
    for (p, alg) in ((prob, SequentialCPM()), (prob, CheckerboardCPM()))
        integ = init(p, alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:3)
        @test minimum(call_allocated(step!, integ) for _ in 1:5) == 0
    end
end

@testitem "offset(n): refused outside a neighborhood fold and in distinct" setup = [
    OffsetFoldsSetup,
] tags = [:potts] begin
    using PottsDynamics
    using PottsDynamics: PottsCompileError
    function refused(name, update; phase = Symbol("@after_mcs"))
        return thrown() do
            @eval begin
                @potts_model $name begin
                    @kinds medium cell
                    @variables q(site) = 0.0
                    @lattice Lattice((24, 24); neighborhood = Moore(1))
                    @energy cells => (volume - 60.0)^2
                    $(Expr(:macrocall, phase, LineNumberNode(1), update))
                    @sweep Metropolis(; temperature = 5.0)
                end
            end
            mtkcompile(Base.invokelatest(getglobal(@__MODULE__, name); name = :m))
        end
    end
    fold = "variable of a fold over a neighborhood"
    @testset "$name" for (name, update, word) in (
            (
                :OFDistinct,
                :(q ~ distinct(owner[n] for n in Moore(1)(site) if offset(n)[1] > 0)),
                "`distinct`",
            ),
            (:OFSite, :(q ~ offset(site)[1]), fold),
            (:OFNumber, :(q ~ offset(3)[1]), fold),
            (:OFSites, :(q ~ sum(offset(s)[1] for s in sites)), fold),
            (:OFCells, :(q ~ sum(offset(c)[1] for c in cells)), fold),
        )
        e = refused(name, update)
        @test e isa PottsCompileError
        @test occursin("`offset(n)`", e.msg) && occursin(word, e.msg)
    end
    write = :((q[n] ~ offset(n)[1] for n in Moore(1)(target)))
    e = refused(:OFWrite, write; phase = Symbol("@on_copy"))
    @test e isa PottsCompileError && occursin(fold, e.msg)
    # an axis that the lattice does not have
    @testset "offset(n)[$k]" for (name, k) in (
            (:OFAxis3, 3), (:OFAxis0, 0), (:OFAxisV, :mcs),
        )
        e = refused(name, :(q ~ sum(offset(n)[$k] for n in Moore(1)(site))))
        @test e isa PottsCompileError && occursin("`offset(n)[$k", e.msg)
        @test occursin("from 1 to 2", e.msg)
    end
    # `lag` keeps no history of it
    e = refused(:OFLag, :(q ~ sum(lag(offset(n)[1], 1) for n in Moore(1)(site))))
    @test e isa PottsCompileError && occursin("`offset(…)`", e.msg)
    # the name is reserved, and controls build
    e = thrown() do
        @eval @potts_model OFParam begin
            @kinds medium cell
            @parameters offset = 1.0
            @lattice Lattice((24, 24))
            @energy cells => (volume - 60.0)^2
            @sweep Metropolis(; temperature = 5.0)
        end
    end
    @test e !== nothing && occursin("`offset`", sprint(showerror, e))
    @test refused(
        :OFOuter, :(
            q ~ sum(
                distinct(owner[m] for m in Moore(1)(n) if offset(n)[1] > 0)
                    for n in Moore(1)(site)
            )
        )
    ) === nothing
end
