# `boundary_normal(s; reach)` in models: every scope that reads it against a recount in
# integers, the footprint, the generated code, the refusals and warm steps. The kernel
# itself is checked in lib/CorePotts/test/boundary_normal_tests.jl.

@testsetup module BoundaryNormalSetup
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
isdefined(@__MODULE__, :FieldPDE) || include(joinpath(@__DIR__, "shared", "field_pde.jl"))
using PottsDynamics
using PottsDynamics: PottsDynamics, CorePotts

const HEX_FACES = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
"The normal of every site of σ: an integer sum of offsets, then embedded, over `h`, unit."
function recount(σ, R = 3; hex = false, closed = false, h = ntuple(_ -> 1.0, ndims(σ)))
    N = ndims(σ)
    len2(o) = hex ? o[1]^2 + o[1] * o[2] + o[2]^2 : sum(abs2, o)
    box = CartesianIndices(ntuple(_ -> (-2R):(2R), N))
    ball = [Tuple(o) for o in box if 0 < len2(Tuple(o)) <= R^2]
    near = hex ? HEX_FACES : [Tuple(o) for o in box if len2(Tuple(o)) == 1]
    function other(I, o)
        J = Tuple(I) .+ o
        closed && !checkbounds(Bool, σ, J...) && return false
        return σ[CartesianIndex(mod1.(J, size(σ)))] != σ[I]
    end
    return map(CartesianIndices(σ)) do I
        g = ntuple(_ -> 0, N)
        any(o -> other(I, o), near) || return Float64.(g)
        for o in ball
            other(I, o) && (g = g .+ o)
        end
        all(iszero, g) && return Float64.(g)
        e = (hex ? (g[1] + g[2] / 2, g[2] * sqrt(3) / 2) : Float64.(g)) ./ h
        return e ./ sqrt(sum(abs2, e))
    end
end
"Boxes of `side` sites, `gap` medium sites apart, numbered from 1."
function boxes(dims, side, gap = 0)
    σ = zeros(Int32, dims)
    c = 0
    for J in CartesianIndices(map(n -> 1:(side + gap):(n - side + 1), dims))
        c += 1
        σ[ntuple(d -> J[d]:(J[d] + side - 1), length(dims))...] .= c
    end
    return σ
end
start(σ) = [ownership => σ, PottsDynamics.kind => fill(:cell, maximum(σ))]
"The columns `name_1`, … of a state's vector site variable as one array of tuples."
function vector(u, name, N)
    cols = [Array(getproperty(u.site, Symbol(name, :_, k))) for k in 1:N]
    return map(tuple, cols...)
end
maxerr(a, b) = maximum(map((x, y) -> maximum(abs, x .- y), a, b))

# every scope between the sweeps
@potts_model BNScopes begin
    @structural_parameters begin
        dims = (24, 24)
        boundary = Periodic()
        geometry = Square()
        spacing = nothing
        reach = 3
    end
    @kinds medium cell
    @variables begin
        before(site)[1:length(dims)] = zeros(length(dims))
        after(site)[1:length(dims)] = zeros(length(dims))
        default(site) = 0.0
        summed(cell) = 0.0
        folded(cell) = 0.0
        near(site) = 0.0
    end
    @lattice Lattice(dims; boundary, geometry, spacing, neighborhood = NeighborOrder(1))
    @energy begin
        cells => (volume - 36.0)^2
        contacts => 2.0
    end
    @before_mcs before ~ boundary_normal(; reach)
    @after_mcs begin
        after ~ boundary_normal(site; reach)
        default ~ boundary_normal()[2]
        summed ~ integral(boundary_normal(; reach)[1]^2)
        folded ~ sum(
            boundary_normal(s; reach)[1]^2 for s in sites if owner[s] == id
        )
        near ~ sum(boundary_normal(n; reach)[1] for n in VonNeumann(1)(site))
    end
    @observed seen ~ boundary_normal(; reach)[1]
    @sweep Metropolis(; temperature = 5.0)
end

# a live drive at either site, an on-copy write and a stored normal in an energy
@potts_model BNCopy begin
    @structural_parameters begin
        dims = (24, 24)
        reach = 3
        at_source = true
    end
    @kinds medium cell
    @parameters begin
        μ = 4.0
        ε = 0.0
        V₀ = 100.0
    end
    @variables begin
        n(site)[1:length(dims)] = zeros(length(dims))
        won(site) = 0.0
    end
    @lattice Lattice(dims; neighborhood = Moore(1))
    @energy begin
        cells => (volume - V₀)^2
        contacts => 2.0
        sites => ε * n[1] * (kind == cell)
    end
    @before_mcs n ~ boundary_normal(; reach)
    if at_source
        @drive copy => ifelse(new != 0, -μ * boundary_normal(source; reach)[1], 0.0)
    else
        @drive copy => ifelse(old != 0, μ * boundary_normal(target; reach)[1], 0.0)
    end
    @on_copy won[target] ~ boundary_normal(source; reach)[1]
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
"The copies `(t, s)` of unlike neighbors of σ, up to `m` of them, as proposals."
function proposals(σ, m)
    out = CorePotts.Proposal[]
    L = LinearIndices(σ)
    ds = [ntuple(k -> k == d ? s : 0, ndims(σ)) for d in 1:ndims(σ) for s in (-1, 1)]
    for t in CartesianIndices(σ), d in ds
        s = CartesianIndex(mod1.(Tuple(t) .+ d, size(σ)))
        σ[s] == σ[t] && continue
        push!(out, CorePotts.Proposal(L[t], L[s], Tuple(t), 1, σ[t], σ[s]))
        length(out) == m && return out
    end
    return out
end
"The footprint of `sys`, and the distance that a checkerboard keeps for its reads."
footprint(sys) = getfield(mtkcompile(sys), :footprint)
need(f) = max(f.read, f.source_read < 0 ? 0 : f.source_read + 1)

# the other places of a copy that read a normal: a slab across x, where only a copy from a
# site with a normal along +x may pass, so its two faces move along +x
@potts_model BNSlab begin
    @structural_parameters begin
        dims = (48, 24)
        gate = :constraint
    end
    @kinds medium cell
    @variables q(site) = 0.0
    @lattice Lattice(dims; neighborhood = VonNeumann(1))
    @energy cells => 0.0 * volume
    if gate === :constraint
        @constraint boundary_normal(source)[1] > 0.9
        @sweep Metropolis(; temperature = 1.0)
    else
        # every copy costs 1: none passes at the low temperature
        @drive copy => 1.0
        @sweep Metropolis(;
            temperature = ifelse(boundary_normal(source)[1] > 0.9, 1.0e6, 1.0e-3)
        )
    end
    # the normal of the cell at both sides of a face
    @on_copy (
        q[n] ~ ifelse(owner[n] != 0, 1.0, -1.0) * boundary_normal(n)[1]
            for n in VonNeumann(1)(target)
    )
end
"The copies and the writes of a slab after 3 MCS go along +x, on any backend."
function slab_moves(gate, alg; dims = (48, 24), T = Float64, kw...)
    σ = zeros(Int32, dims)
    σ[13:36, ntuple(_ -> :, length(dims) - 1)...] .= 1
    prob = PottsProblem(BNSlab(; name = :m, dims, gate), start(σ), (0, 3); seed = 4, T)
    sol = solve(prob, alg; save_everystep = false, kw...)
    u = sol.u[end]
    d = Array(u.ownership) .- σ
    q = Array(u.site.q)
    left(x) = selectdim(x, 1, 1:24)
    right(x) = selectdim(x, 1, 25:48)
    return (;
        retcode = Symbol(sol.retcode), lost = count(<(0), left(d)),
        won = count(>(0), right(d)), wrong = count(>(0), left(d)) + count(<(0), right(d)),
        written = count(>(0.5), right(q)) > 10 && count(<(-0.5), left(q)) > 10,
        flipped = count(<(-0.5), right(q)) + count(>(0.5), left(q)),
    )
end
moved(r) = r.retcode === :Success && r.lost > 10 && r.won > 10 && r.wrong == 0 &&
    r.written && r.flipped == 0

"How many calls of the normal's kernel the generated code of `sys` has."
function normal_calls(sys)
    calls(e) = count("CorePotts.boundary_normal", string(e))
    return filter(>(0), map(calls, PottsDynamics.generated_code(sys)))
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "boundary_normal: every scope between sweeps against a recount" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    cases = (
        ("square", (24, 24), Periodic(), Square(), nothing, 3),
        ("square, closed", (24, 24), Closed(), Square(), nothing, 3),
        ("square, spacing (1, 2)", (24, 24), Periodic(), Square(), (1.0, 2.0), 3),
        ("square, reach 1", (24, 24), Periodic(), Square(), nothing, 1),
        ("hexagonal", (24, 24), Periodic(), Hexagonal(), nothing, 3),
        ("hexagonal, closed", (24, 24), Closed(), Hexagonal(), nothing, 3),
        ("cubic", (12, 12, 12), Periodic(), Square(), nothing, 2),
        ("cubic, closed", (12, 12, 12), Closed(), Square(), nothing, 3),
    )
    @testset "$name" for (name, dims, boundary, geometry, spacing, reach) in cases
        N = length(dims)
        kw = (; hex = geometry isa Hexagonal, closed = boundary isa Closed)
        h = something(spacing, ntuple(_ -> 1.0, N))
        sys = BNScopes(; name = :m, dims, boundary, geometry, spacing, reach)
        σ0 = boxes(dims, N == 2 ? 6 : 3, N == 2 ? 2 : 1)
        prob = PottsProblem(sys, start(σ0), (0, 3); seed = 4)
        # the site phases do not depend on the algorithm: the second one on three lattices
        both = name in ("square", "hexagonal", "cubic, closed")
        for alg in (SequentialCPM(), CheckerboardCPM())[1:(1 + both)]
            sol = solve(prob, alg; saveat = 1)
            last2, u = sol.u[end - 1], sol.u[end]
            σ = Array(u.ownership)
            @test σ != σ0
            want = recount(σ, reach; kw..., h)
            @test maxerr(vector(u, :after, N), want) < 1.0e-12
            # `@before_mcs` reads the state at the start of the MCS
            @test maxerr(
                vector(u, :before, N), recount(Array(last2.ownership), reach; kw..., h)
            ) < 1.0e-12
            second = getindex.(recount(σ, 3; kw..., h), 2)
            @test Array(u.site.default) ≈ second atol = 1.0e-12
            @test maximum(abs, Array(sol[:seen][end]) .- getindex.(want, 1)) < 1.0e-12
            per = [
                sum((want[I][1]^2 for I in findall(==(c), σ)); init = 0.0)
                    for c in 1:maximum(σ0)
            ]
            live = Array(u.cell.volume) .> 0
            @test Array(u.cell.summed)[live] ≈ per[live] atol = 1.0e-10
            @test Array(u.cell.folded)[live] ≈ per[live] atol = 1.0e-10
            faces = kw.hex ? HEX_FACES :
                [ntuple(k -> k == d ? s : 0, N) for d in 1:N for s in (-1, 1)]
            near = map(CartesianIndices(σ)) do I
                sum(faces) do o
                    J = Tuple(I) .+ o
                    kw.closed && !checkbounds(Bool, σ, J...) && return 0.0
                    want[CartesianIndex(mod1.(J, size(σ)))][1]
                end
            end
            @test Array(u.site.near) ≈ near atol = 1.0e-10
        end
    end
end

@testitem "boundary_normal: drives, on-copy writes, a stored normal" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    @testset "$(length(dims))D, at the $(at_source ? "source" : "target")" for dims in (
                (24, 24), (12, 12, 12),
            ), at_source in (true, false)
        N = length(dims)
        σ = boxes(dims, 5, 2)
        sys = BNCopy(; name = :m, dims, at_source)
        prob = PottsProblem(sys, start(σ), (0, 5); seed = 1)
        off = remake(prob; p = [:μ => 0.0])
        ctx = PottsDynamics._host_ctx(prob)
        want = recount(σ)
        props = proposals(σ, 400)
        worst, used = 0.0, 0
        for q in props
            drive = if at_source
                q.new != 0 ? -4.0 * want[q.source][1] : 0.0
            else
                q.old != 0 ? 4.0 * want[q.target][1] : 0.0
            end
            got = prob.f.delta_H(prob.u0, prob.p, q, ctx) -
                prob.f.delta_H(prob.u0, off.p, q, ctx)
            worst = max(worst, abs(got - drive))
            used += drive != 0
        end
        @test used > 50
        @test worst < 1.0e-9
        for alg in (SequentialCPM(), CheckerboardCPM())
            integ = init(prob, alg; save_everystep = false)
            foreach(_ -> step!(integ), 1:3)
            @test minimum(call_allocated(step!, integ) for _ in 1:5) == 0
        end
        # a commit writes the source's normal before the copy
        q = first(props)
        u = deepcopy(prob.u0)
        prob.f.commit!(u, prob.p, q, ctx)
        @test u.site.won[q.target] ≈ want[q.source][1] atol = 1.0e-12
    end

    # a protrusion at the +x side moves the cell along +x, and the opposite sign along -x
    σ = zeros(Int32, 48, 24)
    for I in CartesianIndices(σ)
        (I[1] - 24)^2 + (I[2] - 12)^2 < 36 && (σ[I] = 1)
    end
    sys = BNCopy(; name = :m, dims = (48, 24))
    function shift(alg, μ)
        turn(σ) = sum(cis(2π * I[1] / 48) for I in findall(==(1), σ))
        return sum(1:4) do seed
            p = PottsProblem(sys, [start(σ); :μ => μ; :V₀ => 113.0], (0, 40); seed)
            u = solve(p, alg; save_everystep = false).u[end]
            angle(turn(Array(u.ownership)) / turn(σ)) * 48 / 2π
        end / 4
    end
    for alg in (SequentialCPM(), CheckerboardCPM())
        @test shift(alg, 4.0) > 1.5
        @test shift(alg, -4.0) < -1.5
    end

    # the energy reads the stored normal: ΔH equals the difference of energies
    prob = PottsProblem(
        sys, [start(σ); :ε => 3.0; :μ => 0.0], (0, 3); seed = 2, track = (:energy_change,)
    )
    integ = init(prob, SequentialCPM())
    step!(integ)
    u = PottsDynamics.CorePotts.current_state(integ)
    n1 = [v[1] for v in vector(u, :n, 2)]
    @test any(!=(0), n1)
    @test total_energy(prob, u) - total_energy(remake(prob; p = [:ε => 0.0]), u) ≈
        3.0 * sum(n1[I] for I in findall(==(1), Array(u.ownership))) atol = 1.0e-9
end

@testitem "boundary_normal: @fields inputs and @divide" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    module BNPDE
    using ..FieldPDE
    @variables c(..) src(..) [input = true]
    function deposit()
        C, S = c(t, x, y), src(t, x, y)
        return pdesys([Dt(C) ~ S], [c(0, x, y) ~ 0.0], (24, 24), [C, S])
    end
    end
    @potts_model BNDeposit begin
        @kinds medium cell
        @lattice Lattice((24, 24); neighborhood = Moore(1))
        @energy cells => (volume - 100.0)^2
        @fields c = BNPDE.deposit() (
            src => ifelse(
                owner != 0, boundary_normal()[1]^2 + 2 * boundary_normal()[2], 0.0
            )
        )
        @constraint mcs < 0
        @sweep Metropolis(; temperature = 1.0)
    end
    σ = boxes((24, 24), 9, 3)
    prob = PottsProblem(
        BNDeposit(; name = :m), start(σ), (0, 1); seed = 1,
        field_solver = ExplicitEuler(substeps = 1)
    )
    u = solve(prob, SequentialCPM())[:c][end]
    want = map((s, v) -> s == 0 ? 0.0 : v[1]^2 + 2 * v[2], σ, recount(σ))
    @test any(!=(0), want)
    @test Array(u) ≈ want atol = 1.0e-10

    # an `@after_mcs` normal is the one before the division of that MCS
    @potts_model BNDivide begin
        @kinds medium cell
        @variables n(site)[1:2] = zeros(2)
        @lattice Lattice((24, 24); neighborhood = Moore(1))
        @energy cells => (volume - 60.0)^2
        @after_mcs n ~ boundary_normal()
        @divide cells(cell) when = (mcs == 0) & (volume > 40), along = minor_axis()
        @constraint mcs < 0
        @sweep Metropolis(; temperature = 1.0)
    end
    prob = PottsProblem(BNDivide(; name = :m), start(σ), (0, 2); seed = 1, capacity = 16)
    for alg in (SequentialCPM(), CheckerboardCPM())
        sol = solve(prob, alg; saveat = 1)
        τ = Array(sol.u[2].ownership)
        @test maximum(τ) == 2 * maximum(σ)
        @test maxerr(vector(sol.u[2], :n, 2), recount(σ)) < 1.0e-12
        @test maxerr(vector(sol.u[3], :n, 2), recount(τ)) < 1.0e-12
        # control: the new walls have normals
        @test recount(σ) != recount(τ)
    end
end

@testitem "boundary_normal: footprint, one table per reach and shared code" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    fp(sys) = footprint(sys)
    # `won` reads at the source in every `BNCopy`: models of their own here
    model(name, drive; hoods = :(near = Moore(1))) = @eval begin
        @potts_model $name begin
            @kinds medium cell
            @variables n(site)[1:2] = zeros(2)
            @lattice Lattice((24, 24); neighborhood = Moore(1))
            @neighborhoods $hoods
            @energy cells => (volume - 60.0)^2
            @before_mcs n ~ boundary_normal(; reach = 4)
            @drive copy => $drive
            @sweep Metropolis(; temperature = 5.0)
        end
        $name(; name = :m)
    end
    target = model(:BNTarget, :(boundary_normal(target)[1]))
    source = model(:BNSource, :(boundary_normal(source)[1]))
    @test (fp(target).read, fp(target).source_read) == (3, -1) && need(fp(target)) == 3
    @test (fp(source).read, fp(source).source_read) == (1, 3) && need(fp(source)) == 4
    # inside a fold, the reach counts from the fold's site
    nested = model(
        :BNNested, :(sum(boundary_normal(n; reach = 2)[1] for n in Moore(2)(source)))
    )
    @test fp(nested).source_read == 4
    nested = model(
        :BNNestedT, :(sum(boundary_normal(n; reach = 2)[1] for n in Moore(2)(target)))
    )
    @test fp(nested).read == 4

    # one offset table per reach: a declared ball of the same reach is the normal's table
    tables(sys) = filter(
        r -> r isa CorePotts.Relation && length(r) == 28,
        collect(values(PottsProblem(sys, start(boxes((24, 24), 6, 2)), (0, 1)).relations))
    )
    @test length(tables(target)) == 1
    ball = model(
        :BNBall, quote
            boundary_normal(target)[1] +
                sum(offset(n)[1] for n in ball(target) if owner[n] == old)
        end; hoods = :(ball = EuclideanBall(3))
    )
    @test length(tables(ball)) == 1

    # every component and power of one normal reads one call
    calls = normal_calls(BNScopes(; name = :m))
    @test !isempty(calls)
    vec3 = model(
        :BNShared, :(
            ifelse(
                new != 0,
                dot(boundary_normal(source), boundary_normal(source)) +
                    boundary_normal(source)[1] * boundary_normal(source)[2], 0.0
            )
        )
    )
    @test count(==(1), normal_calls(vec3)) == length(normal_calls(vec3))
end

@testitem "copy-scope folds: the footprint of nested and extended folds" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    ranges(f) = (f.read, f.source_read, need(f))
    dims = (12, 12, 12)
    model(name, lines...) = @eval begin
        @potts_model $name begin
            @kinds medium cell
            @parameters begin
                μ = 0.0
                ν = 0.0
            end
            @variables begin
                q(site) = 0.0
                w(site) = 0.0
            end
            @lattice Lattice($dims; neighborhood = Moore(1))
            $(lines...)
            @sweep Metropolis(; temperature = 5.0)
        end
        $name(; name = $(QuoteNode(name)))
    end
    volumes = :(@energy cells => (volume - 60.0)^2)
    drive(name, x) = model(name, volumes, :(@drive copy => $x))

    # Two systems built apart both number their folds from 1. The normals in their folds
    # count from the target in one and from the source in the other, in either order.
    at(par, s) = :(
        @drive copy => $par * sum(boundary_normal(n; reach = 2)[1] for n in Moore(1)($s))
    )
    base = model(:FPBaseTarget, volumes, at(:μ, :target))
    ext = model(:FPExtSource, at(:ν, :source))
    both = extend(ext, base)
    @test ranges(footprint(base)) == (3, -1, 3)
    @test ranges(footprint(both)) == (3, 3, 4)
    swapped = extend(
        model(:FPExtTarget, at(:μ, :target)), model(:FPBaseSource, volumes, at(:ν, :source))
    )
    @test ranges(footprint(swapped)) == (3, 3, 4)
    # and the value of each fold is that of its own site
    σ = boxes(dims, 5, 1)
    prob = PottsProblem(both, start(σ), (0, 1); seed = 1)
    ctx = PottsDynamics._host_ctx(prob)
    want = recount(σ, 2)
    total(i) = sum(
        want[mod1.(Tuple(CartesianIndices(σ)[i]) .+ Tuple(o), dims)...][1]
            for o in CartesianIndices((-1:1, -1:1, -1:1)) if o != CartesianIndex(0, 0, 0)
    )
    ΔH(p, q) = p.f.delta_H(p.u0, p.p, q, ctx)
    for (par, i) in ((:μ, :target), (:ν, :source))
        on = remake(prob; p = [par => 1.0])
        @test all(proposals(σ, 200)) do q
            isapprox(ΔH(on, q) - ΔH(prob, q), total(getfield(q, i)); atol = 1.0e-9)
        end
    end

    # the radii of nested folds add up
    inner(s) = :(count(owner[k] == 0 for k in Moore(1)($s)))
    @testset "$name" for (name, x, want) in (
            (:FPNestS, :(sum($(inner(:n)) for n in Moore(2)(source))), (1, 3, 4)),
            (:FPNestT, :(sum($(inner(:n)) for n in Moore(2)(target))), (3, -1, 3)),
            (
                :FPNest3,
                :(
                    sum(
                        sum($(inner(:m)) for m in Moore(1)(n)) for n in Moore(1)(source)
                    )
                ),
                (1, 3, 4),
            ),
            # siblings: only the nested one reaches 3
            (
                :FPSiblings,
                :(
                    sum($(inner(:n)) for n in Moore(2)(target)) +
                        sum(q[n] for n in Moore(2)(source))
                ),
                (3, 2, 3),
            ),
            # a site that a fold picks, and a choice between the two sites
            (:FPPick, inner(:(argmax(q[n] for n in Moore(2)(source)))), (1, 3, 4)),
            (:FPChoice, inner(:(ifelse(new == 0, source, target))), (1, 1, 2)),
        )
        @test ranges(footprint(drive(name, x))) == want
    end

    # neighbor writes of two systems, whose variables have one name too
    wide = model(
        :FPWide, volumes,
        :(@on_copy (q[n] ~ boundary_normal(n; reach = 2)[1] for n in Moore(2)(target)))
    )
    narrow = model(
        :FPNarrow,
        :(@on_copy (w[n] ~ boundary_normal(n; reach = 1)[1] for n in Moore(1)(target)))
    )
    for sys in (wide, extend(narrow, wide))
        f = footprint(sys)
        @test (f.read, f.write, f.source_read) == (4, 2, -1)
    end
end

@testitem "boundary_normal: constraints, temperatures and neighbor writes" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    σ = boxes((24, 24), 5, 2)
    props = proposals(σ, 400)
    want = recount(σ)
    sites = CartesianIndices(σ)
    for gate in (:constraint, :temperature)
        prob = PottsProblem(
            BNSlab(; name = :m, dims = (24, 24), gate), start(σ), (0, 1); seed = 1
        )
        f, ctx = prob.f, PottsDynamics._host_ctx(prob)
        call(g, q) = g(prob.u0, prob.p, q, ctx)
        open = [want[q.source][1] > 0.9 for q in props]
        @test 20 < count(open) < length(open) - 20
        if gate === :constraint
            @test [call(f.constraint, q) for q in props] == open
        else
            @test [call(f.temperature, q) for q in props] ==
                map(o -> o ? 1.0e6 : 1.0e-3, open)
        end
        @test (f.footprint.read, f.footprint.source_read, f.footprint.write) == (4, 3, 1)
        # each commit writes the normals before the copy at the target's neighbors
        for q in props[1:40:end]
            u = deepcopy(prob.u0)
            f.commit!(u, prob.p, q, ctx)
            near = [
                CartesianIndex(mod1.(Tuple(sites[q.target]) .+ d, size(σ)))
                    for d in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ]
            q_ = zeros(size(σ))
            foreach(I -> q_[I] = (σ[I] != 0 ? 1 : -1) * want[I][1], near)
            @test maximum(abs, Array(u.site.q) .- q_) < 1.0e-12
        end
        for alg in (SequentialCPM(), CheckerboardCPM())
            @test moved(slab_moves(gate, alg))
            @test moved(slab_moves(gate, alg; dims = (48, 12, 12), T = Float32))
            integ = init(prob, alg; save_everystep = false)
            foreach(_ -> step!(integ), 1:3)
            @test minimum(call_allocated(step!, integ) for _ in 1:5) == 0
        end
    end
end

@testitem "boundary_normal: refusals" setup = [BoundaryNormalSetup] tags = [
    :potts,
] begin
    using PottsDynamics
    using PottsDynamics: PottsCompileError
    refused(name, lines...) = thrown() do
        @eval begin
            @potts_model $name begin
                @kinds medium cell
                @parameters R = 2.0
                @variables q(site) = 0.0
                @lattice Lattice((24, 24); neighborhood = Moore(1))
                @energy cells => (volume - 60.0)^2
                $(lines...)
                @sweep Metropolis(; temperature = 5.0)
            end
        end
        mtkcompile(Base.invokelatest(getglobal(@__MODULE__, name); name = :m))
    end
    energy = ("`boundary_normal(…)`", "energies", "@before_mcs")
    reach = ("`boundary_normal(…; reach = ", "literal integer")
    site = ("`boundary_normal(s)`", "`target`")
    @testset "$name" for (name, line, words) in (
            (:BNSites, :(@energy sites => boundary_normal()[1]), energy),
            (:BNContacts, :(@energy contacts => boundary_normal()[1]), energy),
            (
                :BNFold,
                :(@energy cells => sum(boundary_normal(n)[1] for n in Moore(1)(30))),
                energy,
            ),
            (
                :BNPopulation,
                :(@energy cells => sum(boundary_normal(s)[1] for s in sites)), energy,
            ),
            (:BNZero, :(@after_mcs q ~ boundary_normal(; reach = 0)[1]), reach),
            (:BNFloat, :(@after_mcs q ~ boundary_normal(; reach = 2.5)[1]), reach),
            (:BNSymbolic, :(@after_mcs q ~ boundary_normal(; reach = R)[1]), reach),
            (:BNNumber, :(@after_mcs q ~ boundary_normal(7)[1]), site),
            (:BNCell, :(@drive copy => boundary_normal(new)[1]), site),
            (
                :BNLag, :(@after_mcs q ~ lag(boundary_normal()[1], 1)),
                ("`boundary_normal(…)`",),
            ),
            (:BNBare, :(@drive copy => boundary_normal()[1]), ("`site` is not available",)),
            (
                :BNAxis, :(@after_mcs q ~ boundary_normal()[3]),
                ("`boundary_normal(…)[3]`", "from 1 to 2"),
            ),
            (
                :BNAxisValue, :(@after_mcs q ~ boundary_normal()[mcs]),
                ("`boundary_normal(…)[mcs", "from 1 to 2"),
            ),
        )
        e = refused(name, line)
        @test e isa PottsCompileError
        for w in words
            @test occursin(w, e.msg)
        end
    end
    # the two names are reserved
    e = refused(:BNName, :(@variables boundary_normal(cell) = 0.0))
    @test e !== nothing && occursin("`boundary_normal`", sprint(showerror, e))
end

@testitem "boundary_normal: no allocation in 3D at reach 3 and 4" setup = [
    BoundaryNormalSetup,
] tags = [:potts] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    using AllocCheck: check_allocs
    @testset "reach $reach, $T" for reach in (3, 4), T in (Float64, Float32)
        dims = (24, 24, 24)
        σ = boxes(dims, 6)
        # the site phases, and a drive at the source
        for sys in (BNScopes(; name = :s, dims, reach), BNCopy(; name = :c, dims, reach))
            prob = PottsProblem(sys, start(σ), (0, 100); seed = 1, T)
            for alg in (SequentialCPM(), CheckerboardCPM())
                integ = init(prob, alg; save_everystep = false)
                foreach(_ -> step!(integ), 1:3)
                @test minimum(call_allocated(step!, integ) for _ in 1:4) == 0
            end
        end
        sys = BNCopy(; name = :c, dims, reach)
        prob = PottsProblem(sys, start(σ), (0, 100); seed = 1, T)
        ctx = PottsDynamics._host_ctx(prob)
        types = typeof.((prob.u0, prob.p, first(proposals(σ, 1)), ctx))
        for f in (prob.f.delta_H, prob.f.commit!)
            @test isempty(Base.invokelatest(check_allocs, f, types))
        end
    end
end
