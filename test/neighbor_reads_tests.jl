# Contact reads between sweeps over a named neighborhood (`relation = …`, #247), per unit
# length (`per_length = true`, #247), as a weighted mean (`weights`, `default`, #248) and as
# a contact point (`contact_point`, #245), against a brute force from σ on square, hexagonal
# and 3D lattices with periodic seams, on the CPU, on the device and in a batch.

@testsetup module NeighborReadsSetup
using PottsDynamics
using PottsDynamics: CorePotts

@potts_model NRead begin
    @structural_parameters begin
        dims = (20, 20)
        geometry = Square()
        hood = Moore(1)
        wide = Moore(2)
        temp = 6.0
        J = 4.0
    end
    @kinds medium A B
    @variables begin
        lab(cell) = 0.0
        f_count(cell) = 0.0
        f_sum(cell) = 0.0
        f_medium(cell) = 0.0
        f_mixed(cell) = 0.0
        len(cell) = 0.0
        f_len(cell) = 0.0
        wm(cell) = 0.0
        wz(cell) = 0.0
        wd(cell) = 0.0
        best(cell)::CellRef
        p_med(cell) = 0.0
        p_sum(cell) = 0.0
        p_far(cell) = 0.0
        p_best(cell) = 0.0
        p_self(cell) = 0.0
    end
    @lattice Lattice(dims; geometry, boundary = Periodic())
    @neighborhoods begin
        contact = hood
        far = wide
    end
    @energy begin
        cells(A, B) => (volume - 9)^2
        contacts => J * (kind != neighbor_kind)
    end
    @after_mcs begin
        f_count ~ count(true for n in neighbors(id; relation = far))
        # the fold's neighborhood without the keyword
        f_sum ~ sum(common_surface_area(id, n) for n in neighbors(id; relation = far))
        f_medium ~ common_surface_area(id, 0; relation = far)
        # the contact neighborhood's cells, with their measure over `far`
        f_mixed ~ sum(common_surface_area(id, n; relation = far) for n in neighbors(id))
        len ~ common_surface_area(id, 0; per_length = true)
        f_len ~ sum(
            common_surface_area(id, n; per_length = true)
                for n in neighbors(id; relation = far)
        )
        wm ~ mean(
            lab[n] for n in neighbors(id); weights = common_surface_area(id, n),
            default = -1.0
        )
        # a zero total weight: the default, read in the cell's scope
        wz ~ mean(lab[n] for n in neighbors(id); weights = 0.0 * lab[n], default = -lab)
        wd ~ mean(lab[n] for n in neighbors(id) if kind[n] == B; default = -2.0)
        best ~ argmax(common_surface_area(id, n) for n in neighbors(id))
        p_med ~ contact_point(id, 0, 1)
        p_sum ~ sum(
            contact_point(id, n, 1) + 3 * contact_point(n, id)[2] for n in neighbors(id)
        )
        p_far ~ sum(contact_point(id, n, 2) for n in neighbors(id; relation = far))
        p_best ~ contact_point(id, best, 2)
        p_self ~ contact_point(id, id, 1)
    end
    @observed e_point(cell) ~ contact_point(id, 0, 2; relation = far)
    @sweep Metropolis(; temperature = temp)
end

# A weighted relation, which has no per-length constant: the measure is the sum of the
# weights, and each link counts once in the point
@potts_model NRWeighted begin
    @structural_parameters begin
        dims = (20, 20)
        geometry = Square()
        hood = CorePotts.Weighted(Moore(1), o -> 1 / sqrt(sum(abs2, o)))
        wide = Moore(2)
    end
    @kinds medium A B
    @variables begin
        lab(cell) = 0.0
        wm(cell) = 0.0
        best(cell)::CellRef
        p_med(cell) = 0.0
        p_sum(cell) = 0.0
        p_best(cell) = 0.0
    end
    @lattice Lattice(dims; geometry, boundary = Periodic())
    @neighborhoods begin
        contact = hood
        far = wide
    end
    @energy begin
        cells(A, B) => (volume - 9)^2
        contacts => 4.0 * (kind != neighbor_kind)
    end
    @after_mcs begin
        wm ~ mean(
            lab[n] for n in neighbors(id); weights = common_surface_area(id, n),
            default = -1.0
        )
        best ~ argmax(common_surface_area(id, n) for n in neighbors(id))
        p_med ~ contact_point(id, 0, 1)
        p_sum ~ sum(
            contact_point(id, n, 1) + 3 * contact_point(n, id)[2] for n in neighbors(id)
        )
        p_best ~ contact_point(id, best, 2)
    end
    @observed e_point(cell) ~ contact_point(id, 0, 2; relation = far)
    @sweep Metropolis(; temperature = 6.0)
end

"""
The links of every cell pair of σ over `rel`, medium 0: `(a, b) => (weight, point)`, with
`point` the mean midpoint of the links in the minimum image about one site of `a`, wrapped
and embedded. Written without the table, its anchors or `contact_position`.
"""
function nr_oracle(σ, lat, rel)
    N, L = ndims(σ), size(σ)
    I = CartesianIndices(σ)
    acc = Dict{Tuple{Int, Int}, Tuple{Float64, Vector{Float64}, Int}}()
    ref = Dict{Int, NTuple{N, Int}}()
    for x in I
        a = Int(σ[x])
        a == 0 && continue
        r = get!(ref, a, Tuple(x))
        # the image of x nearest to r (cells are far smaller than half the lattice)
        near = ntuple(e -> r[e] + mod(x[e] - r[e] + L[e] ÷ 2, L[e]) - L[e] ÷ 2, N)
        for k in 1:length(rel)
            d = Tuple(rel.offsets[k])
            b = Int(σ[ntuple(e -> mod1(x[e] + d[e], L[e]), N)...])
            b == a && continue
            w, s, n = get(acc, (a, b), (0.0, zeros(N), 0))
            mid = [near[e] + d[e] / 2 for e in 1:N]
            acc[(a, b)] = (w + Float64(CorePotts.weight(rel, k)), s + mid, n + 1)
        end
    end
    return Dict(
        ab => (w, CorePotts.embed(lat, ntuple(e -> mod(s[e] / n - 1, L[e]) + 1, N)))
            for (ab, (w, s, n)) in acc
    )
end

"""The names of the reads of `u` that differ from the brute force of its σ."""
function nr_wrong(u, lat, hood, wide; rtol)
    σ = Array(u.ownership)
    near = nr_oracle(σ, lat, CorePotts.relation(hood, lat))
    far = nr_oracle(σ, lat, CorePotts.relation(wide, lat))
    # (a weighted relation has no such constant, and `NRWeighted` does not read it)
    scale(R) = haskey(u.cell, :len) ? CorePotts.per_length_scale(R, lat) : 1.0
    cn, cf = scale(hood), scale(wide)
    col(s) = Array(getfield(u.cell, s))
    lab, kinds, vol = col(:lab), col(:kind), col(:volume)
    ids(t, c) = sort!([b for (a, b) in keys(t) if a == c && b != 0])
    w(t, a, b) = haskey(t, (a, b)) ? t[(a, b)][1] : 0.0
    p(t, a, b, k) = haskey(t, (a, b)) ? t[(a, b)][2][k] : 0.0
    bad = Set{Symbol}()
    for c in findall(>(0), vol)
        nb, nf = ids(near, c), ids(far, c)
        kb = filter(b -> kinds[b] == 2, nb)
        best = isempty(nb) ? 0 : nb[argmax([w(near, c, b) for b in nb])]
        want = (
            f_count = length(nf), f_sum = sum(b -> w(far, c, b), nf; init = 0.0),
            f_medium = w(far, c, 0), f_mixed = sum(b -> w(far, c, b), nb; init = 0.0),
            len = w(near, c, 0) / cn, f_len = sum(b -> w(far, c, b), nf; init = 0.0) / cf,
            wm = isempty(nb) ? -1.0 :
                sum(b -> w(near, c, b) * lab[b], nb) / sum(b -> w(near, c, b), nb),
            wz = -lab[c], wd = isempty(kb) ? -2.0 : sum(b -> lab[b], kb) / length(kb),
            best = best, p_med = p(near, c, 0, 1),
            p_sum = sum(b -> p(near, c, b, 1) + 3 * p(near, b, c, 2), nb; init = 0.0),
            p_far = sum(b -> p(far, c, b, 2), nf; init = 0.0),
            # `best = 0` (no neighbor) is the medium
            p_best = p(near, c, best, 2), p_self = 0.0,
        )
        for k in intersect(keys(want), keys(u.cell))
            isapprox(col(k)[c], want[k]; rtol, atol = rtol) || push!(bad, k)
        end
    end
    return sort!(collect(bad))
end

const NR_CASES = (
    (NRead, (20, 20), Square(), Moore(1), Moore(2)),
    (NRead, (20, 20), Hexagonal(), Hex(1), Hex(2)),
    (NRead, (12, 12, 12), Square(), Moore(1), EuclideanBall(2.0)),
    (
        NRWeighted, (20, 20), Square(),
        CorePotts.Weighted(Moore(1), o -> 1 / sqrt(sum(abs2, o))), Moore(2),
    ),
)
end

@testitem "contact reads: every form equals a brute force from σ" setup = [
    NeighborFoldsSetup, NeighborReadsSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    for (model, dims, geometry, hood, wide) in NeighborReadsSetup.NR_CASES,
            alg in (SequentialCPM(), CheckerboardCPM())

        σ, n = NeighborFoldsSetup.nf_state(dims)
        sys = model(; name = :nr, dims, geometry, hood, wide)
        prob = PottsProblem(sys, NeighborFoldsSetup.nf_op(σ, n), (0, 5); seed = 2)
        lat = prob.lattice
        sol = solve(prob, alg; saveat = 1)
        @test PottsDynamics.SciMLBase.successful_retcode(sol)
        @test sol.u[end].ownership != σ
        for u in sol.u[2:end]
            @test NeighborReadsSetup.nr_wrong(u, lat, hood, wide; rtol = 1.0e-9) == Symbol[]
        end
        # `@observed`, from a table rebuilt on the host
        far = NeighborReadsSetup.nr_oracle(
            sol.u[end].ownership, lat, CorePotts.relation(wide, lat)
        )
        e = sol[sys.e_point][end]
        for c in findall(>(0), sol.u[end].cell.volume)
            @test e[c] ≈ (haskey(far, (c, 0)) ? far[(c, 0)][2][2] : 0.0)
        end
    end
end

@testitem "contact reads: a lone cell, a zero weight and the seam" setup = [
    NeighborFoldsSetup, NeighborReadsSetup,
] tags = [:potts, :symbolic] begin
    # a cell across both seams, held still, whose contact point with the medium is its
    # center of symmetry, and no neighbor
    σ = zeros(Int32, 20, 20)
    σ[[20, 1, 2], [20, 1, 2]] .= 1
    # (without contact energy, which would pull its corners in)
    sys = NeighborReadsSetup.NRead(; name = :nr, temp = 1.0e-9, J = 0.0)
    op = [ownership => σ, kind => [:A], :lab => [4.0]]
    prob = PottsProblem(sys, op, (0, 2); seed = 1)
    sol = solve(prob, SequentialCPM())
    c = sol.u[end].cell
    @test sol.u[end].ownership == σ
    # (`best` is 0, the medium)
    @test (c.best[1], c.p_med[1], c.p_best[1], c.p_sum[1]) == (0, 1.0, 1.0, 0.0)
    @test (c.wm[1], c.wz[1], c.wd[1]) == (-1.0, -4.0, -2.0)
    @test c.f_medium[1] > c.len[1] > 0
end

@testitem "contact reads: refused forms" setup = [NeighborFoldsSetup] tags = [
    :potts, :symbolic,
] begin
    using PottsDynamics
    function build(rule; hoods = :(far = Moore(2)))
        name = gensym(:NR)
        return @eval begin
            @potts_model $name begin
                @kinds medium A
                @variables x(cell) = 0.0
                @lattice Lattice((12, 12); neighborhood = Moore(1))
                @neighborhoods $hoods
                @energy cells => (volume - 9)^2
                $rule
                @sweep Metropolis(; temperature = 4.0)
            end
            mtkcompile($name(; name = :m))
        end
    end
    msg(rule; kw...) = NeighborFoldsSetup.nf_msg(() -> build(rule; kw...))
    @test build(:(@after_mcs x ~ contact_point(id, 0, 1; relation = far))) isa
        PottsDynamics.CompiledPottsSystem
    # the relation is a declared, symmetric neighborhood
    @test occursin(
        "@neighborhoods",
        msg(:(@after_mcs x ~ count(true for n in neighbors(id; relation = :far))))
    )
    @test occursin(
        "not symmetric",
        msg(
            :(@after_mcs x ~ common_surface_area(id, 0; relation = far));
            hoods = :(far = Stencil([(1, 0)]))
        )
    )
    # `weights` and `default` belong to `mean` over neighbors
    for k in (:weights, :default)
        @test occursin(
            "keywords of `mean`",
            msg(:(@after_mcs x ~ sum(x[n] for n in neighbors(id); $k = 1.0)))
        )
    end
    # `weights` needs `neighbors(…)`
    for rule in (
            :(@after_mcs x ~ mean(x for c in cells; weights = volume)),
            :(@after_mcs x ~ mean(x for c in cells(A); weights = x)),
            :(@after_mcs x ~ mean(owner[s] for s in far(1); weights = owner[s])),
            :(@after_mcs x ~ mean(k for k in 1:3; weights = k)),
        )
        e = msg(rule)
        @test occursin("`weights` needs a `mean` over `neighbors(…)`", e)
        @test !occursin("Core.Box", e) && !occursin("var\"#", e)
    end
    # an axis of the lattice (checked with the lattice, as for `centroid`)
    σ = zeros(Int32, 12, 12)
    σ[4:6, 4:6] .= 1
    c3 = build(:(@after_mcs x ~ contact_point(id, 0, 3)))
    @test occursin(
        "`contact_point`: axis `3`",
        NeighborFoldsSetup.nf_msg(() -> PottsProblem(c3, [ownership => σ], (0, 1)))
    )
    # between sweeps only
    for r in (
            :(@energy cells => contact_point(id, 0, 1)),
            :(@energy cells => common_surface_area(id, 0; relation = far)),
            :(@energy cells => common_surface_area(id, 0; per_length = true)),
        )
        @test occursin(r"sweep|bound only in interfaces terms", msg(r))
    end
end

@testitem "contact reads: a warm step allocates nothing" setup = [
    NeighborFoldsSetup, NeighborReadsSetup,
] tags = [:potts, :symbolic] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    σ, n = NeighborFoldsSetup.nf_state((20, 20))
    prob = PottsProblem(
        NeighborReadsSetup.NRead(; name = :nr), NeighborFoldsSetup.nf_op(σ, n), (0, 100);
        seed = 1
    )
    for alg in (SequentialCPM(), CheckerboardCPM())
        integ = init(prob, alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:4)
        @test minimum(call_allocated(step!, integ) for _ in 1:6) == 0
    end
end

@testitem "contact reads on the device: single runs and a batch" setup = [
    NeighborFoldsSetup, NeighborReadsSetup,
] tags = [:potts, :gpu, :device] begin
    backend = NeighborFoldsSetup.PottsDevices.device_backend()
    alg = CheckerboardCPM()
    for (model, dims, geometry, hood, wide) in NeighborReadsSetup.NR_CASES
        σ, n = NeighborFoldsSetup.nf_state(dims)
        sys = model(; name = :nr, dims, geometry, hood, wide)
        prob = PottsProblem(
            sys, NeighborFoldsSetup.nf_op(σ, n), (0, 4); seed = 2, T = Float32
        )
        wrong(u) = NeighborReadsSetup.nr_wrong(u, prob.lattice, hood, wide; rtol = 1.0f-4)
        sol = solve(prob, alg; backend)
        @test Array(sol.u[end].ownership) != σ
        @test wrong(sol.u[end]) == Symbol[]
        batch = solve(
            EnsembleProblem(prob; prob_func = (q, ctx) -> remake(q; seed = ctx.sim_id)),
            alg, EnsembleBatched(; fallback = false); backend, trajectories = 4
        )
        @test length(unique(Array(b.u[end].ownership) for b in batch.u)) == 4
        for b in batch.u
            @test wrong(b.u[end]) == Symbol[]
        end
    end
end

@testitem "neighbors beside integral(x) in one model" setup = [
    NeighborFoldsSetup, NeighborReadsSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    # both are refresh items of one list: an integral without hoisted folds failed the
    # build of a model with a neighbor read (`BoundsError`)
    @potts_model NRIntegral begin
        @kinds medium A
        @variables begin
            q(site) = 1.0
            x(cell) = 0.0
            w(cell) = 0.0
            y(cell) = 0.0
        end
        @lattice Lattice((20, 20); neighborhood = Moore(1))
        @energy cells => (volume - 9)^2
        @after_mcs begin
            x ~ integral(q)
            w ~ integral(2q)
            y ~ count(true for n in neighbors(id))
        end
        @sweep Metropolis(; temperature = 4.0)
    end
    σ, n = NeighborFoldsSetup.nf_state((20, 20))
    prob = PottsProblem(NRIntegral(; name = :ni), [ownership => σ], (0, 3); seed = 1)
    u = solve(prob, SequentialCPM()).u[end]
    near = NeighborReadsSetup.nr_oracle(
        u.ownership, prob.lattice, CorePotts.relation(Moore(1), prob.lattice)
    )
    @test u.cell.x == u.cell.volume && u.cell.w == 2 * u.cell.volume
    @test u.cell.y == [count(k -> k[1] == c && k[2] != 0, keys(near)) for c in 1:n]
end
