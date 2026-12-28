# Two-sided face coefficients: `DivKGrad(:face)(K, c)` with `across(u)` (permeability of the
# faces between cells) and `DivKGrad(:face)(K, b, c)` (a directional bias), against a dense
# matrix built from the face formula.

@testsetup module LP_face
include("shared/face.jl")
include("shared/export_all.jl")
end

@testitem "face coefficients: terms and refusals" setup = [LP_face] tags = [
    :latticepde,
] begin
    ce, o = c(t, x, y), own(t, x, y)
    # static symbolic terms: every parameter and input is visible, and `substitute` works
    term = DivKGrad(:face)(gate(o, kin(t, x, y)), bias(o, kin(t, x, y)), ce)
    vs = Symbolics.get_variables(term)
    @test all(v -> any(isequal(unwrap(v)), vs), (Dc, h_, o, kin(t, x, y), ce))
    @test DivKGrad(:face).mean === :face
    @test_throws ArgumentError across(1.0)
    @test_throws ArgumentError DivKGrad(:face)(1.0, 2.0, 3.0)
    @test_throws ArgumentError Symbolics.derivative(across(o), o)
    lower(rhs, dims = (8, 8); kw...) = symbolic_discretize(
        facesystem((c, o, k) -> rhs(c, o), dims, 1.0, [Dc]; per = false),
        LatticeDiscretization(Grid(dims; kw...); T = Float64)
    )
    refusal(f) = try
        f()
        ""
    catch e
        e isa ArgumentError ? sprint(showerror, e) : rethrow()
    end
    # `across` outside a `:face` coefficient, nested, and a bias of another mean
    @test occursin("other side", refusal(() -> lower((c, o) -> Dc * across(c))))
    @test occursin(
        "other side",
        refusal(() -> lower((c, o) -> DivKGrad(:harmonic)(Dc * across(o), c)))
    )
    @test occursin(
        "nest", refusal(() -> lower((c, o) -> DivKGrad(:face)(across(across(o)), c)))
    )
    @test occursin(
        "`:face`", refusal(() -> lower((c, o) -> DivKGrad(:harmonic)(Dc, 1.0 * o, c)))
    )
    @test occursin(
        "hexagonal",
        refusal(() -> lower((c, o) -> DivKGrad(:face)(Dc, c); geometry = LatticePDE.HEX))
    )
end

@testitem "face coefficients: permeability, explicit" setup = [LP_face] tags = [
    :latticepde,
] begin
    h = 0.5
    @testset "$dims, periodic = $per" for dims in ((12, 10), (6, 6, 4)),
            per in (true, false)

        o = cells(dims)
        sys = facesystem(
            (c, o, κ) -> DivKGrad(:face)(gate(o, κ), c), dims, h, [Dc, h_, P]; per
        )
        u0 = rough(dims)
        # zero permeability: each cell keeps its total and no value enters it
        prob = faceproblem(sys, dims; vals = [P => zeros(3, 3)], tend = 5.0)
        u = final(solve(prob, ExplicitEuler(); dt = 0.25), dims)
        @test maximum(abs, celltotals(u, o) .- celltotals(u0, o)) <= 1.0e-12 * sum(u0)
        @test maximum(abs, u .- u0) > 0.1
        only1 = u0 .* (o .== 1)
        u1 = final(
            solve(
                faceproblem(sys, dims; u0 = only1, vals = [P => zeros(3, 3)], tend = 5.0),
                ExplicitEuler(); dt = 0.25
            ), dims
        )
        @test all(iszero, u1[o .!= 1])
        # the control: a coefficient of the kind alone leaks between touching cells
        ctl = facesystem(
            (c, o, κ) -> DivKGrad(:harmonic)(ifelse(o == 0, 0.0, Dc), c), dims, h, [Dc]; per
        )
        uc = final(
            solve(
                faceproblem(ctl, dims; u0 = only1, tend = 5.0),
                ExplicitEuler(; substeps = 8); dt = 0.25
            ), dims
        )
        @test sum(uc[o .> 1]) > 0.05 * sum(only1)
        # the pair table: the Euler steps of the matrix
        prob = faceproblem(sys, dims; vals = [P => PM])
        A = facematrix(dims, per, h, siteK(o, 0.1, h, PM), (i, j) -> 1.0)
        v = euler(A, u0, 0.05, 20)
        w = final(solve(prob, ExplicitEuler(; substeps = 2); dt = 0.1), dims)
        @test vec(w) ≈ v rtol = 1.0e-13
        # the bound covers the spectrum, and is not far above it
        ρ = maximum(abs, eigvals(A))
        ρb = facebound(sys, dims, ["P" => PM])
        @test ρ <= ρb <= 2.5ρ
    end
end

@testitem "face coefficients: directional bias" setup = [LP_face] tags = [:latticepde] begin
    h = 0.5
    rhs(c, o, κ) = DivKGrad(:face)(gate(o, κ), bias(o, κ), c)
    vals = [P => PM, B => BM]
    @testset "$dims, periodic = $per" for dims in ((12, 10), (6, 6, 4)),
            per in (true, false)

        o, u0 = cells(dims), rough(dims)
        A = facematrix(dims, per, h, siteK(o, 0.1, h, PM), siteb(o, BM))
        @test maximum(abs, sum(A; dims = 1)) < 1.0e-13          # (columns conserve)
        sys = facesystem(rhs, dims, h, [Dc, h_, P, B]; per)
        prob = faceproblem(sys, dims; vals)
        w = final(solve(prob, ExplicitEuler(; substeps = 2); dt = 0.1), dims)
        @test vec(w) ≈ euler(A, u0, 0.05, 20) rtol = 1.0e-13
        @test sum(w) ≈ sum(u0) rtol = 1.0e-13
        ue = final(solve(prob, ExplicitEuler(); dt = 0.5), dims)
        @test all(>=(0), ue)
        @test sum(ue) ≈ sum(u0) rtol = 1.0e-13
        ub = final(solve(prob, BackwardEuler(; substeps = 1); dt = 0.1), dims)
        @test vec(ub) ≈ backward(A, u0, 0.1, 10) rtol = 1.0e-4
        @test sum(ub) ≈ sum(u0) rtol = 1.0e-9
        E = exp(A) * vec(u0)
        @test vec(final(solve(prob, CrankNicolson(); dt = 0.05), dims)) ≈ E rtol = 2.0e-3
        @test vec(final(solve(prob, BDF2(); dt = 0.05), dims)) ≈ E rtol = 2.0e-3
        @test maximum(abs, eigvals(A)) <= facebound(sys, dims, ["P" => PM, "B" => BM])
    end
end

# a bias spelled out per pair of kinds compares both sides with every kind (8 indicators):
# the bound takes only the assignments that can occur
@testitem "face coefficients: a bias by kind with scalars has a bound" setup = [
    LP_face,
] tags = [:latticepde] begin
    @parameters P12 = 0.4 b12 = 2.0 b21 = 0.5
    h, dims = 0.5, (12, 10)
    function rhs(c, o, κ)
        closed = (κ == 0) | (across(κ) == 0)
        K = ifelse(o == across(o), Dc, ifelse(closed, 0.0, h_ * P12))
        b = ifelse(
            (κ == 1) & (across(κ) == 2), b12,
            ifelse((κ == 2) & (across(κ) == 1), b21, 1.0)
        )
        return DivKGrad(:face)(K, b, c)
    end
    o, u0 = cells(dims), rough(dims)
    T12 = [0.0 0.0 0.0; 0.0 0.4 0.4; 0.0 0.4 0.4]
    b12s = [1.0 1.0 1.0; 1.0 1.0 2.0; 1.0 0.5 1.0]
    A = facematrix(dims, true, h, siteK(o, 0.1, h, T12), siteb(o, b12s))
    sys = facesystem(rhs, dims, h, [Dc, h_, P12, b12, b21])
    ρb = facebound(sys, dims, [])
    @test maximum(abs, eigvals(A)) <= ρb
    @test ρb ≈ 4 * (h * 0.4 * 2.0) * 2 / h^2          # (4 max(K_f b) Σ 1/h²)
    prob = faceproblem(sys, dims)
    ue = final(solve(prob, ExplicitEuler(); dt = 0.5), dims)
    @test all(>=(0), ue)
    @test sum(ue) ≈ sum(u0) rtol = 1.0e-13
    E = exp(A) * vec(u0)
    uf = final(solve(prob, ExplicitEuler(; substeps = 50); dt = 0.05), dims)
    @test vec(uf) ≈ E rtol = 2.0e-3
    # every assignment that the values of two reads give is taken; equal numbers of two
    # types do not exclude each other, and an inequality is free
    ks = map(q -> unwrap(kin(t, x, y) == q), (0, 1, 2, 3))
    js = map(q -> unwrap(own(t, x, y) == q), (1, 1.0, 2))
    inds = Any[ks..., js..., unwrap(Dc < 1)]
    got = LatticePDE._assignments(inds)
    for a in 0:4, b in 0:3, q in 0:1
        @test Int[(a .== (0:3))...; (b .== (1, 1.0, 2))...; q] in got
    end
    @test length(got) == 60          # (of 2^8)
    @test length(LatticePDE._assignments(inds[1:6])) == 2^6
    @test LatticePDE._assignments(Any[inds; unwrap(h_ < 1)]) === nothing
end

# `across` of a `Bool` input is a `Bool` term: a condition, and the argument of `!` and `&`
@testitem "face coefficients: across of a Bool input" setup = [LP_face] tags = [
    :latticepde,
] begin
    @parameters Ds = 0.05
    dims, h = (12, 10), 0.5
    u0, r = rough(dims), rim(t, x, y)
    on = [isodd(s[1] + s[2] ÷ 3) for s in CartesianIndices(dims)]
    type(u) = LatticePDE.SymbolicUtils.symtype(unwrap(u))
    @test type(across(r)) === Bool && type(across(!r)) === Bool
    @test type(across(own(t, x, y))) === Int32 && type(across(c(t, x, y))) === Real
    sel(q, a, b) = q ? a : b
    far(a, b) = (i, j) -> sel(on[j], a, b)
    both(i, j) = sel(on[i] && on[j], 0.1, 0.0)
    forms = [
        "ifelse(across(rim), …)" => (ifelse(across(r), Dc, Ds), far(0.1, 0.05)),
        "across(ifelse(rim, …))" => (across(ifelse(r, Dc, Ds)), far(0.1, 0.05)),
        "across(!rim)" => (ifelse(across(!r), Dc, Ds), far(0.05, 0.1)),
        "rim & across(rim)" => (ifelse(r & across(r), Dc, 0.0), both),
        "rim * across(rim)" => (Dc * r * across(r), both),
        "rim == across(rim)" =>
            (ifelse(r == across(r), Dc, 0.0), (i, j) -> sel(on[i] == on[j], 0.1, 0.0)),
    ]
    b(i, j) = on[j] ? 2.0 : 0.5
    @testset "$name, biased = $biased" for (name, (K, Kij)) in forms,
            biased in (false, true)

        w = ifelse(across(r), 2.0, 0.5)
        sys = facesystem(dims, h, [Dc, Ds]; extra = [r]) do c, o, κ
            biased ? DivKGrad(:face)(K, w, c) : DivKGrad(:face)(K, c)
        end
        A = facematrix(dims, true, h, Kij, biased ? b : (i, j) -> 1.0)
        prob = faceproblem(sys, dims; more = [r => on])
        ue = final(solve(prob, ExplicitEuler(); dt = 0.05), dims)
        @test vec(ue) ≈ euler(A, u0, 0.05, 20) rtol = 1.0e-13
        ub = final(solve(prob, BackwardEuler(; substeps = 1); dt = 0.05), dims)
        @test vec(ub) ≈ backward(A, u0, 0.05, 20) rtol = 1.0e-5
    end
end

# a table that is not symmetric: the face takes the mean of its two entries
@testitem "face coefficients: an asymmetric K" setup = [LP_face] tags = [
    :latticepde,
] begin
    PA = [0.0 0.01 0.0; 0.06 0.05 0.09; 0.0 0.01 0.04]
    h = 0.5
    @testset "$dims, biased = $biased" for dims in ((12, 10), (6, 6, 4)),
            biased in (false, true)

        o, u0 = cells(dims), rough(dims)
        sys = facesystem(dims, h, biased ? [Dc, h_, P, B] : [Dc, h_, P]) do c, o, κ
            biased ? DivKGrad(:face)(gate(o, κ), bias(o, κ), c) :
                DivKGrad(:face)(gate(o, κ), c)
        end
        K = siteK(o, 0.1, h, PA)
        @test any(K(i, j) != K(j, i) for i in eachindex(o), j in eachindex(o))
        A = facematrix(dims, true, h, K, biased ? siteb(o, BM) : (i, j) -> 1.0)
        prob = faceproblem(sys, dims; vals = biased ? [P => PA, B => BM] : [P => PA])
        ue = final(solve(prob, ExplicitEuler(); dt = 0.05), dims)
        @test vec(ue) ≈ euler(A, u0, 0.05, 20) rtol = 1.0e-13
        @test sum(ue) ≈ sum(u0) rtol = 1.0e-13
        ub = final(solve(prob, BackwardEuler(; substeps = 1); dt = 0.05), dims)
        @test vec(ub) ≈ backward(A, u0, 0.05, 20) rtol = 1.0e-5
        @test sum(ub) ≈ sum(u0) rtol = 1.0e-9
        ρ = facebound(sys, dims, biased ? ["P" => PA, "B" => BM] : ["P" => PA])
        @test maximum(abs, eigvals(A)) <= ρ
    end
end

@testitem "face coefficients: implicit permeability and steady states" setup = [
    LP_face,
] tags = [:latticepde] begin
    h, dims = 0.5, (12, 10)
    o, u0 = cells(dims), rough(dims)
    @testset "periodic = $per" for per in (true, false)
        sys = facesystem(
            (c, o, κ) -> DivKGrad(:face)(gate(o, κ), c), dims, h, [Dc, h_, P]; per
        )
        A = facematrix(dims, per, h, siteK(o, 0.1, h, PM), (i, j) -> 1.0)
        prob = faceproblem(sys, dims; vals = [P => PM])
        u = final(solve(prob, BackwardEuler(); dt = 0.1), dims)
        @test vec(u) ≈ backward(A, u0, 0.1, 10) rtol = 1.0e-6
        # zero permeability: the leak is the linear solver's tolerance
        prob = faceproblem(sys, dims; vals = [P => zeros(3, 3)], tend = 5.0)
        u = final(solve(prob, BackwardEuler(); dt = 0.25), dims)
        @test maximum(abs, celltotals(u, o) .- celltotals(u0, o)) <= 1.0e-6 * sum(u0)
        # the steady state of a decaying field with a source, with and without bias
        for (rhs, b, vals) in (
                ((c, o, κ) -> DivKGrad(:face)(gate(o, κ), c), (i, j) -> 1.0, [P => PM]),
                (
                    (c, o, κ) -> DivKGrad(:face)(gate(o, κ), bias(o, κ), c), siteb(o, BM),
                    [P => PM, B => BM],
                ),
            )
            ps = [Dc, h_, kd, sc, P, B]
            st = facesystem(
                (c, o, κ) -> rhs(c, o, κ) - kd * c + sc * (o == 1), dims, h, ps;
                per, steady = true
            )
            Ab = facematrix(dims, per, h, siteK(o, 0.1, h, PM), b)
            us = final(solve(faceproblem(st, dims; vals), QuasiSteady(); dt = 1.0), dims)
            @test vec(us) ≈ (0.2I - Ab) \ vec(0.3 .* (o .== 1)) rtol = 1.0e-5
        end
    end
end

@testitem "face coefficients: zero-flux state of a biased membrane" setup = [
    LP_face,
] tags = [:latticepde] begin
    # two halves of a closed box, each of one kind: the exact steady state is flat in each,
    # with `b₁₂ c₁ = b₂₁ c₂` at the membrane and the total kept
    dims, h = (8, 6), 0.5
    own2 = Int32[i <= 4 ? 1 : 2 for i in 1:8, j in 1:6]
    b12, b21 = 0.25, 1.5
    BB = [1.0 1 1; 1 1 b12; 1 b21 1]
    sys = facesystem(
        (c, o, κ) -> DivKGrad(:face)(gate(o, κ), bias(o, κ), c), dims, h, [Dc, h_, P, B];
        per = false
    )
    pin = [own(t, x, y) => own2, kin(t, x, y) => own2]
    prob = discretize(sys, LatticeDiscretization(Grid(dims); T = Float64); inputs = pin)
    PP = fill(0.2, 3, 3)
    c2 = 2 * b12 / (b12 + b21)
    exact = [i <= 4 ? 2 - c2 : c2 for i in 1:8, j in 1:6]
    # (it is stationary, and the flat start goes to it)
    p = [P => PP, B => BB]
    start(v) = [c(t, x, y) => v]
    q = remake(prob; p, tspan = (0.0, 10.0), u0 = start(exact))
    @test final(solve(q, ExplicitEuler(); dt = 1.0), dims) ≈ exact rtol = 1.0e-13
    q = remake(prob; p, tspan = (0.0, 1000.0), u0 = start(ones(dims)))
    u = final(solve(q, ExplicitEuler(); dt = 10.0), dims)
    @test u ≈ exact rtol = 1.0e-9
    @test sum(u) ≈ 48 rtol = 1.0e-12
end

@testitem "face coefficients: coordinates, domain, rim and Dirichlet" setup = [
    LP_face,
] tags = [:latticepde] begin
    dims, h = (12, 10), 0.5
    o, u0 = cells(dims), rough(dims)
    X(s) = (s[1] - 0.5) * h
    # a coefficient and a bias of the coordinates: conserved across a periodic seam too
    @testset "periodic = $per" for per in (true, false)
        sys = facesystem(
            (c, o, κ) -> DivKGrad(:face)(Dc * (1 + x * across(x)), 1 + 0.2x, c), dims, h,
            [Dc]; per
        )
        A = facematrix(
            dims, per, h, (i, j) -> 0.1 * (1 + X(i) * X(j)), (i, j) -> 1 + 0.2X(i)
        )
        u = final(
            solve(
                faceproblem(sys, dims; tend = 0.1), ExplicitEuler(; substeps = 1);
                dt = 0.005
            ),
            dims
        )
        @test vec(u) ≈ euler(A, u0, 0.005, 20) rtol = 1.0e-12
        @test sum(u) ≈ sum(u0) rtol = 1.0e-13
    end
    # an irregular domain: no flux through its edge, with a bias that differs there
    dm = [abs(i - 6) + abs(j - 5) <= 5 for i in 1:12, j in 1:10]
    ie = inside(t, x, y)
    sys = facesystem(
        (c, o, κ) -> DivKGrad(:face)(Dc, 1 + 0.2x, c), dims, h, [Dc]; extra = [ie],
        per = false
    )
    A = facematrix(dims, false, h, (i, j) -> 0.1, (i, j) -> 1 + 0.2X(i); ok = s -> dm[s])
    prob = faceproblem(sys, dims; more = [ie => dm], domain = "inside")
    u = final(solve(prob, ExplicitEuler(; substeps = 1); dt = 0.05), dims)
    @test vec(u) ≈ euler(A, u0, 0.05, 20) rtol = 1.0e-12
    u = final(solve(prob, BackwardEuler(; substeps = 1); dt = 0.05), dims)
    @test vec(u) ≈ backward(A, u0, 0.05, 20) rtol = 1.0e-5
    # a field on the boundary sites of each cell (#177): it stays on them, cell by cell
    re = rim(t, x, y)
    function foreign(s, d, σ)
        q = ntuple(e -> mod1(s[e] + (e == d) * σ, dims[e]), 2)
        return o[q...] != o[s]
    end
    onrim = [
        o[s] != 0 && any(foreign(s, d, σ) for d in 1:2, σ in (-1, 1))
            for s in CartesianIndices(dims)
    ]
    sys = facesystem(
        (c, o, κ) -> DivKGrad(:face)(Dc * re * across(re) * (o == across(o)), c), dims, h,
        [Dc]; extra = [re]
    )
    @testset "rim, $(nameof(typeof(alg)))" for alg in (ExplicitEuler(), BackwardEuler())
        prob = faceproblem(sys, dims; more = [re => onrim], u0 = u0 .* onrim, tend = 20.0)
        u = final(solve(prob, alg; dt = 0.5), dims)
        tol = alg isa ExplicitEuler ? 1.0e-12 : 1.0e-5
        @test maximum(abs, u[.!onrim]) <= tol
        for a in 1:4
            m = (o .== a) .& onrim
            @test sum(u[m]) ≈ sum(u0[m]) rtol = tol
            @test maximum(u[m]) - minimum(u[m]) < 0.2 * (maximum(u0[m]) - minimum(u0[m]))
        end
    end
    # a Dirichlet face: the bias of the far side does not reach the face condition
    g(per) = facesystem((c, o, κ) -> DivKGrad(:face)(Dc, 1 + 0.2x, c), dims, h, [Dc]; per)
    s0 = g(false)
    sys = PDESystem(
        MTKB.get_eqs(s0), [c(0, x, y) ~ 1.0, c(t, 0, y) ~ 2.0], MTKB.get_domain(s0),
        [t, x, y], [c(t, x, y), own(t, x, y), kin(t, x, y)], [Dc]; name = :dirichlet
    )
    A = facematrix(dims, false, h, (i, j) -> 0.1, (i, j) -> 1 + 0.2X(i))
    r = zeros(dims)
    L = LinearIndices(dims)
    for j in 1:10
        w = 2 * 0.1 * (1 + 0.2 * X((1, j))) / h^2
        A[L[1, j], L[1, j]] -= w
        r[1, j] = 2w
    end
    prob = faceproblem(sys, dims)
    u = final(solve(prob, ExplicitEuler(; substeps = 1); dt = 0.05), dims)
    @test vec(u) ≈ euler(A, u0, 0.05, 20, r) rtol = 1.0e-12
    u = final(solve(prob, BackwardEuler(; substeps = 1); dt = 0.05), dims)
    @test vec(u) ≈ backward(A, u0, 0.05, 20, r) rtol = 1.0e-5
end

@testitem "face coefficients: a biased field in a group of its own" setup = [
    LP_face,
] tags = [:latticepde] begin
    # `c` crosses a biased membrane, `w` follows it in another group: `c` is stepped as
    # alone, whatever steps `w`
    dims, h = (12, 10), 0.5
    o = cells(dims)
    @variables w(..)
    ce, we = c(t, x, y), w(t, x, y)
    s0 = facesystem(
        (c, o, κ) -> DivKGrad(:face)(gate(o, κ), bias(o, κ), c), dims, h, [Dc, h_, P, B];
        per = false
    )
    sys = PDESystem(
        [MTKB.get_eqs(s0); D(we) ~ ce - we], [MTKB.get_bcs(s0); w(0, x, y) ~ 0.0],
        MTKB.get_domain(s0), [t, x, y], [MTKB.get_dvs(s0); we], [Dc, h_, P, B];
        name = :two
    )
    prob = discretize(
        sys, LatticeDiscretization(Grid(dims); T = Float64);
        inputs = [own(t, x, y) => o, kin(t, x, y) => kinds(o)]
    )
    prob = remake(
        prob; u0 = [ce => rough(dims), we => zeros(dims)], p = [P => PM, B => BM]
    )
    A = facematrix(dims, false, h, siteK(o, 0.1, h, PM), siteb(o, BM))
    @testset "$(nameof(typeof(alg)))" for alg in (ExplicitEuler(), BackwardEuler())
        groups = FieldGroups(ce => ExplicitEuler(; substeps = 2), we => alg)
        sol = solve(prob, groups; dt = 0.1)
        u = vec(Array(sol[ce, lastindex(sol.t)]))
        @test u ≈ euler(A, rough(dims), 0.05, 20) rtol = 1.0e-13
    end
end

@testitem "face coefficients: a warm step allocates nothing" setup = [LP_face] tags = [
    :latticepde,
] begin
    dims = (16, 16)
    sys = facesystem(
        (c, o, κ) -> DivKGrad(:face)(gate(o, κ), bias(o, κ), c), dims, 1.0, [Dc, h_, P, B]
    )
    prob = faceproblem(sys, dims; T = Float32, vals = [P => PM, B => BM], tend = 100.0)
    @testset "$(nameof(typeof(alg)))" for alg in (ExplicitEuler(), BackwardEuler())
        integ = init(
            prob, alg; dt = 0.05, save_start = false, save_everystep = false,
            save_end = false
        )
        foreach(_ -> step!(integ), 1:3)
        @test minimum((@allocated step!(integ)) for _ in 1:20) == 0
    end
end
