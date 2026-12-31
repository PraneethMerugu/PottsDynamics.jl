# `@membrane m[1:N] = pdesys (s => expr)` (#217): a ring PDE per cell of a 2D lattice.

@testsetup module MembraneSetup
using PottsDynamics, Test, LinearAlgebra
using PottsDynamics: CorePotts
using PottsDynamics.Fields
using PottsDynamics.CorePotts.SymbolicIndexingInterface: getp, setp, getu, setu
using SciMLBase: ReturnCode

@parameters φ Dm = 0.5 kd = 0.2 ks = 1.0
@variables m(..) = 0.5 s(..) [input = true]
const M, S = m(t, φ), s(t, φ)
const polar = PDESystem(
    [Differential(t)(M) ~ Dm * laplacian(M) + ks * S - kd * M],
    [m(t, 0) ~ m(t, 2π)], [φ ∈ Interval(0, 2π)], [t, φ], [M, S], [Dm, kd, ks];
    name = :polar
)

# a component of a cell
@variables R(t) = 1.0
const CELL_CLOCK = PottsDynamics.ModelingToolkitBase.System(
    [PottsDynamics.D(R) ~ -0.1 * R], t; name = :clock
)

# `moves = false`: no copy is accepted, so the cells keep their shape
@potts_model Ring begin
    @structural_parameters begin
        N = 16
        moves = true
        strength = -2.0
        volume_term = true
    end
    @kinds medium cell
    @variables c(site) = 0.0
    @lattice Lattice((40, 40); boundary = Periodic(), neighborhood = Moore(1))
    @membrane m[1:N] = polar (s => c)
    if volume_term
        @energy Volume(cell; target = 60.0, strength = 1.0)
    end
    @energy contacts => 1.0 * (kind != neighbor_kind)
    @drive copy => strength * m[target]
    if !moves
        @constraint old == new
    end
    @observed m3(cell) ~ m[3]
    @observed total(cell) ~ sum(m[k] for k in 1:N)
    @sweep Metropolis(; temperature = 5.0)
end

function ring_labels()
    σ = zeros(Int32, 40, 40)
    σ[5:12, 5:12] .= 1
    σ[[38, 39, 40, 1, 2, 3], 20:27] .= 2
    return σ
end
const GRADIENT = [i / 40 + 0.01j for i in 1:40, j in 1:40]
function ring_problem(; T = Float64, tspan = (0, 10), op = [], solver = ExplicitEuler(), kw...)
    model = (; (k => v for (k, v) in kw if k in (:N, :moves, :strength, :volume_term, :Dm))...)
    rest = (; (k => v for (k, v) in kw if !haskey(model, k))...)
    return PottsProblem(
        Ring(; name = :r, model...),
        [ownership => ring_labels(), kind => [:cell, :cell], :c => GRADIENT, op...],
        tspan; T, seed = 3, solvers = [:m => solver], rest...
    )
end
# the ring's rate matrix for a cell of `V` sites
function ring_matrix(N, V, D, k)
    g = N^2 / (4π * V)
    L = zeros(N, N)
    for b in 1:N
        L[b, b] -= 2D * g + k
        L[b, mod1(b + 1, N)] += D * g
        L[b, mod1(b - 1, N)] += D * g
    end
    return L
end
# the input of cell `c` by brute force: the mean of `x` over the rim sites of each bin
function rim_means(prob, u, x, c, N)
    σ, ctx = u.ownership, PottsDynamics._host_ctx(prob)
    out, n = zeros(N), zeros(Int, N)
    for i in eachindex(σ)
        σ[i] == c && CorePotts.is_boundary_site(σ, ctx, i) || continue
        y = CorePotts.coordinates(ctx.lattice, i)
        b = CorePotts.membrane_bin(Float64, u.cell, ctx, c, y, Val(N))
        out[b] += x[i]
        n[b] += 1
    end
    return out ./ n
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "@membrane: the ring PDE against its scheme" setup = [MembraneSetup] tags = [
    :potts, :membrane,
] begin
    N = 16
    m0 = [1 + cos(b) for b in 1:N]
    for T in (Float64, Float32), solver in
            (ExplicitEuler(; substeps = 60), BackwardEuler(; substeps = 4))
        prob = ring_problem(; T, moves = false, solver, op = [:m => m0], tspan = (0, 5))
        u = solve(prob, SequentialCPM()).u[end]
        @test u.ownership == ring_labels()
        for c in 1:2
            L = ring_matrix(N, prob.u0.cell.volume[c], 0.5, 0.2)
            q = rim_means(prob, prob.u0, GRADIENT, c, N)
            @test all(isfinite, q)
            h = 1 / solver.substeps
            x = copy(m0)
            for _ in 1:(5 * solver.substeps)
                x = solver isa ExplicitEuler ? x + h * (L * x + q) : (I - h * L) \ (x + h * q)
            end
            @test u.cell.m[:, c] ≈ x rtol = (solver isa ExplicitEuler ? 1.0e-5 : 3.0e-3)
        end
    end
    # both converge to the exact solution; diffusion alone keeps the amount
    exact(L, q, t) = exp(t * L) * (m0 + L \ q) - L \ q
    prob = ring_problem(;
        moves = false, op = [:m => m0], tspan = (0, 5), solver = ExplicitEuler(; substeps = 4000)
    )
    u = solve(prob, SequentialCPM()).u[end]
    L = ring_matrix(N, 64, 0.5, 0.2)
    @test u.cell.m[:, 1] ≈ exact(L, rim_means(prob, prob.u0, GRADIENT, 1, N), 5) rtol = 1.0e-3
    p = remake(ring_problem(; moves = false, op = [:m => m0]); p = [:kd => 0.0, :ks => 0.0])
    @test vec(sum(solve(p, SequentialCPM()).u[end].cell.m; dims = 1)) ≈ fill(sum(m0), 2)
    # the bound of the metric (a cell of one site) chooses the substeps
    auto = ring_problem()
    @test substep_counts(auto) == [ceil(Int, (4 * 0.5 * N^2 / 4π + 0.2) / 1.8)]
    @test solve(auto, SequentialCPM()).retcode == ReturnCode.Success
end

@testitem "@membrane: initial values, indexing, remake, @extend and saves" setup = [
    MembraneSetup,
] tags = [:potts, :membrane] begin
    prob = ring_problem()
    @test prob.u0.cell.m == fill(0.5, 16, 2)
    @test ring_problem(; op = [:m => 1:16]).u0.cell.m == repeat(1.0:16, 1, 2)
    m0 = [b + 100c for b in 1:16, c in 1:2]
    @test ring_problem(; op = [:m => m0]).u0.cell.m == m0
    @test_throws "a 16 × 2 matrix (bins × cells)" ring_problem(; op = [:m => zeros(2, 16)])
    # `sol[:m]` is bins × cells, `m[k]` a cell quantity
    sol = solve(ring_problem(; op = [:m => m0]), SequentialCPM())
    @test size(sol[:m][end]) == (16, 2)
    @test sol[:m][1] == m0
    @test sol[:m3][end] == sol[:m][end][3, :]
    @test sol[:total][end] ≈ vec(sum(sol[:m][end]; dims = 1))
    @test getu(sol, :m)(sol)[end] == sol[:m][end]
    @test solve(prob, SequentialCPM(); save_idxs = [:m])[:m][end] == solve(prob, SequentialCPM())[:m][end]
    # setters
    integ = init(prob, SequentialCPM())
    step!(integ)
    setu(integ, :m)(integ, m0)
    @test integ[:m] == m0
    integ[:m] = 2.0
    @test integ[:m] == fill(2.0, 16, 2)
    @test_throws DimensionMismatch integ[:m] = zeros(3, 2)
    # parameters of the PDESystem are the model's
    @test getp(prob, :Dm)(prob) == 0.5
    @test ring_problem(; Dm = 0.25).p.Dm == 0.25
    q = remake(prob; p = [:Dm => 0.0])
    @test q.f.fingerprint == prob.f.fingerprint && typeof(q) === typeof(prob)
    @test solve(q, SequentialCPM())[:m][end] != solve(prob, SequentialCPM())[:m][end]
    integ = init(prob, SequentialCPM())
    setp(integ, :ks)(integ, 0.0)
    setp(integ, :kd)(integ, 0.0)
    foreach(_ -> step!(integ), 1:3)
    @test integ[:m] ≈ fill(0.5, 16, 2)
    # a new state and a new solver
    q = remake(prob; u0 = [ownership => ring_labels(), kind => [:cell, :cell], :m => m0])
    @test q.u0.cell.m == m0
    σ3 = ring_labels()
    σ3[20:25, 20:25] .= 3
    @test_throws "build a new problem" remake(
        prob; u0 = [ownership => σ3, kind => fill(:cell, 3)]
    )
    q = remake(prob; solvers = [:m => BackwardEuler()])
    @test q.f.fingerprint != prob.f.fingerprint
    # the fingerprint does not depend on the number of cell slots, and holds the bins
    @test ring_problem(; capacity = 9).f.fingerprint == prob.f.fingerprint
    @test ring_problem(; N = 8).f.fingerprint != prob.f.fingerprint
    # an extension reads the base's membrane, and may bind the name
    @potts_model Child begin
        @extend m = base = Ring(; N = 8)
        @drive copy => 0.5 * m[source]
        @observed first_bin(cell) ~ m[1]
    end
    p = PottsProblem(
        Child(; name = :c), [ownership => ring_labels(), kind => [1, 1], :m => 1:8], (0, 3)
    )
    @test size(p.u0.cell.m) == (8, 2)
    csol = solve(p, SequentialCPM())
    @test csol[:first_bin][end] == csol[:m][end][1, :]
    @test occursin("membrane m[1:8] = polar (s => c(t))", sprint(show, MIME"text/plain"(), Child(; name = :c)))
    # a checkpoint continues the run
    mktempdir() do dir
        whole = init(prob, SequentialCPM())
        foreach(_ -> step!(whole), 1:4)
        path = joinpath(dir, "ck.jls")
        save_checkpoint(path, checkpoint(whole))
        rest = solve!(init(prob, SequentialCPM(); checkpoint = load_checkpoint(path)))
        full = solve(prob, SequentialCPM())
        @test rest.u[end].cell.m == full.u[end].cell.m
        @test rest.u[end].ownership == full.u[end].ownership
    end
end

@testitem "@membrane: the drive reads the target's bin in the new cell" setup = [
    MembraneSetup,
] tags = [:potts, :membrane] begin
    m0 = [b + 100.0c for b in 1:16, c in 1:2]
    @potts_model Both begin
        @extend m = base = Ring(; strength = 0.0)
        @drive copy => m[source] + 1000 * m[target, old]
    end
    plain = ring_problem(; op = [:m => m0], strength = 1.0)
    both = PottsProblem(
        Both(; name = :b), [ownership => ring_labels(), kind => [1, 1], :m => m0], (0, 1)
    )
    σ, lat = ring_labels(), plain.lattice
    ctx = PottsDynamics._host_ctx(plain)
    bin(c, x) = m0[CorePotts.membrane_bin(Float64, plain.u0.cell, ctx, c, x, Val(16)), c]
    drive(p, prop) = p.f.delta_H(p.u0, p.p, prop, PottsDynamics._host_ctx(p)) -
        energy_change(p, p.u0, prop)
    seen = Set{Float64}()
    for I in CartesianIndices(σ), d in ((1, 0), (-1, 0), (0, 1), (0, -1))
        x = Tuple(I)
        y = mod1.(x .+ d, 40)
        σ[x...] == σ[y...] && continue
        old, new = Int(σ[x...]), Int(σ[y...])
        prop = CorePotts.Proposal(
            CorePotts.linear_index(lat, x), CorePotts.linear_index(lat, y), x, 1,
            Int32(old), Int32(new)
        )
        want = new == 0 ? 0.0 : bin(new, x)
        @test drive(plain, prop) ≈ want
        push!(seen, want)
        a = new == 0 ? 0.0 : bin(new, y)
        b = old == 0 ? 0.0 : bin(old, x)
        @test drive(both, prop) ≈ a + 1000b
    end
    @test length(seen) > 20
    # a cell whose bins favor +x moves that way; without the drive it does not
    front = [cos((b - 0.5) * 2π / 16) for b in 1:16]
    function shift(strength)
        p = ring_problem(; strength, op = [:m => front], tspan = (0, 60))
        p = remake(p; p = [:ks => 0.0, :kd => 0.0, :Dm => 0.0])
        u = solve(p, SequentialCPM()).u[end]
        x0 = CorePotts.centroid(p.u0.cell, p.lattice, 1)[1]
        d = CorePotts.centroid(u.cell, p.lattice, 1)[1] - x0
        return d - 40 * round(d / 40)
    end
    @test shift(-20.0) > 3 + abs(shift(0.0))
end

@testitem "@membrane: divisions, new cells, updates and ODEs" setup = [
    MembraneSetup,
] tags = [:potts, :membrane] begin
    @potts_model Life begin
        @extend cell, m = base = Ring(; strength = 0.0, moves = false)
        @variables begin
            q(cell) = 0.0
            r(cell) = 0.0
            made(model) = 0.0
        end
        @after_mcs q ~ m[1] + 10 * m[2]
        @equations D(r) ~ m[2]
        @divide cells(cell) when = (volume > 60 && mcs == 2) along = RandomPlane()
        @create cell when = mcs == 3 at = Sphere((30.0, 5.0), 2.5)
    end
    m0 = [b + 100.0c for b in 1:16, c in 1:2]
    prob = PottsProblem(
        Life(; name = :l),
        [
            ownership => ring_labels(), kind => [1, 1], :m => m0, :Dm => 0.0, :kd => 0.0,
            :ks => 0.0,
        ], (0, 6); capacity = 8
    )
    for alg in (SequentialCPM(), CheckerboardCPM())
        u = solve(prob, alg).u[end]
        alive = findall(>(0), u.cell.volume)
        @test length(alive) == 4
        # the daughter (slot 3) copies its parent's bins; a created cell starts at the
        # declared value
        @test u.cell.m[:, 1] == u.cell.m[:, 3] == m0[:, 1]
        @test u.cell.m[:, 2] == m0[:, 2]
        @test u.cell.m[:, 4] == fill(0.5, 16)
        @test u.cell.q[1:2] == m0[1, :] .+ 10 .* m0[2, :]
        @test u.cell.r[1:2] ≈ 6 .* m0[2, :]
    end
    # an initial value that reads the angle, also for a cell created in the run
    @parameters φ
    @variables w(..) = 0.0
    wave = PDESystem(
        [Differential(t)(w(t, φ)) ~ 0], [w(0, φ) ~ 2 + cos(φ)], [], [t, φ], [w(t, φ)], [];
        name = :wave
    )
    @potts_model Wave begin
        @kinds medium cell
        @lattice Lattice((24, 24))
        @membrane w[1:8] = wave
        @constraint old == new
        @create cell when = mcs == 1 at = Sphere((12.0, 12.0), 3.0)
        @sweep Metropolis(; temperature = 1.0)
    end
    prob = PottsProblem(
        Wave(; name = :w), [ownership => zeros(Int32, 24, 24)], (0, 3); capacity = 2
    )
    @test solve(prob, SequentialCPM()).u[end].cell.w[:, 1] ≈
        [2 + cos((b - 0.5) * 2π / 8) for b in 1:8]
end

@testitem "@membrane: two unknowns, variable diffusion and a cell input" setup = [
    MembraneSetup,
] tags = [:potts, :membrane] begin
    @parameters φ Du = 0.3 kab = 0.1
    @variables u(..) = 1.0 v(..) = 0.0 K(..) [input = true, bounds = (0, 2)] on(..)::Bool [input = true]
    U, V, C, ON = u(t, φ), v(t, φ), K(t, φ), on(t, φ)
    pair = PDESystem(
        [
            Differential(t)(U) ~ DivKGrad(:harmonic)(Du * C, U) - kab * U + kab * V,
            Differential(t)(V) ~ laplacian(V) + kab * U - kab * V + sin(φ) * ON,
        ], [], [], [t, φ], [U, V, C, ON], [Du, kab]; name = :pair
    )
    @potts_model Pair2 begin
        @kinds medium cell
        @variables begin
            c(site) = 0.0
            x(cell) = 0.0
        end
        @lattice Lattice((40, 40); boundary = Periodic(), neighborhood = Moore(1), spacing = (0.5, 0.5))
        @membrane u[1:12], v[1:12] = pair (K => c, on => x[owner] > 50)
        @constraint old == new
        @sweep Metropolis(; temperature = 1.0)
    end
    u0 = [1.0 + b for b in 1:12]
    prob = PottsProblem(
        Pair2(; name = :p),
        [ownership => ring_labels(), kind => [1, 1], :c => GRADIENT, :u => u0, :x => [60, 40]], (0, 2);
        solvers = [:u => ExplicitEuler(; substeps = 200), :v => ExplicitEuler(; substeps = 200)]
    )
    st = solve(prob, SequentialCPM()).u[end]
    for c in 1:2
        k = rim_means(prob, prob.u0, GRADIENT, c, 12)
        on = st.cell.x[c] > 50
        g = 12^2 / (4π * prob.u0.cell.volume[c] * 0.25)
        a, b = copy(u0), zeros(12)
        up(z) = circshift(z, -1)
        dn(z) = circshift(z, 1)
        for _ in 1:400
            face = 0.3 .* 2 .* k .* up(k) ./ (k .+ up(k))
            flux = face .* (up(a) .- a)
            da = g .* (flux .- dn(flux)) .+ 0.1 .* (b .- a)
            db = g .* (up(b) .- 2 .* b .+ dn(b)) .+ 0.1 .* (a .- b) .+
                on .* [sin((j - 0.5) * 2π / 12) for j in 1:12]
            a, b = a .+ da ./ 200, b .+ db ./ 200
        end
        @test st.cell.u[:, c] ≈ a
        @test st.cell.v[:, c] ≈ b
    end
    @test_throws "take the same solver" PottsProblem(
        Pair2(; name = :p), [ownership => ring_labels(), kind => [1, 1]], (0, 1);
        solvers = [:u => BackwardEuler()]
    )
end

@testitem "@membrane: what it refuses, by name" setup = [MembraneSetup] tags = [
    :potts, :membrane,
] begin
    message(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end
    ring(eqs, bcs = []; dvs = [M, S], ps = [Dm], ivs = [t, φ], dom = []) =
        PDESystem(eqs, bcs, dom, ivs, dvs, ps; name = :bad)
    dt = Differential(t)
    dφ = Differential(φ)
    systems = (
        :derivative => ring([dt(M) ~ Dm * dφ(M) + S]),
        :second => ring([dt(M) ~ Dm * dφ(dφ(M)) + S]),
        :arithmetic => ring([dt(M) ~ DivKGrad(:arithmetic)(S, M)]; ps = []),
        :advect => ring([dt(M) ~ Advect(Upwind1())(S, M)]; ps = []),
        :steady => ring([0 ~ laplacian(M) - M + S]; ps = []),
        :face => ring([dt(M) ~ laplacian(M) + S], [m(t, 0) ~ 1.0]; ps = []),
        :domain => ring([dt(M) ~ laplacian(M) + S]; ps = [], dom = [φ ∈ Interval(0, 1)]),
    )
    @potts_model Bad begin
        @structural_parameters begin
            sys = polar
            dims = (12, 12)
            case = :none
            bins = 8
        end
        @kinds medium cell
        @parameters d[1:2] = [1.0, 2.0]
        @variables begin
            c(site) = 0.0
            n(cell) = 1.0
            vec(cell)[1:2] = 0.0
        end
        @lattice Lattice(dims)
        @membrane m[1:bins] = sys (s => c)
        if case === :energy_bin
            @energy cells => m[1]
        elseif case === :energy_site
            @energy sites => m[site]
        elseif case === :constraint
            @constraint m[target] < 1
        elseif case === :on_copy
            @on_copy c[target] ~ m[target]
        elseif case === :temperature
            @drive copy => 0.0 * (new == 0)
        elseif case === :drive_bin
            @drive copy => m[1]
        elseif case === :update_site
            @after_mcs c ~ m[site]
        elseif case === :update
            @after_mcs m ~ 0.0
        elseif case === :transition
            @transition cells(cell) => cell when = volume > 100 begin
                m => 0.0
            end
        elseif case === :bare
            @after_mcs n ~ m
        elseif case === :index
            @after_mcs n ~ m[n]
        elseif case === :range
            @after_mcs n ~ m[9]
        elseif case === :cell_index
            @drive copy => m[new]
        elseif case === :vector_index
            @after_mcs n ~ vec[n]
        elseif case === :divide
            @divide cells(cell) when = volume > 100 begin
                m => 0.0
            end
        end
        @sweep Metropolis(; temperature = case === :temperature ? 1.0 + m[target] : 1.0)
    end
    build(; kw...) = message(() -> mtkcompile(Bad(; name = :b, kw...)))
    @test build() == ""
    for (k, sys) in systems
        says = Dict(
            :derivative => "arc lengths", :second => "arc lengths",
            :arithmetic => "DivKGrad(:harmonic)", :advect => "which a membrane does not take",
            :steady => "one rate equation per unknown", :face => "a membrane is closed",
            :domain => "spans the circle",
        )[k]
        @test occursin(says, build(; sys))
    end
    for (case, says) in (
            :energy_bin => "energies", :energy_site => "energies",
            :constraint => "only in drives", :on_copy => "only in drives",
            :temperature => "only in drives", :drive_bin => "a drive reads `m[target]`",
            :update_site => "only in drives", :bare => "write a bin",
            :index => "literal bin", :range => "has bins 1:8", :cell_index => "literal bin",
            :vector_index => "a literal component", :divide => "a membrane quantity",
            :transition => "a membrane quantity", :update => "a membrane quantity",
        )
        @test occursin(says, build(; case))
    end
    @test occursin(
        "already declared", message() do
            @macroexpand @potts_model Twice begin
                @membrane m[1:8] = polar (s => c)
                @membrane m[1:8] = polar (s => c)
            end
        end
    )
    err = try
        Bad(; name = :b, dims = (6, 6, 6))
    catch e
        e
    end
    @test err isa ArgumentError && occursin("3D membranes are not supported", err.msg)
    @test occursin("N ≥ 3", build(; bins = 2))
    @test occursin("got `Sys`", message(() -> Bad(; name = :b, sys = :Sys))) ||
        occursin("takes a `PDESystem`", message(() -> Bad(; name = :b, sys = :Sys)))
    # an input of a membrane reads no unknown of a component (`@fields` does)
    @potts_model BadComponent begin
        @kinds medium cell
        @lattice Lattice((12, 12))
        @components hep = CELL_CLOCK
        @membrane m[1:12] = polar (s => hep.R[owner])
        @energy contacts => 1.0
        @sweep Metropolis(; temperature = 1.0)
    end
    @test occursin("not a quantity of", message(() -> BadComponent(; name = :b)))
    # solvers
    prob = ring_problem()
    for s in (CrankNicolson(), QuasiSteady(), Adaptive(ExplicitEuler()), ExplicitEuler(; init = :steady))
        @test occursin("membrane quantity `m`", message(() -> remake(prob; solvers = [:m => s])))
    end
    @test occursin("no field to integrate", message(() -> remake(prob; field_solver = BackwardEuler())))
end

@testitem "@membrane: a warm step! allocates nothing and is inferred" setup = [
    MembraneSetup,
] tags = [:potts, :membrane, :qa] begin
    using JET: @test_opt
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    for T in (Float64, Float32), alg in (SequentialCPM(), CheckerboardCPM())
        integ = init(ring_problem(; T, tspan = (0, 1000)), alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:3)
        @test minimum(_ -> call_allocated(step!, integ), 1:5) == 0
        @test_opt target_modules = (CorePotts, PottsDynamics) step!(integ)
    end
end

@testitem "@membrane on the device, solo and batched" setup = [
    GpuSetup, MembraneSetup,
] tags = [:potts, :gpu, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    m0 = [1 + cos(b) for b in 1:16]
    last(p; kw...) = solve(p, alg; kw...).u[end]
    # still cells: the device's bins are the CPU's
    for solver in (ExplicitEuler(), BackwardEuler())
        p = ring_problem(; T = Float32, moves = false, solver, op = [:m => m0])
        a, b = last(p), last(p; backend)
        @test Array(b.cell.m) ≈ a.cell.m rtol = 1.0e-4
    end
    # moving cells, without the per-cell energy the order of the work items would enter:
    # the runs agree until a rounding of the bins changes a copy
    p = ring_problem(; T = Float32, volume_term = false, tspan = (0, 1), op = [:m => m0])
    a, b = last(p), last(p; backend)
    @test Array(b.ownership) == a.ownership
    # a batch: each replica is its solo run
    p = ring_problem(; T = Float32, tspan = (0, 6), op = [:m => m0])
    ens = EnsembleProblem(p; safetycopy = false)
    batch = solve(ens, alg, EnsembleBatched(); backend, trajectories = 4)
    solo = solve(ens, alg, EnsembleThreads(); backend, trajectories = 4)
    for (x, y) in zip(batch.u, solo.u)
        @test x.retcode == ReturnCode.Success
        @test size(x.u[end].cell.m) == (16, 2)
        @test all(isfinite, Array(x.u[end].cell.m))
        @test Array(x.u[end].ownership) == Array(y.u[end].ownership)
        @test Array(x.u[end].cell.m) == Array(y.u[end].cell.m)
    end
    @test allunique(Array(x.u[end].ownership) for x in batch.u)
end
