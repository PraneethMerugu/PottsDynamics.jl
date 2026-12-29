# Models whose fields follow a cell sum from substep to substep (src/field_sums.jl), for the
# CPU and device tests. No copy changes a cell in the "still" models.
# Needs `PottsDynamics` and the module `FieldPDE` (field_pde.jl) in scope.
module LivePDE
    using ..FieldPDE
    using PottsDynamics.LatticePDE: DivKGrad
    @variables N(..) G(..) M(..) L(..)
    @variables free(..) [input = true] pool(..) [input = true] Da(..) [input = true]
    const X = (t, x, y)
    # dN/dt = k · free (no diffusion)
    function linear(dims = (20, 20); u = N)
        @parameters k = 0.01
        return pdesys(
            [Dt(u(X...)) ~ k * free(X...)], [u(0, x, y) ~ 1.0], dims,
            [u(X...), free(X...)], [k]; name = :linear
        )
    end
    # Mori, Jilkine and Edelstein-Keshet (2008): the active form `G` with a well-mixed pool.
    # The harmonic mean of `Da` (0 outside the cell) closes the border of the cell.
    function pinning(dims, h)
        @parameters k₀ = 0.067 γ = 1.0 K = 1.0 δ = 1.0
        A, b, d = G(X...), pool(X...), Da(X...)
        return pdesys(
            [Dt(A) ~ DivKGrad(:harmonic)(d, A) + b * (k₀ + γ * A^2 / (K^2 + A^2)) - δ * A],
            [G(0, x, y) ~ 0.0], dims, [A, b, d], [k₀, γ, K, δ]; spacing = h, name = :pinning
        )
    end
    # a field that spreads over cells that move, grow, divide and die
    function moving(dims)
        @parameters k = 0.02 k_off = 0.5
        n = N(X...)
        return pdesys(
            [Dt(n) ~ 0.1 * laplacian(n) + k * free(X...) - k_off * n], [N(0, x, y) ~ 0.5],
            dims, [n, free(X...)], [k, k_off]; name = :moving
        )
    end
    # two fields with one sum of both, and an aux field that reads it
    function pair(dims = (20, 20))
        n, m, f = N(X...), M(X...), free(X...)
        return pdesys(
            [
                Dt(n) ~ 0.01 * f - 0.1 * n + 0.05 * m,
                Dt(m) ~ 0.1 * n - 0.05 * m,
            ], [N(0, x, y) ~ 1.0, M(0, x, y) ~ 0.5], dims, [n, m, f]; name = :pair
        )
    end
end

# As `SitePool` (site_ode_models.jl), with `N` a field. With `stored`, the pool is a stored
# cell variable, which the fields read once per MCS.
@potts_model FieldPool begin
    @structural_parameters stored = false
    @kinds medium cell other
    @parameters P = 100.0
    @variables begin
        S(cell) = 0.0
        used(cell)
        free(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.linear()
    @fields N = pde (free => stored ? P * (owner != 0) - S[owner] : free[owner])
    if stored
        @after_mcs S ~ integral(N)
    end
    @equations begin
        used ~ integral(N)                  # the sum through a second definition
        free ~ P - used
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
function field_two()
    σ = zeros(Int32, 20, 20)
    σ[4:8, 4:8] .= 1
    σ[12:16, 12:16] .= 2
    return [ownership => σ, kind => [:cell, :other]]
end
function field_pool(n = 100; stored = false, T = Float64, tspan = (0, 1), kw...)
    solver = n === nothing ? ExplicitEuler() : ExplicitEuler(; substeps = n)
    return PottsProblem(
        FieldPool(; name = :pool, stored), field_two(), tspan; T,
        field_solver = solver, kw...
    )
end
# `n` Euler steps of dN/dt = 0.01 (100 - 25 N) from 1
euler_pool(n, t = 1) = 4 - 3 * (1 - 0.25t / n)^n

# Wave pinning in a disc of radius `R` sites. One MCS lasts `Δt` seconds. `stored`: the pool
# is written once per MCS.
@potts_model WavePinning begin
    @structural_parameters begin
        dims = (48, 48)
        h = 0.25                            # µm
        Δt = 5.0                            # s
        stored = false
    end
    @kinds medium cell
    @parameters begin
        total = 2.268
        D_G = 0.1                           # µm²/s
        V₀ = 1257.0
    end
    @variables begin
        inactive(cell)
        held(cell) = 0.0
    end
    @lattice Lattice(dims; spacing = (h, h))
    @energy cells => (volume - V₀)^2        # no copy changes the cell
    pde = LivePDE.pinning(dims, h)
    @fields G = pde (
        pool => stored ? held[owner] : inactive[owner],
        Da => ifelse(owner != 0, D_G, 0.0),
    )
    if stored
        @before_mcs held ~ total - integral(G) / volume
    end
    @equations inactive ~ total - integral(G) / volume
    @sweep Metropolis(; temperature = 1.0e-9, mcs_duration = Δt)
end
function disc_state(R = 20, dims = (48, 48))
    c = dims .÷ 2
    σ = Int32[hypot(i - c[1], j - c[2]) <= R for i in 1:dims[1], j in 1:dims[2]]
    a = [0.2683 + 1.5 * (i - c[1] > 0.6R) for i in 1:dims[1], j in 1:dims[2]] .* σ
    return [ownership => σ, kind => [:cell], :G => a]
end
# `T_end` seconds in steps of `Δt`, with `h = 0.05` s per substep
function pinning_problem(
        Δt, T_end; stored = false, T = Float64, n = round(Int, 20Δt), kw...
    )
    return PottsProblem(
        WavePinning(; name = :pin, Δt, stored), disc_state(), (0, round(Int, T_end / Δt));
        T, field_solver = ExplicitEuler(; substeps = n), kw...
    )
end
# An independent solution: RK4 with the pool taken at every stage, `h` per step
function pinning_reference(T_end; h = 0.01, D_a = 0.1, dx = 0.25, total = 2.268)
    op = disc_state()
    σ, a = op[1][2], copy(op[3][2])
    on = findall(==(1), σ)
    steps = CartesianIndex.(((1, 0), (-1, 0), (0, 1), (0, -1)))
    nbs = [
        [J for J in (I,) .+ steps if σ[J] == 1] for I in on
    ]
    function rate(a)
        b = total - sum(a[I] for I in on) / length(on)
        d = zero(a)
        for (I, ns) in zip(on, nbs)
            u = a[I]
            d[I] = D_a / dx^2 * sum(a[J] - u for J in ns) +
                b * (0.067 + u^2 / (1 + u^2)) - u
        end
        return d
    end
    for _ in 1:round(Int, T_end / h)
        k1 = rate(a)
        k2 = rate(a .+ h / 2 .* k1)
        k3 = rate(a .+ h / 2 .* k2)
        k4 = rate(a .+ h .* k3)
        a .+= h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return a
end

# Cells that move, grow, divide, die and change kind
@potts_model FieldLife begin
    @structural_parameters begin
        dims = (40, 40)
        volume_term = true
        stops = false
    end
    @kinds medium cell aged
    @parameters begin
        P = 60.0
        stop_at = 100
    end
    @variables begin
        free(cell)
        top(cell)
        seen(cell) = 0.0
        q(cell) = 0.0
    end
    @lattice Lattice(dims; neighborhood = Moore(1))
    @energy begin
        cells => volume_term ? (volume - 40.0)^2 : 0.0
        contacts => 3.0 * (kind != neighbor_kind)
    end
    pde = LivePDE.moving(dims)
    @fields N = pde (free => ifelse(kind == cell, free[owner] / (1 + top[owner]), 0.0))
    @equations begin
        free ~ P - integral(N)
        top ~ maximum(N) - minimum(N)
        D(q) ~ integral(N) - integral(N^2) - q
    end
    @after_mcs seen ~ integral(N)
    @divide cells(cell) when = mcs == 2 && id <= 2
    @remove cells(cell) when = mcs == 4 && id == 3
    @transition cells(cell) => aged when = mcs == 6 && id == 1
    if stops
        @terminate when = mcs >= stop_at
    end
    @sweep Metropolis(; temperature = 4.0)
end
function field_life_problem(;
        T = Float64, tspan = (0, 9), dims = (40, 40), n = 20, volume_term = true,
        stops = false, kw...
    )
    σ = zeros(Int32, dims)
    for (c, I) in enumerate(CartesianIndices((3, 3)))
        i, j = 12 .* Tuple(I) .- 6
        σ[i .+ (0:5), j .+ (0:5)] .= c
    end
    return PottsProblem(
        FieldLife(; name = :life, dims, volume_term, stops),
        [ownership => σ, kind => fill(:cell, 9)], tspan;
        T, field_solver = ExplicitEuler(; substeps = n), capacity = 16, seed = 4, kw...
    )
end
