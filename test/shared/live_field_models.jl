# Models whose fields follow a cell sum from substep to substep (src/field_sums.jl), for the
# CPU and device tests. No copy changes a cell in the "still" models.
# Needs `PottsDynamics` and the module `FieldPDE` (field_pde.jl) in scope.
module LivePDE
    using ..FieldPDE
    using PottsDynamics.LatticePDE: DivKGrad
    @variables N(..) G(..) M(..) L(..) K(..) J(..)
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
    # an aux field `K` of the pool. `which`: no equation reads it (`:out`), the rate of `N`
    # reads it (`:in`), it reads a face value that depends on the time (`:face`), `N` is a
    # map (`:map`), or there is a second field `M`: it reads none of them (`:beside`), it
    # reads `K` (`:read`), it is in the sum with `N` (`:both`, by the model), or `K` reads
    # it: itself (`:times`), or through the aux field `J` (`:through`; in `:chain`, `J`
    # holds the sum)
    function aux(which, dims = (20, 20))
        n, m, k, j, f = N(X...), M(X...), K(X...), J(X...), free(X...)
        eqs = [
            which === :map ? Shift(t, 1)(n) ~ n + 0.01 * f :
                Dt(n) ~ (which === :in ? 0.1 * k : 1.0) - 0.1 * n,
            k ~ (which === :chain ? j : f) *
                (which in (:times, :chain) ? m : which === :through ? j : n) +
                (which === :face ? laplacian(n) : 0.0),
        ]
        dvs, bcs = Any[n, k, f], [N(0, x, y) ~ 1.0]
        which === :face && push!(bcs, N(t, 0, y) ~ 1 + 0.5 * t)
        which in (:through, :chain) &&
            (push!(eqs, j ~ which === :chain ? 2 * f : 2 * m); push!(dvs, j))
        if which in (:beside, :read, :both, :times, :through, :chain)
            push!(eqs, Dt(m) ~ (which === :read ? k : 1.0) - 0.2 * m)
            push!(dvs, m)
            push!(bcs, M(0, x, y) ~ 0.5)
        end
        return pdesys(eqs, bcs, dims, dvs; name = :aux)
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

# The aux field `K ~ free[owner] * N` of a live pool (`LivePDE.aux`)
@potts_model FieldAux begin
    @structural_parameters begin
        which = :out
        stops = false
    end
    @kinds medium cell other
    @parameters begin
        P = 10.0
        stop_at = 100
    end
    @variables free(cell)
    @lattice Lattice((20, 20); boundary = which === :face ? Closed() : Periodic())
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.aux(which)
    @fields N, K = pde (free => free[owner])
    @equations free ~ P - 0.1 * integral(N)
    if stops
        @terminate when = mcs >= stop_at
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
# … with a second field `M`
@potts_model FieldAuxTwo begin
    @structural_parameters begin
        which = :beside
        stops = false
    end
    @kinds medium cell other
    @parameters begin
        P = 10.0
        stop_at = 100
    end
    @variables free(cell)
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.aux(which)
    @fields N, K, M = pde (free => free[owner])
    @equations free ~ P - 0.1 * integral(which === :both ? N + M : N)
    if stops
        @terminate when = mcs >= stop_at
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
# … and a second aux field `J`
@potts_model FieldAuxThree begin
    @structural_parameters which = :through
    @kinds medium cell other
    @variables free(cell)
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.aux(which)
    @fields N, K, M, J = pde (free => free[owner])
    @equations free ~ 10 - 0.1 * integral(N)
    @sweep Metropolis(; temperature = 1.0e-9)
end
function field_aux(which, n; T = Float64, tspan = (0, 3), P = 10.0, stops = false)
    solver = which === :map ? ExplicitMap() : ExplicitEuler(; substeps = n)
    return PottsProblem(
        FieldAux(; name = :aux, which, P, stops), field_two(), tspan; T,
        field_solver = solver
    )
end
# `N` and `K` live with 20 substeps, `M` in a group of its own with 5
function field_aux_groups(; T = Float64, tspan = (0, 3), stops = false)
    solvers = [:N => ExplicitEuler(; substeps = 20), :M => ExplicitEuler(; substeps = 5)]
    return PottsProblem(
        FieldAuxTwo(; name = :aux, which = :beside, stops), field_two(), tspan; T, solvers
    )
end
# `K` by its definition from the state `st` at time `t`
function aux_definition(st, which, t; P = 10.0)
    N, σ = st.site.N, st.ownership
    free = [c == 0 ? 0.0 : P - 0.1 * sum(N[σ .== c]) for c in σ]
    which === :times && return free .* st.site.M
    which === :face || return free .* N
    # zero flux, but the value 1 + t/2 on the face x = 0
    g = 1 + 0.5t
    lap = [
        sum(
            checkbounds(Bool, N, a, b) ? N[a, b] - N[i, j] :
                a == 0 ? 2 * (g - N[i, j]) : 0.0
                for (a, b) in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
        ) for i in axes(N, 1), j in axes(N, 2)
    ]
    return free .* N .+ lap
end

# `k` live sums (1, 3 or 6) in the inputs of two fields
@potts_model FieldSums begin
    @structural_parameters k = 3
    @kinds medium cell other
    @variables begin
        a1(cell)
        a2(cell)
        a3(cell)
        a4(cell)
        a5(cell)
        a6(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    pde = LivePDE.pair()
    @fields N, M = pde (
        free => k == 1 ? a1[owner] : k == 3 ? a1[owner] + a2[owner] + a3[owner] :
            a1[owner] + a2[owner] + a3[owner] + a4[owner] + a5[owner] + a6[owner],
    )
    @equations begin
        a1 ~ 1 - 0.01 * integral(N)
        a2 ~ 0.01 * integral(M)
        a3 ~ 0.01 * integral(N * M)
        a4 ~ 0.01 * integral(M^2)
        a5 ~ 0.01 * integral(N^2)
        a6 ~ 0.01 * integral(sqrt(abs(M)))
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
field_sums(k; T = Float64, n = 10, tspan = (0, 100)) = PottsProblem(
    FieldSums(; name = :sums, k), field_two(), tspan; T,
    field_solver = ExplicitEuler(; substeps = n)
)
