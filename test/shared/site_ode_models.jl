# Models with site ODEs (src/site_odes.jl) for the CPU and device tests. No copy changes a
# cell in the "still" models: their target volumes are the volumes of the initial cells.
# Needs `PottsDynamics` in scope.
using PottsDynamics: Rosenbrock23, RK4

# dN/dt = k (P - ΣN): in a cell of 25 sites from N = 1, N(t) = 4 - 3 exp(-0.25 t)
@potts_model SitePool begin
    @kinds medium cell other
    @parameters begin
        k = 0.01
        P = 100.0
    end
    @variables begin
        N(site) = 1.0
        free(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @equations begin
        free ~ P - integral(N)
        D(N) ~ k * free[owner]
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
function site_two()
    σ = zeros(Int32, 20, 20)
    σ[4:8, 4:8] .= 1
    σ[12:16, 12:16] .= 2
    return [ownership => σ, kind => [:cell, :other]]
end
pool_exact(t; k = 0.01) = 4 - 3 * exp(-25k * t)
pool_problem(solver; T = Float64, tspan = (0, 1), kw...) =
    PottsProblem(
    SitePool(; name = :pool), site_two(), tspan; T, solvers = [:N => solver], kw...
)

# Focal adhesions (Rens and Merks 2020, iScience 23:101488, Eq. 11 and 12): `N` bonds at a
# site bind from the free pool of the cell and break as catch-slip bonds under the tension
# `φ` (αφ of the paper). One MCS is 10 s.
#
# Two parts are of this model and not of the paper:
# - `s_max`, a cap of the exponent. Eq. 12 divides the tension by `N`, so the rate is
#   infinite at `N → 0` under tension. The cap is a regularization in the model: no solver
#   clips `N`.
# - the tension: it grows with the distance `ρ` from the centre and builds up in `2.3 ρ` s.
@potts_model CatchSlip begin
    @structural_parameters begin
        dims = (24, 24)
        floored = true                 # the floor `N₀` of the paper, after each 10 s
    end
    @kinds medium cell
    @parameters begin
        γ = 0.01
        N_m = 1.0e5
        N_b = 390.0
        N₀ = 50.0
        φ_s = 4.02
        φ_c = 7.76
        s_max = 15.0
        φ_max = 350.0
    end
    @variables begin
        N(site) = 50.0
        ρ(site) = 0.0
        N_a(cell)
    end
    @lattice Lattice(dims)
    @energy cells => (volume - 197.0)^2
    φ = φ_max * ρ * (1 - exp(-time / (2.3 * ρ + 0.01)))
    s = min(φ / max(N, 1.0e-6), s_max)
    @equations begin
        N_a ~ N_m - integral(N)
        D(N) ~ ifelse(
            owner != 0,
            γ * N_a[owner] * (1 - N / N_b) - (exp(s - φ_s) + exp(φ_c - s)) * N, 0
        )
    end
    @on_copy N[target] ~ ifelse(new != 0, N₀, 0)
    if floored
        @after_mcs N ~ ifelse(owner != 0, max(Pre(N), N₀), 0)
    end
    @schedule sweep, components, after_mcs
    @sweep Metropolis(; temperature = 1.0e-9, mcs_duration = 10.0)
end
function catch_slip_state(R = 8, dims = (24, 24))
    ρ = [hypot(i - 12, j - 12) / R for i in 1:dims[1], j in 1:dims[2]]
    σ = Int32.(ρ .<= 1)
    return [ownership => σ, kind => [:cell], :N => 50.0 .* σ, :ρ => ρ .* σ]
end
# the right side of the model for the bonds `N` of one cell, at the distances `ρ`
function catch_slip_rate!(dN, N, ρ, t)
    N_a = 1.0e5 - sum(N)
    for i in eachindex(N)
        φ = 350 * ρ[i] * (1 - exp(-t / (2.3 * ρ[i] + 0.01)))
        s = min(φ / max(N[i], 1.0e-6), 15.0)
        dN[i] = 0.01 * N_a * (1 - N[i] / 390) - (exp(s - 4.02) + exp(7.76 - s)) * N[i]
    end
    return nothing
end

# Two unknowns that share two live sums, a rate that reads the time, a kind table and a
# stored cell variable, and a model variable; `C` is held at the sites of the other kind.
@potts_model SitePair begin
    @kinds medium cell other
    @parameters begin
        k_on[kind] = [0.0, 0.02, 0.01]
        k_off = 0.3
        k_x = 0.5
        ω = 1.7
        V₀ = 25.0
        temp = 1.0e-9
    end
    @variables begin
        A(site) = 0.4
        C(site) = 0.1
        w(site) = 1.0
        total(cell) = 60.0
        m(cell) = 0.0
        G(model) = 1.0
        free(cell)
        load(cell)
        peak(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - V₀)^2
    @equations begin
        free ~ (total - integral(A + 2 * C * w)) / volume
        load ~ integral(C) / (1 + G)
        peak ~ maximum(A) - minimum(A)
        D(A) ~ k_on[kind] * free[owner] * (1 + sin(ω * time)) - k_off * A * load[owner] +
            0.01 * w
        D(C) ~ ifelse(kind == cell, k_x * A * free[owner] - C * (1 + 0.1 * peak[owner]), 0)
        D(m) ~ integral(C) - m
    end
    @sweep Metropolis(; temperature = temp)
end
function site_pair_problem(solver; T = Float64, tspan = (0, 3), kw...)
    w = [1 + 0.5 * sin(3i + 5j) for i in 1:20, j in 1:20]
    return PottsProblem(
        SitePair(; name = :pair), [site_two(); :w => w], tspan; T,
        solvers = [:A => solver, :C => solver], ode_solver = RK4(; substeps = 20), kw...
    )
end

# A moving model for batches, allocations and the lifecycle: cells grow, divide and die.
# With `volume_term = false` no copy reads a volume, so a run on a device repeats bit for
# bit in any order of the work items.
@potts_model SiteLife begin
    @structural_parameters begin
        dims = (40, 40)
        volume_term = true
        stops = false
    end
    @kinds medium cell aged
    @parameters begin
        stop_at = 100
        k = 0.02
        P = 60.0
        k_off = 5.0
    end
    @variables begin
        N(site) = 0.5
        free(cell)
        seen(cell) = 0.0
        now(cell) = 0.0
    end
    @lattice Lattice(dims; neighborhood = Moore(1))
    @energy begin
        cells => volume_term ? (volume - 40.0)^2 : 0.0
        contacts => 3.0 * (kind != neighbor_kind)
    end
    @equations begin
        free ~ P - integral(N)
        D(N) ~ ifelse(kind == cell, k * free[owner] - k_off * N, 0)
    end
    @on_copy N[target] ~ ifelse(new != 0, 0.5, 0)
    @after_mcs begin
        seen ~ integral(N)
        now ~ free
    end
    @divide cells(cell) when = mcs == 2 && id <= 2
    @remove cells(cell) when = mcs == 4 && id == 3
    @transition cells(cell) => aged when = mcs == 6 && id == 1
    if stops
        @terminate when = mcs >= stop_at
    end
    @schedule sweep, components, after_mcs
    @sweep Metropolis(; temperature = 4.0)
end
function site_life_problem(
        solver; T = Float64, tspan = (0, 9), dims = (40, 40), volume_term = true,
        stops = false, kw...
    )
    σ = zeros(Int32, dims)
    for (c, I) in enumerate(CartesianIndices((3, 3)))
        i, j = 12 .* Tuple(I) .- 6
        σ[i .+ (0:5), j .+ (0:5)] .= c
    end
    return PottsProblem(
        SiteLife(; name = :life, dims, volume_term, stops),
        [ownership => σ, kind => fill(:cell, 9)], tspan;
        T, solvers = [:N => solver], capacity = 16, seed = 4, kw...
    )
end
