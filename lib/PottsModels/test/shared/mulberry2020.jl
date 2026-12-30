# Base-Julia oracles of `Mulberry2020`: the equations, the neighbor means and the energy of
# the Morpheus files M2051, M2052 and M2053, written file by file from their XML and not
# from the model's common form.

# the rates of one cell with the levels (L, R, I, E), whose neighbors have the means `Lnb`
# (ligand) and `Rnb` (receptor)
function morpheus_rates(circuit, kind, (L, R, I, E), Lnb, Rnb)
    Kt, Kc, γ, γI = 5.0e-5, 5.0e-4, 0.1, 0.5
    h = I^2 / (200.0^2 + I^2)
    if circuit === :single_genotype
        return (
            1000 * (200.0^2 / (200.0^2 + I^2)) - Kc * R * L - Kt * L * Rnb - γ * L,
            500 * (1 + h) - Kc * R * L - Kt * R * Lnb - γ * R,
            Kt * R * Lnb - γI * I, h - γ * E,
        )
    elseif kind === :B          # N is R; in M2052, G is L
        dL = circuit === :three_layer ? 1000 * h - Kt * L * Rnb - γ * L : 0.0
        return (
            dL, 500 * (1 + h) - Kt * R * Lnb - γ * R, Kt * R * Lnb - γI * I, h - γ * E,
        )
    elseif circuit === :three_layer
        return (
            1000 - Kt * L * Rnb - γ * L, 500 * (1 + h) - Kt * R * Lnb - γ * R,
            Kt * R * Lnb - γI * I, h - γ * E,
        )
    end
    return (1000 - Kt * L * Rnb - γ * L, 0.0, 0.0, 0.0)
end

# classic Runge-Kutta over `Δt`, in `m` steps, with the neighbors held
function morpheus_step(circuit, kind, y, Lnb, Rnb, Δt; m = 20)
    f(z) = morpheus_rates(circuit, kind, z, Lnb, Rnb)
    h = Δt / m
    for _ in 1:m
        k1 = f(y)
        k2 = f(y .+ h / 2 .* k1)
        k3 = f(y .+ h / 2 .* k2)
        k4 = f(y .+ h .* k3)
        y = y .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return y
end

# neighbors of order 6 on the square lattice: the squared distances 1, 2, 4, 5, 8, 9
const ORDER6 = [(i, j) for i in -3:3 for j in -3:3 if 0 < i^2 + j^2 <= 9]

# the set of the owners (0 is the medium) that touch each cell
function touching(σ)
    out = [Set{Int}() for _ in 1:maximum(σ)]
    for i in CartesianIndices(σ), o in ORDER6
        j = i + CartesianIndex(o)
        checkbounds(Bool, σ, j) && σ[i] > 0 && σ[j] != σ[i] && push!(out[σ[i]], σ[j])
    end
    return out
end

# `NeighborhoodReporter` with scaling = cell and mapping = average: every neighbor counts
# once, the medium too, and only the partner kind carries the molecule
function reporter(circuit, kinds, x, near)
    carries(c, n) = n > 0 && (circuit === :single_genotype || kinds[n] !== kinds[c])
    return [
        isempty(near[c]) ? 0.0 :
            sum(carries(c, n) ? x[n] : 0.0 for n in near[c]) / length(near[c])
            for c in eachindex(near)
    ]
end

# volume and contact energy, with ShapeSurface scaling = norm: the pairs are divided by
# `Σ |o| / π`, the mean number of order-6 pairs that cross a unit of straight interface
function morpheus_energy(σ, cad; strength = -1.6)
    H = sum(c -> (count(==(c), σ) - 200.0)^2, 1:length(cad))
    scale = sum(hypot(o...) for o in ORDER6) / π
    for i in CartesianIndices(σ), o in ORDER6
        j = i + CartesianIndex(o)
        checkbounds(Bool, σ, j) && σ[i] != σ[j] || continue
        a, b = σ[i], σ[j]
        J = a == 0 || b == 0 ? 22.0 : 16.0 + strength * min(cad[a], cad[b])
        H += J / scale / 2                       # the loop visits each pair twice
    end
    return H
end
