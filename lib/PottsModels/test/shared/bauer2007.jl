# Shared by the tests of `Bauer2007`: a copy-blocked twin of the model and Base-Julia
# oracles that read only σ, the kinds and the arrays of a state.

using PottsDynamics, PottsModels
using PottsDynamics: CorePotts

# the model with every copy refused: the field and the cell rules are then exact
@potts_model BlockedBauer begin
    @structural_parameters begin
        lattice = (300, 192)
        buds = 1
        proliferation = :region
    end
    @extend base = PottsModels.Bauer2007(; lattice, buds, proliferation)
    @parameters mobile = 0.0
    @constraint mobile > 0.5
end

const KIND = (;
    fluid = 1, matrix = 2, tissue = 3, tip = 4, stalk = 5, proliferating = 6, inactive = 7,
)
is_ec(k) = 4 <= k <= 7

# Table 1, by the kind numbers of the model
function table1(a, b)
    a, b = minmax(min(a, 4), min(b, 4))
    a == 0 && return 0.0
    return Dict(
        (1, 1) => 35.0, (1, 2) => 35.0, (1, 3) => 32.0, (1, 4) => 32.0, (2, 2) => 5.0,
        (2, 3) => 30.0, (2, 4) => 16.0, (3, 3) => 2.0, (3, 4) => 31.0, (4, 4) => 1.0
    )[(a, b)]
end

# Eq. 2: each unlike pair of the 8 neighbors once, x closed and y periodic
function hamiltonian(σ, kinds, rest; γ = (; e = 0.7, t = 0.8, m = 0.0, f = 0.0), A_e = 256)
    X, Y = size(σ)
    H = 0.0
    for x in 1:X, y in 1:Y, dx in -1:1, dy in -1:1
        (dx, dy) == (0, 0) && continue
        1 <= x + dx <= X || continue
        a, b = σ[x, y], σ[x + dx, mod1(y + dy, Y)]
        a == b || (H += table1(kinds[a], kinds[b]) / 2)
    end
    for c in 1:maximum(σ)
        a = count(==(c), σ)
        a == 0 && continue
        k = kinds[c]
        H += if is_ec(k)
            γ.e * (a - A_e * (k == KIND.proliferating ? 2 : 1))^2
        else
            (k == KIND.tissue ? γ.t : k == KIND.matrix ? γ.m : γ.f) * (a - rest[c])^2
        end
    end
    return H
end

# Eq. 1 in `m` forward Euler steps of `h` (over one MCS by default), with the face values
# midway between the edge site and its ghost
function vegf_step(V, ec; m, D, λ = 0.6498, β = 0.06 / 256, S = 0.035, h = 1 / m)
    X, Y = size(V)
    V = Float64.(V)
    for _ in 1:m
        W = similar(V)
        for y in 1:Y, x in 1:X
            left = x == 1 ? -V[x, y] : V[x - 1, y]
            right = x == X ? 2S - V[x, y] : V[x + 1, y]
            lap = left + right + V[x, mod1(y - 1, Y)] + V[x, mod1(y + 1, Y)] - 4V[x, y]
            W[x, y] = V[x, y] +
                h * (D * lap - λ * V[x, y] - (ec[x, y] ? min(V[x, y], β) : 0.0))
        end
        V = W
    end
    return V
end

# the exact steady profile of the discrete Eq. 1 without uptake, at site `x` of `X`
function steady_profile(x, X; D = 117381.0, λ = 0.6498, S = 0.035)
    κ = acosh(1 + λ / 2D)
    # V = A sinh(κ (x - 1/2)); the mean of the last site and its ghost is S
    A = 2S / (sinh(κ * (X - 0.5)) + sinh(κ * (X + 0.5)))
    return A * sinh(κ * (x - 0.5))
end

mean_x(σ, c) = sum(I[1] for I in findall(==(c), σ)) / count(==(c), σ)
cell_mean(a, σ, c) = sum(a[σ .== c]) / count(==(c), σ)
