# Shared by the tests of `Jiang2005` (Jiang et al. 2005): a copy-blocked twin of the model,
# small layered states, and oracles in Base Julia that read only σ, the kinds and the arrays
# of a state. The numbers here are typed from the paper, not read from the model.

using PottsDynamics, PottsModels
using PottsDynamics: CorePotts
using LinearAlgebra: I, lu

# the model with every copy refused: fields, network and lifecycle rules are then exact
@potts_model BlockedJiang begin
    @structural_parameters begin
        lattice = (32, 32, 32)
        spacing = 4.4
        order = 1
    end
    @extend base = PottsModels.Jiang2005(; lattice, spacing, order)
    @parameters mobile = 0.0
    @constraint mobile > 0.5
end

const KIND = (; proliferating = 1, quiescent = 2, necrotic = 3)
# no arrest by chemistry or volume, and no necrosis
const CALM = [:oxy_N => -1.0, :glc_N => -1.0, :lac_N => 1.0e9, :ε => 100.0]

# a ball of 3 × 3 × 3 cells: a core (one necrotic cell), a quiescent shell and a rim
function layered_state(dims; r = minimum(dims) / 3, core = r / 3)
    σ, kinds, block = zeros(Int32, dims), Symbol[], Dict{NTuple{3, Int}, Int32}()
    mid = dims .÷ 2
    for x in CartesianIndices(σ)
        b = fld.(Tuple(x) .- mid, 3)
        ρ = sqrt(sum(abs2, 3 .* b .+ 1))
        ρ <= r || continue
        k = ρ <= core ? :necrotic : ρ <= 2r / 3 ? :quiescent : :proliferating
        key = k === :necrotic ? (99, 99, 99) : b
        σ[x] = get!(block, key) do
            push!(kinds, k)
            Int32(length(kinds))
        end
    end
    return [ownership => σ, kind => kinds]
end

# Eq 1 with the couplings of p. 3889; 28 for two quiescent cells
function coupling(a, b)
    a, b = minmax(a, b)
    a == b && return a in (1, 2) ? 28.0 : 0.0
    return Dict(
        (0, 1) => 16.0, (0, 2) => 14.0, (0, 3) => 12.0, (1, 2) => 28.0, (1, 3) => 24.0,
        (2, 3) => 22.0
    )[(a, b)]
end
const FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
function hamiltonian(σ, kinds, targets)
    k(c) = c == 0 ? 0 : Int(kinds[c])
    H = 0.0
    for x in CartesianIndices(σ), d in FACES[1:2:5]
        y = x + CartesianIndex(d)
        checkbounds(Bool, σ, y) && σ[x] != σ[y] && (H += coupling(k(σ[x]), k(σ[y])))
    end
    for c in 1:maximum(σ)
        γ = (1.0, 4.0, 1000.0)[k(c)]      # p. 3889: 1 to 3, and 4 times that at rest
        H += γ * (count(==(c), σ) - targets[c])^2
    end
    return H
end

# the largest |ΔH − (H after − H before)| over the copies from the face neighbors, with H
# from the loops above
function delta_error(prob, u = prob.u0)
    ctx = PottsDynamics._host_ctx(prob)
    σ, lin = u.ownership, LinearIndices(u.ownership)
    H(s) = hamiltonian(s, u.cell.kind, u.cell.V_target)
    before = H(σ)
    worst, tried = 0.0, 0
    for t in CartesianIndices(σ), d in FACES
        y = t + CartesianIndex(d)
        checkbounds(Bool, σ, y) && σ[t] != σ[y] || continue
        prop = CorePotts.Proposal(lin[t], lin[y], Tuple(t), 1, σ[t], σ[y])
        s = copy(σ)
        s[t] = σ[y]
        dH = prob.f.delta_H(u, prob.p, prop, ctx)
        worst = max(worst, abs(dH - (H(s) - before)))
        tried += 1
    end
    return (; worst, tried)
end

# The Appendix equations on the grid coarsened by 4: one backward Euler step of `dt` hours,
# by a dense solve. A node whose 64 sites are all medium holds the medium's value. Any other
# node has the mean rate of its tumor sites. Closed faces.
function chemistry_step(
        u, σ, kinds, dying; dt = 0.75, o2 = 0.08, glucose = 5.5, f_lac = 1.0
    )
    n = size(σ) .÷ 4
    node = LinearIndices(n)
    N = length(node)
    kindof(x) = σ[x] == 0 ? 0 : Int(kinds[σ[x]])
    held, p, q, d = falses(N), zeros(N), zeros(N), zeros(N)
    for b in CartesianIndices(n)
        sites = CartesianIndices(ntuple(i -> (4b[i] - 3):(4b[i]), 3))
        free = [x for x in sites if σ[x] != 0]
        i = node[b]
        held[i] = isempty(free)
        held[i] && continue
        p[i] = count(x -> kindof(x) == 1, free) / length(free)
        q[i] = count(x -> kindof(x) == 2, free) / length(free)
        d[i] = count(x -> dying[x], free) / length(free)
    end
    h = 4 * 4.4
    L = zeros(N, N)
    for b in CartesianIndices(n), e in FACES
        c = b + CartesianIndex(e)
        checkbounds(Bool, node, c) || continue
        L[node[b], node[c]] += 1 / h^2
        L[node[b], node[b]] -= 1 / h^2
    end
    # (1 − dt D L + dt k) u = u₀ + dt (k u_T + s) at the free nodes
    function solve(D, u0, k, shift, source, value)
        A = Matrix{Float64}(I, N, N) .- dt .* D .* L
        rhs = vec(Float64.(u0)) .+ dt .* (k .* shift .+ source)
        for i in 1:N
            A[i, i] += dt * k[i]
            held[i] || continue
            A[i, :] .= 0
            A[i, i], rhs[i] = 1, value
        end
        return lu(A) \ rhs
    end
    # the uptake is on where u > u_T: repeat until the set does not change
    function uptake(D, u0, rate, uT, uO, value)
        on = trues(N)
        for _ in 1:50
            x = solve(D, u0, rate .* on ./ (uO - uT), uT, zeros(N), value)
            (x .> uT) == on && return x
            on = x .> uT
        end
        return error("the uptake switch did not settle")
    end
    O = uptake(5.94e6, u.oxygen, 108 .* p .+ 50 .* q, 0.02, 0.28, o2)
    G = uptake(1.52e5, u.glucose, 216 .* p .+ 80 .* q, 0.06, 5.5, glucose)
    share = (max.(O .- 0.02, 0) ./ 0.26 .+ max.(G .- 0.06, 0) ./ 5.44) ./ 2
    z = zeros(N)
    made = f_lac .* ((240 .* p .+ 110 .* q) .* share .+ 10 .* d)
    W = solve(2.124e5, u.lactate, z, 0.0, made, 0.0)
    F = solve(100.0, u.growth, z, 0.0, -(0.01 .* p .+ 0.005 .* q), 1.0)
    H = solve(100.0, u.inhibitor, z, 0.0, 0.01 .* q .+ 0.02 .* d, 0.0)
    grid(x) = reshape(x, n)
    return (;
        oxygen = grid(O), glucose = grid(G), lactate = grid(W), growth = grid(max.(F, 0)),
        inhibitor = grid(H),
    )
end
# the mean over the sites of cell `c` of a coarse field
function cell_mean(a, σ, c)
    sites = findall(==(c), σ)
    return sum(a[CartesianIndex((Tuple(x) .+ 3) .÷ 4)] for x in sites) / length(sites)
end

# Fig 2: the 11 proteins after stage `k + 1` (k = 0 … 5) by the rule of p. 3887, every
# factor level above the threshold
const EDGES = Dict(                     # protein => (its inputs, all links stimulatory?)
    4 => ([2], true), 5 => ([4], true), 6 => ([4, 3], true), 7 => ([3], true),
    8 => ([1, 5, 6], false), 9 => ([6, 7], false), 10 => ([8, 9], false),
    11 => ([10], true)
)
const TIERS = ([1, 2, 3], [4], [5, 6, 7], [8, 9], [10], [11])
function network_stage(x, k)
    y = copy(x)
    for i in TIERS[k + 1]
        inputs, stimulatory = get(EDGES, i, (Int[], true))
        y[i] = all(j -> x[j] == stimulatory, inputs)
    end
    return y
end
