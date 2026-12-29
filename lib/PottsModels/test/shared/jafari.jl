# Shared by the tests of `JafariTumorAngiogenesis` (Jafari Nivlouei et al. 2021): a
# copy-blocked twin of the model, a small start, and Base-Julia oracles that read only σ,
# the kinds and the arrays of a state.

using PottsDynamics, PottsModels
using PottsDynamics: CorePotts

# the model with every copy refused: fields, inputs and lifecycle rules are then exact
@potts_model BlockedJafari begin
    @structural_parameters begin
        lattice = (80, 80)
        integrin = :any_contact
    end
    @extend base = PottsModels.JafariTumorAngiogenesis(; lattice, integrin)
    @parameters mobile = 0.0
    @constraint mobile > 0.5
end

const SMALL = (80, 80)
small_state() = jafari_state(; lattice = SMALL, center = (51, 40))
const KIND = (;
    vascular = 1, neovascular = 2, active = 3, migrating = 4, proliferating = 5,
    quiescent = 6, necrotic = 7,
)

wrap(i, L) = mod1(i, L)
# the first-order (face) contact pairs of cell `c`: with the ECM, and with any other owner
function face_contacts(σ, c)
    X, Y = size(σ)
    ecm = any = 0
    for x in 1:X, y in 1:Y
        σ[x, y] == c || continue
        for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1))
            o = σ[wrap(x + dx, X), wrap(y + dy, Y)]
            o == c && continue
            any += 1
            ecm += o == 0
        end
    end
    return (; ecm, any)
end
cell_mean(a, σ, c) = sum(a[σ .== c]) / count(==(c), σ)

# Table 2, by the kind numbers of the model (0 the ECM)
function table2(a, b)
    ec(k) = 1 <= k <= 3
    a == b == 0 && return 66.0
    (a == 0 || b == 0) && return max(a, b) == 7 ? 10.0 : 12.0
    ec(a) && ec(b) && return 5.0
    (ec(a) || ec(b)) && return 30.0
    return a == b == 7 ? 8.0 : (a == 7 || b == 7) ? 10.0 : 8.0
end
function pieces4(σ, c)
    left = Set(findall(==(c), σ))
    X, Y = size(σ)
    n = 0
    while !isempty(left)
        n += 1
        stack = [pop!(left)]
        while !isempty(stack)
            x, y = Tuple(pop!(stack))
            for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1))
                q = CartesianIndex(wrap(x + dx, X), wrap(y + dy, Y))
                q in left && (delete!(left, q); push!(stack, q))
            end
        end
    end
    return n
end
# Eqs 1 to 3: each unlike pair within squared distance 5 (four shells) once
function hamiltonian(σ, kinds, targets)
    X, Y = size(σ)
    k(c) = c == 0 ? 0 : Int(kinds[c])
    H = 0.0
    for x in 1:X, y in 1:Y, dx in -2:2, dy in -2:2
        0 < dx^2 + dy^2 <= 5 || continue
        a, b = σ[x, y], σ[wrap(x + dx, X), wrap(y + dy, Y)]
        a == b || (H += table2(k(a), k(b)) / 2)
    end
    for c in 1:maximum(σ)
        a = count(==(c), σ)
        a == 0 && continue
        H += 8.0 * (a - targets[c])^2 + 300.0 * (pieces4(σ, c) > 1)
    end
    return H
end
lap(a, x, y) = (
    X = size(a, 1); Y = size(a, 2);
    a[wrap(x + 1, X), y] + a[wrap(x - 1, X), y] + a[x, wrap(y + 1, Y)] +
        a[x, wrap(y - 1, Y)] - 4a[x, y]
)
# Eqs 7 and 8 over one MCS in `m` forward Euler steps
function field_step(n, V, kindmap; m, D_n, D_V = 37.5)
    fmol = 60 * 1.0e15 / 32                 # mol per cell and s → fmol per site and MCS
    β(k) = k in (4, 5) ? 5.17e-17 * fmol : k == 6 ? 2.41e-17 * fmol : 0.0
    S_n, k_V, e, s = 8.83e-16 * 60 * 1.0e15 / 32, 0.9375 / 60, 0.001 / 32, 0.035
    ec = 1 .<= kindmap .<= 3
    n, V, h = copy(n), copy(V), 1 / m
    n[ec] .= S_n
    for _ in 1:m
        n1, V1 = similar(n), similar(V)
        for I in CartesianIndices(n)
            x, y = Tuple(I)
            n1[I] = ec[I] ? S_n : n[I] + h * (D_n * lap(n, x, y) - min(n[I], β(kindmap[I])))
            V1[I] = V[I] + h * (
                D_V * lap(V, x, y) - k_V * V[I] - ec[I] * min(V[I], e) +
                    s * (kindmap[I] == 6)
            )
        end
        n, V = n1, V1
    end
    return n, V
end

# the largest |ΔH − (energy after − energy before)| over every copy from the 8 neighbors in
# the state `u`, and the numbers of copies that split a cell or join its pieces
function delta_error(prob, u = prob.u0)
    ctx = PottsDynamics._host_ctx(prob)
    σ, before = u.ownership, total_energy(prob, u)
    lin, dims = LinearIndices(σ), size(σ)
    worst, tried, splits, joins = 0.0, 0, 0, 0
    for t in CartesianIndices(σ), dx in -1:1, dy in -1:1
        y = mod1.(Tuple(t) .+ (dx, dy), dims)
        old, new = σ[t], σ[y...]
        old == new && continue
        prop = CorePotts.Proposal(lin[t], lin[y...], Tuple(t), 1, old, new)
        a = deepcopy(u)
        a.ownership[t] = new
        prob.f.delta_H(u, prob.p, prop, ctx)          # `commit!` stores the pieces it finds
        prob.f.commit!(a, prob.p, prop, ctx)
        dH = energy_change(prob, u, prop)
        worst = max(worst, abs(dH - (total_energy(prob, a) - before)))
        tried += 1
        change = [pieces4(a.ownership, c) - pieces4(σ, c) for c in (old, new) if c > 0]
        splits += any(>(0), change)
        joins += any(<(0), change)
    end
    return (; worst, tried, splits, joins)
end
