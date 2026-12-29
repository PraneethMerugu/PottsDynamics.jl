# Shared by the tests of `Bauer2009` (Bauer, Jackson & Jiang 2009): a copy-blocked twin of
# the model, a small start, and Base-Julia oracles that read only σ, the kinds and the
# arrays of a state.

using PottsDynamics, PottsModels
using PottsDynamics: CorePotts

# the model with every copy refused: field, updates and lifecycle rules are then exact
@potts_model BlockedBauer2009 begin
    @structural_parameters lattice = (48, 40)
    @extend base = PottsModels.Bauer2009(; lattice, detached = :contact)
    @parameters mobile = 0.0
    @constraint mobile > 0.5
end

const SMALL = (48, 40)
const VESSEL, TIP, STALK, PROLIFERATING = 1, 2, 3, 4
const PIXEL = 0.5538                       # μm
const MOORE = [(a, b) for a in -1:1, b in -1:1 if (a, b) != (0, 0)]
const FACES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
const SHELL3 = [(a, b) for a in -2:2, b in -2:2 if 0 < a^2 + b^2 <= 4]

# a tip and three more endothelial cells on random fibers. Cell 2 of them is in two pieces,
# and a gap of one site lets a copy join them.
function crowded(; lattice = SMALL, ρ = 0.4)
    X, Y = lattice
    σ = zeros(Int32, X, Y)
    σ[1, :] .= 1:Y
    kinds = [fill(:vessel, Y); :tip; :stalk; :stalk; :proliferating]
    σ[20:31, 14:25] .= Y + 1
    σ[10:19, 15:24] .= Y + 2
    σ[14:16, 26:27] .= Y + 2
    σ[2:9, 16:25] .= Y + 3
    σ[6:18, 36:40] .= Y + 4                             # across the periodic edge
    σ[6:18, 1:3] .= Y + 4
    fiber = bauer2009_fibers(ρ; lattice, seed = 5)
    return [ownership => σ, kind => kinds, :fiber => float.(fiber)]
end

# the site at an offset, or `nothing` across a closed end of x; y wraps
function at_offset(I, o, (X, Y))
    x = I[1] + o[1]
    return 1 <= x <= X ? CartesianIndex(x, mod1(I[2] + o[2], Y)) : nothing
end

# the pieces of cell `c` by breadth-first search
function count_pieces(σ, c, steps = FACES)
    left, n = Set(findall(==(c), σ)), 0
    while !isempty(left)
        n += 1
        queue = [pop!(left)]
        while !isempty(queue)
            I = popfirst!(queue)
            for o in steps
                J = at_offset(I, o, size(σ))
                J !== nothing && J in left && (delete!(left, J); push!(queue, J))
            end
        end
    end
    return n
end

# Eq. 1 without the chemotaxis term, as written: each unordered pair of neighbors once.
# Two uncovered sites of different type count `J_fm` when `fluid_matrix` is on.
function hamiltonian(σ, kinds, fiber, targets; steps = SHELL3, pieces = FACES, J_fm = 0.0)
    kindof(c) = c == 0 ? 0 : Int(kinds[c])
    H = 0.0
    for I in CartesianIndices(σ), o in steps
        J = at_offset(I, o, size(σ))
        J === nothing && continue
        a, b = kindof(σ[I]), kindof(σ[J])
        e = if a == VESSEL || b == VESSEL || (a > 0 && σ[I] == σ[J])
            0.0
        elseif a > 0 && b > 0
            30.0
        elseif a == b == 0
            fiber[I] == fiber[J] ? 0.0 : J_fm
        else
            (a == 0 ? fiber[I] : fiber[J]) == 1 ? 66.0 : 76.0
        end
        H += e / 2
    end
    for c in eachindex(kinds)
        kindof(c) >= TIP || continue
        area = count(==(c), σ)
        H += 0.8 * (area - targets[c])^2 + 300.0 * (count_pieces(σ, c, pieces) > 1)
    end
    return H
end

# Compare the energy change of the model with the oracle, over every copy from the 8
# neighbors into a site of `region`. The states of the oracle are recounted from σ.
function delta_error(prob; region = CartesianIndices(prob.u0.ownership), kw...)
    ctx = PottsDynamics._host_ctx(prob)
    u = prob.u0
    σ, kinds, fiber = Int.(u.ownership), u.cell.kind, u.site.fiber
    targets = u.cell.V_target
    before = hamiltonian(σ, kinds, fiber, targets; kw...)
    lin = LinearIndices(σ)
    worst, tried, splits, joins = 0.0, 0, 0, 0
    for I in region, o in MOORE
        J = at_offset(I, o, size(σ))
        J === nothing && continue
        old, new = σ[I], σ[J]
        (old == new || I[1] == 1 || J[1] == 1) && continue       # the wall is frozen
        prop = CorePotts.Proposal(lin[I], lin[J], Tuple(I), 1, Int32(old), Int32(new))
        after = copy(σ)
        after[I] = new
        want = hamiltonian(after, kinds, fiber, targets; kw...) - before
        prob.f.delta_H(u, prob.p, prop, ctx)
        got = PottsDynamics.energy_change(prob, u, prop)
        worst = max(worst, abs(got - want))
        tried += 1
        change = [count_pieces(after, c) - count_pieces(σ, c) for c in (old, new) if c > 0]
        splits += any(>(0), change)
        joins += any(<(0), change)
    end
    return (; worst, tried, splits, joins)
end

# the right side of Eq. 2 at every site: V = 0 and V = S at the ends of x, half a site out
function vegf_rate(V, uptake; D = 1956.35, λ = 0.01083, S = 0.035)
    out = similar(V)
    X, Y = size(V)
    for I in CartesianIndices(V)
        x, y = Tuple(I)
        left = x == 1 ? -V[I] : V[x - 1, y]
        right = x == X ? 2S - V[I] : V[x + 1, y]
        lap = left + right + V[x, mod1(y + 1, Y)] + V[x, mod1(y - 1, Y)] - 4V[I]
        out[I] = D * lap - λ * V[I] - min(V[I], uptake[I])
    end
    return out
end
# β / area on the sites of an endothelial cell, 0 elsewhere
function uptake_map(σ, kinds; β = 0.06 / 60)
    return [
        c > 0 && kinds[c] >= TIP ? β / count(==(c), σ) : 0.0 for c in σ
    ]
end
