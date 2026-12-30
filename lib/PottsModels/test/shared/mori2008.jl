# Shared by the tests of `MoriWavePinning` on the CPU and on the device: runs, the active
# fraction, and an independent field step in plain Julia.

const MORI_SOLVER = ExplicitEuler(; substeps = 100)
const MORI_THRESHOLD = mori_front(2.2683312).threshold        # a_T(b_c) = 0.61425

"The fraction of the sites of the cell with `a` above the threshold."
active_fraction(a, σ) = count(>(MORI_THRESHOLD), a[σ .== 1]) / count(==(1), σ)

"The operating point `op` with the entries of `new` in place of its own."
function with_entries(op, new...)
    names = [first(n) for n in new]
    return [filter(p -> !any(n -> isequal(n, first(p)), names), op); new...]
end

"""
`n` explicit Euler steps of `dt` seconds on the sites `σ .== 1`, from `a`, with the sum of
both forms `amount`, or with the inactive form held at `b`. No flux through the cell edge.
Returns `a` and the inactive form.
"""
function plain_steps(a, σ, amount; n = 100, dt = 0.05, h = 0.25, D_a = 0.1, b = nothing)
    on = findall(==(1), σ)
    index = zeros(Int, size(σ))
    index[on] .= eachindex(on)
    around = CartesianIndex.(((1, 0), (-1, 0), (0, 1), (0, -1)))
    # a neighbor outside the cell counts as the site itself
    near = [
        ntuple(4) do d
            J = I + around[d]
            k = checkbounds(Bool, index, J) ? index[J] : 0
            k == 0 ? index[I] : k
        end for I in on
    ]
    x, y = Float64.(a[on]), zeros(length(on))
    pool(x) = b === nothing ? (amount - sum(x)) / length(on) : b
    for _ in 1:n
        held = pool(x)
        for (i, js) in enumerate(near)
            u = x[i]
            lap = sum(j -> x[j] - u, js) / h^2
            y[i] = u + dt * (D_a * lap + held * (0.067 + u^2 / (1 + u^2)) - u)
        end
        x, y = y, x
    end
    full = zeros(size(σ))
    full[on] .= x
    return full, pool(x)
end
