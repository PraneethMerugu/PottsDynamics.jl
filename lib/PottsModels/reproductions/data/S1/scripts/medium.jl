# What the medium does to the mean over the neighbors. Eq. 1 of the paper averages over
# cells. Morpheus and the model count the medium as one more neighbor with the value 0.
# Writes ../medium.tsv to OUT, from one run of each circuit, and prints one cell with held
# neighbors.
#
#   julia -t 3 --project=lib/PottsModels/test medium.jl OUT
#
# Columns: the living cells, those that touch the medium (`rim`), the mean number of
# neighbor cells of these, the mean fall of their neighbor mean, and what their steady
# cadherin gains with cells only. For the last, each rim cell keeps its neighbor means and
# starts from its levels in the run.
using PottsDynamics, PottsModels
include(joinpath(pkgdir(PottsModels), "test", "shared", "mulberry2020.jl"))

# the levels (L, R, I, E) after `time`, with the neighbor means held
function settle(circuit, kind, y, L_nb, R_nb; time = 1000)
    return morpheus_step(circuit, kind, y, L_nb, R_nb, time; m = 20 * time)
end

function build(circuit)
    @named layers = Mulberry2020(; circuit)
    prob = PottsProblem(
        layers, mulberry2020_state(; circuit), (0, 40_000); seed = 1,
        ode_solver = PottsDynamics.Rosenbrock23()
    )
    return circuit => prob
end

function measure(circuit, u, mcs)
    near = touching(Array(u.ownership))
    rim = [c for c in eachindex(near) if 0 in near[c] && length(near[c]) > 1]
    n = [length(near[c]) - 1 for c in rim]
    c_ = u.cell
    gain = map(rim, n) do c, k
        kind = (:A, :B)[c_.kind[c]]
        y = (c_.net₊L[c], c_.net₊R[c], c_.net₊I[c], c_.net₊E[c])
        share = circuit === :three_layer && kind === :A ? 1 / 3 : 1.0
        E(f) = settle(circuit, kind, y, f * c_.L_nb[c], f * c_.R_nb[c])[4]
        share * (E((k + 1) / k) - E(1.0))
    end
    r(x) = round(x; digits = 3)
    return (
        circuit, mcs, count(!isempty, near), length(rim), r(sum(n) / length(n)),
        r(sum(1 ./ (n .+ 1)) / length(n)), r(minimum(gain)), r(maximum(gain)),
        count(>(1), abs.(gain)),
    )
end

function main(out)
    # built one after the other, then solved on threads
    probs = [build(c) for c in (:two_layer, :three_layer, :single_genotype)]
    tasks = map(probs) do (circuit, prob)
        Threads.@spawn begin
            sol = solve(
                prob, SequentialCPM(; skip_interior = true); saveat = [10_000, 40_000],
                save_start = false
            )
            [measure(circuit, u, t) for (t, u) in zip(sol.t, sol.u)]
        end
    end
    table = reduce(vcat, fetch.(tasks))
    open(out, "w") do io
        names = "circuit mcs cells rim neighbors fall gain_min gain_max gain_above_1"
        println(io, replace(names, ' ' => '\t'))
        foreach(row -> println(io, join(row, '\t')), table)
    end
    # one cell of the one-genotype circuit from the files' start, with 4 neighbors
    for (name, f) in (("cells only", 1.0), ("with the medium", 4 / 5))
        y = settle(:single_genotype, :A, (3000.0, 1000.0, 0.0, 0.0), 2850f, 330f)
        println(name, ": E = ", round(y[4]; digits = 2))
    end
    return nothing
end

main(ARGS[1])
