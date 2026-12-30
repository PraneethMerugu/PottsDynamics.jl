# The choice of `γ`, `T_m` and `ε` of Model 06 from single cells and small colonies. No run here
# is a spheroid, and no value is compared with a target of protocol.jl (D-155).
#
#   julia -t 8 --project=lib/PottsModels/test <this file> <dir>      # writes cells.tsv
#
# The rules, written down before the first run with `UnlikeNeighbor`:
#
# 1. "cells typically double their volume in four Monte Carlo steps" (p. 3887). `T_m = 10` and
#    `γ = 3` stay if a free founder of 27 sites that never divides reaches 54 sites in 3 to 5
#    MCS (the mean of 12). If not, the nearest pair of the grid that does is taken.
# 2. The paper lets a cell go on when it has grown in proportion to its time, and gives no
#    tolerance. `ε` is the smallest value of 0, 0.05, 0.1, 0.2 and 0.3 at which each of 12
#    founders has at least 8 cells after 24 MCS on 64³ sites. `ε` = 0 is the paper's text.
#
# The causes of arrest are written for information. They do not enter a rule.
using PottsDynamics, PottsModels
using Statistics: mean

const L = (64, 64, 64)
const REPLICAS = 1:12
const START = jiang_state(; lattice = L)
founder(p, tmax) = PottsProblem(
    Jiang2005(; name = :colony, lattice = L), [START[1:2]; p], (0, tmax); seed = 64,
    capacity = 4000, field_solver = BackwardEuler(; lower_bound = 0.0)
)
function each_replica(f, prob, p; saveat)
    out = Vector{Any}(undef, length(REPLICAS))
    Threads.@threads for r in REPLICAS
        q = remake(prob; p, replica = r)
        out[r] = f(solve(q, SequentialCPM(); saveat))
    end
    return out
end
first_at(sol, v) = something(findfirst(u -> u.cell.volume[1] >= v, sol.u), Inf) - 1

function counts(u)
    live = u.cell.volume .> 0
    cause = [count(live .& (u.cell.arrest .== a)) for a in 1:3]
    return [count(live); count(live .& (u.cell.kind .== 2)); cause]
end

open(joinpath(ARGS[1], "cells.tsv"), "w") do io
    row(x...) = (println(io, join(x, '\t')); println(join(x, '\t')); flush(stdout))
    row("test", "T_m", "gamma", "epsilon", "MCS", "quantity", "mean", "min", "max")
    summary(x) = (round(mean(x); digits = 3), minimum(x), maximum(x))
    # 1. a free founder; 100 stages before its cycle starts, so that it never divides
    free = founder([:stage => -100.0], 12)
    for T in (5.0, 10.0, 20.0, 40.0), γ in (1.0, 2.0, 3.0)
        t = each_replica(s -> first_at(s, 54), free, [:T_m => T, :γ => γ]; saveat = 1)
        row("free cell", T, γ, "", 12, "MCS to 54 sites", summary(t)...)
    end
    # 2. colonies
    colony = founder([:stage => 1.0], 40)
    for ε in (0.0, 0.05, 0.1, 0.2, 0.3)
        both = each_replica(
            s -> (counts(s.u[1]), counts(s.u[2])), colony, [:ε => ε]; saveat = [24, 40]
        )
        names = ("cells", "resting", "by proteins", "by chemistry", "by volume")
        for (k, t) in enumerate((24, 40)), (i, name) in enumerate(names)
            row("colony", 10.0, 3.0, ε, t, name, summary([b[k][i] for b in both])...)
        end
    end
end
