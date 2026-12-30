# What a "split" frame of S-S1 is: 6 runs of 20 000 MCS at s = 8 with each chord, one frame
# every 100 MCS. Not registered; run after S-S1. Writes pieces.tsv: the fraction of frames
# with a segment in pieces, and with the rod in pieces, and the fraction of sites outside
# the largest piece of their segment.
#
#   julia -t 6 --project=lib/PottsModels/test \
#       lib/PottsModels/reproductions/data/13/scripts/pieces.jl <record dir>
include(joinpath(@__DIR__, "protocol.jl"))
const P = Protocol13
using PottsDynamics, PottsModels.Analysis
const HEX = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
# the sites of cell c outside its largest piece
function loose(σ, c)
    left = Set(Tuple.(findall(==(c), σ)))
    n, largest = length(left), 0
    while !isempty(left)
        stack, k = [pop!(left)], 0
        while !isempty(stack)
            x = pop!(stack)
            k += 1
            for o in HEX
                y = mod1.(x .+ o, size(σ))
                y in left && push!(stack, pop!(left, y))
            end
        end
        largest = max(largest, k)
    end
    return n - largest
end
function frames(j)
    prob, lat, _, _ = P.problem(j)
    integ = init(prob, SequentialCPM(); save_start = false, save_everystep = false)
    segment = rod = 0
    sites = 0.0
    pieces(σ) = split_segments(σ, lat; neighborhood = Hex(1)) > 0
    for t in 1:j.mcs
        step!(integ)
        t % 100 == 0 || continue
        σ = Array(ownership(integ.state))
        segment += pieces(σ)
        rod += pieces(Int.(σ .> 0))
        sites += sum(c -> loose(σ, c), 1:j.segments) / count(>(0), σ)
    end
    return (segment, rod, sites) ./ (j.mcs ÷ 100)
end
js = [j for j in P.jobs("theta") if j.seed <= 6]
rows = fetch.([Threads.@spawn frames(j) for j in js])
open(joinpath(ARGS[1], "pieces.tsv"), "w") do io
    println(io, "chord\tseed\tsplit_segment\tsplit_rod\tloose_sites")
    for (j, r) in zip(js, rows)
        println(io, join((j.chord, j.seed, round.(r; sigdigits = 5)...), '\t'))
    end
end
