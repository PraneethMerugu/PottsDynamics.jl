# The sibling of `StarrussMyxobacteria` (see siblings_tests.jl): a filament pulled by its
# head, built from public primitives only. It is a chain of cells on a square lattice with a
# bending energy in the angle (a worm-like chain, `β (1 + cos φ)`) instead of the radius of
# curvature, and only the head is propelled, along the bond to its successor, instead of
# every segment.

@testsetup module StarrussSiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
using PottsModels.Analysis
@potts_model PulledFilament begin
    @kinds medium bead
    @parameters begin
        λ = 2.0
        ζ = 4.0
        β = 60.0
        pull = 6.0
        T = 4.0
        J[kind, kind] = [0 4; 4 6]
    end
    @relationship string(cell, cell) ordered = true
    @lattice Lattice((60, 60); boundary = Periodic(), neighborhood = Moore(1))
    @neighborhoods proposal = VonNeumann(1)
    @energy begin
        cells(bead) => λ * (volume - 16)^2
        contacts => J[kind, neighbor_kind]
        links(string) => ζ * (distance - 4)^2
        angles(string) => β * (1 + cos(angle))
    end
    bond(c, k) = separation(c, next(string, c))[k] / 4
    @drive copy => ifelse(
        (new != 0) & !alive(prev(string, new)),
        -pull * (bond(new, 1) * direction[1] + bond(new, 2) * direction[2]), 0.0
    )
    @constraint no_extinction
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "StarrussMyxobacteria sibling: a filament pulled by its head" setup = [
    StarrussSiblingSetup,
] tags = [:pottsmodels, :core] begin
    # five beads in a row, the head on the right
    σ = zeros(Int32, 60, 60)
    for c in 1:5
        σ[(40 - 4c):(43 - 4c), 28:31] .= c
    end
    op = [ownership => σ, kind => fill(:bead, 5), :string => [(c, c + 1) for c in 1:4]]
    prob = PottsProblem(PulledFilament(; name = :f), op, (0, 600))
    rods = [collect(1:5)]
    place(u) = rod_centroids(Array(ownership(u)), prob.lattice, rods)
    function advance(p, seed)
        sol = solve(remake(p; seed), SequentialCPM(); saveat = 20)
        # the mean position along the first axis, unwrapped in time
        x = [(sum(first, only(place(u))) / 5,) for u in sol.u]
        track = Analysis.unwrap_track(x, (60,), true)
        return track[end][1] - track[1][1]
    end
    pulled = [advance(prob, s) for s in 1:3]
    free = [advance(remake(prob; p = [:pull => 0.0]), s) for s in 1:3]
    # the head drags the chain forward; control: without the pull it stays
    @test mean(pulled) > mean(free) + 5
end
