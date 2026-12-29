# The sibling of `Bauer2009` (see siblings_tests.jl): crawlers on a two-type substrate under
# a slope, built from public primitives only. The contact energy reads the type of the
# uncovered site, the penalty reads `largest_piece` with corner neighbors, and a dormant
# seed wakes when the last crawler has left its strip. No PDE and no cell cycle.

@testsetup module Bauer2009SiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
@potts_model Crawlers begin
    @kinds ground seed[frozen] crawler
    @parameters begin
        λ = 1.0
        T = 4.0
        slope = 60.0
        J[kind] = [6.0, 0.0, 10.0]
    end
    @variables begin
        rough(site) = 0.0
        V_target(cell) = ifelse(kind == seed, 1.0, 25.0)
        near(cell) = 0.0
        wake(model) = 0.0
    end
    @lattice Lattice((40, 24); boundary = Closed(), neighborhood = Moore(1))
    @energy begin
        cells(crawler) => λ * (volume - V_target)^2 +
            80.0 * (largest_piece(; adjacency = :full) != volume)
        contacts => ifelse(
            (owner == 0) | (neighbor_owner == 0),
            J[ground] + 4.0 * ifelse(owner == 0, rough, neighbor(rough)), J[crawler]
        )
    end
    @drive copy => -slope * ifelse(new != 0, 1.0, 0.0) * direction[1]
    @after_mcs begin
        near ~ integral(position[1] < 12)
        wake ~ sum(near[c] for c in cells(crawler)) == 0
    end
    @transition cells(seed) => crawler when =
        (wake > 0) & (id == argmax(-id for c in cells(seed))),
        V_target => 25.0
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Bauer2009 sibling: crawlers wake the next seed" setup = [
    Bauer2009SiblingSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 40, 24)
    foreach(k -> σ[2, 6k] = k, 1:3)
    σ[8:12, 10:14] .= 4
    rough = [float(isodd(x ÷ 3 + y ÷ 3)) for x in 1:40, y in 1:24]
    prob = PottsProblem(
        Crawlers(; name = :c),
        [ownership => σ, kind => [:seed, :seed, :seed, :crawler], :rough => rough],
        (0, 80); seed = 1
    )
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); saveat = 1)
    @test Symbol(sol.retcode) === :Success
    # a seed wakes in the MCS in which no crawler is left in the strip, and not before
    woken(u) = count(==(2), u.cell.kind) - 1
    @test woken(sol.u[1]) == 0 && woken(sol.u[end]) >= 1
    k = findfirst(u -> woken(u) == 1, sol.u)
    inside(u) = any(c -> c == 4, view(u.ownership, 1:11, :))
    @test inside(sol.u[k - 2]) && !inside(sol.u[k])
    # level ground: the crawler stays, and no seed wakes
    level = solve(remake(prob; p = [:slope => 0.0]), SequentialCPM(); saveat = 80)
    @test woken(level.u[end]) == 0
end
