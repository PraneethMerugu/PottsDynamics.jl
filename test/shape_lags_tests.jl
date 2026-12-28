# Lagged shape descriptors in 3D energies (D-399): each reads a stored value, computed once
# per cell at the MCS boundary. Against the descriptors of the saved σ, written here from
# the site coordinates and `eigvals`: on the CPU, on the device and in a batch.

@testsetup module ShapeLagSetup
using PottsDynamics, LinearAlgebra
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

@potts_model ShapeLags begin
    @kinds medium c
    @parameters k = 1.0
    @lattice Lattice((16, 16, 16); neighborhood = Moore(1), boundary = Periodic())
    @energy begin
        cells(c) => (volume - 64.0)^2
        contacts => 4.0 * (kind != neighbor_kind)
        cells(c) => k * volume / 64 * (
            40 * lag(eccentricity, 1) + 5 * lag(major_length, 1) +
                3 * lag(minor_length, 2) + 0.05 * lag(polar_moment, 1) +
                10 * lag(eccentricity, 3)
        )
    end
    @sweep Metropolis(; temperature = 20.0)
end

function problem(; T = Float64, tspan = (0, 6), kws...)
    σ = zeros(Int32, 16, 16, 16)
    # two of the cells lie across a seam
    for (i, (x, y, z)) in enumerate(((15, 3, 3), (7, 3, 3), (3, 11, 15), (11, 11, 7)))
        σ[mod1.(x:(x + 3), 16), mod1.(y:(y + 3), 16), mod1.(z:(z + 3), 16)] .= i
    end
    sys = ShapeLags(; name = :s)
    return PottsProblem(sys, [ownership => σ], tspan; seed = 4, T, kws...)
end

"""(eccentricity, major, minor, polar) of cell `c` of σ, from its sites."""
function descriptors(σ, c)
    sites = findall(==(c), σ)
    L = size(σ)
    r = sites[1]
    X = [
        r[e] + mod(s[e] - r[e] + L[e] ÷ 2, L[e]) - L[e] ÷ 2
            for e in 1:3, s in sites
    ]
    Y = X .- sum(X; dims = 2) ./ length(sites)
    λ = eigvals(Symmetric(Y * Y' ./ length(sites)))
    return (√(1 - λ[1] / λ[3]), 2√(5λ[3]), 2√(5λ[1]), sum(abs2, Y))
end

"""
The factor of `k * volume / 64` of cell `c` at saved state `j` (states at t = 0, 1, …): the
lag `n` is the value of state `j - n + 1`, or of the first one.
"""
function factor(σs, j, c)
    at(n) = descriptors(σs[max(j - n + 1, 1)], c)
    e, major, _, polar = at(1)
    return 40e + 5major + 3at(2)[3] + 0.05polar + 10at(3)[1]
end

"""The largest relative error of the lagged energy of the states `us` against σ."""
function worst_energy(prob, us)
    flat = remake(prob; p = [:k => 0.0])
    σs = [Array(u.ownership) for u in us]
    return maximum(eachindex(us)) do j
        got = total_energy(prob, us[j]) - total_energy(flat, us[j])
        want = sum(count(==(c), σs[j]) / 64 * factor(σs, j, c) for c in 1:4)
        abs(got - want) / abs(want)
    end
end
end

@testitem "3D shape lags: H and ΔH equal a brute force from σ" setup = [
    ShapeLagSetup, LinkExactSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    using Random: Xoshiro
    prob = ShapeLagSetup.problem()
    flat = remake(prob; p = [:k => 0.0])
    for alg in (SequentialCPM(), CheckerboardCPM())
        us = solve(prob, alg; saveat = 1).u
        @test us[end].ownership != us[1].ownership
        @test ShapeLagSetup.worst_energy(prob, us) < 1.0e-9
        # ΔH of random copies in the last state: the lagged factor times the volume change
        σs = [u.ownership for u in us]
        F = [ShapeLagSetup.factor(σs, length(us), c) for c in 1:4]
        f(c) = c == 0 ? 0.0 : F[c] / 64
        u, lat = us[end], prob.lattice
        R = CorePotts.relation(prob.contact, lat)
        rng, n, worst = Xoshiro(1), 0, 0.0
        while n < 200
            t = rand(rng, 1:length(u.ownership))
            x = CorePotts.coordinates(lat, t)
            _, y = CorePotts.shift(lat, x, R.offsets[rand(rng, 1:length(R))])
            s = CorePotts.linear_index(lat, y)
            old, new = u.ownership[t], u.ownership[s]
            old == new && continue
            prop = CorePotts.Proposal(t, s, x, 1, old, new)
            d = LinkExactSetup.energy_change(prob, u, prop) -
                LinkExactSetup.energy_change(flat, u, prop)
            worst = max(worst, abs(d - (f(new) - f(old))))
            n += 1
        end
        @test worst < 1.0e-9
    end
end

@testitem "3D shape lags on the device: single runs and a batch" setup = [
    ShapeLagSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    backend = ShapeLagSetup.PottsDevices.device_backend()
    alg = CheckerboardCPM()
    prob = ShapeLagSetup.problem(; T = Float32)
    host = ShapeLagSetup.problem()
    ok(us) = ShapeLagSetup.worst_energy(host, us) < 1.0e-5
    sol = solve(prob, alg; backend, saveat = 1)
    @test Array(sol.u[end].ownership) != Array(sol.u[1].ownership)
    @test ok(sol.u)
    batch = solve(
        EnsembleProblem(prob; prob_func = (q, ctx) -> remake(q; seed = ctx.sim_id)), alg,
        EnsembleBatched(; fallback = false); backend, trajectories = 4, saveat = 1
    )
    @test length(unique(Array(b.u[end].ownership) for b in batch.u)) == 4
    @test all(b -> ok(b.u), batch.u)
end
