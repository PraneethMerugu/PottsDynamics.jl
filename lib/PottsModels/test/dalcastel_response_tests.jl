# The response of `DalCastelChemotaxis` to the gradient (Dal-Castel et al. 2025, Physica A
# 666:130524, Figs 4 and 5) on the CPU, at R = 10, φ_l = 0.05, λ_F = 125:
# - μ = 10⁶: the polarization points up the gradient and the cell drifts there;
# - μ = 0: no preferred direction, with about the same drift speed along the polarization;
# - negative control: with `gate = :per_mcs`, Eq 2 read literally, half of the base converts
#   at once and the cell moves down the gradient, which is why it is not the default.
# The device runs are in acceptance/dalcastel_device_tests.jl.

@testsetup module DalCastelResponseSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
using PottsModels.Analysis: heading_histogram, unwrap_track, velocity_components
const WARMUP, EVERY = 500, 20
# n runs of `tmax` MCS on the threads: the pooled heading bias, the mean x velocity and the
# drift speed along the polarization (nucleus track, δ = EVERY), in 10⁻⁴ R/MCS
function response(; μ, n = 8, tmax = 4500, kw...)
    sys = DalCastelChemotaxis(; name = :dc, kw...)
    op = [dalcastel_state(10, 0.05, sys); :λ_F => 125.0; :μ => μ]
    prob = PottsProblem(sys, op, (0, tmax))
    out = Vector{Any}(undef, n)
    Threads.@threads for i in 1:n
        sol = solve(
            remake(prob; seed = i), SequentialCPM(); saveat = WARMUP:EVERY:tmax,
            save_start = false
        )
        us = [u for (t, u) in zip(sol.t, sol.u) if t >= WARMUP]
        o(x) = [observe(prob, x, u)[1] for u in us]
        N = unwrap_track(collect(zip(o(:nx), o(:ny))), (59, 59), true)
        out[i] = (N, collect(zip(o(:Πx), o(:Πy))))
    end
    N, Π = first.(out), last.(out)
    vx = mean((t[end][1] - t[1][1]) / ((length(t) - 1) * EVERY) for t in N) * 1.0e3
    vd = velocity_components(Π, N, 1; dt = EVERY).parallel * 1.0e3
    return (; bias = heading_histogram(Π).bias, vx, vd)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "DalCastelChemotaxis: the cell turns up the gradient" setup = [
    DalCastelResponseSetup,
] tags = [:pottsmodels, :core] begin
    led, free = response(; μ = 1.0e6), response(; μ = 0.0)
    @info "Dal-Castel response, μ = 10⁶ and μ = 0" led free
    @test led.bias > 0.3 && led.vx > 1
    @test abs(free.bias) < 0.3 && abs(free.vx) < led.vx
    # the drift speed along the polarization is there without a gradient too
    @test free.vd > 3 && 0.7 < led.vd / free.vd < 1.5
end

@testitem "DalCastelChemotaxis: Eq 2 read once per MCS reverses the response" setup = [
    DalCastelResponseSetup,
] tags = [:pottsmodels, :core] begin
    s = response(; μ = 1.0e6, gate = :per_mcs, n = 4, tmax = 2500)
    @info "Dal-Castel response with gate = :per_mcs" s
    @test s.bias < -0.5 && s.vx < -1
end
