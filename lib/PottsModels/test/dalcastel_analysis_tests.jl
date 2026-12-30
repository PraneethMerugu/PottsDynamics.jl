# The analysis of Dal-Castel et al. (2025, Physica A 666:130524) in PottsModels.Analysis,
# against oracles with a known answer:
# - the velocity components, the angle histogram, C_rr, the mVACF and the displacement
#   histograms on hand tracks with exact values;
# - the four-regime fit on exact curves at every row of the paper's Table S2, and on
#   tracks of a persistent walker with a drift;
# - a walker whose heading ignores or follows the gradient: the angle distribution is flat
#   or peaked, while the drift speed along the polarization is the same;
# - negative controls: a polarization that ignores the motion, a gradient of 0.

@testsetup module DalCastelAnalysisSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
using PottsModels.Analysis
using StableRNGs: StableRNG
# Table S2 of the supplement (μ = 10⁶): φ, λ, D, P, S, B, V_d, V_T, ε
const TABLE_S2 = (
    (0.05, 125, 3.2e-4, 1.2e3, 5.9e-2, 1.07e-7, 5.75e-4, 3.28e-4, 0.57),
    (0.05, 150, 1.45e-3, 3.15e3, 1.33e-2, 1.0e-7, 7.61e-4, 3.17e-4, 0.416),
    (0.05, 175, 4.79e-3, 9.27e3, 3.97e-3, 3.97e-8, 7.47e-4, 1.99e-4, 0.267),
    (0.1, 125, 1.85e-4, 9.95e2, 9.78e-2, 2.32e-8, 4.49e-4, 1.52e-4, 0.339),
    (0.1, 150, 1.73e-3, 2.76e3, 1.11e-2, 4.61e-8, 7.83e-4, 2.15e-4, 0.274),
    (0.1, 175, 6.8e-3, 7.15e3, 2.8e-3, 2.88e-8, 9.72e-4, 1.7e-4, 0.174),
    (0.2, 150, 7.54e-4, 2.58e3, 2.51e-2, 9.69e-9, 5.14e-4, 9.84e-5, 0.191),
    (0.2, 175, 3.19e-3, 3.69e3, 5.87e-3, 1.49e-8, 9.13e-4, 1.22e-4, 0.134),
)
# A walker of speed `v` along its heading θ, plus isotropic noise `sd` per axis and sample.
# The heading diffuses (`dr` per sample) in the potential −κ cos θ, so its stationary
# distribution is von Mises with concentration κ/dr: flat at κ = 0.
function walkers(rng; v, sd, dr, κ, n, ntracks = 8)
    tracks, Πs = Vector{NTuple{2, Float64}}[], Vector{NTuple{2, Float64}}[]
    for _ in 1:ntracks
        θ, x = 2π * rand(rng), (0.0, 0.0)
        tr, Π = NTuple{2, Float64}[], NTuple{2, Float64}[]
        for k in -2000:n
            k >= 1 && (push!(tr, x); push!(Π, 0.3 .* (cos(θ), sin(θ))))
            x = x .+ v .* (cos(θ), sin(θ)) .+ sd .* (randn(rng), randn(rng))
            θ += -κ * sin(θ) + sqrt(2dr) * randn(rng)
        end
        push!(tracks, tr)
        push!(Πs, Π)
    end
    return Πs, tracks
end
# I₁(k)/I₀(k) = ⟨cos θ⟩ of the von Mises distribution, by quadrature
function vonmises_bias(k; m = 20_000)
    θ = [2π * (j - 0.5) / m for j in 1:m]
    return sum(cos.(θ) .* exp.(k .* cos.(θ))) / sum(exp.(k .* cos.(θ)))
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Dal-Castel analysis: velocity components and headings on hand tracks" setup = [
    DalCastelAnalysisSetup,
] tags = [:pottsmodels, :core] begin
    # Π along y: up is parallel, −x is +90° from Π
    Π = fill((0.0, 3.0), 4)
    track = [(0.0, 0.0), (-1.0, 2.0), (-1.0, 1.0), (-4.0, 5.0)]
    v = velocity_components(Π, track, 1; dt = 2.0)
    @test v.parallel ≈ (2 - 1 + 4) / 3 / 2 && v.abs_parallel ≈ (2 + 1 + 4) / 3 / 2
    @test v.perpendicular ≈ (1 + 0 + 3) / 3 / 2 && v.abs_perpendicular ≈ 4 / 3 / 2
    @test v.n == 3
    # Π at the start of the window counts, and a window without a direction is left out
    w = velocity_components([(1.0, 0.0), (0.0, 0.0), (NaN, 0.0)], track[1:3], 1)
    @test w.n == 1 && w.parallel == -1.0 && w.perpendicular == 2.0
    # pooled over two series
    @test velocity_components([Π, Π], [track, track], 1; dt = 2.0).parallel ≈ v.parallel
    # u_∥ of Thomas et al. with `unit = true` is the same number
    @test polarization_statistics(Π, track, 1; dt = 2.0, unit = true).u_parallel ≈
        v.parallel
    @test_throws ArgumentError velocity_components(Π, track, 4)
    @test_throws ArgumentError velocity_components(Π[1:3], track, 1)
    # headings: one sample per quadrant direction, one twice
    Πs = [(1.0, 0.1), (0.1, 1.0), (-1.0, 0.1), (1.0, 0.2), (0.0, 0.0)]
    h = heading_histogram(Πs; bins = 4)
    @test h.n == 4 && h.θ ≈ [-3, -1, 1, 3] .* (π / 4)
    @test h.density .* 4 .* (π / 2) ≈ [0, 0, 3, 1]
    @test sum(h.density) * (π / 2) ≈ 1
    # the angle is measured from `direction`
    @test heading_histogram([(0.0, 1.0)]; direction = (0.0, 5.0)).bias == 1.0
    @test heading_histogram([(0.0, 1.0)]; direction = (0.0, -5.0)).bias == -1.0
    # θ = π falls in the last bin
    @test heading_histogram([(-1.0, 0.0)]).density[end] > 0
    @test_throws ArgumentError heading_histogram([(1.0, 0.0)]; bins = 0)
    @test_throws ArgumentError heading_histogram([(1.0, 0.0)]; direction = (0.0, 0.0))
end

@testitem "Dal-Castel analysis: the four-regime MSD fit at Table S2" setup = [
    DalCastelAnalysisSetup,
] tags = [:pottsmodels, :core] begin
    Δt = exp10.(range(0, 6; length = 61))
    for (φ, λ, D, P, S, B, V_d, V_T, ε) in TABLE_S2
        m = directed_furth_mean_squared_displacement(Δt, S, D, P, B)
        f = directed_furth_fit(Δt, m)
        @test f.D ≈ D rtol = 1.0e-4
        @test f.P ≈ P rtol = 1.0e-4
        @test f.S ≈ S rtol = 1.0e-4
        @test f.B ≈ B rtol = 1.0e-4
        @test f.V_T == sqrt(f.B)
        @test f.D_fast ≈ D * S / (1 - S) rtol = 1.0e-4
        # Eq 15, and the ordering of Eq 16
        @test f.t_taxis ≈ 2D / (B * (1 - S)) rtol = 1.0e-4
        @test S * P < optimal_interval(S).Δτ * P < P < f.t_taxis
        # the table is consistent with itself: V_T = √B, ε = V_T/V_d (2 % rounding)
        @test sqrt(B) ≈ V_T rtol = 0.02
        @test chemotactic_efficiency(V_T, V_d) ≈ ε rtol = 0.02
    end
    # B = 0: the curve of Fortuna et al., and a fit without a ballistic term
    m0 = directed_furth_mean_squared_displacement(Δt, 0.01, 1.7e-3, 2.8e3, 0.0)
    @test m0 == furth_mean_squared_displacement(Δt, 0.01, 1.7e-3, 2.8e3)
    f0 = directed_furth_fit(Δt, m0)
    @test f0.V_T < 1.0e-6
    @test f0.P ≈ 2.8e3 rtol = 1.0e-4
    # negative control: the fit without B misses the terminal regime
    m = directed_furth_mean_squared_displacement(Δt, 0.0133, 1.45e-3, 3.15e3, 1.0e-7)
    g = furth_fit(Δt, m; method = :lsq, offset = false)
    @test !isapprox(g.P, 3.15e3; rtol = 0.5)
    @test_throws ArgumentError directed_furth_fit(Δt[1:4], m[1:4])
    @test_throws ArgumentError directed_furth_fit(Δt, -m)
    @test_throws ArgumentError directed_furth_fit(reverse(Δt), m)
    @test_throws ArgumentError directed_furth_mean_squared_displacement(Δt, 0.1, 1, 1, -1)
    @test_throws ArgumentError chemotactic_efficiency(1.0, 0.0)
end

@testitem "Dal-Castel analysis: autocorrelations and histograms on hand tracks" setup = [
    DalCastelAnalysisSetup,
] tags = [:pottsmodels, :core] begin
    # a steady drift: C_rr = (v |Π|)² along, 0 across; mVACF = v²
    track = [(3.0k, 0.0) for k in 0:9]
    Π = fill((2.0, 0.0), 10)
    c = displacement_autocorrelation(Π, track, [1, 5])
    @test c.parallel ≈ [36, 36] && c.perpendicular == [0, 0]
    @test displacement_autocorrelation(Π, track, [1]; unit = true).parallel ≈ [9]
    @test velocity_autocorrelation(track, [2, 4], 2; dt = 0.5) ≈ [36, 36]
    # a step undone by the next one: negative at lag 1, positive at lag 2
    zig = [(isodd(k) ? 1.0 : 0.0, 0.0) for k in 1:9]
    cz = displacement_autocorrelation(fill((1.0, 0.0), 9), zig, [1, 2])
    @test cz.parallel == [-1, 1]
    # Π taken at each step: turning with the motion keeps the correlation at 1
    turn = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    Πt = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]
    @test displacement_autocorrelation(Πt, turn, [1]).parallel == [1]
    # … while the mean velocities are orthogonal
    @test velocity_autocorrelation(turn, [1], 1) == [0]
    # a missing polarization leaves out its pairs
    Πn = [(1.0, 0.0), (NaN, 0.0), (-1.0, 0.0), (1.0, 0.0)]
    @test displacement_autocorrelation(Πn, turn, [2]).parallel == [1]
    @test_throws ArgumentError velocity_autocorrelation(track, [1], 2)
    @test_throws ArgumentError velocity_autocorrelation(track, [9], 1)
    @test_throws ArgumentError displacement_autocorrelation(Π, track, [9])
    # histograms: the cell frame turns every step onto the first axis
    hc = displacement_histogram(Πt, turn, 1, -1.5:1.0:1.5)
    @test hc.n == 3 && hc.mean == (1.0, 0.0)
    @test hc.density[3, 2] == 1 && sum(hc.density) == 1
    hl = displacement_histogram(Πt, turn, 1, -1.5:1.0:1.5; frame = :laboratory)
    @test all(hl.density[k...] ≈ 1 / 3 for k in ((3, 2), (2, 3), (1, 2)))
    # displacements outside the edges count in n
    @test sum(displacement_histogram(Πt, turn, 1, 0:0.5:1).density) == 0
    @test_throws ArgumentError displacement_histogram(Πt, turn, 1, [1, 0])
    @test_throws ArgumentError displacement_histogram(Πt, turn, 1, 0:1; frame = :other)
end

@testitem "Dal-Castel analysis: a gradient turns the heading, not the drift speed" setup = [
    DalCastelAnalysisSetup,
] tags = [:pottsmodels, :core] begin
    v, sd, dr = 0.02, 0.05, 2.0e-3
    n = 40_000
    lags = unique(round.(Int, exp10.(range(0, 4; length = 41))))
    flat = walkers(StableRNG(1); v, sd, dr, κ = 0.0, n)
    led = walkers(StableRNG(2); v, sd, dr, κ = 1.5dr, n)
    vd = map((flat, led)) do (Π, tr)
        velocity_components(Π, tr, 1).parallel
    end
    # the drift speed is v with and without the gradient (SE ≈ sd/√(8n) ≈ 9e-5)
    @test all(x -> isapprox(x, v; atol = 5.0e-4), vd)
    # |V_∥| and |V_⊥| diverge as δ → 0: √(2/π) sd ≫ v
    a = velocity_components(led..., 1)
    @test a.abs_perpendicular ≈ sqrt(2 / π) * sd rtol = 0.02
    @test a.abs_perpendicular > 5 * velocity_components(led..., 100).abs_perpendicular
    @test abs(a.perpendicular) < 5.0e-4
    # the heading: flat without, von Mises (concentration 1.5) with the gradient. The
    # heading decorrelates in 1/dr = 500 samples: 640 independent samples, SE ≈ 0.03
    @test abs(heading_histogram(flat[1]).bias) < 0.12
    @test heading_histogram(led[1]).bias ≈ vonmises_bias(1.5) atol = 0.1
    hf, hg = heading_histogram(flat[1]).density, heading_histogram(led[1]).density
    @test maximum(hf) / minimum(hf) < 2 < 5 < maximum(hg) / minimum(hg)
    # the terminal speed is v⟨cos θ⟩, so ε is the bias of the heading
    msd = mean_squared_displacement(led[2]; lags)
    f = directed_furth_fit(lags, msd)
    @test chemotactic_efficiency(f.V_T, vd[2]) ≈ vonmises_bias(1.5) atol = 0.1
    @test velocity_autocorrelation(led[2], [8000], 50)[1] ≈ f.V_T^2 rtol = 0.4
    @test abs(velocity_autocorrelation(flat[2], [8000], 50)[1]) < 0.2 * v^2
    # negative control: a polarization that ignores the motion has no drift along it
    shuffled = [reverse(P) for P in flat[1]]
    @test abs(velocity_components(shuffled, flat[2], 1).parallel) < 0.3v
end
