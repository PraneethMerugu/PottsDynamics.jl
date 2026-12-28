# The rounding of population folds in Float32 (`_ds_add`, src/lower.jl). A plain Float32 sum
# over the sites of a 3D lattice is biased when the values are nearly equal: the mean of a
# constant 0.1 was 1.7 % low at 128³ and 15 % high at 256³, and the energies that read it
# changed with it. The folds are double-single, without Float64.

@testsetup module PopulationSumsSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, _ds_add, _ds_sum
@potts_model MeanFieldVolume begin
    @structural_parameters dims = (8, 8, 8)
    @kinds medium cell
    @variables q(site) = 0.1
    @lattice Lattice(dims; neighborhood = VonNeumann(1))
    @energy cells(cell) => 100.0 * volume * mean(q[s] for s in sites)
    @observed begin
        total_q ~ sum(q[s] for s in sites)
        mean_q ~ mean(q[s] for s in sites)
        volumes ~ sum(volume for c in cells)
    end
    @sweep Metropolis(; temperature = 8.0)
end
function mean_field(L, T; q = fill(T(0.1), L, L, L))
    σ = zeros(Int32, L, L, L)
    σ[2:5, 1:4, 1:4] .= 1
    sys = MeanFieldVolume(; name = :m, dims = (L, L, L))
    return PottsProblem(sys, [ownership => σ, kind => [:cell], :q => q], (0, 1); T)
end
"""ΔH of the copy that removes one site of cell 1, read from state `u`."""
function removal(prob, u)
    lat = prob.lattice
    x, y = (5, 2, 2), (6, 2, 2)
    prop = CorePotts.Proposal(
        CorePotts.linear_index(lat, x), CorePotts.linear_index(lat, y), x, 1, Int32(1),
        Int32(0)
    )
    ctx = (; lattice = lat, contact = prob.contact, prob.relations...)
    return prob.f.delta_H(u, prob.p, prop, ctx)
end
"""The double-single sum of `xs`, as the generated fold takes it."""
function ds_fold(T, xs)
    hi = lo = plain = zero(T)
    for x in xs
        hi, lo = _ds_add(hi, lo, x)
        plain += x
    end
    return _ds_sum(hi, plain)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Float32 population folds: ΔH and observed values at 128³" setup = [
    PopulationSumsSetup,
] tags = [:potts, :symbolic] begin
    L = 128
    prob = mean_field(L, Float32)
    u = init(prob, SequentialCPM(); save_start = false).u
    q = prob.u0.site.q
    # the plain sum gave -9.829177
    @test removal(prob, u) === -10.0f0
    # control: the plain Float32 sum of these values is off by more than 1 %
    @test abs(foldl(+, vec(q)) / Float32(L^3) - 0.1f0) > 1.0f-3
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    @test sol[:total_q][1] === Float32(sum(Float64, q))
    @test sol[:mean_q][1] === 0.1f0
end

@testitem "population folds in Float64 stay plain sums" setup = [
    PopulationSumsSetup,
] tags = [:potts, :symbolic] begin
    sys = MeanFieldVolume(; name = :m)
    code(T) = string(generated_code(sys; T).phases)
    @test occursin("_ds_add", code(Float32))
    @test !occursin("_ds_", code(Float64))
    @test !occursin("Float64", code(Float32))
end

@testitem "the double-single sum" setup = [PopulationSumsSetup] tags = [
    :potts, :symbolic,
] begin
    using StableRNGs: StableRNG
    using ForwardDiff: Dual, value
    # the sites of a 256³ lattice: the plain sum is 15 % high
    n = 2^24
    @test ds_fold(Float32, (0.1f0 for _ in 1:n)) === Float32(n * Float64(0.1f0))
    @test foldl(+, (0.1f0 for _ in 1:n)) / n > 0.11f0
    rng = StableRNG(1)
    xs = rand(rng, Float32, 10^6)
    @test ds_fold(Float32, xs) === Float32(sum(Float64, xs))
    ys = randn(rng, Float32, 10^6)                          # with cancellation
    @test ds_fold(Float32, ys) ≈ sum(Float64, ys) rtol = 1.0e-6
    # integers, and values that a plain sum propagates
    @test ds_fold(Float32, Int32[3, 4]) === 7.0f0
    @test ds_fold(Float32, [1.0f0, Inf32, 2.0f0]) === Inf32
    @test ds_fold(Float32, [1.0f0, -Inf32, 2.0f0]) === -Inf32
    @test isnan(ds_fold(Float32, [Inf32, -Inf32]))
    @test isnan(ds_fold(Float32, [1.0f0, NaN32, 2.0f0]))
    @test ds_fold(Float32, Float32[]) === 0.0f0
    # a Dual value takes the plain sum
    d = ds_fold(Float32, [Dual(1.0f0, 2.0f0), Dual(3.0f0, 1.0f0)])
    @test value(d) === 4.0f0 && d.partials[1] === 3.0f0
end

@testitem "Float32 population folds on the device" setup = [
    GpuSetup, PopulationSumsSetup,
] tags = [:potts, :gpu, :device] begin
    # the snapshot of the device run, at a size where the plain sum is 1.7 % low; the
    # suite's device IR scan checks that the kernel holds no `double`
    prob = mean_field(128, Float32)
    integ = init(
        prob, CheckerboardCPM(); backend = PottsDevices.device_backend(),
        save_start = false, save_everystep = false
    )
    snaps = [k for k in keys(integ.u.model) if startswith(string(k), "__snap")]
    @test length(snaps) == 1
    @test only(Array(getfield(integ.u.model, only(snaps)))) === 0.1f0
end
