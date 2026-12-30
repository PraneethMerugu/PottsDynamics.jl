# `DalCastelChemotaxis` (Dal-Castel et al. 2025, Physica A 666:130524): the model, its start
# and its mechanisms against oracles that read σ alone (shared/fortuna.jl).
# - build: the lattice rule (Fig 1c), the parameters, the keyword checks;
# - the start: the half ball, the nucleus and the one-layer ring of Fig 1a;
# - F-actin is the indicator of the lamellipodium's base layer; Eq 1 on extensions;
# - ⟨Q⟩ and σ_Q over the base, also across the periodic seam; φ and its 100-MCS mean;
# - the nucleation pass (Eq 2) equals a counter-addressed draw oracle at μ = 0, 1 and 10⁶,
#   for both readings of the switch, which closes it;
# - the end of a run when the lamellipodium is lost;
# - `remake` and `setp` of μ, a short run, and no allocation in a warm step.
# The response to the gradient is in dalcastel_response_tests.jl.

@testsetup module DalCastelSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
include(joinpath(@__DIR__, "shared", "fortuna.jl"))
include(joinpath(@__DIR__, "shared", "own_allocs.jl"))
using PottsDynamics: @parameters, @constraint
using PottsModels.Analysis: unwrap_track, velocity_components, heading_histogram
# The copy-blocked twin: only the updates and the nucleation pass change the state.
@potts_model DalCastelBlocked begin
    @structural_parameters begin
        lattice = (59, 59, 21)
        gate = :per_site
    end
    @extend base = PottsModels.DalCastelChemotaxis(; lattice, gate)
    @parameters mobile = 0.0
    @constraint mobile > 0.5
end
const DC_SYSTEMS = Dict{Any, Any}()
dc_sys(φ_l = 0.05; kw...) = get!(DC_SYSTEMS, (:model, φ_l, values(kw))) do
    DalCastelChemotaxis(; name = :dc, lattice = dalcastel_dims(10, φ_l), kw...)
end
dc_twin(; kw...) = get!(DC_SYSTEMS, (:twin, values(kw))) do
    DalCastelBlocked(; name = :twin, kw...)
end
function dc_problem(
        sys = dc_sys(); φ_l = 0.05, p = (), tspan = (0, 1), seed = 1, op = nothing, kw...
    )
    start = something(op, dalcastel_state(10, φ_l, sys))
    return PottsProblem(sys, [start; :φ_l => φ_l; collect(p)], tspan; seed, kw...)
end
base_sites(σ, ids) = [I for I in CartesianIndices(σ) if I[3] == 2 && σ[I] in ids]
# ⟨Q⟩ and σ_Q over the base by hand, Q = x from the cytoplasm centroid (minimum image)
function oracle_Q(σ)
    L = size(σ, 1)
    c = oracle_centroid(σ, (1,))[1]
    q(I) = minimum_image_distance(I[1] - c, L)
    qs = [q(I) for I in base_sites(σ, (1, 3))]
    m = sum(qs) / length(qs)
    return m, sqrt(sum(abs2, qs .- m) / length(qs)), q
end
share_of(u) = volumes(u)[3] / sum(volumes(u)[1:3])
nucleation_draw(seed, t, s) = CorePotts.uniform(
    Float64, CorePotts.draw(
        CorePotts.RNGKey(seed), t, s, CorePotts.stream_id("Potts.convert.nucleation")
    )[1]
)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "DalCastelChemotaxis builds; lattice, parameters and contacts" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    @test dalcastel_dims(10, 0.05) == (59, 59, 21)
    @test dalcastel_dims(10, 0.1) == (67, 67, 21)              # the axes of Fig 1c
    @test dalcastel_dims(10, 0.2) == (80, 80, 21)
    @test dalcastel_dims(15, 0.1)[3] == 31
    @test mtkcompile(dc_sys()) isa CompiledPottsSystem
    @test_throws ArgumentError DalCastelChemotaxis(; name = :d, drive = :retraction_only)
    @test_throws ArgumentError DalCastelChemotaxis(; name = :d, gate = :sometimes)
    p = dc_problem().p
    @test (p.R, p.φ_n, p.φ_l, p.T, p.λ, p.λ_F, p.μ, p.ρ) ==
        (10.0, 0.15, 0.05, 100.0, 10.0, 150.0, 0.0, 0.5)
    # the contact energies are those of the base model, but cytoplasm–lamellipodium: 10
    fsys = model_sys((80, 80, 21))
    f = fortuna_problem(fsys, fortuna_state(10, fsys), 10, 0.05)
    J, Jf = Matrix(p.J), Matrix(f.p.J)
    @test J[4, 5] == J[5, 4] == 10 && Jf[4, 5] == Jf[5, 4] == 20
    J[4, 5] = J[5, 4] = 20
    @test J == Jf
    @test dc_problem().lattice.periodic == (true, true, false)
    @test length(dc_problem().contact) == 32
end

@testitem "DalCastelChemotaxis: the start is a half ball with a ring" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    for φ_l in (0.05, 0.1, 0.2)
        V = ball_volume(10)
        sys = dc_sys(φ_l)
        op = dalcastel_state(10, φ_l, sys)
        σ = entry(op, ownership)
        @test entry(op, kind) == [:cytoplasm, :nucleus, :lamellipodium, :substrate, :lid]
        @test entry(op, cluster) == [1, 1, 1, 4, 5]
        n = [count(==(c), σ) for c in 1:5]
        # the volumes near their targets (the half ball has a full layer at its base)
        @test n[1] + n[2] ≈ (1 - φ_l) * V rtol = 0.08
        @test n[2] ≈ 0.15 * V rtol = 0.05
        @test n[3] ≈ φ_l * V rtol = 0.1
        @test n[4] == n[5] == size(σ, 1)^2
        @test all(==(4), view(σ, :, :, 1)) && all(==(5), view(σ, :, :, size(σ, 3)))
        # one layer of lamellipodium, on the substrate, around the cytoplasm
        lam = findall(==(3), σ)
        @test all(I -> I[3] == 2, lam)
        m = size(σ, 1) / 2 + 1
        r(I) = hypot(I[1] - m, I[2] - m)
        @test minimum(r, lam) >= maximum(r, base_sites(σ, (1, 2)))
        # the widest layer of the half ball is its base, and the cell fits in the lattice
        @test maximum(r, lam) < size(σ, 1) / 2 - 2
        @test maximum(I[3] for I in findall(in((1, 2)), σ)) < size(σ, 3) - 1
        # concentric: no polarization at the start
        @test all(abs.(oracle_polarization(σ, 1, 2)) .< 1.0e-9)
        prob = dc_problem(sys; φ_l)
        @test abs(observe(prob, :Πx)[1]) < 1.0e-9 && abs(observe(prob, :Πy)[1]) < 1.0e-9
        @test observe(prob, :lam_cyto)[1] == oracle_lam_cyto(σ, 3, 1) > 0
        @test prob.u0.cell.V_target[3] ≈ φ_l * V rtol = 1.0e-12
    end
end

@testitem "DalCastelChemotaxis: the F-actin field and the protrusion of Eq 1" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    # ρ = 0: no nucleation after the update, so F is the indicator of the saved state
    prob = dc_problem(; p = (:ρ => 0.0, :λ_F => 125.0), tspan = (0, 20))
    u = solve(prob, SequentialCPM(); save_everystep = false).u[end]
    σ, F = Array(ownership(u)), observe(prob, :F, u)
    @test F == [σ[I] == 3 && I[3] == 2 for I in CartesianIndices(σ)]
    @test count(==(3), σ) > sum(F) > 100              # some lamellipodium is above the base
    props = boundary_proposals(prob, u)
    lam(c) = c == 3
    extension(p) = lam(p.new) && p.old == 0
    gain(p) = 125.0 * (F[p.target] - F[p.source])
    retraction(p) = lam(p.old) && p.new == 0
    both(p) = extension(p) || retraction(p)
    @test maximum(p -> abs(drive(prob, u, p) - both(p) * gain(p)), props) < 1.0e-6
    # an extension out of the base is favored by λ_F; one from above the base is not
    out = filter(p -> extension(p) && F[p.source] == 1, props)
    above = filter(p -> extension(p) && F[p.source] == 0, props)
    @test !isempty(out) && all(p -> drive(prob, u, p) ≈ -125, out)
    @test !isempty(above) && all(p -> abs(drive(prob, u, p)) < 1.0e-6, above)
    # a retraction of the base is opposed by λ_F; the variant leaves it free
    ret = filter(p -> retraction(p) && F[p.target] == 1, props)
    @test !isempty(ret) && all(p -> drive(prob, u, p) ≈ 125, ret)
    ext = dc_problem(dc_sys(; drive = :extension_only); p = (:λ_F => 125.0,))
    @test all(p -> drive(ext, u, p) ≈ -125, out)
    @test all(p -> abs(drive(ext, u, p)) < 1.0e-6, ret)
end

@testitem "DalCastelChemotaxis: the sensed gradient and the memory of 100 MCS" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    # Q over the base against σ. With ρ = 0 the updates see the saved state
    prob = dc_problem(; p = (:ρ => 0.0,), tspan = (0, 130))
    sol = solve(prob, SequentialCPM(); saveat = 1)
    for k in (2, 30, 131)
        u = sol.u[k]
        m, s, _ = oracle_Q(Array(ownership(u)))
        @test u.cell.Q_mean[1] ≈ m atol = 1.0e-8
        @test u.cell.Q_sd[1] ≈ s rtol = 1.0e-8
        @test u.cell.φ[1] ≈ share_of(u) rtol = 1.0e-12
    end
    # the mean: φ_l for the first 100 MCS, then the mean of the last 100, this MCS included
    φ = [u.cell.φ[1] for u in sol.u[2:end]]           # φ[t] after MCS t
    @test all(u -> u.cell.φ_mean[1] == 0.05, sol.u[1:101])
    @test all(t -> sol.u[t + 1].cell.φ_mean[1] ≈ mean(φ[(t - 99):t]), 101:130)
    @test !isapprox(sol.u[131].cell.φ_mean[1], mean(φ[30:129]); rtol = 1.0e-9)   # control
    # across the seam: the same cell, moved, senses the same gradient
    op = dalcastel_state(10, 0.05, dc_sys())
    σ = Array(ownership(sol.u[131]))
    twin = dc_twin()
    stats = map((0, 17, 29, 40, 55)) do k
        moved = [ownership => circshift(σ, (k, 2k, 0)); op[2:3]]
        u = solve(dc_problem(twin; op = moved, p = (:ρ => 0.0,)), SequentialCPM()).u[end]
        (u.cell.Q_mean[1], u.cell.Q_sd[1])
    end
    @test all(s -> all(isapprox.(s, stats[1]; atol = 1.0e-7)), stats)
end

@testitem "DalCastelChemotaxis: the nucleation pass equals the draw oracle" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    twin = dc_twin()
    u0 = dc_problem(twin).u0
    σ = Array(ownership(u0))
    m, s, q = oracle_Q(σ)
    cyto, lin = base_sites(σ, (1,)), LinearIndices(σ)
    # the switch is on at the start: 16 sites are missing from φ_l V_cell
    @test share_of(u0) < 0.05
    deficit = ceil(0.05 * sum(volumes(u0)[1:3]) - volumes(u0)[3])
    @test deficit == 16
    converted(sys, μ, seed) = begin
        p = dc_problem(sys; p = (:μ => μ,), seed)
        u = solve(p, SequentialCPM(); save_everystep = false).u[end]
        @test volumes(u)[3] - 204 == count(Array(ownership(u)) .!= σ)
        findall(Array(ownership(u)) .!= σ)
    end
    for μ in (0.0, 1.0, 1.0e6)
        P(I) = 0.5 * (tanh(μ * (q(I) - m) / s) + 1)
        share = deficit / sum(P, cyto)
        for seed in 1:2
            draws = [(I, nucleation_draw(seed, 0, lin[I])) for I in cyto]
            # the default: P times the missing sites over ΣP
            @test Set(converted(twin, μ, seed)) ==
                Set(I for (I, d) in draws if d < share * P(I))
            # Eq 2 read once per MCS: P itself, about half of the base
            got = converted(dc_twin(; gate = :per_mcs), μ, seed)
            @test Set(got) == Set(I for (I, d) in draws if d < P(I))
            @test 0.4 < length(got) / length(cyto) < 0.6
            # at μ = 10⁶ all of the sites above ⟨Q⟩, and no other (Fig 2)
            μ == 1.0e6 && @test Set(got) == Set(filter(I -> q(I) > m, cyto))
        end
    end
    # over seeds, the default converts the missing sites on average, at μ = 0 all over the
    # base and at μ = 10⁶ only above ⟨Q⟩
    base = dc_problem(twin; p = (:μ => 1.0e6,))
    moved(p) = findall(Array(ownership(solve(p, SequentialCPM()).u[end])) .!= σ)
    led = [moved(remake(base; seed)) for seed in 1:60]
    free = [moved(remake(base; seed, p = [:μ => 0.0])) for seed in 1:60]
    se = sqrt(deficit / 60)
    @test mean(length, led) ≈ deficit atol = 4se
    @test mean(length, free) ≈ deficit atol = 4se
    @test all(I -> q(I) > m, reduce(vcat, led))
    @test 0.4 < mean(I -> q(I) > m, reduce(vcat, free)) < 0.6
end

@testitem "DalCastelChemotaxis: the switch closes the nucleation" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    # in the blocked twin only the pass moves sites. With `gate = :per_mcs` the first pass
    # puts φ above the mean, and no site converts after it
    sol = solve(
        dc_problem(dc_twin(; gate = :per_mcs); tspan = (0, 5)), SequentialCPM(); saveat = 1
    )
    σs = [Array(ownership(u)) for u in sol.u]
    @test σs[2] != σs[1] && all(==(σs[2]), σs[3:6])
    @test share_of(sol.u[2]) > 0.05 && sol.u[6].model.lam_births[1] == 0
    # with the default the share stays within the draw's noise of the mean, and a pass
    # converts only while it is below
    sol = solve(dc_problem(dc_twin(); tspan = (0, 5)), SequentialCPM(); saveat = 1)
    for k in 1:5
        grew = volumes(sol.u[k + 1])[3] - volumes(sol.u[k])[3]
        @test grew >= 0 && (grew == 0 || share_of(sol.u[k]) < 0.05)
    end
    @test 0.045 < share_of(sol.u[6]) < 0.056
    # ρ scales the probability; ρ = 0 converts nothing
    none = solve(dc_problem(dc_twin(); p = (:ρ => 0.0,)), SequentialCPM()).u[end]
    @test Array(ownership(none)) == σs[1]
end

@testitem "DalCastelChemotaxis: a run ends when the lamellipodium is lost" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    # φ_l = 0: the target is 0, the ring shrinks away and nothing nucleates
    sys = dc_sys()
    op = dalcastel_state(10, 0.05, sys)
    prob = PottsProblem(sys, [op; :φ_l => 0.0; :λ_F => 0.0], (0, 500); seed = 1)
    for alg in (SequentialCPM(), CheckerboardCPM())
        sol = solve(prob, alg; save_everystep = false)
        @test Symbol(sol.retcode) === :Terminated && 0 < sol.t[end] < 500
        @test volumes(sol.u[end])[3] == 0
    end
    # no lamellipodium at the start: the pass makes one, which also ends the run
    σ = copy(entry(op, ownership))
    σ[σ .== 3] .= 0
    σ[σ .> 3] .-= 1
    bare = [
        ownership => σ, kind => [:cytoplasm, :nucleus, :substrate, :lid],
        cluster => [1, 1, 3, 4],
    ]
    prob = dc_problem(; op = bare, tspan = (0, 50))
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    @test Symbol(sol.retcode) === :Terminated && sol.t[end] == 1
    @test sol.u[end].model.lam_births[1] == 1
    # control: the default run goes to its end
    sol = solve(dc_problem(; tspan = (0, 50)), SequentialCPM(); save_everystep = false)
    @test Symbol(sol.retcode) === :Success && sol.t[end] == 50
end

@testitem "DalCastelChemotaxis: a short run, remake, setp and allocations" setup = [
    DalCastelSetup,
] tags = [:pottsmodels, :core] begin
    prob = dc_problem(; p = (:μ => 1.0e6, :λ_F => 125.0), tspan = (0, 300))
    sol = solve(prob, SequentialCPM(); saveat = 50)
    @test Symbol(sol.retcode) === :Success && sol.t[end] == 300
    u = sol.u[end]
    σ, v = Array(ownership(u)), volumes(u)
    @test v == [count(==(c), σ) for c in eachindex(v)] && v[4] == v[5] == 59^2
    @test all(c -> abs(v[c] / u.cell.V_target[c] - 1) < 0.03, 1:2)
    @test 0.9 < v[3] / u.cell.V_target[3] < 1.1
    @test all(
        isapprox.(
            (observe(prob, :Πx, u)[1], observe(prob, :Πy, u)[1]),
            oracle_polarization(σ, 1, 2); atol = 1.0e-9
        )
    )
    # up to the rounding of two total energies, each a sum of about 10⁵ contact terms
    @test selfcheck(prob; n = 100) < 1.0e-7
    # the same seed gives the same run; another seed or μ another
    last_σ(p) = Array(ownership(solve(p, SequentialCPM(); save_everystep = false).u[end]))
    @test last_σ(prob) == σ
    @test last_σ(remake(prob; seed = 2)) != σ
    iso = remake(prob; p = [:μ => 0.0])
    @test iso.p.μ == 0 && prob.p.μ == 1.0e6 && last_σ(iso) != σ
    # setting μ before the run is the same as the remake
    integ = init(prob, SequentialCPM(); save_everystep = false)
    integ.ps[:μ] = 0.0
    @test Array(ownership(solve!(integ).u[end])) == last_σ(iso)
    # a warm step allocates nothing in our code (past MCS 100, so the window is full)
    warm = init(prob, SequentialCPM(); save_start = false, save_everystep = false)
    foreach(_ -> step!(warm), 1:105)
    @test minimum(_ -> own_allocated(() -> step!(warm)), 1:3) == 0
end
