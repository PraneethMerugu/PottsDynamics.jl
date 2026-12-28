# `PersistentMotion` (#216): a base model that other models extend. The polarity is checked
# against an oracle that reads σ alone, and the motion against the same model without the
# drive. The device run is test/gpu_persistent_motion_tests.jl.

@testsetup module PersistentMotionSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
include(joinpath(@__DIR__, "shared", "persistent_walkers.jl"))

@potts_model DividingWalker begin
    @structural_parameters reset = true
    @kinds medium cell
    @extend centroid_known, polarity = persistence = PersistentMotion()
    @lattice Lattice((40, 40); boundary = Periodic(), neighborhood = Moore(1))
    @energy cells(cell) => (volume - 40.0)^2
    if reset
        @divide cells(cell) when = mcs == 5, centroid_known => 0.0
    else
        @divide cells(cell) when = mcs == 5
    end
    @sweep Metropolis(; temperature = 10.0)
end

# The sibling (siblings_tests.jl): persistent motion written by hand from public primitives,
# with the raw law `-μ p ⋅ displacement` of AUTHORING §12.2 in place of `DirectedMotion`
@potts_model RawPersistence begin
    @kinds medium cell
    @parameters begin
        μ = 0.0
        m = 0.8
    end
    @variables begin
        p(cell)[1:2] = [0.0, 0.0]
        x(cell)[1:2] = [0.0, 0.0]
    end
    @lattice Lattice((40, 40); boundary = Periodic(), neighborhood = Moore(1))
    @energy cells(cell) => (volume - 40.0)^2
    @drive copy => -μ * (dot(p[new], displacement(new)) + dot(p[old], displacement(old)))
    @after_mcs begin
        p ~ [
            ifelse(
                mcs == 0, 0.0,
                m * Pre(p[k]) + (1 - m) * minimum_image(centroid(k) - Pre(x[k]), k)
            ) for k in 1:2
        ]
        x ~ [centroid(1), centroid(2)]
    end
    @sweep Metropolis(; temperature = 10.0)
end

# the distance between the first and last centroids of cell 1, summed over the MCS (the
# cell can go round the lattice)
function net_displacement(sol; L = 40)
    xs = [centroid_of(u.ownership, 1, L) for u in sol.u]
    return hypot(
        reduce(
            (a, b) -> a .+ b, [
                wrap.(xs[i + 1] .- xs[i], L)
                    for i in 1:(length(xs) - 1)
            ]
        )...
    )
end
mean_displacement(prob, seeds = 1:12) = mean(
    net_displacement(solve(remake(prob; seed), SequentialCPM(); saveat = 1)) for seed in seeds
)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "PersistentMotion: the polarity is the running mean of the centroid's change" setup = [
    PersistentMotionSetup,
] tags = [:pottsmodels, :core] begin
    for (T, tol) in ((Float64, 1.0e-10), (Float32, 1.0e-4)),
            alg in (SequentialCPM(), CheckerboardCPM())

        sol = solve(walkers(; T, seed = 2), alg; saveat = 1)
        err, crossed = polarity_error(sol, 0.8)
        @test err < tol
        @test crossed                                   # the minimum image was needed
        # control: another memory is another polarity
        @test polarity_error(sol, 0.5)[1] > 100tol
    end
    # a run that starts at a later MCS has no centroid before it either
    sol = solve(walkers((100, 110); seed = 2), SequentialCPM(); saveat = 1)
    @test polarity_error(sol, 0.8)[1] < 1.0e-10
    @test all(iszero, sol.u[2].cell.polarity_1)
end

@testitem "PersistentMotion: @extend, symbolic indexing, setp and remake" setup = [
    PersistentMotionSetup,
] tags = [:pottsmodels, :core] begin
    using PottsDynamics: getp, setp
    prob = walkers(; seed = 1)
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); saveat = 10)
    speed = sol[:speed][end]
    u = sol.u[end]
    @test speed[1:3] ≈ hypot.(u.cell.polarity_1[1:3], u.cell.polarity_2[1:3])
    @test all(>(0), speed[1:3])
    # the parameters are the extension's own
    @test getp(prob, :persistence_strength)(prob) == 40.0
    off = remake(prob; p = [:persistence_strength => 0.0])
    @test getp(off, :persistence_strength)(off) == 0.0
    @test getp(prob, :persistence_strength)(prob) == 40.0
    integ = init(prob, SequentialCPM())
    setp(integ, :persistence_memory)(integ, 0.5)
    @test getp(integ, :persistence_memory)(integ) == 0.5
    solve!(integ)
    # the strength reaches ΔH: a copy that moves cell 1 along +x with polarity +x
    σ = prob.u0.ownership
    lat = prob.lattice
    x = (7, 3)
    prop = CorePotts.Proposal(
        CorePotts.linear_index(lat, x), CorePotts.linear_index(lat, (6, 3)), x, 1,
        σ[7, 3], σ[6, 3]
    )
    ctx = (; lattice = lat, contact = prob.contact, prob.relations...)
    st = deepcopy(prob.u0)
    st.cell.polarity_1[1] = 0.3
    ΔH(q) = q.f.delta_H(st, q.p, prop, ctx)
    @test ΔH(prob) - ΔH(off) ≈ -40.0                    # both vectors are normalized
    # 3D: the placeholder lattice sets the number of components
    @test mtkcompile(PersistentMotion(; name = :p3, lattice = (8, 8, 8))) isa
        PottsDynamics.CompiledPottsSystem
end

@testitem "PersistentMotion: a division with `centroid_known => 0.0`" setup = [
    PersistentMotionSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 40, 40)
    σ[17:22, 17:22] .= 1
    function jump(reset)
        sys = DividingWalker(; name = :d, reset)
        prob = PottsProblem(sys, [ownership => σ, kind => [:cell]], (0, 8); seed = 1)
        sol = solve(prob, SequentialCPM(); saveat = 1)
        @test sol.stats.lifecycle.divisions == 1
        # the first state with two cells, and the one after
        i = findfirst(u -> count(>(0), u.cell.volume) == 2, sol.u)
        a, b = sol.u[i].cell, sol.u[i + 1].cell
        pol(u, c) = (u.polarity_1[c], u.polarity_2[c])
        @test pol(a, 1) == pol(a, 2)                    # both keep the parent's polarity
        return maximum(c -> hypot((pol(b, c) .- pol(a, c))...), 1:2)
    end
    @test jump(true) == 0.0
    # control: without the reset, the split enters the polarity
    @test jump(false) > 0.1
end

@testitem "PersistentMotion: cells go farther than without the drive" setup = [
    PersistentMotionSetup,
] tags = [:pottsmodels, :core] begin
    prob = walkers((0, 300); n = 1)
    on = mean_displacement(prob)
    off = mean_displacement(remake(prob; p = [:persistence_strength => 0.0]))
    @info "PersistentMotion: mean net displacement over 300 MCS, 12 seeds" on off
    @test on > 1.8off
end

@testitem "sibling of PersistentMotion: the raw displacement law" setup = [
    PersistentMotionSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 40, 40)
    σ[17:22, 17:22] .= 1
    sys = RawPersistence(; name = :raw)
    prob = PottsProblem(sys, [ownership => σ, kind => [:cell], :μ => 2000.0], (0, 300))
    @test selfcheck(remake(prob; seed = 1)) < 1.0e-9
    on = mean_displacement(prob)
    off = mean_displacement(remake(prob; p = [:μ => 0.0]))
    @info "raw persistence: mean net displacement over 300 MCS, 12 seeds" on off
    @test on > 1.8off
end
