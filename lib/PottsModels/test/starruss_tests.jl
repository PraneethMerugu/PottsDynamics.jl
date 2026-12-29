# `StarrussMyxobacteria` (Starruß et al. 2007, J. Stat. Phys. 128:269): the model, its
# starts and its mechanisms against oracles that read σ alone, and the rod analysis.
# - Table I, the lattice, the refusals, the starts;
# - the energy of Eq 5 term by term and the ΔH of every copy against a hand computation,
#   with controls that change one rule of the oracle;
# - the propulsion of Eqs 9 and 10 against a hand computation, unit and raw chord;
# - short runs on SequentialCPM and CheckerboardCPM: conserved segments, links and volumes,
#   and the controls ω = 0 (no directed motion) and ξ = 0 (no straightening);
# - the observables on hand-made rods;
# - a short run on the device.

@testsetup module StarrussSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
using PottsModels.Analysis
using LinearAlgebra: dot

entry(op, key) = op[findfirst(q -> isequal(q.first, key), op)].second
model(lattice; kw...) = StarrussMyxobacteria(; name = :rods, lattice, kw...)
rods_of(op) = rod_segments(entry(op, cluster), entry(op, :ν))
points(prob, u, rods) = rod_centroids(Array(ownership(u)), prob.lattice, rods)

# --- the oracle: hexagonal geometry in the plane, from σ alone ----------------------------
plane(v) = [v[1] + v[2] / 2, v[2] * sqrt(3) / 2]
# the nearest of the nine images of a difference, in the plane
function arm(δ, L)
    images = [plane((δ[1] + i * L[1], δ[2] + j * L[2])) for i in -1:1, j in -1:1]
    return images[argmin([hypot(v...) for v in images])]
end
# centroid of cell c in lattice coordinates, sites unwrapped about its first site
function site_mean(σ, c)
    L = size(σ)
    I = Tuple.(findall(==(c), σ))
    unwrap(x, d) = I[1][d] + mod(x - I[1][d] + L[d] ÷ 2, L[d]) - L[d] ÷ 2
    return ntuple(d -> mean(unwrap(x[d], d) for x in I), 2)
end
const SHELL1 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
const SHELL2 = [(1, 1), (-1, -1), (2, -1), (-2, 1), (1, -2), (-1, 2)]
const TABLE = (;
    A = 12.0, D = sqrt(12.0), λ = 0.7, ζ = 35.0, ξ = 300.0, J_CM = 1.0, J_CC = 3.0,
    J_SS = 0.3,
)
# the four terms of Eq 5; `rods` gives the segments, head first. `inner` is the energy of
# two segments of one rod that are not adjacent (J_CC as Eq 6 is printed)
function oracle_terms(σ, rods; q = TABLE, inner = q.J_CC)
    L = size(σ)
    place = Dict(
        c => (r, i) for (r, cells) in enumerate(rods) for (i, c) in enumerate(cells)
    )
    H_J = 0.0
    for x in CartesianIndices(σ), o in [SHELL1; SHELL2]
        a, b = σ[x], σ[mod1(x[1] + o[1], L[1]), mod1(x[2] + o[2], L[2])]
        a == b && continue
        J = if a == 0 || b == 0
            q.J_CM
        else
            (r, i), (s, j) = place[a], place[b]
            r != s ? q.J_CC : abs(i - j) == 1 ? q.J_SS : inner
        end
        H_J += J / 2                                # ordered pairs, half each
    end
    H_A = sum(q.λ * (count(==(c), σ) - q.A)^2 for cells in rods for c in cells)
    H_L = H_B = 0.0
    for cells in rods
        S = [site_mean(σ, c) for c in cells]
        for i in 1:(length(S) - 1)
            H_L += q.ζ * (hypot(arm(S[i] .- S[i + 1], L)...) - q.D)^2
        end
        for i in 2:(length(S) - 1)
            u, v = arm(S[i - 1] .- S[i], L), arm(S[i + 1] .- S[i], L)
            φ = acos(clamp(dot(u, v) / (hypot(u...) * hypot(v...)), -1, 1))
            H_B += q.ξ * (2 * sin(φ) / hypot((u - v)...))^2         # Eqs 2 and 3
        end
    end
    return (; contact = H_J, area = H_A, length = H_L, bending = H_B)
end
oracle_energy(args...; kw...) = sum(oracle_terms(args...; kw...))
# Eq 9 by hand
function oracle_θ(σ, rods, c; unit = true)
    for cells in rods
        i = findfirst(==(c), cells)
        i === nothing && continue
        j = clamp(i, 2, length(cells) - 1)
        v = arm(site_mean(σ, cells[j - 1]) .- site_mean(σ, cells[j + 1]), size(σ))
        return unit ? v / hypot(v...) : v
    end
    return [0.0, 0.0]
end
# Eq 10 by hand for a copy
function oracle_drive(σ, rods, prop, d; ω = 0.5, unit = true)
    e = plane(d)
    return -ω * (
        dot(e, oracle_θ(σ, rods, prop.old; unit)) +
            dot(e, oracle_θ(σ, rods, prop.new; unit))
    )
end

# every `step`-th copy between nearest neighbors with different owners, with its offset
function copies(prob, u; step = 1)
    lat, σ = prob.lattice, Array(ownership(u))
    out = Tuple{CorePotts.Proposal{2}, NTuple{2, Int}}[]
    for t in eachindex(σ), o in SHELL1
        x = CorePotts.coordinates(lat, t)
        y = ntuple(d -> mod1(x[d] + o[d], size(σ, d)), 2)
        s = CorePotts.linear_index(lat, y)
        σ[t] == σ[s] && continue
        push!(out, (CorePotts.Proposal(t, s, x, 1, σ[t], σ[s]), .-o))
    end
    return out[1:step:end]
end
function context(prob)
    spacing = prob.spacing === nothing ? (;) : (; spacing = prob.spacing)
    return (; prob.lattice, prob.contact, prob.relations..., spacing...)
end
# the work of the drive: ΔH with the drive minus the energy change
drive(prob, u, prop) = prob.f.delta_H(u, prob.p, prop, context(prob)) -
    energy_change(prob, u, prop)

# nine rods of 5 segments on 28 % of a small torus, so that rods touch and cross its edges
function crowded(; kw...)
    sys = model((44, 44); kw...)
    op = starruss_state(sys; rods = 9, segments = 5, seed = 4)
    prob = PottsProblem(sys, op, (0, 40); seed = 3)
    return prob, solve(prob, SequentialCPM(); saveat = 20).u, rods_of(op)
end
const CROWDED = Ref{Any}(nothing)
crowded_run() = CROWDED[] === nothing ? (CROWDED[] = crowded()) : CROWDED[]
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "StarrussMyxobacteria: Table I, the lattice and the refusals" setup = [
    StarrussSetup,
] tags = [:pottsmodels, :core] begin
    sys = model((60, 60))
    prob = PottsProblem(sys, starruss_rod_state(sys), (0, 1))
    p = prob.p
    @test (p.A, p.λ, p.ζ, p.ξ) == (12.0, 0.7, 35.0, 300.0)
    @test (p.ω, p.kT, p.J_SS) == (0.5, 0.8, 0.3)
    @test p.D₀ ≈ sqrt(12)
    @test Matrix(p.J) == [0 1; 1 3]
    @test prob.lattice.periodic == (true, true)
    @test prob.lattice.geometry isa Hexagonal
    # 12 sites, not the 18 of Hex(2)
    @test Set(prob.contact.offsets) == Set([SHELL1; SHELL2])
    @test_throws ArgumentError StarrussMyxobacteria(; name = :r, chord = :norm)
    # 100 rods: 14,400 sites of rods of 12 segments at the density of Fig 6
    @test starruss_dims(12, 0.1) == (379, 379)
    @test starruss_dims(8, 0.3; rods = 50) == (126, 126)
    @test_throws ArgumentError starruss_dims(8, 0.0)
    @test_throws ArgumentError starruss_state(sys; segments = 2, seed = 1)
    @test_throws ArgumentError starruss_rod_state(sys; segments = 2)
    @test_throws ArgumentError starruss_rod_state(sys; shape = :round)
end

@testitem "StarrussMyxobacteria: the starts" setup = [StarrussSetup] tags = [
    :pottsmodels, :core,
] begin
    for (s, ρ) in ((3, 0.1), (8, 0.3), (20, 0.2))
        sys = model(starruss_dims(s, ρ))
        op = starruss_state(sys; segments = s, seed = 2)
        σ = entry(op, ownership)
        lat = Lattice(size(σ); geometry = Hexagonal())
        @test maximum(σ) == 100s && length(entry(op, :chain)) == 100 * (s - 1)
        @test abs(count(>(0), σ) / length(σ) - ρ) < 0.01
        rods = rods_of(op)
        @test rods == [collect((r - 1) * s .+ (1:s)) for r in 1:100]
        X = rod_centroids(σ, lat, rods)
        shapes = [rod_shape(x, lat) for x in X]
        # straight, with consecutive centroids √12 apart
        @test all(q -> q.end_to_end > 0.98 * q.length, shapes)
        @test mean(q -> q.length / (s - 1), shapes) ≈ sqrt(12) rtol = 0.03
        # the heads point in random directions: the polar order of 100 is about 0.09 (the
        # excluded volume aligns the axes of long rods a little, not the heads)
        o = orientational_order([first(rod_directions(x, lat)) for x in X])
        @test o.polar < 0.3
        @test s > 3 || o.nematic < 0.3
        # the seed sets the start
        @test entry(starruss_state(sys; segments = s, seed = 2), ownership) == σ
        @test entry(starruss_state(sys; segments = s, seed = 3), ownership) != σ
    end
    sys = model((80, 80))
    lat = Lattice((80, 80); geometry = Hexagonal())
    for angle in (0.0, 1.0)
        op = starruss_rod_state(sys; segments = 6, angle)
        x = only(rod_centroids(entry(op, ownership), lat, rods_of(op)))
        @test all(
            v -> isapprox(v[1] * cos(angle) + v[2] * sin(angle), 1; atol = 0.02),
            rod_directions(x, lat)
        )
    end
    # the U: a right angle at two corners, so the two arms are antiparallel
    op = starruss_rod_state(sys; segments = 12, shape = :bent)
    x = only(rod_centroids(entry(op, ownership), lat, rods_of(op)))
    θ = rod_directions(x, lat)
    @test dot(θ[2], θ[11]) < -0.95 && rod_shape(x, lat).curvature² * 300 > 50
end

@testitem "StarrussMyxobacteria: the energy of Eq 5 and its change" setup = [
    StarrussSetup,
] tags = [:pottsmodels, :core] begin
    prob, us, rods = crowded_run()
    # both contact kinds between segments of one rod occur in the bent rod below, so the
    # control on Eq 6's "else" is not empty
    bent = begin
        sys = model((44, 44))
        op = starruss_rod_state(sys; segments = 4, shape = :bent, area = 12)
        PottsProblem(sys, op, (0, 1)), rods_of(op)
    end
    states = [[(prob, u, rods) for u in us]; (bent[1], bent[1].u0, bent[2])]
    for (p, u, r) in states
        σ = Array(ownership(u))
        @test total_energy(p, u) ≈ oracle_energy(σ, r) rtol = 1.0e-10
        t = oracle_terms(σ, r)
        @test all(>(0), values(t))
        # each term scales with its own strength
        for (k, term) in ((:λ, :area), (:ζ, :length), (:ξ, :bending))
            off = remake(p; p = [k => 0.0])
            @test total_energy(p, u) - total_energy(off, u) ≈ t[term] rtol = 1.0e-8
        end
    end
    p, u, r = last(states)
    σ = Array(ownership(u))
    @test !isapprox(total_energy(p, u), oracle_energy(σ, r; inner = 0.3); rtol = 1.0e-6)
    # ΔH of single copies against the difference of the oracle's energies
    worst, control, n = 0.0, 0.0, 0
    for (p, u, r) in states[(end - 1):end]
        σ = Array(ownership(u))
        H0 = oracle_energy(σ, r)
        B0 = oracle_terms(σ, r).bending
        for (prop, _) in copies(p, u; step = 11)
            prop.old != 0 && count(==(prop.old), σ) == 1 && continue
            w = copy(σ)
            w[prop.target] = prop.new
            t = oracle_terms(w, r)
            ΔH = energy_change(p, u, prop)
            worst = max(worst, abs(ΔH - (sum(t) - H0)))
            control = max(control, abs(ΔH - (sum(t) - H0 - t.bending + B0)))
            n += 1
        end
    end
    @test n > 100
    @test worst < 1.0e-8
    @test control > 1                                # control: ΔH without the bending
end

@testitem "StarrussMyxobacteria: the propulsion of Eqs 9 and 10" setup = [
    StarrussSetup,
] tags = [:pottsmodels, :core] begin
    prob, us, rods = crowded_run()
    u = us[end]
    σ = Array(ownership(u))
    props = copies(prob, u; step = 3)
    @test length(props) > 300
    gap(p, unit; ω = 0.5) = maximum(
        ((q, d),) -> abs(drive(p, u, q) - oracle_drive(σ, rods, q, d; ω, unit)), props
    )
    @test gap(prob, true) < 1.0e-8
    @test gap(prob, false) > 1                       # control: the raw chord
    # ω scales the drive; ω = 0 removes it
    @test gap(remake(prob; p = [:ω => 0.2]), true; ω = 0.2) < 1.0e-8
    off = remake(prob; p = [:ω => 0.0])
    @test all(((q, _),) -> abs(drive(off, u, q)) < 1.0e-10, props)
    # the raw variant
    raw, usr, rodsr = crowded(; chord = :raw)
    σr = Array(ownership(usr[1]))
    @test maximum(
        ((q, d),) -> abs(
            drive(raw, usr[1], q) - oracle_drive(σr, rodsr, q, d; unit = false)
        ), copies(raw, usr[1]; step = 7)
    ) < 1.0e-8
    # the head advancing into the medium and the tail retracting are both favored
    sys = model((60, 60))
    op = starruss_rod_state(sys)
    p = PottsProblem(sys, op, (0, 1))
    c = copies(p, p.u0)
    front = [q for (q, d) in c if q.new == 1 && q.old == 0 && plane(d)[1] > 0.9]
    rear = [q for (q, d) in c if q.old == 8 && q.new == 0 && plane(d)[1] > 0.9]
    @test !isempty(front) && !isempty(rear)
    @test all(q -> drive(p, p.u0, q) < -0.4, [front; rear])
    # the observables: centroids and θ of every segment, and the analysis helper
    for k in 1:45
        θ = oracle_θ(σ, rods, k)
        @test [observe(prob, :θx, u)[k], observe(prob, :θy, u)[k]] ≈ θ atol = 1.0e-9
    end
    x = points(prob, u, rods)
    for (r, cells) in enumerate(rods), (i, k) in enumerate(cells)
        @test collect(rod_directions(x[r], prob.lattice)[i]) ≈ oracle_θ(σ, rods, k) atol =
            1.0e-9
        # Cartesian: equal up to a period of the torus
        c = [observe(prob, :cx, u)[k], observe(prob, :cy, u)[k]] - plane(x[r][i])
        @test minimum(
            hypot((c - plane((44a, 44b)))...) for a in -2:2, b in -2:2
        ) < 1.0e-9
    end
end

@testitem "StarrussMyxobacteria: short runs on both solvers" setup = [
    StarrussSetup,
] tags = [:pottsmodels, :core] begin
    sys = model(starruss_dims(8, 0.2; rods = 20))
    op = starruss_state(sys; rods = 20, seed = 5)
    rods = rods_of(op)
    prob = PottsProblem(sys, op, (0, 400); seed = 5)
    for alg in (SequentialCPM(), CheckerboardCPM())
        sol = solve(prob, alg; saveat = 200)
        @test Symbol(sol.retcode) === :Success
        for u in sol.u
            σ = Array(ownership(u))
            @test volumes(u)[1:160] == [count(==(c), σ) for c in 1:160]
            @test minimum(volumes(u)[1:160]) >= 4        # every segment lives
            @test u.cell.links__chain == prob.u0.cell.links__chain
        end
        x = [points(prob, u, rods) for u in sol.u]
        m = rod_motion(x[2], x[3], prob.lattice, 200)
        # the control ω = 0: rods diffuse and do not follow their heads
        off = solve(remake(prob; p = [:ω => 0.0]), alg; saveat = 200)
        y = [points(prob, u, rods) for u in off.u]
        m0 = rod_motion(y[2], y[3], prob.lattice, 200)
        @test m.propulsion_alignment > 0.9 && abs(m0.propulsion_alignment) < 0.6
        @test m.speed > 3 * m0.speed
        shapes = [rod_shape(q, prob.lattice) for q in x[3]]
        # the contact energy shortens the rods (about 5 % at these parameters)
        @test 0.9 < mean(q -> q.length, shapes) / (7 * sqrt(12)) < 1
    end
    # a run repeats for one seed under SequentialCPM
    a, b = solve(prob, SequentialCPM()).u[end], solve(prob, SequentialCPM()).u[end]
    @test ownership(a) == ownership(b)
end

@testitem "StarrussMyxobacteria: the bending energy straightens a bent rod" setup = [
    StarrussSetup,
] tags = [:pottsmodels, :core] begin
    sys = model((90, 90); ω = 0.0)
    op = starruss_rod_state(sys; segments = 8, shape = :bent)
    rods = rods_of(op)
    prob = PottsProblem(sys, op, (0, 800))
    # Σ 1/R² at the end, the mean of 6 seeds
    function bend(ξ)
        ens = EnsembleProblem(
            remake(prob; p = [:ξ => ξ]);
            prob_func = (q, ctx) -> remake(q; seed = ctx.sim_id),
            output_func = (sol, ctx) -> (
                rod_shape(only(points(prob, sol.u[end], rods)), prob.lattice).curvature²,
                false,
            )
        )
        return mean(
            solve(ens, SequentialCPM(); trajectories = 6, save_start = false).u
        )
    end
    start = rod_shape(only(points(prob, prob.u0, rods)), prob.lattice).curvature²
    stiff, soft = bend(300.0), bend(0.0)
    @test stiff < start / 3
    @test soft > 3 * stiff                           # control: no bending energy
end

@testitem "Rod analysis on hand-made rods" setup = [StarrussSetup] tags = [
    :pottsmodels, :core,
] begin
    lat = Lattice((60, 60); geometry = Hexagonal())
    row(x, y; n = 4, s = 1) = [(x + 3.0 * s * i, Float64(y)) for i in 0:(n - 1)]
    # a circle of radius 10 in the plane: 1/R = 0.1 at every inner segment
    back(v) = (v[1] - v[2] / sqrt(3), 2 * v[2] / sqrt(3))
    arc = [back((40 + 10 * cos(a), 20 + 10 * sin(a))) for a in 0:0.3:1.5]
    s = rod_shape(arc, lat)
    @test s.max_curvature ≈ 0.1 && s.curvature² ≈ 4 * 0.01
    @test s.length ≈ 5 * 20 * sin(0.15) && s.end_to_end ≈ 20 * sin(0.75)
    @test_throws ArgumentError rod_directions(arc[1:2], lat)
    # clusters: 1 and 2 are near and parallel; 3 is near 2 and antiparallel; 4 is far; 5 is
    # near 1 through the periodic edge
    rods = [row(20, 2), row(21, 7), row(32, 11; s = -1), row(20, 32), row(22, 57)]
    @test sort(aligned_clusters(rods, lat)) == [[1, 2, 5], [3], [4]]
    @test sort(aligned_clusters(rods, lat; angle = 3.2)) == [[1, 2, 3, 5], [4]]
    @test length(aligned_clusters(rods, lat; distance = 1.0)) == 5
    @test_throws ArgumentError aligned_clusters(rods, lat; distance = 20)
    c = aligned_clusters(rods, lat)
    @test largest_cluster_fraction(c) == 0.6
    @test cluster_size_distribution(c) == [0.4, 0.0, 0.6, 0.0, 0.0]
    @test sum(cluster_size_distribution(c)) ≈ 1
    # orders
    @test orientational_order([(2.0, 0.0), (0.0, 1.0)]).polar ≈ sqrt(0.5)
    @test orientational_order([(2.0, 0.0), (0.0, 1.0)]).nematic < 1.0e-12
    @test isnan(orientational_order([(0.0, 0.0)]).polar)
    # motion: both rods run 2 sites along the first axis, one of them backwards
    a = [row(58, 5; s = -1), row(20, 30; s = 1)]
    b = [[p .+ (2.0, 0.0) for p in r] for r in a]
    b[1] = [p .- (60.0, 0.0) for p in b[1]]
    m = rod_motion(a, b, lat, 4)
    @test (m.speed, m.collective_speed) == (0.5, 0.5)
    @test abs(m.propulsion_alignment) < 1.0e-12
    # tracks: a straight one and one that returns
    line = [(0.5 * k, 0.0) for k in 0:40]
    @test track_speed(line, 4, 10) ≈ 0.05
    @test motion_efficiency(line, 5.0) ≈ 1
    @test motion_efficiency([(0.0, 0.0), (5.0, 0.0), (0.0, 0.0)], 10.0) == 0
    @test isnan(motion_efficiency(line, 100.0))
    # the fit recovers a noisy exponential; a straight line fits worse
    t = 0:50:6000
    E = 120 .* exp.(-t ./ 1500) .+ 3 .* sin.(1:length(t))
    f = relaxation_fit(t, E)
    @test f.rate ≈ 1 / 1500 rtol = 0.03
    @test f.amplitude ≈ 120 rtol = 0.03
    @test f.r² > 0.99 > relaxation_fit(t, collect(t)).r²
    @test_throws ArgumentError rod_segments([1, 1], [1, 3])
    # a split segment on the hexagonal lattice: (1, −1) is a neighbor there, (1, 1) is not
    σ = zeros(Int, 60, 60)
    σ[5, 5] = σ[6, 4] = 1
    σ[10, 10] = σ[11, 11] = 2
    σ[60, 20] = σ[1, 20] = 3
    @test split_segments(σ, lat; neighborhood = Hex(1)) == 1
end

@testitem "StarrussMyxobacteria on the device" setup = [StarrussSetup] tags = [
    :pottsmodels, :gpu, :device,
] begin
    # a smoke test: the kinetics have their own benchmark (benchmark/kinetics/rods.jl)
    if PottsDevices.on_device()
        sys = model(starruss_dims(8, 0.2; rods = 20))
        op = starruss_state(sys; rods = 20, seed = 5)
        rods = rods_of(op)
        prob = PottsProblem(sys, op, (0, 400); seed = 5, T = Float32)
        backend = PottsDevices.device_backend()
        function motion(p)
            sol = solve(p, CheckerboardCPM(); backend, saveat = 200)
            @test Symbol(sol.retcode) === :Success
            σ = Array(ownership(sol.u[end]))
            @test Array(volumes(sol.u[end]))[1:160] == [count(==(c), σ) for c in 1:160]
            @test minimum(Array(volumes(sol.u[end]))[1:160]) >= 4
            x = [points(prob, u, rods) for u in sol.u]
            return rod_motion(x[2], x[3], prob.lattice, 200)
        end
        on, off = motion(prob), motion(remake(prob; p = [:ω => 0.0f0]))
        @test on.propulsion_alignment > 0.9 && abs(off.propulsion_alignment) < 0.6
        @test on.speed > 3 * off.speed
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end

@testitem "Starruß protocol: a device batch is the runs of its jobs" setup = [
    StarrussProtocolSetup,
] tags = [:pottsmodels, :gpu, :device] begin
    # a run too short for the unordered reads of a device to change a copy
    if PottsDevices.on_device()
        js = [j for j in P.jobs("theta") if j.chord == "unit" && j.seed <= 3]
        backend = PottsDevices.device_backend()
        batch = P.run_batch(js, backend; mcs = 200)
        alg = CheckerboardCPM()
        solo = [P.run_job(j, alg; T = Float32, mcs = 200, backend) for j in js]
        same(a, b) = all(k -> a[k] == b[k], ("t", "com", "head", "E", "split"))
        @test [same(b, s) for b in batch, s in solo] == [i == k for i in 1:3, k in 1:3]
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end
