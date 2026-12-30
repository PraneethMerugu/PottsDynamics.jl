# `Bauer2009` (Bauer, Jackson & Jiang 2009, PLoS Comput. Biol. 5:e1000445): parameters,
# start, matrices, energy, chemotaxis, VEGF field, recruitment, proliferation and
# degradation, each against an oracle in Base Julia (shared/bauer2009.jl) or a value typed
# from the paper.

@testsetup module Bauer2009Setup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "bauer2009.jl"))
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Bauer2009: Table 1 in lattice units" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    sys = Bauer2009(; name = :b)
    @test PottsDynamics.lattice(sys).dims == bauer2009_dims() == (300, 192)
    @test_throws ArgumentError bauer2009_dims(; spacing = 0.0)
    for bad in ((; chemotaxis = :loss), (; detached = :never))
        @test_throws ArgumentError Bauer2009(; name = :b, bad...)
    end
    prob = PottsProblem(
        Bauer2009(; name = :b, lattice = SMALL), bauer2009_state(; lattice = SMALL),
        (0, 1); field_solver = BackwardEuler()
    )
    g(s) = getp(prob, s)(prob)
    @test g(:D_V) ≈ 3.6e-4 * 1.0e8 / 60 / PIXEL^2 rtol = 1.0e-4         # cm²/h
    @test g(:λ_V) ≈ 0.6498 / 60 && g(:β) ≈ 0.06 / 60
    @test (g(:S), g(:v_a), g(:χ)) == (0.035, 1.0e-4, 1.11e6)
    @test (g(:J_ee), g(:J_em), g(:J_ef), g(:J_fm)) == (30, 66, 76, 85)
    @test (g(:γ_e), g(:α), g(:T)) == (0.8, 300, 2.5)
    @test g(:χ_kind)[3:5] == [1.45, 1.42, 1.4] && g(:cycle) == 18 * 60
    @test 2 * PIXEL * sqrt(g(:A_e) / π) ≈ 10 rtol = 0.01                 # μm
end

@testitem "Bauer2009: the start and the matrices" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    op = Dict(bauer2009_state(; row = 1))                  # across the periodic edge
    σ, kinds = op[ownership], op[kind]
    @test σ[1, :] == 1:192 && count(==(193), σ) == 256
    @test kinds == [fill(:vessel, 192); :tip] && count_pieces(σ, 193) == 1
    @test minimum(I -> I[1], findall(==(193), σ)) == 2
    V = op[:V]
    @test maximum(abs, vegf_rate(V, zero(V))) < 1.0e-9     # a steady state of Eq. 2
    for ρ in (0.05, 0.4, 0.975)
        m = bauer2009_fibers(ρ; seed = 3)
        @test abs(count(m) / length(m) - ρ) < 2.0e-4
        @test m == bauer2009_fibers(ρ; seed = 3) != bauer2009_fibers(ρ; seed = 4)
    end
    @test !any(bauer2009_fibers(0)) && all(bauer2009_fibers(1))
    # aligned bundles: like neighbors along the bundles outnumber those across
    along(m, d) = count(m .& circshift(m, d))
    m0, m90 = (bauer2009_fibers(0.2; angles = (a,)) for a in (0, 90))
    @test along(m0, (1, 0)) > 1.3along(m0, (0, 1))
    @test along(m90, (0, 1)) > 1.3along(m90, (1, 0))
    # Fig. 5: thickness and spacing of the cords
    runs(v) = (d = diff([false; v; false]); findall(==(-1), d) .- findall(==(1), d))
    @test runs(bauer2009_cords(:wide)[9, :]) == fill(13, 4)
    @test runs(bauer2009_cords(:thin)[9, :]) == fill(4, 8)
    @test runs(bauer2009_cords(:across)[:, 9]) == fill(4, 19)
    c = bauer2009_cords(:crossed)
    @test c == circshift(c, (0, 24)) && c[:, 1:191] != c[:, 2:192]
    for f in (
            () -> bauer2009_fibers(1.2), () -> bauer2009_cords(:round),
            () -> bauer2009_state(; lattice = (20, 40)), () -> bauer2009_state(; row = 0),
            () -> bauer2009_state(; fibers = trues(3, 3)),
        )
        @test_throws ArgumentError f()
    end
end

@testitem "Bauer2009: Eq. 1 against brute force" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    # every copy into a site of a state with a cell in two pieces and one across the
    # periodic edge, for each neighborhood and both kinds of pieces
    cases = (
        ((;), (;)),
        ((; adhesion = NeighborOrder(1)), (; steps = FACES)),
        ((; adhesion = NeighborOrder(3)), (; steps = SHELL3)),
        ((; continuity = :full), (; pieces = MOORE)),
        ((; fluid_matrix = true), (; J_fm = 85.0)),
    )
    for (structure, oracle) in cases, T in (Float64, Float32)
        T === Float32 && !isempty(structure) && continue
        prob = PottsProblem(
            Bauer2009(; name = :b, lattice = SMALL, structure...), crowded(), (0, 1); T,
            field_solver = BackwardEuler()
        )
        check = delta_error(prob; oracle...)
        @test check.worst < (T === Float64 ? 1.0e-8 : 0.05)
        @test check.tried > 500 && check.splits > 5 && check.joins > 0
        u = prob.u0
        H = hamiltonian(
            Int.(u.ownership), u.cell.kind, u.site.fiber, u.cell.V_target; oracle...
        )
        @test total_energy(prob) ≈ H rtol = (T === Float64 ? 1.0e-12 : 1.0e-6)
    end
end

@testitem "Bauer2009: the chemotaxis term" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    # a field without symmetry; the cell that gains the site counts, or the cell that loses
    # it to the stroma. The stalk cell Y + 3 is not activated.
    Y = SMALL[2]
    V = [1.0e-4 * (x + 0.3y) for x in 1:SMALL[1], y in 1:Y]
    active = [zeros(Y); 1.0; 1.0; 0.0; 1.0]
    factor = [zeros(Y); 1.45; 1.42; 1.42; 1.4]
    for chemotaxis in (:gain, :gain_or_loss), T in (Float64, Float32)
        prob = PottsProblem(
            Bauer2009(; name = :b, lattice = SMALL, chemotaxis),
            [crowded(); :V => V; :active => active], (0, 1); T,
            field_solver = BackwardEuler()
        )
        u, σ = prob.u0, Int.(prob.u0.ownership)
        ctx, lin = PottsDynamics._host_ctx(prob), LinearIndices(σ)
        worst, seen = 0.0, Set{Tuple{Bool, Bool}}()
        for I in CartesianIndices(σ), o in MOORE
            J = at_offset(I, o, size(σ))
            (J === nothing || I[1] == 1 || J[1] == 1 || σ[I] == σ[J]) && continue
            prop = CorePotts.Proposal(
                lin[I], lin[J], Tuple(I), 1, Int32(σ[I]), Int32(σ[J])
            )
            c = σ[J] > 0 ? σ[J] : chemotaxis === :gain ? 0 : σ[I]
            k = c == 0 ? 0.0 : active[c] * factor[c]
            got = prob.f.delta_H(u, prob.p, prop, ctx) -
                PottsDynamics.energy_change(prob, u, prop)
            worst = max(worst, abs(got + 1.11e6 * k * (V[I] - V[J])))
            push!(seen, (σ[J] > 0, k > 0))
        end
        @test worst < (T === Float64 ? 1.0e-8 : 0.05)
        @test (true, true) in seen && (true, false) in seen
        @test ((false, true) in seen) == (chemotaxis === :gain_or_loss)
    end
end

@testitem "Bauer2009: Eq. 2 against nested loops" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    # one MCS of backward Euler: (V₁ − V₀) / 1 MCS is the right side at V₁
    V0 = [0.02 + 0.01 * sinpi(x / 24) * cospi(y / 10) for x in 1:SMALL[1], y in 1:SMALL[2]]
    V0[25:30, 18:22] .= 1.0e-6                            # below the uptake of a cell
    for (T, tol, reltol) in ((Float64, 1.0e-6, 1.0e-12), (Float32, 1.0e-3, 1.0e-6))
        prob = PottsProblem(
            BlockedBauer2009(; name = :b, lattice = SMALL), [crowded(); :V => V0], (0, 1);
            T, field_solver = BackwardEuler(;
                linsolve = LatticePCG(; maxiters = 60, reltol)
            )
        )
        V1 = Float64.(solve(prob, SequentialCPM(); save_everystep = false)[:V][end])
        B = uptake_map(Int.(prob.u0.ownership), prob.u0.cell.kind)
        rate = vegf_rate(V1, B)
        # relative to the size of one diffusion term
        @test maximum(abs, V1 .- V0 .- rate) < tol * 1956.35 * 0.035
        # the uptake is in the balance: without it the residual is that of `B`
        T === Float64 &&
            @test maximum(abs, V1 .- V0 .- vegf_rate(V1, zero(B))) > 0.9 * 1.0e-3 / 169
    end
end

@testitem "Bauer2009: activation, recruitment and proliferation" setup = [
    Bauer2009Setup,
] tags = [:pottsmodels, :core] begin
    Y = SMALL[2]
    function after(σ, kinds; p = Pair[], structure = (;), mcs = 1)
        prob = PottsProblem(
            BlockedBauer2009(; name = :b, lattice = SMALL, structure...),
            [ownership => σ; kind => kinds; :fiber => zeros(SMALL); p], (0, mcs);
            capacity = 64, field_solver = BackwardEuler(), seed = 2
        )
        return solve(prob, SequentialCPM(); save_everystep = false).u[end]
    end
    vessel = fill(:vessel, Y)
    function cells(boxes...)
        σ = zeros(Int32, SMALL)
        σ[1, :] .= 1:Y
        foreach(((c, b),) -> σ[b...] .= Y + c, enumerate(boxes))
        return σ
    end
    # a tip at the wall holds the vessel back; one site away the wall cell of its last row
    # follows, as a stalk cell with one site
    kinds = [vessel; :tip]
    u = after(cells((2:17, 10:25)), kinds)
    @test u.cell.kind[1:Y] == fill(VESSEL, Y) && u.model.root_y[1] ≈ 17.5
    u = after(cells((3:18, 10:25)), kinds; p = [:root_y => 21.0])
    @test findall(==(STALK), u.cell.kind) == [21]
    @test u.cell.V_target[21] == 256 && u.cell.volume[21] == 1 && u.cell.clock[21] == 0
    u = after(cells((3:18, 10:25)), kinds; p = [:root_y => 21.0, :recruiting => 0.0])
    @test !any(==(STALK), u.cell.kind)
    # activation at a mean of `v_a`, kept when the field falls
    for (v, on) in ((0.9e-4, 0), (1.1e-4, 1))
        u = after(cells((2:17, 10:25)), kinds; p = [:V => fill(v, SMALL)])
        @test u.cell.active[Y + 1] == on
    end
    u = after(
        cells((2:17, 10:25)), kinds;
        p = [:V => zeros(SMALL), :active => [zeros(Y); 1.0]]
    )
    @test u.cell.active[Y + 1] == 1
    # a stalk cell that touches the tip proliferates, the next one does not
    σ = cells((30:40, 10:25), (15:29, 10:25), (2:14, 10:25))
    u = after(σ, [vessel; :tip; :stalk; :stalk]; mcs = 11)
    @test u.cell.kind[(Y + 1):(Y + 3)] == [TIP, PROLIFERATING, STALK]
    # its target grows by 256 sites in 1080 MCS from the MCS after the change on
    @test u.cell.clock[Y + 2] == 10 && u.cell.V_target[Y + 2] ≈ 256 * (1 + 10 / 1080)
    @test u.cell.V_target[Y + 3] == 256
    # it divides at twice the area and after a full cycle, and not before
    for (clock, width, divides) in ((1080, 32, true), (1070, 32, false), (1080, 31, false))
        σ = cells((2:4, 1:3), (10:(9 + width), 10:25))
        p = [:clock => [zeros(Y + 1); clock]]
        u = after(σ, [vessel; :stalk; :proliferating]; p)
        @test count(==(PROLIFERATING), u.cell.kind[u.cell.volume .> 0]) == 1 + divides
        divides && @test sort(u.cell.volume[u.cell.kind .== PROLIFERATING]) == [256, 256]
    end
end

@testitem "Bauer2009: the center rule of the recruitment" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    # the center of the base cell is 9.0 sites from the face of the wall (x = 1.5), or 9.5;
    # the radius of a resting cell is 9.03
    Y = SMALL[2]
    @potts_model BlockedCenter begin
        @extend base = PottsModels.Bauer2009(; lattice = SMALL, detached = :center)
        @parameters mobile = 0.0
        @constraint mobile > 0.5
    end
    for (x, n) in ((2:19, 0), (2:20, 1))
        σ = zeros(Int32, SMALL)
        σ[1, :] .= 1:Y
        σ[x, 12:25] .= Y + 1
        prob = PottsProblem(
            BlockedCenter(; name = :c),
            [ownership => σ, kind => [fill(:vessel, Y); :tip], :fiber => zeros(SMALL)],
            (0, 1); field_solver = BackwardEuler()
        )
        u = solve(prob, SequentialCPM(); save_everystep = false).u[end]
        found = findall(==(STALK), u.cell.kind)
        @test length(found) == n
        n == 1 && @test only(found) in (18, 19)
    end
    # a start that rests touches the wall, and holds the vessel back; copies end that
    start = bauer2009_state(; lattice = SMALL, fibers = falses(SMALL))
    prob = PottsProblem(
        BlockedCenter(; name = :c), start, (0, 5); field_solver = BackwardEuler()
    )
    u = solve(prob, SequentialCPM(); save_everystep = false).u[end]
    @test !any(==(STALK), u.cell.kind) && u.model.attached[1] == 1
end

@testitem "Bauer2009: the center rule recruits while a cell is at the wall" setup = [
    Bauer2009Setup,
] tags = [:pottsmodels, :core] begin
    # The rule is no literal detachment (see the deviations of the reproduction page). The
    # start is attached by 0.03 sites only, so the copies of the first MCS detach it, and
    # later cells also come while an older one is at the wall. This pins the record's model.
    # the sites next to the wall of the cells that are not `new`
    touching(σ, k, new) = count(
        c -> c > 0 && k[c] >= TIP && !(c in new), view(σ, 1:2, :)
    )
    alive(u) = Set(
        c for c in eachindex(u.cell.kind) if u.cell.kind[c] >= TIP && u.cell.volume[c] > 0
    )
    sys = Bauer2009(; name = :b)
    solver = BackwardEuler(;
        linsolve = LatticeMultigrid(; cycle = (1, 1), cycles = 1),
        nlsolve = LatticeNewton(; max_iter = 1, check_div = false)
    )
    for seed in 1:4
        op = bauer2009_state(; fibers = bauer2009_fibers(0.4; seed))
        integ = init(
            PottsProblem(sys, op, (0, 100); seed, capacity = 256, field_solver = solver),
            SequentialCPM(; skip_interior = true); save_everystep = false
        )
        old, recruited, contact = alive(integ.u), Int[], Int[]
        while integ.t < (seed == 1 ? 100 : 1)
            step!(integ)
            new = setdiff(alive(integ.u), old)
            isempty(new) && continue
            push!(recruited, integ.t)
            push!(contact, touching(integ.u.ownership, integ.u.cell.kind, new))
            union!(old, new)
        end
        @test recruited[1] == 1 && all(>(0), contact)
        seed == 1 && @test length(recruited) > 2
    end
end

@testitem "Bauer2009: degradation" setup = [Bauer2009Setup] tags = [
    :pottsmodels, :core,
] begin
    # only matrix sites below the tip are lost, one per MCS on average
    op = crowded(; ρ = 0.6)
    σ, fiber = op[1].second, op[3].second
    lost = Int[]
    for seed in 1:4, rate in (0.0, 1.0)
        prob = PottsProblem(
            BlockedBauer2009(; name = :b, lattice = SMALL), [op; :degradation => rate],
            (0, 40); seed, field_solver = BackwardEuler()
        )
        after = solve(prob, SequentialCPM(); save_everystep = false)[:fiber][end]
        @test all(after .<= fiber) && all(σ[after .!= fiber] .== SMALL[2] + 1)
        rate == 0 ? (@test after == fiber) : push!(lost, count(after .!= fiber))
    end
    @test 160 - 4 * sqrt(160) < sum(lost) < 160 + 4 * sqrt(160)
end

@testitem "Bauer2009: a warm step, a checkpoint and the measures" setup = [
    Bauer2009Setup,
] tags = [:pottsmodels, :core] begin
    start = bauer2009_state(;
        lattice = SMALL, fibers = bauer2009_fibers(0.4; lattice = SMALL)
    )
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM()))
        prob = PottsProblem(
            Bauer2009(; name = :b, lattice = SMALL), start, (0, 40); T, capacity = 64,
            field_solver = BackwardEuler()
        )
        kw = (; save_start = false, save_everystep = false)
        integ = init(prob, alg; kw...)
        foreach(_ -> step!(integ), 1:10)
        # KA's PoCL wait can allocate in another task: the smallest of several steps counts
        @test minimum(_ -> (@allocated step!(integ)), 1:10) == 0
        if alg isa SequentialCPM
            c = checkpoint(integ)
            solve!(integ)
            again = solve!(init(prob, alg; checkpoint = c, kw...))
            @test again.u[end].ownership == integ.u.ownership
        end
    end
    # a sprout drawn by hand across the periodic edge: a body of 12 rows, 40 long, and a
    # bud of 6 columns that is 18 sites, about its 10 μm, and more
    Y = 60
    function drawn(bud)
        σ = zeros(Int32, 60, Y)
        σ[1, :] .= 1:Y
        σ[2:21, [56:60; 1:7]] .= Y + 1
        σ[22:41, [56:60; 1:7]] .= Y + 2
        bud > 0 && (σ[18:23, 8:(7 + bud)] .= Y + 1)
        kinds = [fill(VESSEL, Y); STALK; TIP]
        volume = [count(==(c), σ) for c in 1:(Y + 2)]
        return (; ownership = σ, cell = (; kind = kinds, volume))
    end
    r = bauer2009_observables(drawn(0))
    @test r.tip_x ≈ r.front_x ≈ 40 * PIXEL && r.thickness ≈ 12 * PIXEL
    @test (r.cells, r.recruited, r.parts, r.branches, r.loops) == (2, 0, 1, 0, 0)
    @test r.cell_length ≈ 20 * PIXEL && r.area == 240
    @test bauer2009_observables(drawn(8)).branches == 0
    @test bauer2009_observables(drawn(26)).branches == 1
end
