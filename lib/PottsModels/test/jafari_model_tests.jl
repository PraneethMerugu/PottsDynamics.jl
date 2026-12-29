# `JafariTumorAngiogenesis` (Jafari Nivlouei et al. 2021, PLoS Comput. Biol. 17:e1009081):
# parameters, start, signaling table, energy, fields, receptor inputs and lifecycle rules,
# each against an oracle in Base Julia (shared/jafari.jl) or a value typed from the paper.

@testsetup module JafariSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "jafari.jl"))
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "JafariTumorAngiogenesis: Table 2 in lattice units" setup = [JafariSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = JafariTumorAngiogenesis(; name = :j)
    @test PottsDynamics.lattice(sys).dims == jafari_dims() == (300, 300)
    @test jafari_dims(; side = 400.0) == (100, 100)
    @test_throws ArgumentError jafari_dims(; side = 0.0)
    @test_throws ArgumentError JafariTumorAngiogenesis(; name = :j, integrin = :none)
    prob = PottsProblem(sys, jafari_state(), (0, 1); field_solver = ExplicitEuler())
    g(s) = getp(prob, s)(prob)
    dx2, mcs, sites = 4.0^2, 60.0, 32           # μm², s, sites per cell
    @test g(:D_n) ≈ 1.0e3 * mcs / dx2 && g(:D_V) ≈ 10.0 * mcs / dx2
    @test g(:k_V) ≈ 0.9375 / 60
    @test g(:β_P) ≈ 5.17e-17 * mcs / sites * 1.0e15          # fmol per site and MCS
    @test g(:β_Q) ≈ 2.41e-17 * mcs / sites * 1.0e15
    @test g(:S_n) ≈ 8.83e-16 * mcs / sites * 1.0e15
    @test g(:e_V) ≈ 0.001 / sites && g(:s_V) == 0.035 && g(:n₀) == 4.6
    @test (g(:T_RTK), g(:T_V), g(:T_ITG), g(:T_cad), g(:T_Wnt)) ==
        (4.48e-3, 9.5e-4, 0.3, 0.3, 0.15)
    @test g(:T_hyp) ≈ 2 * 4.48e-3
    @test (g(:γ_e), g(:α), g(:T_m), g(:cycle)) == (8.0, 300.0, 10.0, 24 * 60.0)
    @test g(:J) == [table2(a, b) for a in 0:7, b in 0:7]
end

@testitem "JafariTumorAngiogenesis: the start" setup = [JafariSetup] tags = [
    :pottsmodels, :core,
] begin
    for (lattice, center) in ((jafari_dims(), nothing), (SMALL, (51, 40)))
        σ, kinds = last.(jafari_state(; lattice, center))
        tumor = findall(==(:migrating), kinds)
        @test length(tumor) == 4 && all(c -> count(==(c), σ) == 33, tumor)
        @test sort(unique(σ)) == 0:length(kinds)
        @test all(c -> pieces4(σ, c) == 1, 1:length(kinds))
        @test all(c -> 40 <= count(==(c), σ) <= 96, setdiff(eachindex(kinds), tumor))
        # the vessels form one connected network, and the tumor touches none
        @test pieces4(Int.((σ .> 0) .& .!in.(σ, Ref(tumor))), 1) == 1
        @test pieces4(Int.(σ .> 0), 1) == 2
    end
    @test count(==(:neovascular), last(jafari_state()[2])) == 6
    σ, kinds = last.(jafari_state(; vessels = false))
    @test length(kinds) == 4 && count(>(0), σ) == 132
    @test_throws ArgumentError jafari_state(; lattice = (80, 80), center = (35, 40))
    @test_throws ArgumentError jafari_state(; lattice = (24, 24))
    @test_throws ArgumentError jafari_state(; lattice = (80, 80, 4))
end

@testitem "JafariTumorAngiogenesis: Fig 3 and the network of Table 1" setup = [
    JafariSetup,
] tags = [:pottsmodels, :core] begin
    # Fig 3 (p. 12) as printed: (ITG, RTK, Wnt) => cadherin off, on; the bits are growth,
    # proliferation, apoptosis, migration
    fig3 = Dict(
        (1, 1, 1) => ("1101", "1101"), (1, 0, 1) => ("0011", "0011"),
        (0, 1, 1) => ("0010", "0010"), (0, 0, 1) => ("0010", "0010"),
        (1, 1, 0) => ("1101", "1100"), (1, 0, 0) => ("0011", "0010"),
        (0, 1, 0) => ("0010", "0010"), (0, 0, 0) => ("0010", "0010")
    )
    bits(x...) = join(Int.(x))
    # Table 1 (p. 8), synchronous, with APC = NF1 = off and Src for the printed "Scr"
    function table1(s, I, R, W, C)
        β, G, Src, FAK, RhoA, ROCK, Rac, Ras, Raf, MEK, ERK, RSK, TSC, mTOR, MNK, eIF, MSK,
            Fos, Myc, PI3K, Akt, eNOS, NO, Casp, Mdm2, p53, Actin, SNAIL = s
        return (
            W | (Akt & !C), R & Src, FAK, I, FAK, RhoA, PI3K & !RhoA, G, Ras, Raf | Rac,
            MEK, ERK, !RSK | !Akt, !TSC, ERK, MNK, ERK, MSK & RSK, ERK | β, Ras, PI3K, Akt,
            eNOS, !NO, Akt, !Mdm2, ROCK | Rac, β,
        )
    end
    output(s) = bits(s[16] | s[14], s[18] & s[19], s[24] | s[26], s[27] & s[28])
    draw(i, k) = isodd(count_ones(hash((i, k))))        # any fixed set of start states
    misses = []
    for (k, printed) in fig3, c in 0:1
        in4 = (Bool.(k)..., c == 1)
        @test bits(jafari_phenotype(in4...)...) == printed[c + 1]
        ends = map(1:200) do i
            s = ntuple(j -> draw(i, j), 28)
            for _ in 1:40
                s = table1(s, in4...)
            end
            s == table1(s, in4...) ? output(s) : "no fixed point"
        end
        @test length(unique(ends)) == 1                 # one attractor from every start
        ends[1] == printed[c + 1] || push!(misses, (k, c, ends[1]))
    end
    @test misses == [((1, 0, 0), 0, "0010")]            # the known misprint of the figure
end

@testitem "JafariTumorAngiogenesis: ΔH and the Hamiltonian" setup = [JafariSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = JafariTumorAngiogenesis(; name = :j, lattice = SMALL)
    prob = PottsProblem(
        sys, small_state(), (0, 3); capacity = 256,
        field_solver = ExplicitEuler(), seed = 2
    )
    # every copy of a state with rough cells, some of which split a cell
    rough = solve(remake(prob; p = [:D_n => 25.0]), SequentialCPM(); save_everystep = false)
    check = delta_error(prob, rough.u[end])
    @test check.worst < 1.0e-9 && check.tried > 1000 && check.splits > 10
    # Eqs 1 to 3 against the oracle, with a tumor cell in three pieces and every tumor
    # kind; a gap of one site lets a copy join two of the pieces
    σ, kinds = last.(small_state())
    t = findall(==(:migrating), kinds)
    σ[40:41, 33:34] .= t[1]
    σ[43:44, 33:34] .= t[1]
    kinds[t] .= [:migrating, :proliferating, :quiescent, :necrotic]
    codes = [KIND[k] for k in kinds]
    targets = [k <= 3 ? 64.0 : 32.0 for k in codes]
    p2 = remake(prob; u0 = [ownership => σ, kind => kinds])
    @test pieces4(σ, t[1]) == 3
    @test total_energy(p2) ≈ hamiltonian(σ, codes, targets) rtol = 1.0e-12
    check = delta_error(p2)
    @test check.worst < 1.0e-9 && check.joins > 0
end

@testitem "JafariTumorAngiogenesis: the chemotaxis drives" setup = [JafariSetup] tags = [
    :pottsmodels, :core,
] begin
    # a linear field in x: a copy won or lost by a migrating (active) cell pays
    # -χ (c[target] - c[source]), any other copy pays nothing
    σ, _ = last.(small_state())
    kinds = [c == 1 ? :active : :necrotic for c in 1:maximum(σ)]
    kinds[end] = :migrating
    ramp = [0.01 * x for x in 1:80, y in 1:80]
    prob = PottsProblem(
        JafariTumorAngiogenesis(; name = :j, lattice = SMALL),
        [ownership => σ, kind => kinds, :n => ramp, :V => 1.0e-4 .* ramp], (0, 1);
        field_solver = ExplicitEuler(substeps = 2100)
    )
    u = prob.u0
    ctx = PottsDynamics._host_ctx(prob)
    lin(x, y) = x + 80 * (y - 1)
    tested = Set{Symbol}()
    for y in 2:79, x in 2:79, dx in (-1, 1)
        a, b = σ[x, y], σ[x + dx, y]
        a == b && continue
        prop = CorePotts.Proposal(lin(x, y), lin(x + dx, y), (x, y), 1, a, b)
        name(c) = c == 0 ? :ecm : kinds[c]
        both = (name(a), name(b))
        dn, dV = -0.01dx, -1.0e-6dx
        want = (:migrating in both) * (-100.0 * dn) + (:active in both) * (-1.61e6 * dV)
        got = prob.f.delta_H(u, prob.p, prop, ctx) - energy_change(prob, u, prop)
        @test got ≈ want atol = 1.0e-8
        union!(tested, both)
    end
    @test tested == Set([:ecm, :active, :migrating, :necrotic])
end

@testitem "JafariTumorAngiogenesis: Eqs 7 and 8 against nested loops" setup = [
    JafariSetup,
] tags = [:pottsmodels, :core] begin
    σ, kinds = last.(small_state())
    t = findall(==(:migrating), kinds)
    kinds[t] .= [:migrating, :proliferating, :quiescent, :necrotic]
    kindmap = [c == 0 ? 0 : KIND[kinds[c]] for c in σ]
    wave(a, b) = [a + b * sinpi(x / 40) * cospi(y / 40) for x in 1:80, y in 1:80]
    # n crosses both caps, and V crosses e_V, inside the lattice
    n0, V0 = wave(0.1, 0.1), wave(5.0e-5, 5.0e-5)
    m = 200
    prob = PottsProblem(
        BlockedJafari(; name = :b, lattice = SMALL),
        [ownership => σ, kind => kinds, :n => n0, :V => V0, :D_n => 25.0], (0, 1);
        field_solver = ExplicitEuler(substeps = m)
    )
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    n1, V1 = field_step(n0, V0, kindmap; m, D_n = 25.0)
    @test sol[:n][end] ≈ n1 rtol = 1.0e-10
    @test sol[:V][end] ≈ V1 rtol = 1.0e-10
    @test all(sol[:n][end][1 .<= kindmap .<= 3] .== getp(prob, :S_n)(prob))
    # the fields wrap on both axes: an oracle without the wrap differs
    @test maximum(abs, sol[:V][end][1, :] .- V0[1, :]) > 0
    # the printed diffusion constant: the depletion over the tumor is below 1 %, so no cell
    # is near the hypoxia threshold (one MCS is about four diffusion times of this lattice)
    big = PottsProblem(
        BlockedJafari(; name = :b, lattice = SMALL), small_state(), (0, 1);
        field_solver = ExplicitEuler()
    )
    n = solve(big, SequentialCPM(); save_everystep = false)[:n][end]
    @test minimum(n) > 0.99 * getp(big, :S_n)(big)
end

@testitem "JafariTumorAngiogenesis: receptor inputs and growth" setup = [
    JafariSetup,
] tags = [:pottsmodels, :core] begin
    prob = PottsProblem(
        JafariTumorAngiogenesis(; name = :j, lattice = SMALL, D_n = 25.0), small_state(),
        (0, 12); capacity = 256, field_solver = ExplicitEuler(), seed = 4
    )
    sol = solve(prob, SequentialCPM(); saveat = 1)
    @test Symbol(sol.retcode) === :Success
    for i in (1, 6, 12)                       # the inputs of an MCS come from its start
        u, w = sol.u[i], sol.u[i + 1]
        σ, n, V = u.ownership, sol[:n][i], sol[:V][i]
        for c in findall(>(0), w.cell.volume)
            k, a = u.cell.kind[c], count(==(c), σ)
            f = face_contacts(σ, c)
            ec = k <= 3
            @test w.cell.n_cell[c] ≈ cell_mean(n, σ, c)
            @test w.cell.V_cell[c] ≈ cell_mean(V, σ, c) atol = 1.0e-15
            @test w.cell.itg[c] == ((ec ? f.ecm : f.any) / a >= 0.3)
            @test w.cell.cad[c] == ((f.any - f.ecm) / a >= 0.3)
            @test w.cell.wnt[c] == (f.ecm / a >= 0.15)
            @test w.cell.rtk[c] ==
                (ec ? cell_mean(V, σ, c) >= 9.5e-4 : cell_mean(n, σ, c) >= 4.48e-3)
            grown = !ec && w.cell.itg[c] == w.cell.rtk[c] == 1
            @test w.cell.V_target[c] ≈ u.cell.V_target[c] + grown * 32 / 1440
        end
    end
end

@testitem "JafariTumorAngiogenesis: lifecycle rules" setup = [JafariSetup] tags = [
    :pottsmodels, :core,
] begin
    # the copy-blocked twin from hand states: one MCS, one rule at a time
    σ, kinds = last.(small_state())
    t = findall(==(:migrating), kinds)
    sys = BlockedJafari(; name = :b, lattice = SMALL)
    base = PottsProblem(
        sys, [ownership => σ, kind => kinds, :D_n => 25.0], (0, 1); capacity = 256,
        field_solver = ExplicitEuler(substeps = 200)
    )
    function after(; k = kinds, n = 1.0, V = 0.0, p = Pair[], s = σ, u = Pair[])
        op = [ownership => s, kind => k, :n => fill(n, SMALL), :V => fill(V, SMALL)]
        prob = remake(base; u0 = [op; u], p = [:D_n => 25.0; p])
        return solve(prob, SequentialCPM(); save_everystep = false)
    end
    as(k) = (q = copy(kinds); q[t] .= k; q)
    tumor(sol) = sol.u[end].cell.kind[t]
    alive(sol) = sol.u[end].cell.volume[t] .> 0
    # Wnt is on in the four seed cells, so they migrate; with Wnt off they only proliferate
    for k in (:migrating, :proliferating, :quiescent)
        @test tumor(after(; k = as(k))) == fill(KIND.migrating, 4)
        @test tumor(after(; k = as(k), p = [:T_Wnt => 2.0])) == fill(KIND.proliferating, 4)
    end
    # hypoxia between T_RTK and 2 T_RTK; a quiescent cell below T_RTK is necrotic, for good
    @test tumor(after(; n = 7.0e-3)) == fill(KIND.quiescent, 4)
    @test tumor(after(; k = as(:quiescent), n = 7.0e-3)) == fill(KIND.quiescent, 4)
    @test tumor(after(; k = as(:quiescent), n = 4.0e-3)) == fill(KIND.necrotic, 4)
    @test tumor(after(; k = as(:necrotic))) == fill(KIND.necrotic, 4)
    # starvation alone removes no cell; integrin off and the therapy do
    @test all(alive(after(; n = 1.0e-3)))
    @test !any(alive(after(; p = [:T_ITG => 2.0])))
    for k in (:migrating, :proliferating, :quiescent)
        @test !any(alive(after(; k = as(k), p = [:therapy => 0.0])))
    end
    @test all(alive(after(; k = as(:necrotic), p = [:therapy => 0.0])))
    # VEGF at T_V activates the neovascular cells and no vascular cell
    q = copy(kinds)
    q[1] = :neovascular
    for (V, k) in ((9.4e-4, KIND.neovascular), (9.6e-4, KIND.active))
        got = after(; k = q, V).u[end].cell.kind
        @test got[1] == k && got[2] == KIND.vascular
    end
    # division at twice the resting area: 64 sites for a tumor cell, not 63
    for (a, n) in ((63, 0), (64, 1))
        s = zeros(Int32, SMALL)
        s[CartesianIndices((45:52, 36:43))[1:a]] .= 1
        sol = after(; s, k = [:proliferating], u = [:V_target => 64.0])
        @test sol.stats.lifecycle.divisions == n
        n == 1 && @test sol.u[end].cell.V_target[1:2] == [32.0, 32.0] &&
            sum(sol.u[end].cell.volume[1:2]) == 64
    end
end

@testitem "JafariTumorAngiogenesis: contact inhibition of active cells" setup = [
    JafariSetup,
] tags = [:pottsmodels, :core] begin
    # three 8 × 8 active cells in a row: the ends touch one neighbor (8/64), the middle two
    # (16/64). ECM contact is 24/64 and 16/64.
    σ = zeros(Int32, SMALL)
    foreach(c -> σ[(20 + 8c):(27 + 8c), 40:47] .= c, 1:3)
    prob = PottsProblem(
        BlockedJafari(; name = :b, lattice = SMALL),
        [ownership => σ, kind => fill(:active, 3), :V => fill(2.0e-3, SMALL), :D_n => 25.0],
        (0, 1); field_solver = ExplicitEuler(substeps = 200)
    )
    grown(p) = solve(
        remake(prob; p), SequentialCPM(); save_everystep = false
    )[:V_target][end][1:3] .> 64
    @test grown([:T_ITG => 0.3]) == [true, false, true]     # integrin off in the middle
    @test grown([:T_ITG => 0.2]) == [true, true, true]
    @test grown([:T_ITG => 0.2, :T_cad => 0.2]) == [true, false, true]
    @test grown([:T_ITG => 0.4]) == [false, false, false]
    @test grown([:T_V => 3.0e-3]) == [false, false, false]
end

@testitem "JafariTumorAngiogenesis: a warm step, remake and checkpoint" setup = [
    JafariSetup,
] tags = [:pottsmodels, :core] begin
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM()))
        prob = PottsProblem(
            JafariTumorAngiogenesis(; name = :j, lattice = SMALL, D_n = 25.0),
            small_state(), (0, 40); T, capacity = 256, field_solver = ExplicitEuler()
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
        @test getp(remake(prob; p = [:T_RTK => 1.0e-3]), :T_hyp)(
            remake(prob; p = [:T_RTK => 1.0e-3])
        ) ≈ 2.0e-3
    end
end
