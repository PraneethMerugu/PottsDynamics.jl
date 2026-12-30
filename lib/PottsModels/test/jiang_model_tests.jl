# `Jiang2005` (Jiang et al. 2005, Biophys. J. 89:3884): parameters, start, energy, the five
# fields, the protein network and the lifecycle rules, each against an oracle in Base Julia
# (shared/jiang.jl) or a value typed from the paper.

@testsetup module JiangSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "jiang.jl"))
const DIMS = (32, 32, 32)
const IMPLICIT = BackwardEuler(; lower_bound = 0.0)
# a blocked problem: no copy is accepted
function blocked(op, n = 1; dims = DIMS, kw...)
    return PottsProblem(
        BlockedJiang(; name = :b, lattice = dims), op, (0, n); field_solver = IMPLICIT,
        kw...
    )
end
settle(prob, alg = SequentialCPM(); kw...) = solve(prob, alg; save_everystep = false, kw...)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "Jiang2005: Table 1 in μm and hours" setup = [JiangSetup] tags = [
    :pottsmodels, :core,
] begin
    sys = Jiang2005(; name = :j, lattice = DIMS)
    prob = PottsProblem(sys, jiang_state(; lattice = DIMS), (0, 1); field_solver = IMPLICIT)
    g(s) = getp(prob, s)(prob)
    cm2 = 1.0e8                                    # μm² in a cm²
    @test g(:D_oxy) ≈ 5.94e-2 * cm2 && g(:D_glc) ≈ 1.52e-3 * cm2
    @test g(:D_lac) ≈ 2.124e-3 * cm2 && g(:D_gf) ≈ g(:D_if) ≈ 1.0e-6 * cm2
    @test (g(:a_P), g(:a_Q), g(:c_P), g(:c_Q)) == (108.0, 50.0, 240.0, 110.0)
    @test (g(:b_P), g(:b_Q)) == (216.0, 80.0)      # the erratum of 2006, not 162
    @test (g(:d_P), g(:d_Q), g(:e_Q), g(:e_N)) == (0.01, 0.005, 0.01, 0.02)
    @test g(:c_N) == 10.0 && g(:f_lac) == 1.0
    @test (g(:oxy_T), g(:oxy_O), g(:glc_T), g(:glc_O)) == (0.02, 0.28, 0.06, 5.5)
    @test (g(:oxy_N), g(:glc_N), g(:lac_N)) == (0.02, 0.06, 8.0)
    @test (g(:oxy_M), g(:glc_M), g(:R_shed), g(:p_shed)) == (0.08, 5.5, 300.0, 0.2)
    @test g(:J) == [coupling(a, b) for a in 0:3, b in 0:3]
    @test PottsDynamics.lattice(Jiang2005(; name = :j)).dims == jiang_dims()
    # the lifecycle copies every column of a dividing cell in one `map`, which compiles for
    # a device below 32 columns only
    @test count(CorePotts._lc_copied, keys(prob.u0.cell)) < 32
end

@testitem "Jiang2005: the start" setup = [JiangSetup] tags = [:pottsmodels, :core] begin
    σ, kinds, stage = last.(jiang_state(; lattice = (16, 24, 32)))
    I = findall(==(1), σ)
    @test extrema(I) == (CartesianIndex(7, 11, 15), CartesianIndex(9, 13, 17))
    @test length(I) == 27 && count(!=(0), σ) == 27
    @test kinds == [:proliferating] && stage == 1.0
    @test jiang_dims(; side = 200.0) == (48, 48, 48)
    @test_throws ArgumentError jiang_dims(; side = 0.0)
    for bad in ((16, 16), (16, 16, 18), (4, 16, 16))
        @test_throws ArgumentError jiang_state(; lattice = bad)
    end
end

@testitem "Jiang2005: ΔH against nested loops" setup = [JiangSetup] tags = [
    :pottsmodels, :core,
] begin
    dims = (16, 16, 16)
    for T in (Float64, Float32)
        prob = blocked(layered_state(dims; r = 7, core = 3.5); dims, T)
        @test sort(unique(prob.u0.cell.kind[prob.u0.cell.volume .> 0])) == [1, 2, 3]
        prob.u0.cell.V_target .= T(30)             # away from rest in every kind
        check = delta_error(prob)
        @test check.tried > 1000
        @test check.worst < (T == Float64 ? 1.0e-8 : 0.05)
    end
end

@testitem "Jiang2005: the Appendix equations against a dense solve" setup = [
    JiangSetup,
] tags = [:pottsmodels, :core] begin
    # σ held; the core is dead for less than 24 h in the first MCS, and for more later
    op = layered_state(DIMS)
    σ, kinds = last.(op)
    codes = [KIND[k] for k in kinds]
    core = map(c -> c != 0 && codes[c] == 3, σ)
    names = (:oxygen, :glucose, :lactate, :growth, :inhibitor)
    @test any(b -> 0 < count(==(0), b) < 64, (σ[i:(i + 3), 13:16, 13:16] for i in 1:4:29))
    for (T, tol) in ((Float64, 2.0e-5), (Float32, 1.0e-3)), hours in (0.0, 24.0)
        p = [:f_lac => 3.4, :oxy_M => 0.28, :glc_M => 16.5]
        prob = blocked([op; CALM; p; :dead_hours => hours .* core]; T)
        u = settle(prob).u[end]
        want = (; (n => zeros(DIMS .÷ 4) for n in names)...)
        for _ in 1:4
            dying = core .& (hours == 0)
            want = chemistry_step(
                want, σ, codes, dying; o2 = 0.28, glucose = 16.5, f_lac = 3.4
            )
        end
        for n in names
            got, w = getproperty(u.site, n), getproperty(want, n)
            @test maximum(abs, got .- w) <= tol * maximum(abs, w)
        end
        @test maximum(want.lactate) > 1 && minimum(want.oxygen) < 0.275
    end
end

@testitem "Jiang2005: the steady lactate bound" setup = [JiangSetup] tags = [
    :pottsmodels, :core,
] begin
    # D_lac L + Σ D u weighted by the lactate made per unit of uptake is at most its value
    # in the medium: 4.54 mM at 0.08/5.5 mM, below the necrosis threshold of 8 mM
    bound(o, g) = (
        max(120 / 108, 55 / 50) * 5.94e6 * (o - 0.02) +
            max(120 / 216, 55 / 80) * 1.52e5 * (g - 0.06)
    ) / 2.124e5
    @test bound(0.08, 5.5) ≈ 4.54 atol = 0.01
    @test bound(0.28, 16.5) ≈ 16.17 atol = 0.01
    # a ball of quiescent cells at rest, with uptake 200 times faster (a spheroid 14 times
    # wider): the field gets close to the bound and does not pass it
    dims = (32, 32, 32)
    σ, kinds = last.(layered_state(dims; r = 14.0, core = 0.0))
    fill!(kinds, :quiescent)
    fast = [k => 200 * v for (k, v) in (:a_Q => 50.0, :b_Q => 80.0, :c_Q => 110.0)]
    prob = blocked([ownership => σ, kind => kinds, CALM..., fast...], 4)
    peak = maximum(settle(prob).u[end].site.lactate)
    quiet = (1.1 * 5.94e6 * 0.06 + 0.6875 * 1.52e5 * 5.44) / 2.124e5
    @test 0.8 * quiet < peak <= quiet * (1 + 1.0e-6) < 8
end

@testitem "Jiang2005: the protein network, every state and stage" setup = [
    JiangSetup,
] tags = [:pottsmodels, :core] begin
    # 2^11 protein states × 6 stages, one site per cell, one pass per stage: after an MCS
    # each cell has done four stages
    dims = (24, 24, 24)
    rows = [(x, k) for x in 0:(2^11 - 1) for k in 0:5]
    σ = zeros(Int32, dims)
    σ[eachindex(rows)] .= eachindex(rows)
    bit(x, i) = isodd(x >> (i - 1))
    op = [
        ownership => σ, kind => fill(:proliferating, length(rows)), CALM...,
        :stage => [Float64(k) for (_, k) in rows],
        [Symbol(:protein_, i) => [Float64(bit(x, i)) for (x, _) in rows] for i in 1:11]...,
    ]
    proteins(u) = [getproperty(u.cell, Symbol(:protein_, i)) for i in 1:11]
    for alg in (SequentialCPM(), CheckerboardCPM())
        # θ below every factor level: the deterministic rule
        u = settle(blocked([op; :θ => -1.0e3]; dims), alg).u[end]
        got, wrong = proteins(u), 0
        for (c, (x, k)) in enumerate(rows)
            y, s, off = [bit(x, i) for i in 1:11], k, false
            while s < k + 4 && !off
                s < 6 && (y = network_stage(y, s))
                off = s == 5 && !y[11]
                s += 1
            end
            same = all(i -> got[i][c] == y[i], 1:11) && u.cell.stage[c] == s &&
                u.cell.arrest[c] == off && u.cell.kind[c] == (off ? 2 : 1)
            wrong += !same
        end
        @test wrong == 0
    end
    # from the paper's start (the top tier on) E2F is on at the end of G1
    done = foldl(network_stage, 0:5; init = [i <= 3 for i in 1:11])
    @test done[11] && done[10] && !done[8] && !done[9]
end

@testitem "Jiang2005: Eq 4 and the draws below the threshold" setup = [JiangSetup] tags = [
    :pottsmodels, :core,
] begin
    dims = (24, 24, 24)
    n = 8000
    σ = zeros(Int32, dims)
    σ[1:n] .= 1:n
    # α = 0 gives a factor level of 1/2 in every cell; θ = 2 is above it
    base = [ownership => σ, kind => fill(:proliferating, n), CALM...]
    u = settle(blocked([base; :α => 0.0; :θ => 2.0; :stage => zeros(n)]; dims)).u[end]
    on = [getproperty(u.cell, Symbol(:protein_, i))[1:n] .> 0 for i in 1:11]
    @test all(==(0.5), u.cell.level[1:n])
    for i in 1:9                                   # the tiers of the four passes
        @test abs(count(on[i]) - n / 2) < 5 * sqrt(n / 4)
    end
    for i in 1:9, j in 1:(i - 1)                   # each protein has its own draw
        @test abs(count(on[i] .== on[j]) - n / 2) < 5 * sqrt(n / 4)
    end
    @test !any(on[10]) && !any(on[11])             # not reached yet
    # E2F below the threshold: a cell arrests with probability 1 − level
    v = settle(blocked([base; :α => 0.0; :θ => 2.0; :stage => fill(5.0, n)]; dims)).u[end]
    @test abs(count(==(1), v.cell.arrest[1:n]) - n / 2) < 5 * sqrt(n / 4)
    @test (v.cell.arrest[1:n] .== 1) == (v.cell.protein_11[1:n] .== 0)
    # Eq 4 at the default α and θ, from the fields of the last pass
    op = layered_state(DIMS)
    w = settle(blocked([op; CALM]; dims = DIMS)).u[end]
    s = last(op[1])
    for c in 1:7:length(last(op[2]))
        x = cell_mean(w.site.growth, s, c) - cell_mean(w.site.inhibitor, s, c)
        @test w.cell.level[c] ≈ 1 / (1 + exp(-10 * (x - 0.5))) rtol = 1.0e-9
    end
end

@testitem "Jiang2005: volume checkpoints, division and shedding" setup = [
    JiangSetup,
] tags = [:pottsmodels, :core] begin
    # one block of `v` sites, one MCS; a cell at `stage` does four more stages
    function after(v, stage; p = Pair[])
        σ = zeros(Int32, DIMS)
        σ[CartesianIndices((13:16, 13:16, 13:16))[1:v]] .= 1
        op = [ownership => σ, kind => [:proliferating], :stage => Float64(stage)]
        calm = [k => x for (k, x) in CALM if k !== :ε]
        return settle(blocked([op; calm; :ε => 0.3; :θ => -1.0e3; p]; capacity = 8))
    end
    arrest(sol) = sol.u[end].cell.arrest[1]
    # (1 − 0.3) · 32 · (1 + stage/16) is 30.8 at the end of G1, 39.2 of S and 44.8 of G2/M
    for (stage, low) in ((8, 39), (12, 44))
        @test arrest(after(low, stage)) == 3
        @test arrest(after(low + 1, stage)) == 0
    end
    # G1 ends at stage 6: the proteins must pass too, so start from the top tier
    @test arrest(after(30, 2; p = [:protein_4 => 1.0])) == 3
    @test arrest(after(31, 2; p = [:protein_4 => 1.0])) == 0
    @test arrest(after(1, 7)) == 0                  # no checkpoint inside S
    small = after(39, 8).u[end].cell
    @test small.kind[1] == KIND.quiescent && small.V_target[1] == 39
    # division: 16 stages and 44.8 sites, into halves that start again at stage 0
    for (v, stage, n) in ((45, 12, 1), (45, 11, 0), (64, 12, 1))
        sol = after(v, stage)
        @test sol.stats.lifecycle.divisions == n
        n == 1 && @test sol.u[end].cell.stage[1:2] == [0, 0] &&
            sol.u[end].cell.V_target[1:2] == [64, 64] && sum(sol.u[end].cell.volume) == v
    end
    # shedding: above the radius, at the surface, with probability `p_shed`
    shed(; p...) = after(64, 12; p = collect(Pair{Symbol, Any}, p)).stats.lifecycle
    @test shed(; R_shed = 5.0, p_shed = 1.0).removals == 1
    @test shed(; R_shed = 5.0, p_shed = 0.0).divisions == 1
    @test shed(; p_shed = 1.0).divisions == 1       # the radius is 11 μm, not 300
end

@testitem "Jiang2005: arrest by chemistry and the necrotic core" setup = [
    JiangSetup,
] tags = [:pottsmodels, :core] begin
    # three quiescent cells and a proliferating one in hostile chemistry
    σ = zeros(Int32, DIMS)
    foreach(c -> σ[(4c + 1):(4c + 4), 13:16, 13:16] .= c, 1:4)
    kinds = [:quiescent, :proliferating, :quiescent, :quiescent]
    op = [ownership => σ, kind => kinds, :stage => 7.0, CALM...]
    hostile = (:oxy_N => 1.0, :glc_N => 100.0, :lac_N => -1.0)
    for one in hostile                              # any one of the three is enough
        sol = settle(blocked([op; one]; capacity = 8))
        u = sol.u[end]
        @test u.cell.kind[1] == KIND.necrotic       # the first dying cell is the core
        @test u.cell.volume[1:4] == [192, 64, 0, 0]
        @test u.cell.V_target[1] == 192 && u.cell.deaths[1] == 3
        @test u.cell.kind[2] == KIND.quiescent && u.cell.arrest[2] == 2
        @test u.ownership == map(c -> c in (3, 4) ? Int32(1) : c, σ)
        # the next MCS: the arrested cell dies too, into the same core
        w = settle(blocked([op; one], 2; capacity = 8)).u[end]
        @test w.cell.volume[1:4] == [256, 0, 0, 0] && w.cell.V_target[1] == 256
        @test w.cell.deaths[1] == 4
    end
    calm = settle(blocked(op; capacity = 8))
    @test calm.u[end].cell.kind[1:4] == [2, 1, 2, 2]
    # a dead site secretes for 24 h: its inhibitor grows for 8 MCS and then stays
    dead = [ownership => σ, kind => fill(:necrotic, 4), CALM...]
    prob = blocked([dead; :D_if => 1.0e-9], 10; capacity = 8)
    sol = solve(prob, SequentialCPM(); saveat = 1)
    made = [maximum(u.site.inhibitor) for u in sol.u]
    @test made ≈ 0.02 .* 3 .* min.(0:10, 8) rtol = 1.0e-6
end

@testitem "Jiang2005: a founder grows, a warm step, and the controls" setup = [
    JiangSetup,
] tags = [:pottsmodels, :core] begin
    dims = (40, 40, 40)
    sys = Jiang2005(; name = :j, lattice = dims)
    kw = (; save_start = false, save_everystep = false)
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM()))
        prob = PottsProblem(
            sys, jiang_state(; lattice = dims), (0, 24); T, capacity = 512,
            field_solver = IMPLICIT, seed = 1
        )
        integ = init(prob, alg; kw...)
        foreach(_ -> step!(integ), 1:10)
        # KA's PoCL wait can allocate in another task: the smallest of several steps counts
        @test minimum(_ -> (@allocated step!(integ)), 1:8) == 0
        sol = solve!(integ)
        @test Symbol(sol.retcode) === :Success
        u = sol.u[end]
        @test u.cell.volume == [count(==(c), u.ownership) for c in eachindex(u.cell.volume)]
        # 24 MCS are six cycles of four: at most 64 cells
        @test 20 <= integ[:n_viable] <= 64
        @test integ[:n_G1] + integ[:n_S] <= integ[:n_viable]
        @test integ[:tumor_sites] == count(!=(0), u.ownership)
        @test integ[:radius] ≈ 4.4 * cbrt(3 * integ[:tumor_sites] / 4π) rtol = 1.0e-5
        # no oxygen and glucose: the founder is arrested by its chemistry, and dies
        starved = solve(
            remake(prob; p = [:oxy_M => 0.0, :glc_M => 0.0]), alg; save_everystep = false
        )
        @test starved.stats.lifecycle.divisions == 0
        @test starved.u[end].cell.kind[1] == KIND.necrotic
    end
end

@testitem "Jiang2005: a copy comes from an unlike neighbor (p. 3886)" setup = [
    JiangSetup,
] tags = [:pottsmodels, :core] begin
    prob = PottsProblem(
        Jiang2005(; name = :j, lattice = DIMS), jiang_state(; lattice = DIMS), (0, 4);
        capacity = 64, field_solver = IMPLICIT, seed = 1
    )
    ownership(alg) = settle(prob, alg).u[end].ownership
    for alg in (SequentialCPM, CheckerboardCPM)
        default = ownership(alg())
        @test default == ownership(alg(; proposal = UnlikeNeighbor(NeighborOrder(1))))
        # the draw from all neighbors, for one solve
        @test default != ownership(alg(; proposal = NeighborOrder(1)))
    end
end
