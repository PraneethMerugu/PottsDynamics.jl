# Batched device ensembles (`EnsembleBatched`, D-408) on symbolic models: 16 replicas of
# 40 MCS against solo runs of the same replicas. Graner–Glazier without a volume term is
# order-independent, so every replica equals its solo run bitwise; the volume- and
# cluster-coupled models (Graner–Glazier, compartments, WortelAct with its batched Act
# `SitePhase`) by their invariants, their mean acceptance and at least 2 replicas bitwise
# (D-370: device runs of such a model are not repeatable; two solo runs of a λ = 1 model
# agreed in 12 of 16 replicas, `lib/CorePotts/test/gpu_ensemble_tests.jl`). The Zajac
# term (coupled contact pairs) by its store against a rebuild and by its acceptance rate
# against solo runs.

@testitem "EnsembleBatched on the device: symbolic models against solo runs" setup = [
    GpuSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsModels: GranerGlazier, WortelAct, graner_glazier_state
    using Statistics: mean, std
    using SciMLBase: ReturnCode
    CP = CorePotts
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    nosave = (; save_start = false, save_everystep = false, save_end = false)
    rep(prob, r) = remake(prob; replica = prob.replica + UInt32(r))
    @potts_model BatchCompartments begin
        @kinds medium cytoplasm nucleus
        @parameters begin
            J[kind, kind] = [0 16 16; 16 14 30; 16 30 14]
            Jint = 2.0
            V₀[kind] = [0.0, 48.0, 16.0]
            Vc = 64.0
            Sc = 32.0
        end
        @lattice Lattice((60, 60); neighborhood = Moore(1))
        @energy begin
            cells => (volume - V₀[kind])^2
            contacts => ifelse(
                cluster[owner] == cluster[neighbor_owner], Jint, J[kind, neighbor_kind]
            )
            clusters(cytoplasm) => (cluster_volume - Vc)^2 + 0.1 * (cluster_surface - Sc)^2
        end
        @constraint no_extinction
        @sweep Metropolis(; temperature = 10.0)
    end
    cσ = zeros(Int32, 60, 60)
    nc = 0
    for i in 2:10:52, j in 2:10:52
        nc += 1
        cσ[i:(i + 7), j:(j + 7)] .= nc
        cσ[(i + 2):(i + 5), (j + 2):(j + 5)] .= 36 + nc
    end
    @potts_model BatchZajac begin
        @structural_parameters begin
            n = 48
        end
        @kinds medium cell
        @parameters begin
            λ = 2.0
            V₀ = 18.0
            J[kind, kind] = [0 8; 8 4]
            α = 1.5
        end
        @lattice Lattice((n, n); neighborhood = Moore(1))
        @energy begin
            cells(cell) => λ * (volume - V₀)^2
            contacts => J[kind, neighbor_kind]
            interfaces(cell, cell) => -common_surface_area *
                (α * eccentricity[a] * axis_distance(a, interface_centroid)) *
                (α * eccentricity[b] * axis_distance(b, interface_centroid))
        end
        @sweep Metropolis(; temperature = 6.0)
    end
    # n ÷ 8 by n ÷ 8 cells of 5 × 5 sites
    function zajac_cells(n)
        m = n ÷ 8
        zσ = zeros(Int32, n, n)
        for i in 0:(m - 1), j in 0:(m - 1)
            zσ[2 + 8i .+ (1:5), 2 + 8j .+ (1:5)] .= m * i + j + 1
        end
        return zσ
    end
    gg = graner_glazier_state()
    wσ = zeros(Int32, 100, 100)
    wσ[40:62, 40:62] .= 1
    cases = [
        "Graner–Glazier, λ = 0" => (
            PottsProblem(
                GranerGlazier(; name = :g0, λ = 0.0), [ownership => gg[1], kind => gg[2]],
                (0, 100); T = Float32
            ), true,
        ),
        "Graner–Glazier 72²" => (
            PottsProblem(
                GranerGlazier(; name = :gg), [ownership => gg[1], kind => gg[2]],
                (0, 100); T = Float32
            ), false,
        ),
        "compartments" => (
            PottsProblem(
                BatchCompartments(; name = :c), [
                    ownership => cσ, kind => [fill(:cytoplasm, 36); fill(:nucleus, 36)],
                    cluster => [1:36; 1:36],
                ], (0, 100); T = Float32
            ), false,
        ),
        "WortelAct (batched Act phase)" => (
            PottsProblem(
                WortelAct(; name = :w, lattice = (100, 100)),
                [ownership => wσ, kind => [:cell]], (0, 100); T = Float32
            ), false,
        ),
    ]
    R, N = 16, 40
    # The most work items, at most `G`, of the compiled batched MCS kernel (fewer than `G`
    # on CUDA, whose compiler gives each kernel its own registers); 0 and -1 stay
    function lanes(probs, a, G)
        G > 0 || return G
        B = CP._batch_build(probs, a; backend, nosave..., group = 0)
        ig = B.integs[1]
        args = CP._batch_args(ig.cache, ig.p, ig.t, (1, 1), 1, B.m, B.kargs)
        return min(G, CP._max_group(backend, B.mcs!, G, args))
    end
    host(ig) = CP.Adapt.adapt(Array, current_state(ig))
    recount(u) = [count(==(c), Array(u.ownership)) for c in 1:length(u.cell.volume)]
    for (name, (prob, exact)) in cases
        @testset "$name" begin
            probs = [rep(prob, r) for r in 1:R]
            B = CP._batch_build(probs, alg; backend, nosave...)
            name == "WortelAct (batched Act phase)" && @test B.phases
            foreach(_ -> CP._bstep!(B), 1:N)
            stepped(B) = @allocated CP._bstep!(B)
            # a warm batched MCS allocates nothing of ours (three more MCS on the batch
            # only)
            foreach(_ -> stepped(B), 1:2)
            @test PottsDevices.launches_only(stepped(B))
            same = 0
            acc_b, acc_s = Float64[], Float64[]
            for (r, q) in enumerate(probs)
                s = init(q, alg; backend, nosave...)
                foreach(_ -> step!(s), 1:(N + 3))
                b = B.integs[r]
                same += Array(b.state.ownership) == Array(s.state.ownership)
                for ig in (b, s)
                    CP._finish!(ig)
                    @test ig.retcode == ReturnCode.Success
                    u = host(ig)
                    @test u.cell.volume == recount(u)
                end
                push!(acc_b, b.stats.committed / (N + 3))
                push!(acc_s, s.stats.committed / (N + 3))
            end
            r1(x) = round(x; digits = 1)
            @info "EnsembleBatched, $name: $same/$R replicas bitwise; accepted per MCS \
                batched $(r1(mean(acc_b))) ± $(r1(std(acc_b))), \
                solo $(r1(mean(acc_s))) ± $(r1(std(acc_s)))"
            exact ? (@test same == R) : (@test same >= 2)
            @test abs(mean(acc_b) - mean(acc_s)) <= 3 * (std(acc_s) + 1) / sqrt(R)
        end
    end

    # 48² in one workgroup, and 288² (1296 blocks) per phase and strided over a workgroup of
    # 1024: the largest kernel of the package on the most lanes (a register spill there has
    # given wrong values on ROCm, PR 316)
    @testset "the Zajac term, $(n)², workgroup $G: pair store, acceptance rate" for (
            n, G,
        ) in ((48, -1), (288, 0), (288, 1024))

        nc = (n ÷ 8)^2
        prob = PottsProblem(
            BatchZajac(; name = :z, n), [
                ownership => zajac_cells(n), kind => fill(:cell, nc),
            ], (0, 100); T = Float32
        )
        lat = prob.lattice
        function rows(cell)
            P, C, S = Array(cell.pair_cell), Array(cell.pair_count), Array(cell.pair_sum)
            return [
                sort(
                    [
                        (P[j, c], C[j, c], S[2j - 1, c], S[2j, c])
                            for j in axes(P, 1) if C[j, c] > 0
                    ]
                ) for c in axes(P, 2)
            ]
        end
        probs = [rep(prob, r) for r in 1:R]
        group = lanes(probs, alg, G)
        B = CP._batch_build(probs, alg; backend, nosave..., group)
        n == 48 || @test B.G == group && (G == 0) == (group == 0)
        foreach(_ -> CP._bstep!(B), 1:N)
        acc_b, acc_s = Float64[], Float64[]
        for (r, q) in enumerate(probs)
            s = init(q, alg; backend, nosave...)
            foreach(_ -> step!(s), 1:N)
            b = B.integs[r]
            for ig in (b, s)
                CP._finish!(ig)
                @test ig.retcode == ReturnCode.Success
            end
            u = host(b)
            own = Array(u.ownership)
            @test u.cell.volume[1:nc] == [count(==(c), own) for c in 1:nc]
            h = CorePotts.contact_pair_state(
                own, lat, Moore(1), size(u.cell.pair_cell, 2);
                degree = size(u.cell.pair_cell, 1), anchor = Array(u.cell.anchor)
            ).cell
            @test rows(u.cell) == rows(h)
            push!(acc_b, b.stats.committed / N)
            push!(acc_s, s.stats.committed / N)
        end
        @info "EnsembleBatched, Zajac term, $(n)², G = $G: accepted per MCS batched \
            $(round(mean(acc_b); digits = 1)) ± $(round(std(acc_b); digits = 1)), solo \
            $(round(mean(acc_s); digits = 1)) ± $(round(std(acc_s); digits = 1))"
        @test abs(mean(acc_b) - mean(acc_s)) <= 3 * (std(acc_s) + 1) / sqrt(R)
    end

    # The rebuild above cannot see a wrong ΔH. `region = 3` puts the work items 21 sites
    # apart, past a cell of 5 × 5 sites and its neighbors, so a run does not depend on their
    # order, and each replica must equal its solo run bit for bit: the ownership, the
    # volumes, the moments, and the pair store as sets of slots.
    @testset "the Zajac term at region = 3, workgroup $G: bitwise" for G in (0, 1024)
        n, m = 672, 112
        # gaps of one site between the cells: every cell has pair contacts
        tσ = zeros(Int32, n, n)
        for i in 0:(m - 1), j in 0:(m - 1)
            tσ[6i .+ (1:5), 6j .+ (1:5)] .= m * i + j + 1
        end
        prob = PottsProblem(
            BatchZajac(; name = :z3, n), [
                ownership => tσ, kind => fill(:cell, m^2), :V₀ => 25.0,
            ], (0, 100); T = Float32
        )
        a3 = CheckerboardCPM(; region = 3)
        probs = [remake(rep(prob, r); p = [:α => 1.0 + 0.2r]) for r in 1:3]
        group = lanes(probs, a3, G)
        B = CP._batch_build(probs, a3; backend, nosave..., group)
        @test B.G == group && (G == 0) == (group == 0)
        @test CP.nblocks(B.integs[1].cache.layout) == 784
        foreach(_ -> CP._bstep!(B), 1:10)
        slots(c, j) = sort(tuple.(c.pair_cell[:, j], c.pair_count[:, j]))
        for (b, q) in zip(B.integs, probs)
            s = init(q, a3; backend, nosave...)
            foreach(_ -> step!(s), 1:10)
            x, y = host(b), host(s)
            @test x.ownership == y.ownership != tσ
            @test all(k -> x.cell[k] == y.cell[k], (:volume, :m1, :m2, :anchor))
            @test all(c -> slots(x.cell, c) == slots(y.cell, c), 1:(m^2))
            @test b.stats.committed == s.stats.committed
        end
    end
end

# An implicit field has no batched form: a batch runs it once per trajectory and says so
# once per session, and its trajectories equal solo runs. They also continue from the
# checkpoints of a first part (`checkpoint(sol)`). The lattice of 12 × 12 sites has one
# block per phase, so no two work items run at once and a run is repeatable.
@testitem "EnsembleBatched on the device: a QuasiSteady field, notice and resume" setup = [
    GpuSetup, PortsSetup,
] tags = [:potts, :gpu, :device] begin
    using Logging: Logging
    using SciMLBase: ReturnCode
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM(; proposal = Moore(1))
    # V₀ = 9.0 keeps a unique steady state on this small lattice (D-276)
    make(tspan) = PottsProblem(
        MERKS, [ownership => merks_state(), kind => [1, 1], :V₀ => 9.0], tspan;
        T = Float32, field_solver = QuasiSteady()
    )
    n, half = 60, 4
    kw = (; backend, trajectories = 3, saveat = 1)
    whole, short = EnsembleProblem(make((0, n))), EnsembleProblem(make((0, half)))
    notice = (:info, r"`QuasiSteady` has no batched form.*`EnsembleThreads\(\)`")
    a = @test_logs notice match_mode = :any solve(whole, alg, EnsembleBatched(); kw...)
    # not with `verbose = false`, nor in an ensemble that does not batch
    function noticed(ens; k...)
        logs, _ = Test.collect_test_logs(; min_level = Logging.Info) do
            solve(whole, alg, ens; kw..., k...)
        end
        return any(l -> occursin("has no batched form", string(l.message)), logs)
    end
    @test noticed(EnsembleBatched())            # control
    @test !noticed(EnsembleBatched(); verbose = false)
    @test !noticed(EnsembleBatched(); trajectories = 1)
    @test !noticed(EnsembleThreads())
    b = solve(whole, alg, EnsembleSerial(); kw...)
    cks = checkpoint.(solve(short, alg, EnsembleBatched(); kw..., verbose = false).u)
    resume = EnsembleProblem(
        whole.prob; prob_func = (p, ctx) -> remake(p; checkpoint = cks[ctx.sim_id])
    )
    c = solve(resume, alg, EnsembleBatched(); kw..., verbose = false)
    for (x, y, z) in zip(a.u, b.u, c.u)
        @test x.retcode == y.retcode == z.retcode == ReturnCode.Success
        @test x.t == y.t == 0:n && z.t == half:n
        # the largest difference of the fields over the MCS, from the batch to the solo run
        # and from the continued run to the uninterrupted one: the solve starts from the
        # last field, which the checkpoint holds, so both are 0
        far(us, vs) = maximum(maximum(abs, u.site.c .- v.site.c) for (u, v) in zip(us, vs))
        same_cells(us, vs) = all(u.ownership == v.ownership for (u, v) in zip(us, vs))
        later = x.u[(half + 1):end]
        @test same_cells(x.u, y.u) && same_cells(z.u, later)
        @test far(x.u, y.u) == 0
        @test far(z.u, later) == 0
        # the cells moved and the field followed them after the checkpoint
        @test length(unique(u.ownership for u in later)) > 5
        @test length(unique(u.site.c for u in later)) > 5
    end
end
