# `Jiang2005` on a device in Float32: the five fields against the dense solve of
# ../shared/jiang.jl, the protein network, the necrotic core, a growing founder and a batch,
# and no `double` in the kernels that the item compiles (ROCm and CUDA; the verdicts are
# those of test/shared/device_ir_scan.jl). The CPU items are ../jiang_model_tests.jl.

@testsetup module JiangDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "jiang.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "Jiang2005 on the device: fields, network, core and growth" setup = [
    JiangDeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    dims = (32, 32, 32)
    kw = (; T = Float32, field_solver = BackwardEuler(; lower_bound = 0.0))
    sys = BlockedJiang(; name = :b, lattice = dims)
    last_state(prob) = solve(prob, alg; backend, save_everystep = false).u[end]
    col(u, name) = Array(getproperty(u.cell, name))
    # one MCS with every copy refused: the Appendix equations
    op = layered_state(dims)
    σ, kinds = last.(op)
    codes = [KIND[k] for k in kinds]
    dying = map(c -> c != 0 && codes[c] == 3, σ)
    u = last_state(PottsProblem(sys, [op; CALM], (0, 1); kw...))
    names = (:oxygen, :glucose, :lactate, :growth, :inhibitor)
    want = (; (n => zeros(dims .÷ 4) for n in names)...)
    for _ in 1:4
        want = chemistry_step(want, σ, codes, dying)
    end
    for n in names
        got, w = Array(getproperty(u.site, n)), getproperty(want, n)
        @test maximum(abs, got .- w) <= 1.0e-3 * maximum(abs, w)
    end
    # every protein state at the start of G1, one site per cell, four stages
    n = 2^11
    τ = zeros(Int32, dims)
    τ[1:n] .= 1:n
    bit(x, i) = isodd(x >> (i - 1))
    rows = [
        ownership => τ, kind => fill(:proliferating, n), CALM..., :θ => -1.0e3,
        [Symbol(:protein_, i) => [Float64(bit(c - 1, i)) for c in 1:n] for i in 1:11]...,
    ]
    u = last_state(PottsProblem(sys, rows, (0, 1); kw...))
    ends = map(1:n) do c
        foldl(network_stage, 0:3; init = [bit(c - 1, i) for i in 1:11])
    end
    for i in 1:11
        @test (col(u, Symbol(:protein_, i))[1:n] .> 0) == [y[i] for y in ends]
    end
    # hostile chemistry: the quiescent cells join one core
    u = last_state(PottsProblem(sys, [op; CALM; :lac_N => -1.0], (0, 1); kw...))
    alive = col(u, :volume) .> 0
    core = only(findall(alive .& (col(u, :kind) .== 3)))
    @test col(u, :volume)[core] == count(c -> c != 0 && codes[c] != 1, σ)
    # the core starts at the default target, 64; each cell adds its volume
    @test col(u, :V_target)[core] == 64 + count(c -> c != 0 && codes[c] == 2, σ)
    @test col(u, :deaths)[core] == count(==(:quiescent), kinds)

    # free runs: a founder for 3 days, then a batch with seeds away from the solo run's
    grown = (40, 40, 40)
    prob = PottsProblem(
        Jiang2005(; name = :j, lattice = grown), jiang_state(; lattice = grown), (0, 24);
        capacity = 512, seed = 1, kw...
    )
    sol = solve(prob, alg; backend, save_everystep = false)
    @test Symbol(sol.retcode) === :Success
    s = Array(sol.u[end].ownership)
    @test col(sol.u[end], :volume) == [count(==(c), s) for c in 1:512]
    @test 20 <= count(>(0), col(sol.u[end], :volume)) <= 64
    trajectory(q, i) =
        remake(q; seed = 100 + i, p = [:oxy_M => i > 2 ? 0.0 : 0.08])
    ens = solve(
        EnsembleProblem(prob; prob_func = (q, ctx) -> trajectory(q, ctx.sim_id)), alg,
        EnsembleBatched(); backend, trajectories = 4, save_everystep = false
    )
    # without oxygen the Float32 solve of a zero field stops at its rounding floor, which
    # SciML also counts as a success
    @test [Symbol(x.retcode) for x in ens.u[1:2]] == [:Success, :Success]
    @test all(x -> Symbol(x.retcode) in (:Success, :StalledSuccess), ens.u)
    @test [count(>(0), col(x.u[end], :volume)) > 1 for x in ens.u] ==
        [true, true, false, false]

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test length(mine) > 10
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Jiang)" kernels = length(mine)
    end
end
