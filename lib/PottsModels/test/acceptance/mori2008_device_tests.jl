# `MoriWavePinning` on a device in Float32: a batch of cells over the total against the CPU,
# a moving cell, and no `double` in the kernels that the item compiles (ROCm and CUDA; the
# verdicts are those of test/shared/device_ir_scan.jl). The CPU items are
# ../mori2008_tests.jl.

@testsetup module MoriDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "mori2008.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "S2 Mori on the device: a batch over the total and a moving cell" setup = [
    MoriDeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    sys = MoriWavePinning(; name = :m)
    op = mori_state(sys)
    σ, n = op[1].second, count(==(1), op[1].second)
    prob = PottsProblem(
        sys, op, (0, 60); T = Float32, field_solver = MORI_SOLVER, seed = 1
    )
    totals = (2.05, 2.2, 2.45, 2.65)
    # a state map replaces the whole start, so it repeats the ownership, kinds and field
    start(total) = with_entries(op[1:4], :amount => [total * n])
    trajectory(q, i) = remake(q; u0 = start(totals[i]))
    batch = EnsembleProblem(prob; prob_func = (q, ctx) -> trajectory(q, ctx.sim_id))
    ens = solve(
        batch, alg, EnsembleBatched(); backend, trajectories = 4, save_everystep = false
    )
    @test all(x -> Symbol(x.retcode) === :Success, ens.u)
    # nothing here is random: the device and the CPU take the same steps
    for (i, x) in enumerate(ens.u)
        solo = solve(trajectory(prob, i), SequentialCPM(); save_everystep = false)
        a = Array(x[:active][end])
        @test Array(ownership(x.u[end])) == σ
        @test a ≈ solo[:active][end] rtol = 2.0e-3
        @test active_fraction(a, σ) ≈ active_fraction(solo[:active][end], σ) atol = 0.002
    end
    # copies: the total holds, and the front stays
    moving = PottsProblem(
        sys, mori_state(sys; moving = true), (0, 40); T = Float32,
        field_solver = MORI_SOLVER, seed = 1
    )
    sol = solve(moving, alg; backend, save_everystep = false)
    edge, a = Array(ownership(sol.u[end])), Array(sol[:active][end])
    @test edge != σ
    @test all(iszero, a[edge .!= 1])
    held = sum(Float64, a[edge .== 1]) + count(==(1), edge) * only(Array(sol[:inactive][end]))
    @test held ≈ only(op[4].second) rtol = 1.0e-5
    @test 0.15 < active_fraction(a, edge) < 0.45

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test !isempty(mine)
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Mori)" kernels = length(mine)
    end
end
