# `SeifertVesicle` on a device in Float32: a batch of vesicles over the adhesion strength
# against the CPU, and no `double` in the kernels that the item compiles (ROCm and CUDA; the
# verdicts are those of test/shared/device_ir_scan.jl). The CPU items are
# ../seifert1991_tests.jl.

@testsetup module SeifertDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "SeifertVesicle on the device: a batch over the adhesion strength" setup = [
    SeifertDeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    rows, area, ν = 8, 1000, 0.8
    sys = SeifertVesicle(; name = :v, lattice = seifert_dims(area; ν, wall = rows))
    op = [seifert_state(sys; area, ν, wall = rows); :T => 4.5]
    prob = PottsProblem(sys, op, (0, 4000); T = Float32, seed = 1)
    Ws = (0.0, 1.2, 2.4, 4.8)
    trajectory(q, i) = remake(q; seed = 100 + i, p = [:W => Ws[i]])
    batch = EnsembleProblem(prob; prob_func = (q, ctx) -> trajectory(q, ctx.sim_id))
    ens = solve(
        batch, alg, EnsembleBatched(); backend, trajectories = 4,
        saveat = 1000:100:4000, save_start = false
    )
    @test all(x -> Symbol(x.retcode) === :Success, ens.u)
    contact(sol) = mean(sol.u) do u
        σ = Array(ownership(u))
        seifert_observables(σ; wall = rows).contact
    end
    for x in ens.u
        σ = Array(ownership(x.u[end]))
        # the wall is frozen, and the tracked areas are those of the sites
        @test all(==(2), σ[:, 1:rows]) && !any(==(2), σ[:, (rows + 1):end])
        vol = Array(x.u[end].cell.volume)
        @test vol == [count(==(c), σ) for c in 1:2]
        @test vol[1] ≈ area atol = 60
    end
    # adhesion holds the vesicle on the wall, as on the CPU
    found = contact.(ens.u)
    @test found[1] < minimum(found[2:end])
    solo = solve(
        trajectory(prob, 4), alg; saveat = 1000:100:4000, save_start = false
    )
    @test found[4] ≈ contact(solo) rtol = 0.15

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test !isempty(mine)
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Seifert)" kernels = length(mine)
    end
end
