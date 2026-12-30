# `Mulberry2020` on a device in Float32, with the rate equations (`Rosenbrock23`) and with
# their jump twin (`SSA`): the neighbor means against the oracle in ../shared/mulberry2020.jl,
# the trajectories of a batch against solo runs, and no `double` and no call of the Julia
# runtime in the kernels that the item compiles (ROCm and CUDA; the verdicts are those of
# test/shared/device_ir_scan.jl). The CPU items are ../mulberry2020_tests.jl.

@testsetup module MulberryDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "mulberry2020.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "Mulberry2020 on the device: signaling and batches" setup = [
    MulberryDeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    lattice = (96, 96)
    op = mulberry2020_state(; circuit = :three_layer, lattice, senders = 8, receivers = 5)
    kinds = last(op[2])
    @testset "$dynamics" for dynamics in (:ode, :ssa)
        # 20 time units in 400 MCS, with a neighbor reading in every MCS
        sys = Mulberry2020(;
            name = :m, circuit = :three_layer, dynamics, lattice, mcs_duration = 0.05,
            signal_every = 1
        )
        prob = PottsProblem(
            sys, op, (0, 400); T = Float32, seed = 2,
            ode_solver = PottsDynamics.Rosenbrock23()
        )
        nosave = (; backend, save_everystep = false)
        sol = solve(prob, alg; backend, saveat = [399, 400], save_start = false)
        @test Symbol(sol.retcode) === :Success
        u = sol.u[end]
        σ = Array(u.ownership)
        col(name) = Float64.(Array(getproperty(u.cell, name)))
        @test Array(u.cell.volume) == [count(==(c), σ) for c in eachindex(kinds)]
        near = touching(σ)
        for (mean_, x) in ((:L_nb, :net₊L), (:R_nb, :net₊R))
            # read after the sweep, from the levels before the equations' last step
            before = Float64.(Array(getproperty(sol.u[1].cell, x)))
            @test col(mean_) ≈ reporter(:three_layer, kinds, before, near) rtol = 1.0e-4
        end
        if dynamics === :ssa
            @test all(isinteger, col(:net₊L)) && all(isinteger, col(:net₊E))
        end
        receivers = findall(==(:B), kinds)
        @test mean(col(:cad)[receivers]) > 1
        # a batch gives the runs of its trajectories
        batch = solve(
            EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 4, nosave...
        )
        for s in batch.u
            solo = solve(remake(prob; replica = s.prob.replica), alg; nosave...)
            @test Symbol(s.retcode) === :Success
            # the sweep of a device is not reproducible bit for bit (timing): compare what
            # does not depend on it
            v, w = s.u[end], solo.u[end]
            @test sum(Array(v.cell.volume)) ≈ sum(Array(w.cell.volume)) rtol = 0.05
            @test sum(Array(v.cell.net₊R)) ≈ sum(Array(w.cell.net₊R)) rtol = 0.1
        end
        @test allunique([Array(s.u[end].ownership) for s in batch.u])
    end

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test length(mine) > 10
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Mulberry 2020)" kernels = length(mine)
    end
end
