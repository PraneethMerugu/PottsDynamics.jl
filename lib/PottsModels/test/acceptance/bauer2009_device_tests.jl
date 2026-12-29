# `Bauer2009` on a device in Float32: Eq. 2, the recruitment and the degradation against the
# Base-Julia oracles of ../shared/bauer2009.jl, a free run, a batch, and no `double` in the
# kernels that the item compiles (ROCm and CUDA; the verdicts are those of
# test/shared/device_ir_scan.jl). The CPU items are ../bauer2009_model_tests.jl.

@testsetup module Bauer2009DeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "bauer2009.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "Bauer2009 on the device: field, recruitment and a batch" setup = [
    Bauer2009DeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    Y = SMALL[2]
    # one MCS with every copy refused: backward Euler against nested loops, and the tip
    # loses matrix only below itself
    V0 = [0.02 + 0.01 * sinpi(x / 24) * cospi(y / 10) for x in 1:SMALL[1], y in 1:Y]
    held = PottsProblem(
        BlockedBauer2009(; name = :b, lattice = SMALL),
        [crowded(; ρ = 0.6); :V => V0; :degradation => 5.0], (0, 1); T = Float32,
        capacity = 64, field_solver = BackwardEuler(;
            linsolve = LatticePCG(; maxiters = 60, reltol = 1.0e-6)
        )
    )
    sol = solve(held, alg; backend, save_everystep = false)
    σ, V1 = Int.(held.u0.ownership), Float64.(Array(sol[:V][end]))
    rate = vegf_rate(V1, uptake_map(σ, held.u0.cell.kind))
    @test maximum(abs, V1 .- V0 .- rate) < 1.0e-3 * 1956.35 * 0.035
    before, after = held.u0.site.fiber, Array(sol[:fiber][end])
    @test all(after .<= before) && all(σ[after .!= before] .== Y + 1)

    # a free run: exact volumes and pieces, and new cells from the wall
    # with the VEGF gradient of the paper's domain: a steeper one pulls cells apart
    start = Dict{Any, Any}(
        bauer2009_state(;
            lattice = SMALL, fibers = bauer2009_fibers(0.4; lattice = SMALL)
        )
    )
    start[:V] .*= SMALL[1] / 300
    start[:S] = 0.035 * SMALL[1] / 300
    prob = PottsProblem(
        Bauer2009(; name = :b, lattice = SMALL), collect(start), (0, 200);
        T = Float32, capacity = 64, field_solver = BackwardEuler(), seed = 4
    )
    sol = solve(prob, alg; backend, saveat = [200], save_start = false)
    @test Symbol(sol.retcode) === :Success
    u = sol.u[end]
    s, k, vol = Int.(Array(u.ownership)), Array(u.cell.kind), Array(u.cell.volume)
    @test s != Int.(prob.u0.ownership)
    @test all(c -> vol[c] == count(==(c), s), eachindex(vol))
    @test all(
        c -> vol[c] == 0 || Array(u.cell.pieces)[c] == count_pieces(s, c),
        eachindex(vol)
    )
    @test count(c -> k[c] >= TIP && vol[c] > 0, eachindex(k)) >= 2

    # a batch: two trajectories with recruitment, two without
    ens = solve(
        EnsembleProblem(
            prob; prob_func = (q, ctx) -> remake(
                q; seed = ctx.sim_id, p = [:recruiting => ctx.sim_id > 2 ? 0.0 : 1.0]
            )
        ), alg, EnsembleBatched(); backend, trajectories = 4, save_everystep = false
    )
    cells(x) = count(
        (Array(x.u[end].cell.kind) .>= TIP) .& (Array(x.u[end].cell.volume) .> 0)
    )
    @test all(x -> Symbol(x.retcode) === :Success, ens.u)
    @test [cells(x) > 1 for x in ens.u] == [true, true, false, false]

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test length(mine) > 10
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Bauer2009)" kernels = length(mine)
    end
end
