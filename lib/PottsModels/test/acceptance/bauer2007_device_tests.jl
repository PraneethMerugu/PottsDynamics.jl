# `Bauer2007` on a device in Float32: the field and the energy bookkeeping against the
# Base-Julia oracles of ../shared/bauer2007.jl, and no `double` in the kernels that the item
# compiles (ROCm and CUDA; the verdicts are those of test/shared/device_ir_scan.jl). The CPU
# items are ../bauer2007_tests.jl.

@testsetup module BauerDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "bauer2007.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "Bauer2007 on the device: field, roles and cell cycle" setup = [
    BauerDeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    # one MCS with every copy refused: Eq. 1 against nested loops in Float64
    lattice = (60, 48)
    op = bauer2007_state(; lattice, fibers = false)
    σ, kinds = last.(op)
    ec = [kinds[c] === :tip for c in σ]
    wave = [0.01 + 0.01 * sinpi(x / 30) * cospi(y / 24) for x in 1:60, y in 1:48]
    held = PottsProblem(
        BlockedBauer(; name = :b, lattice), [op; :V => wave; :D_V => 5.0; :β => 9.0e-3],
        (0, 1); T = Float32, field_solver = ExplicitEuler(substeps = 50)
    )
    V = Array(solve(held, alg; backend, save_everystep = false)[:V][end])
    @test V ≈ vegf_step(wave, ec; m = 50, D = 5.0, β = 9.0e-3) rtol = 1.0e-5

    # a free run on the paper's lattice, through three divisions
    prob = PottsProblem(
        Bauer2007(; name = :b), bauer2007_state(), (0, 60); T = Float32, capacity = 64,
        field_solver = BackwardEuler(), seed = 2
    )
    sol = solve(prob, alg; backend, saveat = [59, 60], save_start = false)
    @test Symbol(sol.retcode) === :Success && sol.stats.lifecycle.divisions == 3
    u, w = sol.u[end - 1], sol.u[end]
    s, s1 = Array(u.ownership), Array(w.ownership)
    col(x, name) = Array(getproperty(x.cell, name))
    vol, k = col(w, :volume), col(w, :kind)
    @test all(c -> vol[c] == count(==(c), s1), eachindex(vol))
    # tissue and matrix gain no site in an MCS
    k0 = col(u, :kind)
    fixed = (KIND.matrix, KIND.tissue)
    @test all(i -> s1[i] == s[i] || !(k0[s1[i]] in fixed), eachindex(s))
    cells = [c for c in findall(>(0), vol) if is_ec(k[c])]
    @test length(cells) == 4
    # what the cells read at the end of the sweep
    V59 = Array(sol[:V][end - 1])
    @test all(c -> isapprox(col(w, :V_c)[c], cell_mean(V59, s1, c); rtol = 1.0e-4), cells)
    @test all(c -> isapprox(col(w, :x_c)[c], mean_x(s1, c); rtol = 1.0e-4), cells)
    @test count(==(KIND.tip), k[cells]) <= 1 && count(==(KIND.proliferating), k[cells]) <= 1

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test length(mine) > 10
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Bauer 2007)" kernels = length(mine)
    end
end
