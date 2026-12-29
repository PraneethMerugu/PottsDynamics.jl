# `JafariTumorAngiogenesis` on a device in Float32: the fields and the receptor inputs
# against the Base-Julia oracles of ../shared/jafari.jl, a batch of trajectories, and no
# `double` in the kernels that the item compiles (ROCm and CUDA; the verdicts are those of
# test/shared/device_ir_scan.jl). The CPU items are ../jafari_model_tests.jl.

@testsetup module JafariDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
include(joinpath(@__DIR__, "..", "shared", "jafari.jl"))
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "JafariTumorAngiogenesis on the device: fields, inputs and a batch" setup = [
    JafariDeviceSetup,
] tags = [:pottsmodels, :gpu_only, :device] begin
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    # one MCS with every copy refused: Eqs 7 and 8 against nested loops in Float64
    σ, kinds = last.(small_state())
    t = findall(==(:migrating), kinds)
    kinds[t] .= [:migrating, :proliferating, :quiescent, :necrotic]
    kindmap = [c == 0 ? 0 : KIND[kinds[c]] for c in σ]
    wave(a, b) = [a + b * sinpi(x / 40) * cospi(y / 40) for x in 1:80, y in 1:80]
    n0, V0 = wave(0.1, 0.1), wave(5.0e-5, 5.0e-5)
    held = PottsProblem(
        BlockedJafari(; name = :b, lattice = SMALL),
        [ownership => σ, kind => kinds, :n => n0, :V => V0, :D_n => 25.0], (0, 1);
        T = Float32, field_solver = ExplicitEuler(substeps = 200)
    )
    sol = solve(held, alg; backend, save_everystep = false)
    n1, V1 = field_step(n0, V0, kindmap; m = 200, D_n = 25.0)
    @test Array(sol[:n][end]) ≈ n1 rtol = 1.0e-5
    @test Array(sol[:V][end]) ≈ V1 rtol = 1.0e-5

    # a free run: the inputs of the last MCS come from the state before it
    prob = PottsProblem(
        JafariTumorAngiogenesis(; name = :j, lattice = SMALL, D_n = 25.0), small_state(),
        (0, 240); T = Float32, capacity = 256, field_solver = ExplicitEuler(), seed = 4
    )
    sol = solve(prob, alg; backend, saveat = [239, 240], save_start = false)
    @test Symbol(sol.retcode) === :Success
    u, w = sol.u[end - 1], sol.u[end]
    s, s1 = Array(u.ownership), Array(w.ownership)
    @test s1 != Array(prob.u0.ownership)
    n, V = Array(sol[:n][end - 1]), Array(sol[:V][end - 1])
    col(x, name) = Array(getproperty(x.cell, name))
    k, vol = col(u, :kind), col(w, :volume)
    @test all(c -> vol[c] == count(==(c), s1), eachindex(vol))
    live = [c for c in findall(>(0), vol) if any(==(c), s)]
    @test count(c -> k[c] >= 4, live) >= 4
    for c in live
        a, f, ec = count(==(c), s), face_contacts(s, c), k[c] <= 3
        @test col(w, :n_cell)[c] ≈ cell_mean(n, s, c) rtol = 1.0e-5
        @test col(w, :itg)[c] == ((ec ? f.ecm : f.any) / a >= 0.3f0)
        @test col(w, :cad)[c] == ((f.any - f.ecm) / a >= 0.3f0)
        @test col(w, :wnt)[c] == (f.ecm / a >= 0.15f0)
        @test col(w, :rtk)[c] ==
            (ec ? cell_mean(V, s, c) >= 9.5e-4 : cell_mean(n, s, c) >= 4.48e-3)
    end

    # a batch: two trajectories with the therapy from MCS 120 on, two without, with seeds
    # away from the solo run's
    trajectory(q, i) =
        remake(q; seed = 100 + i, p = [:therapy => i > 2 ? 120.0 : 1.0e9])
    ens = solve(
        EnsembleProblem(prob; prob_func = (q, ctx) -> trajectory(q, ctx.sim_id)), alg,
        EnsembleBatched(); backend, trajectories = 4, save_everystep = false
    )
    tumor(x) = count((col(x, :kind) .>= 4) .& (col(x, :volume) .> 0))
    @test all(x -> Symbol(x.retcode) === :Success, ens.u)
    @test [tumor(x.u[end]) > 0 for x in ens.u] == [true, true, false, false]
    # trajectory 4 against its solo run on the CPU: the same cells live, with the same kinds
    # and targets. Single copies differ (device runs of a model with volume terms are not
    # repeatable, D-370), so the volumes agree within a few sites only.
    batched = ens.u[4].u[end]
    solo = solve(trajectory(prob, 4), alg; save_everystep = false).u[end]
    @test (col(batched, :volume) .> 0) == (col(solo, :volume) .> 0)
    @test col(batched, :kind) == col(solo, :kind)
    @test col(batched, :V_target) == col(solo, :V_target)
    @test maximum(abs, col(batched, :volume) - col(solo, :volume)) <= 10

    # each verdict: the kernel, its lines with `double`, its calls of the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test length(mine) > 10
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (Jafari)" kernels = length(mine)
    end
end
