# `DalCastelChemotaxis` on a device (Dal-Castel et al. 2025, Physica A 666:130524): the
# batched Float32 runs of the reproduction (`EnsembleBatched`, the recorded model of
# reproductions/data/14c/scripts/protocol.jl) against solo `SequentialCPM` runs on the CPU.
# Agreement is statistical. (`CheckerboardCPM` on the CPU is no reference: it runs the
# blocks of a phase in a fixed order, and this cell then drifts to +y.)
# - every run of the batch ends at its last MCS; the volumes and the substrate stay;
# - the velocity up the gradient and the heading bias agree with the CPU within 4 standard
#   errors of the difference, and the drift speed along the polarization within 25 %;
# - the gradient turns the cells (control: μ = 0 does not), and no side is favored;
# - no kernel of the batch holds a `double` (ROCm, CUDA; Metal refuses such a kernel).

@testsetup module DalCastelDeviceSetup
include(joinpath(@__DIR__, "..", "shared", "common.jl"))
const SCRIPTS = joinpath(pkgdir(PottsModels), "reproductions", "data", "14c", "scripts")
include(joinpath(SCRIPTS, "protocol.jl"))
const P14C = DalCastelProtocol
const ON_DEVICE = PottsDevices.on_device()
const TMAX, EVERY = 4000, 10
# one set of solo runs on the CPU's threads, recorded as the batch records
function solo_runs(prob, μ, n)
    out = Vector{Any}(undef, n)
    Threads.@threads for k in 1:n
        p = remake(prob; p = [:λ_F => 125.0, :μ => μ], seed = 700 + k + round(Int, μ))
        sol = solve(p, SequentialCPM(); saveat = EVERY:EVERY:TMAX, save_start = false)
        first_cell(f) = [Float32(f(u.cell)[1]) for u in sol.u]
        out[k] = P14C.stationary(
            (;
                t = sol.t, cx = first_cell(c -> c.r_cx), cy = first_cell(c -> c.r_cy),
                nx = first_cell(c -> c.r_nx), ny = first_cell(c -> c.r_ny),
                vc = first_cell(c -> c.volume), vn = first_cell(c -> c.r_vn),
            ), 0.05
        )
    end
    return P14C.analyze_set(out, EVERY).row
end
include(joinpath(@__DIR__, "..", "shared", "export_visible.jl"))
end

@testitem "DalCastelChemotaxis on the device: a batch against solo CPU runs" setup = [
    DalCastelDeviceSetup,
] tags = [:pottsmodels, :acceptance, :gpu_only, :device] begin
    if ON_DEVICE
        prob = P14C.problem(0.05, TMAX)
        n, μs = 16, (0.0, 1.0e6)
        function prob_func(prob, ctx)
            j, k = fldmod1(ctx.sim_id, n)
            return remake(
                prob; p = [:λ_F => 125.0, :μ => μs[j]], seed = 900 + 100 * j + k
            )
        end
        sol = solve(
            EnsembleProblem(prob; prob_func), CheckerboardCPM(),
            EnsembleBatched(; observe = P14C.OBSERVE, every = EVERY);
            backend = PottsDevices.device_backend(), trajectories = 2n, save_start = false,
            save_everystep = false
        )
        @test all(s -> string(s.retcode) == "Success", sol.u)
        # the volumes at R = 10: cytoplasm, nucleus and lamellipodium near their targets
        cell = 4 / 3 * π * 10^3
        targets = (vc = 0.8cell, vn = 0.15cell, vl = 0.05cell)
        for (s, v) in pairs(targets), r in sol.u
            @test isapprox(mean(getfield(r.observables, s)), v; rtol = 0.1)
        end
        rows = map(1:2) do j
            ks = ((j - 1) * n + 1):(j * n)
            P14C.analyze_set(
                [P14C.stationary(sol.u[k].observables, 0.05) for k in ks], EVERY
            ).row
        end
        cpu = [solo_runs(prob, μ, 6) for μ in μs]
        for (μ, d, c) in zip(μs, rows, cpu)
            @info "Dal-Castel, device batch and CPU" μ d.V_d c.V_d d.V_T c.V_T d.bias c.bias
            @test isapprox(d.V_d, c.V_d; rtol = 0.25)
            for (x, e) in ((:V_T, :V_T_se), (:bias, :bias_se))
                @test abs(d[x] - c[x]) < 4 * hypot(d[e], c[e])
            end
            @test abs(d.bias_y) < 4 * d.bias_y_se
            @test d.V_d > 3.0e-4                        # not two still cells that agree
        end
        @test rows[2].bias > 3 * rows[2].bias_se && rows[2].V_T > 3 * rows[2].V_T_se
        @test abs(rows[1].bias) < 4 * rows[1].bias_se
        if isdefined(Main, :DeviceIRScan)
            S = Main.DeviceIRScan
            res = filter(r -> !S.iscontrol(r[1]), Base.invokelatest(S.verdicts))
            @info "Dal-Castel, device IR" kernels = length(res)
            @test !isempty(res) && all(r -> isempty(r[2]) && isempty(r[3]), res)
        end
    end
end
