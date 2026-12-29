# `Bending` on the device: the lockless CheckerboardCPM in Float32, with the relation of
# weights read in the contact loop. The energy of the final state against the CPU, the
# summed ΔH of the committed copies, the volumes and the host bytes of a warm step. The CPU
# oracle is bending_tests.jl; the suite's last item scans the device IR for `double`.

@testitem "bending on the device: energy, volumes and ΔH bookkeeping" setup = [
    GpuSetup, BendingSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    backend = PottsDevices.device_backend()
    KA = CorePotts.KernelAbstractions
    @testset "$geo, reach $reach" for (geo, reach) in TABLES
        kw = (; geometry = GEOMETRY[geo], reach, track = (:energy_change,), tspan = (0, 60))
        host = on_tissue(BDBending; kw...)
        dev = on_tissue(BDBending; T = Float32, kw...)
        # one trajectory, then a batch of them (`EnsembleBatched`, the default on ROCm)
        solo = solve(dev, CheckerboardCPM(); backend, save_everystep = false)
        ens = solve(
            EnsembleProblem(dev; prob_func = (q, ctx) -> remake(q; seed = ctx.sim_id)),
            CheckerboardCPM(), EnsembleBatched(); backend, trajectories = 4,
            save_everystep = false
        )
        for (name, sol) in ("solo" => solo, ("batched $r" => ens.u[r] for r in 1:4)...)
            @test Symbol(sol.retcode) === :Success
            u = sol.u[end]
            σ = Array(u.ownership)
            @test σ != tissue()
            @test Array(u.cell.volume)[1:36] == [count(==(c), σ) for c in 1:36]
            # the same state on the CPU: total energy in Float64, and the bending part
            # against the sum over the bonds of each cell
            v = on_tissue(BDBending; σ, kw...)
            @test total_energy(host, u) ≈ total_energy(v) rtol = 1.0e-12
            @test Float64(total_energy(dev, u)) ≈ total_energy(v) rtol = 1.0e-5
            @test bending(v) ≈ per_cell(c -> 75.0, σ, geo, reach) rtol = 1.0e-10
        end
        # The summed ΔH of the commits. Two concurrent copies are farther apart than the
        # reach, so the bending and contact terms are exact at the default region. The
        # volume term is not (λ = 0 here): copies of one cell in flight read its volume
        # live (D-370). With `region = 3` they are more than a cell apart, and
        # all terms are.
        for (name, alg, p) in (
                ("no volume term", CheckerboardCPM(), [:λ => 0.0]),
                ("all terms", CheckerboardCPM(; region = 3), Pair{Symbol, Float64}[]),
            )
            h, d = remake(host; p), remake(dev; p)
            sol = solve(d, alg; backend, save_everystep = false)
            dH = total_energy(h, sol.u[end]) - total_energy(h)
            err = sol.stats.accepted_energy_change - dH
            @info "bending on the device: the energy bookkeeping" geo reach name dH err
            # at most 0.0004 over 20 MCS on square lattices on ROCm (gfx1151)
            @test abs(err) <= 0.01
        end
        integ = init(dev, CheckerboardCPM(); backend, save_everystep = false)
        foreach(_ -> step!(integ), 1:10)
        KA.synchronize(backend)
        @test minimum(call_allocated(step!, integ) for _ in 1:10) == 0
    end
end
