# `boundary_normal` and `offset(n)` on the device, in Float32: the values at every site
# against a recount on the host, exact zeros on a hexagonal lattice, a drive at the
# source, a batch, and the bytes of a warm step. The CPU oracle is
# boundary_normal_tests.jl; the suite's last item scans the IR of these kernels for
# `double`.

@testitem "boundary_normal on the device: values, batches and warm steps" setup = [
    GpuSetup, BoundaryNormalSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    KA = CorePotts.KernelAbstractions
    backend = PottsDevices.device_backend()
    @potts_model BNDevice begin
        @structural_parameters begin
            dims = (48, 48)
            geometry = Square()
            reach = 3
            still = false
        end
        @kinds medium cell
        @parameters μ = 4.0
        @variables begin
            n(site)[1:length(dims)] = zeros(length(dims))
            g(site) = 0.0
            m(cell) = 0.0
        end
        @lattice Lattice(dims; geometry, neighborhood = NeighborOrder(2))
        @neighborhoods ball = EuclideanBall(reach)
        @energy begin
            cells => (volume - 36.0)^2
            contacts => 2.0
        end
        @drive copy => ifelse(new != 0, -μ * boundary_normal(source; reach)[1], 0.0)
        if still
            @constraint mcs < 0
        end
        @after_mcs begin
            n ~ boundary_normal(; reach)
            g ~ sum(offset(s)[1] for s in ball(site) if owner[s] != owner)
            m ~ integral(boundary_normal(; reach)[2]^2)
        end
        @sweep Metropolis(; temperature = 8.0)
    end
    cases = (
        ("2D, reach 3", (48, 48), Square(), 3),
        ("hexagonal, reach 3", (48, 48), Hexagonal(), 3),
        ("3D, reach 2", (24, 24, 24), Square(), 2),
        ("3D, reach 3", (24, 24, 24), Square(), 3),
        ("3D, reach 4", (24, 24, 24), Square(), 4),
    )
    @testset "$name" for (name, dims, geometry, reach) in cases
        N, hex = length(dims), geometry isa Hexagonal
        σ0 = boxes(dims, N == 2 ? 6 : 4, N == 2 ? 2 : 1)
        sys = BNDevice(; name = :m, dims, geometry, reach)
        still = BNDevice(; name = :m, dims, geometry, reach, still = true)
        held(σ) = [ownership => σ, PottsDynamics.kind => fill(:cell, maximum(σ0))]
        prob = PottsProblem(sys, start(σ0), (0, 6); seed = 3, T = Float32)
        solo = solve(prob, CheckerboardCPM(); backend, save_everystep = false)
        ens = solve(
            EnsembleProblem(prob; prob_func = (q, ctx) -> remake(q; seed = ctx.sim_id)),
            CheckerboardCPM(), EnsembleBatched(); backend, trajectories = 4,
            save_everystep = false
        )
        zeros_ = 0
        for sol in (solo, ens.u...)
            @test Symbol(sol.retcode) === :Success
            u = sol.u[end]
            σ = Array(u.ownership)
            @test σ != σ0
            want = recount(σ, reach; hex)
            got = vector(u, :n, N)
            @test eltype(got) === NTuple{N, Float32}
            @test maxerr(got, want) < 1.0e-6
            # an exact zero of the integers is an exact zero here
            @test all(map((a, b) -> all(iszero, a) == all(iszero, b), got, want))
            zeros_ += count(v -> all(iszero, v), want)
            live = findall(>(0), Array(u.cell.volume))
            per = [sum(want[I][2]^2 for I in findall(==(c), σ)) for c in live]
            @test Array(u.cell.m)[live] ≈ per rtol = 1.0e-5
            # `offset` sums: no net force, and the host's sums of the same state
            g = Float64.(Array(u.site.g))
            @test abs(sum(g)) < 1.0e-6 * max(1.0, sum(abs, g))
            # a batch member and a solo run with the same cells have the same normals, bit
            # for bit (the trajectories themselves can differ on ROCm)
            again = solve(
                PottsProblem(still, held(σ), (0, 1); T = Float32), CheckerboardCPM();
                backend, save_everystep = false
            ).u[end]
            @test Array(again.ownership) == σ && vector(again, :n, N) == got
        end
        @test zeros_ > 0
        integ = init(prob, CheckerboardCPM(); backend, save_everystep = false)
        foreach(_ -> step!(integ), 1:4)
        KA.synchronize(backend)
        @test minimum(call_allocated(step!, integ) for _ in 1:10) == 0
    end
    # random hexagonal patterns: many sums cancel, and none may give a direction
    σ = Int32.(boxes((48, 48), 1, 0))
    σ .= mod.(σ .* Int32(7) .+ fld.(σ, Int32(5)), Int32(4))
    @potts_model BNFrozen begin
        @kinds medium cell
        @variables n(site)[1:2] = zeros(2)
        @lattice Lattice((48, 48); geometry = Hexagonal(), neighborhood = NeighborOrder(1))
        @energy cells => (volume - 36.0)^2
        @constraint mcs < 0
        @after_mcs n ~ boundary_normal()
        @sweep Metropolis(; temperature = 1.0)
    end
    prob = PottsProblem(BNFrozen(; name = :m), start(σ), (0, 1); seed = 1, T = Float32)
    u = solve(prob, CheckerboardCPM(); backend).u[end]
    want = recount(σ; hex = true)
    cancel = findall(v -> all(iszero, v), want)
    @test length(cancel) > 20
    @test all(I -> vector(u, :n, 2)[I] === (0.0f0, 0.0f0), cancel)
    @test maxerr(vector(u, :n, 2), want) < 1.0e-6
end

@testitem "boundary_normal on the device: gates and neighbor writes" setup = [
    GpuSetup, BoundaryNormalSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    backend = PottsDevices.device_backend()
    @testset "$gate, $(length(dims))D" for gate in (:constraint, :temperature),
            dims in ((48, 24), (48, 12, 12))
        @test moved(slab_moves(gate, CheckerboardCPM(); dims, T = Float32, backend))
    end
end
