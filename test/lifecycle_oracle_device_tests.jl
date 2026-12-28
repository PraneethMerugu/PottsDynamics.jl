# The lifecycle tracker oracle (#213) on the device: `CheckerboardCPM` in Float32 (the
# device float; `SequentialCPM` runs on the host only). Each run is compared with the
# recount from its own σ, never with a CPU run (D-359, D-370).

@testitem "lifecycle oracle on the device: cell events and retirement" setup = [
    LifecycleOracleSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM(; proposal = Moore(1))
    @testset "$name, $(lat[1])" for name in (:life, :deferred, :retire), lat in LATTICES
        broken = known_broken(name, Float32)
        check_oracle(name, lat, alg; backend, T = Float32, broken)
    end
end

@testitem "lifecycle oracle on the device: clusters and @convert_sites" setup = [
    LifecycleOracleSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM(; proposal = Moore(1))
    @testset "$name, $(lat[1])" for name in (:cluster, :convert, :chain), lat in LATTICES
        broken = known_broken(name, Float32)
        check_oracle(name, lat, alg; backend, T = Float32, broken)
    end
end

@testitem "lifecycle oracle on the device: @create, declared trackers, the store" setup = [
    LifecycleOracleSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM(; proposal = Moore(1))
    @testset "$name, $(lat[1])" for name in (:create, :declared), lat in LATTICES
        broken = known_broken(name, Float32)
        check_oracle(name, lat, alg; backend, T = Float32, broken)
    end
    @testset "the per-pair store without the lifecycle, $(lat[1])" for lat in LATTICES
        res = store_run(lat, alg; backend, T = Float32)
        @test any(!=(0), res.cells[end].pair_cell)
        @test all(s -> s.pairs === true && isempty(failing(s)), res.stages)
    end
end

@testitem "lifecycle oracle on the device: the per-pair store with events" setup = [
    LifecycleOracleSetup,
] tags = [:potts, :gpu, :device] begin
    using PottsDynamics
    # the store under the lifecycle and the conversion passes (#215)
    backend = PottsDevices.device_backend()
    alg = CheckerboardCPM(; proposal = Moore(1))
    @testset "$name, $(lat[1])" for (name, lat) in (
            (:life, LATTICES[1]), (:retire, LATTICES[1]), (:retire, LATTICES[2]),
            (:cluster, LATTICES[1]), (:convert, LATTICES[1]), (:chain, LATTICES[2]),
            (:create, LATTICES[1]), (:declared, LATTICES[3]), (:moves, LATTICES[3]),
        )
        check_pair_store(name, lat, alg; backend, T = Float32)
    end
end
