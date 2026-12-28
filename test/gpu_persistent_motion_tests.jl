# `PersistentMotion` on the device (#216): the polarity of a Float32 CheckerboardCPM run
# against the oracle that reads σ alone. The CPU items are
# lib/PottsModels/test/persistent_motion_tests.jl.

@testitem "PersistentMotion on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    using PottsModels: PersistentMotion
    include(
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test", "shared",
            "persistent_walkers.jl"
        )
    )
    backend = PottsDevices.device_backend()
    prob = walkers(; T = Float32, seed = 2)
    sol = solve(prob, CheckerboardCPM(); backend, saveat = 1)
    @test Symbol(sol.retcode) === :Success
    @test polarity_error(sol, 0.8) < 1.0e-4
    @test all(>=(1), seam_jumps(sol))                   # a centroid crossed each boundary
    @test polarity_error(sol, 0.5) > 1.0e-2             # control: another memory
end
