# `TerminatePhase` with the other ends of a run: a batch's stop rule, and a fatal status
# word. Its own semantics are tested through `@terminate` (test/terminate_tests.jl).

@testitem "TerminatePhase and a stop rule in one batch (host)" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    include(joinpath(pkgdir(CorePotts), "test", "shared", "terminate.jl"))
    # a phase that ends a trajectory shortens the list of the running ones: it must not
    # bring back a trajectory that the rule ended before
    alg = CheckerboardCPM()
    for (group, fuse) in ((0, 1), (64, 8), (16, 4))
        probs = terminate_problems(TERMINATE_ENDS)
        B = host_batch(
            probs, alg; group, fuse, observe = (; medium = terminate_medium()),
            stop = stop_rule
        )
        @test B.polls
        @test terminate_batch_wrong(B, probs, alg) == Int[]
    end
end

@testitem "TerminatePhase and a stop rule in one batch on the device" setup = [
    CP_contact_pairs,
] tags = [:corepotts, :sciml, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        include(joinpath(pkgdir(CorePotts), "test", "shared", "terminate.jl"))
        backend = PottsDevices.device_backend()
        alg = CheckerboardCPM()
        probs = terminate_problems(TERMINATE_ENDS; T = Float32)
        B = CorePotts._batch_build(
            probs, alg; backend, save_start = false, save_everystep = false,
            save_end = false, observe = (; medium = terminate_medium()), stop = stop_rule
        )
        @test terminate_batch_wrong(B, probs, alg; backend) == Int[]
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end

@testitem "TerminatePhase does not hide a full row of the contact pairs" setup = [
    CP_contact_pairs,
] tags = [:corepotts, :contact_pairs] begin
    quiet = (; save_start = false, save_everystep = false)
    for alg in (SequentialCPM(), CheckerboardCPM())
        s = init(cp_overflow_problem(7), alg; quiet...)
        @test_logs (:warn, r"degree") step!(s, 30)
        full = s.t                               # the MCS that filled a row
        function ends_at(e)
            at_e(st, p, ctx, key, mcs) = mcs + 1 == e
            return cp_overflow_problem(7; terminate = at_e)
        end
        # the condition holds in that MCS: the run failed
        sol = @test_logs (:warn, r"degree") solve(ends_at(full), alg; quiet...)
        @test (sol.t[end], sol.retcode) == (full, ReturnCode.Failure)
        # control: it holds before
        sol = @test_logs solve(ends_at(full - 1), alg; quiet...)
        @test (sol.t[end], sol.retcode) == (full - 1, ReturnCode.Terminated)
    end
end

@testitem "TerminatePhase does not hide a full row on the device" setup = [
    CP_contact_pairs,
] tags = [:corepotts, :contact_pairs, :gpu, :device, :gpu_only] begin
    if PottsDevices.on_device()
        backend = PottsDevices.device_backend()
        alg = CheckerboardCPM(; region = 1)
        quiet = (; backend, save_start = false, save_everystep = false, save_end = false)
        at20(st, p, ctx, key, mcs) = mcs + 1 == 20
        # a loop of `step!`: no host read before the condition holds, at MCS 20
        integ = init(cp_overflow_problem(7; T = Float32, terminate = at20), alg; quiet...)
        @test_logs (:warn, r"degree") match_mode = :any step!(integ, 30)
        @test integ.t == 20 && integ.retcode == ReturnCode.Failure
        # control: rows that never fill
        integ = init(cp_overflow_problem(16; T = Float32, terminate = at20), alg; quiet...)
        step!(integ, 30)
        @test integ.t == 20 && integ.retcode == ReturnCode.Terminated
        # a batch
        sol = @test_logs (:warn, r"degree") match_mode = :any solve(
            SciMLBase.EnsembleProblem(
                cp_overflow_problem(7; T = Float32, terminate = at20)
            ), alg, EnsembleBatched(); trajectories = 2, quiet...
        )
        @test all(s -> s.retcode == ReturnCode.Failure, sol.u)
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end
