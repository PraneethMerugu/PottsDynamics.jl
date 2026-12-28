# Checkpoints and ensembles: a checkpoint holds its run's random stream, so an ensemble
# refuses one checkpoint for several trajectories, and continues each trajectory from a
# checkpoint of its own (`prob_func` with `remake(p; checkpoint)`), made from the solutions
# of the first part (`checkpoint(sol)`). The continued trajectories equal uninterrupted ones
# bit for bit: the model has copies without a volume term, divisions, removals and an event
# log, and runs the same in any order of the work items (ensemble_lifecycle_tests.jl).

@testsetup module CP_ensemble_checkpoint
using CorePotts, Test
using CorePotts: LatticeFields
using SciMLBase: SciMLBase, ReturnCode, solve, remake
export ec_error, ec_parts, ec_same, ec_problem

"""The error of `f()`, or `nothing`."""
function ec_error(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

"""An ensemble of `R` trajectories to MCS `n` in one part (`whole`), and in two parts, the
second from the checkpoints `cks` of the first (`rest`). `ens` runs both parts."""
function ec_parts(prob, alg, ens; R, half, n, first_ens = ens, kw...)
    long, short = remake(prob; tspan = (0, n)), remake(prob; tspan = (0, half))
    skw = (; trajectories = R, save_everystep = false, kw...)
    whole = solve(EnsembleProblem(long), alg, ens; skw...).u
    first_part = solve(EnsembleProblem(short), alg, first_ens; skw...).u
    cks = checkpoint.(first_part)
    resume = EnsembleProblem(
        long; prob_func = (p, ctx) -> remake(p; checkpoint = cks[ctx.sim_id])
    )
    return (; whole, cks, resume, rest = solve(resume, alg, ens; skw...).u)
end

# the counts that do not depend on how often the host read the state or launched kernels
ec_counts(s) = (
    s.mcs, s.attempts, s.committed,
    map(f -> getfield(s.lifecycle, f), fieldnames(typeof(s.lifecycle))),
)
"""Whether two runs ended in the same state, bit for bit, with the same counts."""
function ec_same(a, b)
    x, y = a.u[end], b.u[end]
    return a.t[end] == b.t[end] && x.ownership == y.ownership &&
        isequal(x.cell, y.cell) && isequal(x.site, y.site) && isequal(x.model, y.model) &&
        ec_counts(a.stats) == ec_counts(b.stats) && a.divisions == b.divisions
end

"""Copies without a volume term, with divisions, removals and cell serials."""
function ec_problem(pl_problem, el_rates, args...; rng, T)
    r = (0.0, 0.0, 0.0, 0.0)
    prob = pl_problem(rng, Lattice((36, 36)); n = 24, spare = 40, r, T)
    q = el_rates(prob, args...)
    return remake(q; p = merge(prob.p, (; λ = zero(T), dies = 0.02f0, divides = 0.05f0)))
end
end

@testitem "one checkpoint for several trajectories is refused" setup = [
    CP_batched, CP_ensemble_checkpoint,
] tags = [:corepotts, :sciml, :checkpoint] begin
    σ, kinds = blocks((40, 40), 5)
    prob = PottsProblem(
        GG, initial_state(σ, kinds), Lattice((40, 40)), (0, 8), gg_params(); seed = 3
    )
    alg = SequentialCPM(; proposal = Moore(1))
    integ = init(prob, alg)
    foreach(_ -> step!(integ), 1:3)
    ck = checkpoint(integ)
    whole = solve(prob, alg; save_everystep = false)
    calls = Threads.Atomic{Int}(0)
    count_calls(p, ctx) = (Threads.atomic_add!(calls, 1); p)
    plain = EnsembleProblem(prob; prob_func = count_calls)
    held = EnsembleProblem(remake(prob; checkpoint = ck))
    kw = (; save_everystep = false)
    @testset "$name" for (name, ens) in (
            "the default" => (), "EnsembleSerial" => (EnsembleSerial(),),
            "EnsembleThreads" => (EnsembleThreads(),),
            "EnsembleBatched" => (EnsembleBatched(),),
            "EnsembleBatched, fallback" => (EnsembleBatched(; fallback = true),),
            "EnsembleSplitThreads" => (SciMLBase.EnsembleSplitThreads(),),
        )
        errs = [
            ec_error() do
                solve(plain, alg, ens...; checkpoint = ck, trajectories = 3, kw...)
            end,
            # SciMLBase's batches of one trajectory do not hide it
            ec_error() do
                solve(
                    plain, alg, ens...; checkpoint = ck, trajectories = 3, batch_size = 1,
                    kw...
                )
            end,
            # the ensemble's own problem holds it, and no `prob_func` changes anything
            ec_error(() -> solve(held, alg, ens...; trajectories = 3, kw...)),
        ]
        for err in errs
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin("one `checkpoint` for 3 trajectories", msg)
            @test occursin("prob_func", msg) && occursin("remake(p; checkpoint", msg)
            # the way to independent replicates, and what it restarts
            @test occursin("u0 = ck.state, tspan = (ck.t, tend)", msg)
            @test occursin("fresh start", msg)
        end
    end
    # refused before any trajectory
    @test calls[] == 0
    # one trajectory continues the run, from either place
    @testset "one trajectory, $name" for (name, ens) in (
            "the default" => (), "EnsembleSerial" => (EnsembleSerial(),),
            "EnsembleThreads" => (EnsembleThreads(),),
            "EnsembleBatched, fallback" => (EnsembleBatched(; fallback = true),),
        )
        for sol in (
                solve(plain, alg, ens...; checkpoint = ck, trajectories = 1, kw...),
                solve(held, alg, ens...; trajectories = 1, kw...),
            )
            @test only(sol.u).t == [3, 8]
            @test ec_same(only(sol.u), whole)
        end
    end
    # `checkpoint = nothing` is no checkpoint, also over the problem's own, and the
    # trajectories are replicates
    for ens in (plain, held)
        r = solve(ens, alg; checkpoint = nothing, trajectories = 3, kw...).u
        @test all(s -> s.t == [0, 8], r)
        @test allunique(s.u[end].ownership for s in r)
    end
    # the way that the message names: new runs from the checkpoint's state
    fresh = remake(prob; u0 = ck.state, tspan = (ck.t, 8))
    r = solve(EnsembleProblem(fresh), alg; trajectories = 3, kw...).u
    @test all(s -> s.t == [3, 8] && s.u[1].ownership == ck.state.ownership, r)
    @test all(s -> s.stats.mcs == 5, r)
    @test allunique(s.u[end].ownership for s in r)
end

@testitem "a prob_func with a checkpoint: scans, own checkpoints, seeds" setup = [
    CP_batched, CP_ensemble_checkpoint,
] tags = [:corepotts, :sciml, :checkpoint] begin
    σ, kinds = blocks((40, 40), 5)
    prob = PottsProblem(
        GG, initial_state(σ, kinds), Lattice((40, 40)), (0, 8), gg_params(); seed = 3
    )
    alg = SequentialCPM(; proposal = Moore(1))
    kw = (; save_everystep = false)
    first_part = solve(
        EnsembleProblem(remake(prob; tspan = (0, 3))), alg; trajectories = 3, kw...
    )
    cks = checkpoint.(first_part.u)
    ck = cks[1]
    held = remake(prob; checkpoint = ck)
    run(e, ens) = solve(e, alg, ens; trajectories = 3, kw...).u
    @testset "$(nameof(typeof(ens)))" for ens in (EnsembleSerial(), EnsembleThreads())
        # a scan of a parameter from the problem's checkpoint: each run is the solo run
        temps = [5.0, 10.0, 20.0]
        hot(p, T) = remake(p; p = merge(p.p, (; T)))
        r = run(EnsembleProblem(held; prob_func = (p, c) -> hot(p, temps[c.sim_id])), ens)
        for (s, T) in zip(r, temps)
            @test s.t == [3, 8] && s.u[1].ownership == ck.state.ownership
            @test ec_same(s, solve(hot(prob, T), alg; checkpoint = ck, kw...))
        end
        @test allunique(s.u[end].ownership for s in r)
        # a checkpoint of its own for each trajectory, over the problem's
        own = EnsembleProblem(
            held; prob_func = (p, c) -> remake(p; checkpoint = cks[c.sim_id])
        )
        whole = run(EnsembleProblem(prob), ens)
        @test all(ec_same.(run(own, ens), whole))
        @test allunique(s.u[end].ownership for s in whole)

        # another seed or replica has no effect next to a checkpoint: refused
        @testset "$name" for (name, f) in (
                "seed" => (p, c) -> remake(p; checkpoint = ck, seed = 100 + c.sim_id),
                "replica" => (p, c) -> remake(p; checkpoint = ck, replica = 100 + c.sim_id),
                "seed" => (p, c) -> remake(p; seed = 100 + c.sim_id),
            )
            # the last one leaves the problem's checkpoint in place
            err = ec_error(() -> run(EnsembleProblem(held; prob_func = f), ens))
            while err isa Union{TaskFailedException, CompositeException}
                err = err isa CompositeException ? first(err.exceptions) :
                    err.task.exception
            end
            @test err isa ArgumentError
            @test occursin("the new $name would have no effect", sprint(showerror, err))
        end
        # the checkpoint's own seed and replica are no change
        same = EnsembleProblem(
            prob; prob_func = (p, c) -> begin
                k = cks[c.sim_id]
                remake(p; checkpoint = k, seed = k.seed, replica = k.replica)
            end
        )
        @test all(ec_same.(run(same, ens), whole))
        # a new seed without a checkpoint, from the checkpoint's state (as the message says)
        new = EnsembleProblem(
            held; prob_func = (p, c) -> remake(
                p; u0 = ck.state, tspan = (ck.t, 8), seed = 100 + c.sim_id,
                checkpoint = nothing
            )
        )
        @test allunique(s.u[end].ownership for s in run(new, ens))
    end
end

@testitem "checkpoint(sol) equals the integrator's checkpoint" setup = [
    CP_checkpoint, CP_ensemble_checkpoint,
] tags = [:corepotts, :checkpoint] begin
    alg = SequentialCPM()
    prob = everything_problem()
    whole = solve(prob, alg; save_everystep = false)
    short = remake(prob; tspan = (0, 12))
    sol = solve(short, alg; saveat = 5)
    ck = checkpoint(sol)
    integ = init(prob, alg)
    foreach(_ -> step!(integ), 1:12)
    ref = checkpoint(integ)
    for f in (:t, :seed, :replica, :repeat, :p, :fingerprint, :log, :format)
        @test isequal(getfield(ck, f), getfield(ref, f))
    end
    @test ck.state.ownership == ref.state.ownership && ck.state.cell == ref.state.cell
    @test ck.state.site == ref.state.site && ck.state.model == ref.state.model
    # a copy: neither the state nor the statistics are the solution's
    @test ck.state.ownership !== sol.u[end].ownership && ck.stats !== sol.stats
    # it continues to the end of a longer run, also through a file
    path = tempname()
    save_checkpoint(path, ck)
    for c in (ck, load_checkpoint(path))
        @test ec_same(solve(prob, alg; checkpoint = c, save_everystep = false), whole)
    end
    # a chain of parts: the statistics count from the first
    mid = solve(
        remake(prob; tspan = (0, 20), checkpoint = ck), alg; save_everystep = false
    )
    @test mid.stats.mcs == 20
    @test ec_same(
        solve(prob, alg; checkpoint = checkpoint(mid), save_everystep = false), whole
    )

    @testset "a run that ended early" begin
        stop(at) = DiscreteCallback((u, t, i) -> t == at, terminate!)
        nosave = (; save_everystep = false)
        a = solve(prob, alg; callback = stop(7), nosave...)
        @test a.retcode == ReturnCode.Terminated && checkpoint(a).t == 7
        @test ec_same(solve(prob, alg; checkpoint = checkpoint(a), nosave...), whole)
        # from a checkpoint that the problem holds
        b = solve(remake(prob; checkpoint = ck), alg; callback = stop(17), nosave...)
        @test checkpoint(b).t == 17
        @test ec_same(solve(prob, alg; checkpoint = checkpoint(b), nosave...), whole)
        c = solve(prob, alg; maxiters = 4, verbose = false, nosave...)
        @test c.retcode == ReturnCode.MaxIters && checkpoint(c).t == 4
        # from the keyword, the solution does not tell where its run began
        d = solve(prob, alg; checkpoint = ck, callback = stop(17), nosave...)
        @test ec_error(() -> checkpoint(d)) isa ArgumentError
    end
    @testset "a write after the last save is not in the solution" begin
        # (the limit that the docstring names)
        write!(i) = (fill!(i.u.site.c, 7.0); derivative_discontinuity!(i, true))
        cb = DiscreteCallback((u, t, i) -> t == 12, write!; save_positions = (true, false))
        i = init(short, alg; callback = cb, save_everystep = false)
        s = solve!(i)
        @test all(==(7.0), checkpoint(i).state.site.c)
        @test checkpoint(s).state.site.c == s.u[end].site.c == ref.state.site.c
    end
    @testset "refused: $name" for (name, bad) in (
            "`save_end = true`" => solve(prob, alg; saveat = [10], save_end = false),
            "`save_end = true`" => solve(
                prob, alg; saveat = Int[], save_start = false, save_everystep = false,
                save_end = false
            ),
            "`save_idxs`" => solve(prob, alg; saveat = 10, save_idxs = [:ownership]),
            "failed" => solve(
                prob, alg; save_everystep = false,
                callback = DiscreteCallback(
                    (u, t, i) -> t == 5, i -> terminate!(i, ReturnCode.Failure)
                )
            ),
        )
        err = ec_error(() -> checkpoint(bad))
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin(name, msg)
        # the integrator of a failed run is no way out
        @test occursin("checkpoint(integ)", msg) == (name != "failed")
    end
end

@testitem "each trajectory of an ensemble continues from its own checkpoint" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle, CP_ensemble_checkpoint,
] tags = [:corepotts, :sciml, :checkpoint, :lifecycle] begin
    using CorePotts: RandomSide
    prob = ec_problem(
        pl_problem, el_rates, RandomSide(), true, gg_delta_H, gg_commit!, gg_temperature,
        nothing; rng = Xoshiro(61), T = Float64
    )
    R, half, n = 5, 6, 14
    @testset "$(nameof(typeof(alg))), $(nameof(typeof(ens)))" for
        alg in (SequentialCPM(), CheckerboardCPM()),
            ens in (EnsembleSerial(), EnsembleThreads())

        x = ec_parts(prob, alg, ens; R, half, n)
        @test all(ck -> ck.t == half, x.cks)
        @test all(s -> s.t == [half, n], x.rest)
        @test all(ec_same.(x.rest, x.whole))
        # the runs differ, copy, and divide in both parts
        @test allunique(s.u[end].ownership for s in x.whole)
        @test all(s -> s.stats.accepted > 0, x.whole)
        @test sum(ck -> length(ck.log), x.cks) > 0
        @test any(s -> any(d -> d.mcs >= half, division_log(s)), x.rest)
    end
    # the batch's launches on the host (`solve` refuses a batch on the CPU)
    alg = CheckerboardCPM()
    long = remake(prob; tspan = (0, n))
    cks = ec_parts(prob, alg, EnsembleSerial(); R, half, n).cks
    from(ck) = remake(long; checkpoint = ck)
    x = el_compare(from.(cks), n - half)
    @test el_ok(x) && all(ig -> ig.t == n, x.B.integs)
    @test all(ig -> ig.stats.mcs == n, x.B.integs)
    # a batch has one clock: checkpoints at different MCS are refused, and
    # `EnsembleThreads()` takes them
    early = checkpoint(
        solve(remake(prob; tspan = (0, half - 2)), alg; save_everystep = false)
    )
    err = ec_error(() -> el_batch(from.([cks[1], early]), alg, CorePotts.CPU()))
    @test err isa CorePotts._BatchIneligible && occursin("another time span", err.msg)
    mixed = [early, cks[1]]
    e = EnsembleProblem(
        long; prob_func = (p, ctx) -> remake(p; checkpoint = mixed[ctx.sim_id])
    )
    sols = solve(e, alg, EnsembleThreads(); trajectories = 2, save_everystep = false).u
    @test [s.t for s in sols] == [[half - 2, n], [half, n]]
end

@testitem "EnsembleBatched: a notice names the implicit field solver once" setup = [
    CP_batched,
] tags = [:corepotts, :sciml] begin
    using CorePotts: LatticeFields
    P = LatticeFields.Problems
    notice = CorePotts._unbatched_field_notice
    order(algs...) = Phases(;
        after_mcs = ntuple(i -> stub_field_phase(algs[i]), length(algs))
    )
    @testset "$(nameof(typeof(a)))" for a in
        (P.BackwardEuler(), P.CrankNicolson(), P.BDF2(), P.QuasiSteady())
        rec = (:info, Regex("$(nameof(typeof(a))).*EnsembleThreads\\(\\)"))
        # once per logger, so once per session
        @test_logs rec begin
            @test notice(order(a))
            @test notice(order(P.ExplicitEuler(), a))
        end
    end
    # no notice for explicit fields, and none without fields
    @test_logs (@test !notice(order(P.ExplicitEuler())))
    @test_logs (@test !notice(Phases()))
end

@testitem "checkpoints of an ensemble on the device: batched resume" setup = [
    CP_lifecycle_pipeline, CP_ensemble_lifecycle, CP_ensemble_checkpoint,
] tags = [:corepotts, :sciml, :checkpoint, :gpu, :device, :gpu_only] begin
    using StaticArrays: SMatrix
    using CorePotts: RandomSide
    include(joinpath(pkgdir(CorePotts), "test", "shared", "ensemble_fields.jl"))
    backend = PottsDevices.device_backend()
    float64_ok = LatticeFields.Exec.supports(backend, Float64)
    σ, kinds = blocks((96, 96), 6)
    free = PottsProblem(
        CPMFunction(gg_delta_H; temperature = gg_temperature), initial_state(σ, kinds),
        Lattice((96, 96)), (0, 20),
        (; J = SMatrix{3, 3, Float32}(gg_params().J), λ = 0.0f0, V0 = 36.0f0, T = 10.0f0);
        seed = 2
    )
    events = ec_problem(
        pl_problem, el_rates, RandomSide(), true, gg_delta_H, gg_commit!, gg_temperature,
        nothing; rng = Xoshiro(61), T = Float32
    )
    field = first(chemo_problem((64, 60), 1; float64_ok))
    R, half, n = 8, 6, 14
    @testset "$name" for (name, prob, alg) in (
            ("copies", free, CheckerboardCPM(; proposal = Moore(1))),
            ("copies, divisions and removals", events, CheckerboardCPM()),
            ("an explicit field", field, CheckerboardCPM(; proposal = Moore(1))),
        )
        x = ec_parts(prob, alg, EnsembleBatched(); R, half, n, backend)
        @test all(ck -> ck.t == half, x.cks)
        @test all(ec_same.(x.rest, x.whole))
        @test allunique(s.u[end].ownership for s in x.whole)
        kw = (; backend, trajectories = R, save_everystep = false)
        # the same checkpoints as solo runs, uninterrupted and continued
        for ens in (EnsembleSerial(), EnsembleThreads())
            @test all(ec_same.(solve(x.resume, alg, ens; kw...).u, x.whole))
        end
        long = EnsembleProblem(remake(prob; tspan = (0, n)))
        solo = solve(long, alg, EnsembleSerial(); kw...)
        @test all(ec_same.(solo.u, x.whole))
        name == "copies, divisions and removals" &&
            @test any(s -> any(d -> d.mcs >= half, division_log(s)), x.rest)

        # one checkpoint: one trajectory in a batch, not several
        one = solve(
            long, alg, EnsembleBatched(); backend, trajectories = 1, save_everystep = false,
            checkpoint = x.cks[1]
        )
        @test ec_same(only(one.u), x.whole[1])
        err = ec_error() do
            solve(long, alg, EnsembleBatched(); kw..., checkpoint = x.cks[1])
        end
        @test err isa ArgumentError && occursin("prob_func", err.msg)
        # different MCS
        short = remake(prob; tspan = (0, half - 2))
        early = checkpoint(solve(short, alg; backend, save_everystep = false))
        mixed = [x.cks[1:(end - 1)]; early]
        e = EnsembleProblem(
            long.prob; prob_func = (p, ctx) -> remake(p; checkpoint = mixed[ctx.sim_id])
        )
        err = ec_error(() -> solve(e, alg, EnsembleBatched(); kw...))
        @test err isa ArgumentError && occursin("another time span", err.msg)
        @test occursin("EnsembleThreads()", err.msg)
    end
end
