# Frames written to disk during a run (`FrameWritingCallback`, `FrameFile`) and read back
# lazily (`PottsFrames`): read-back equals the in-memory saves, also when the writer is
# slower than the run, writer failures surface, the frames survive a failure, an interrupt
# and (up to the last checkpoint) a killed process, a custom writer works, and the reader
# indexes by frame and by MCS. Each property has a negative control.

@testsetup module CP_frames
using Test, CorePotts, StaticArrays, Random, JLD2
using SciMLBase: SciMLBase, ReturnCode
include("shared/gg_model.jl")
# PottsDevices: the device of the GPU group (test/shared/devices.jl)
include(joinpath(@__DIR__, "..", "..", "..", "test", "shared", "devices.jl"))

# a Graner–Glazier run with a site and a model array that the frames must carry too
function frames_problem(; seed = 3, tf = 40)
    σ, kinds = blocks((40, 40), 6)
    st = initial_state(
        σ, kinds; site = (; c = rand(MersenneTwister(1), Float32, 40, 40)),
        model = (; m = [2.5])
    )
    return PottsProblem(
        GG, st, Lattice((40, 40)), (0, tf), gg_params(); contact = Moore(1), seed
    )
end

leaves(u::CPMState) = (
    u.ownership, values(u.cell)..., values(u.site)..., values(u.model)...,
    values(u.history)...,
)
# two states hold the same arrays under the same names
function same_state(a::CPMState, b::CPMState)
    return keys(a.cell) == keys(b.cell) && keys(a.site) == keys(b.site) &&
        keys(a.model) == keys(b.model) && all(map(isequal, leaves(a), leaves(b)))
end
function same_states(fr, sol)
    return fr.t == sol.t && all(same_state(fr[i], sol[i]) for i in eachindex(sol.t))
end

# a writer that fails once, at the frame of MCS `fail_at`, else writes to a new FrameFile
# at `path` for each run
mutable struct FailingWriter <: AbstractFrameWriter
    path::String
    fail_at::Int
    file::Union{Nothing, FrameFile}
end
FailingWriter(path, fail_at) = FailingWriter(path, fail_at, nothing)
function CorePotts.open_frames!(w::FailingWriter, u)
    w.file = FrameFile(w.path)
    return open_frames!(w.file, u)
end
function CorePotts.write_frame!(w::FailingWriter, t, u)
    t == w.fail_at && (w.fail_at = -1; error("disk full at MCS $t"))
    return write_frame!(w.file, t, u)
end
Base.close(w::FailingWriter) = close(w.file)

# a writer slower than the run (`delay` s per frame) that keeps a copy of each frame, or,
# with `copy = false`, the buffer itself; it fails at the frame of MCS `fail_at`
mutable struct SlowFrames <: AbstractFrameWriter
    delay::Float64
    copy::Bool
    fail_at::Int
    t::Vector{Int}
    u::Vector{Any}
end
SlowFrames(; delay = 0.02, copy = true, fail_at = -1) =
    SlowFrames(delay, copy, fail_at, Int[], Any[])
CorePotts.open_frames!(w::SlowFrames, u) = (empty!(w.t); empty!(w.u); nothing)
function CorePotts.write_frame!(w::SlowFrames, t, u)
    sleep(w.delay)
    t == w.fail_at && error("slow writer failed at MCS $t")
    push!(w.t, t)
    push!(w.u, w.copy ? deepcopy(u) : u)
    return nothing
end
CorePotts.frame_times(w::SlowFrames) = w.t
CorePotts.read_frame(w::SlowFrames, i) = w.u[i]

# a callback that copies the frame directory `dir` to `copy` at MCS `at`, once the writer
# task has had time to write the frames sent so far (a snapshot of a run that is killed)
function snapshot_at(at, dir, copy)
    function affect!(integ)
        sleep(0.5)
        cp(dir, copy; force = true)
        return nothing
    end
    return DiscreteCallback((u, t, i) -> t == at, affect!; save_positions = (false, false))
end

# an in-memory writer and reader
mutable struct MemoryFrames <: AbstractFrameWriter
    t::Vector{Int}
    u::Vector{Any}
    opened::Int
    closed::Int
end
MemoryFrames() = MemoryFrames(Int[], Any[], 0, 0)
CorePotts.open_frames!(w::MemoryFrames, u) = (empty!(w.t); empty!(w.u); w.opened += 1)
function CorePotts.write_frame!(w::MemoryFrames, t, u)
    push!(w.t, t)
    push!(w.u, deepcopy(u))
    return nothing
end
Base.close(w::MemoryFrames) = (w.closed += 1; nothing)
CorePotts.frame_times(w::MemoryFrames) = w.t
CorePotts.read_frame(w::MemoryFrames, i) = w.u[i]

struct NoMethodsWriter <: AbstractFrameWriter end

# a run with every kind of leaf that a region treats: site arrays, a coarse site array, a
# cell matrix, a model array and the history of a site and of a cell array
function region_problem(dims::NTuple{N}; F = Float64, tf = 6) where {N}
    σ, kinds = blocks(dims, 3)
    rng = MersenneTwister(1)
    c, n = rand(rng, Float32, dims), length(kinds)
    st = initial_state(
        σ, kinds;
        site = (; c, mark = rand(rng, Bool, dims), coarse = rand(rng, Float32, 4, 4)),
        shapes = (; coarse = (4, 4)), cell = (; w = rand(rng, Float32, 2, n)),
        model = (; m = F[2.5]),
        history = (;
            c_hist = CorePotts.history_buffer(c, 2),
            v_hist = CorePotts.history_buffer(zeros(Int32, n), 2),
        )
    )
    phases = Phases(;
        end_mcs = (
            SitePhase((st, p, ctx, key, mcs, i) -> (st.site.c[i] *= 0.9f0; nothing)),
            HistoryPush(:c_hist => (:site, :c)), HistoryPush(:v_hist => (:cell, :volume)),
        )
    )
    f = CPMFunction(gg_delta_H; temperature = gg_temperature, phases)
    return PottsProblem(
        f, st, Lattice(dims), (0, tf), gg_params(F); contact = Moore(1), seed = 3
    )
end

# the saved state `u` with each lattice-shaped leaf indexed by `region`: the oracle
function cut_state(u::CPMState, region)
    cut(a) = collect(view(a, region...))
    σ = u.ownership === nothing ? nothing : cut(u.ownership)
    site = NamedTuple{keys(u.site)}(
        map(k -> k === :coarse ? u.site[k] : cut(u.site[k]), keys(u.site))
    )
    history = NamedTuple{keys(u.history)}(
        map(keys(u.history)) do k
            a = u.history[k]
            k === :c_hist ? collect(view(a, region..., :)) : a
        end
    )
    return CPMState(σ, u.cell; site, model = u.model, history)
end
# same names, types, shapes and bits
function same_region(a::CPMState, b::CPMState)
    return same_state(a, b) &&
        map(typeof, leaves(a)) == map(typeof, leaves(b)) &&
        all(map((x, y) -> x === y || size(x) == size(y), leaves(a), leaves(b)))
end

# regions of a 2D and of a 3D lattice of 16 sites per axis, and whether `ownership` is one
# run of memory
const REGIONS_2D = (
    ((:, 4:12), true), ((:, 5), true), ((3:9, 7), true), ((5, 6), true), ((:, :), true),
    ((1:16, 2:3), true), ((10:15, 10:15), false), ((8, :), false),
    ((1:4:16, 2:3:16), false), ((:, 1:2:16), false),
)
const REGIONS_3D = (
    ((:, :, 8), true), ((:, :, 4:12), true), ((:, 3:5, 8), true),
    ((1:2:16, 1:2:16, 1:2:16), false), ((8, :, :), false), ((:, 8, :), false),
    ((2:9, 5, 1:5:16), false),
)

include("shared/export_all.jl")
end

@testitem "frames: read-back equals the in-memory saves" setup = [CP_frames] tags = [
    :corepotts,
] begin
    prob = frames_problem()
    mktempdir() do dir
        path = joinpath(dir, "run.jld2")
        cb = FrameWritingCallback(FrameFile(path); saveat = 10)
        sol = solve(prob, SequentialCPM(); saveat = 10, callback = cb)
        @test sol.t == [0, 10, 20, 30, 40]
        frames = PottsFrames(path)
        @test same_states(frames, sol)
        @test frames[1].site.c == prob.u0.site.c
        close(frames)
        # every MCS (the callback's default, as `solve`'s)
        cb = FrameWritingCallback(FrameFile(path))
        sol = solve(prob, SequentialCPM(); callback = cb)
        frames = PottsFrames(path)
        @test frames.t == collect(0:40)
        @test same_states(frames, sol)
        close(frames)
        # a few leaves only
        cb = FrameWritingCallback(FrameFile(path); saveat = 20, save_idxs = [:ownership])
        sol = solve(
            prob, SequentialCPM(); saveat = 20, save_idxs = [:ownership], callback = cb
        )
        frames = PottsFrames(path)
        @test same_states(frames, sol)
        @test isempty(frames[end].cell)
        close(frames)
        # negative control: another seed's frames differ from these saves
        cb = FrameWritingCallback(FrameFile(path); saveat = 20, save_idxs = [:ownership])
        solve(
            remake(prob; seed = 4), SequentialCPM(); save_everystep = false, callback = cb
        )
        frames = PottsFrames(path)
        @test frames.t == sol.t
        @test !same_states(frames, sol)
        close(frames)
    end
end

@testitem "frames: the callback leaves the solution's saving as it was" setup = [
    CP_frames,
] tags = [:corepotts] begin
    prob = frames_problem(; tf = 12)
    mktempdir() do dir
        cb = FrameWritingCallback(FrameFile(joinpath(dir, "a.jld2")); saveat = 4)
        # the default saves every MCS (SciML's `save_everystep = isempty(saveat)`)
        @test solve(prob, SequentialCPM(); callback = cb).t == collect(0:12)
        cb = FrameWritingCallback(FrameFile(joinpath(dir, "b.jld2")); saveat = 4)
        sol = solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        @test sol.t == [0, 12]
        # negative control: a callback that fires at the same MCS and saves (the default
        # `save_positions`) adds saves, which the check above would see
        saving = DiscreteCallback((u, t, i) -> t % 4 == 0, i -> nothing)
        @test count(
            ==(4), solve(
                prob, SequentialCPM(); save_everystep = false, callback = saving
            ).t
        ) == 2
    end
end

@testitem "frames: a writer failure surfaces and the file stays valid" setup = [
    CP_frames,
] tags = [:corepotts] begin
    prob = frames_problem()
    mktempdir() do dir
        path = joinpath(dir, "run.jld2")
        cb = FrameWritingCallback(FailingWriter(path, 20); saveat = 10)
        err = try
            solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
            nothing
        catch e
            e
        end
        @test err isa FrameWriteError
        @test occursin("disk full at MCS 20", sprint(showerror, err))
        # the frames before the failure, in a closed file
        frames = PottsFrames(path)
        @test frames.t == [0, 10]
        @test frames[2].ownership isa Matrix{Int32}
        close(frames)
        # the same callback writes the next run (its writer fails only once)
        @test solve(prob, SequentialCPM(); save_everystep = false, callback = cb).retcode ==
            ReturnCode.Success
        frames = PottsFrames(path)
        @test frames.t == [0, 10, 20, 30, 40]
        close(frames)
        # negative control: a writer that fails at an MCS without a frame raises nothing
        cb = FrameWritingCallback(FailingWriter(path, 25); saveat = 10)
        @test solve(prob, SequentialCPM(); save_everystep = false, callback = cb).retcode ==
            ReturnCode.Success
    end
end

@testitem "frames: the file is valid after a failed or interrupted run" setup = [
    CP_frames,
] tags = [:corepotts] begin
    prob = frames_problem()
    mktempdir() do dir
        path = joinpath(dir, "run.jld2")
        for (ex, T) in (
                (InterruptException(), InterruptException), (
                    ErrorException("x"),
                    ErrorException,
                ),
            )
            boom = DiscreteCallback((u, t, i) -> t == 25, i -> throw(ex))
            cb = FrameWritingCallback(FrameFile(path); saveat = 10)
            @test_throws T solve(
                prob, SequentialCPM(); save_everystep = false,
                callback = CallbackSet(cb, boom)
            )
            frames = PottsFrames(path)
            @test frames.t == [0, 10, 20]
            close(frames)
        end
        # negative control: the files of a writer that is not closed hold no frames
        w = FrameFile(path)
        open_frames!(w, prob.u0)
        write_frame!(w, 0, prob.u0)
        @test_throws ArgumentError PottsFrames(w)       # (this writer is still writing)
        copy = joinpath(dir, "copy")
        cp(path, copy)
        frames = @test_logs (:warn, r"last segment") PottsFrames(copy)
        @test isempty(frames.t)
        close(w)
        frames = PottsFrames(w)
        @test frames.t == [0]
        close(frames)
    end
end

@testitem "frames: a killed run keeps the frames up to its last checkpoint" setup = [
    CP_frames,
] tags = [:corepotts] begin
    prob = frames_problem(; tf = 12)
    mktempdir() do dir
        path = joinpath(dir, "run")
        early, late = joinpath(dir, "early"), joinpath(dir, "late")
        # every MCS, a segment closed every 3 frames; byte copies of the open run's files
        # at MCS 1 (frames 0 and 1, no segment closed) and at MCS 7 (frames 0–7: 2 segments
        # closed, frames 6 and 7 in the open one), as a killed process would leave them
        cb = FrameWritingCallback(FrameFile(path; checkpoint = 3))
        sol = solve(
            prob, SequentialCPM();
            callback = CallbackSet(
                cb, snapshot_at(1, path, early), snapshot_at(7, path, late)
            )
        )
        frames = @test_logs (:warn, r"last segment") PottsFrames(late)
        @test frames.t == 0:5
        @test all(same_state(frames[i], sol[i]) for i in 1:6)
        close(frames)
        # the finished run holds every frame, in 5 segments
        frames = PottsFrames(path)
        @test same_states(frames, sol)
        @test count(endswith(".jld2"), readdir(path)) == 5
        close(frames)
        # negative control: before the first checkpoint, no frame survives
        frames = @test_logs (:warn, r"last segment") PottsFrames(early)
        @test isempty(frames.t)
        @test_throws ArgumentError FrameFile(path; checkpoint = 0)
    end
end

@testitem "frames: a writer slower than the run" setup = [CP_frames] tags = [
    :corepotts,
] begin
    prob = frames_problem(; tf = 20)
    # both buffers are busy at every MCS, and the run waits for the writer: the frames still
    # equal the saves, so no buffer is reused before its frame is written
    w = SlowFrames()
    sol = solve(prob, SequentialCPM(); callback = FrameWritingCallback(w))
    @test same_states(PottsFrames(w), sol)
    # a slow writer that fails while the run waits for a buffer: the failure surfaces
    w = SlowFrames(; fail_at = 5)
    @test_throws FrameWriteError solve(
        prob, SequentialCPM(); save_everystep = false, callback = FrameWritingCallback(w)
    )
    @test w.t == 0:4
    # negative control: a writer that keeps the buffer instead of a copy sees it reused
    w = SlowFrames(; copy = false)
    solve(prob, SequentialCPM(); save_everystep = false, callback = FrameWritingCallback(w))
    @test w.t == 0:20
    @test !same_states(PottsFrames(w), sol)
end

@testitem "frames: a custom writer and reader" setup = [CP_frames] tags = [:corepotts] begin
    prob = frames_problem()
    w = MemoryFrames()
    cb = FrameWritingCallback(w; saveat = [5, 15], save_start = false)
    sol = solve(prob, SequentialCPM(); saveat = [5, 15], save_start = false, callback = cb)
    @test (w.opened, w.closed) == (1, 1)
    @test w.t == [5, 15, 40]
    frames = PottsFrames(w)
    @test same_states(frames, sol)
    # `init`/`reinit!` start a new set of frames
    integ = init(prob, SequentialCPM(); save_everystep = false, callback = cb)
    step!(integ, 10)
    reinit!(integ)
    solve!(integ)
    @test (w.opened, w.closed) == (3, 3)
    @test w.t == [5, 15, 40]
    # one run at a time: a second integrator is refused while the first writes
    integ = init(prob, SequentialCPM(); save_everystep = false, callback = cb)
    @test_throws ArgumentError init(prob, SequentialCPM(); callback = cb)
    # a hand-driven run stops early with `terminate!` and `solve!`, which close the writer
    step!(integ, 20)
    terminate!(integ)
    solve!(integ)
    @test (w.opened, w.closed) == (4, 4)
    @test w.t == [5, 15, 20]
    # a restart that skips the callbacks' start writes nothing, with a warning
    reinit!(integ; reinit_callbacks = false)
    @test_logs (:warn, r"writes no frames") step!(integ)
    @test w.t == [5, 15, 20]
    # negative control: a writer without the interface methods is refused at the start
    err = try
        solve(prob, SequentialCPM(); callback = FrameWritingCallback(NoMethodsWriter()))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("open_frames!", sprint(showerror, err))
    @test_throws ArgumentError FrameWritingCallback(w; saveat = 0)
end

@testitem "frames: a FrameFile holds one run" setup = [CP_frames] tags = [:corepotts] begin
    prob = frames_problem(; tf = 10)
    mktempdir() do dir
        path = joinpath(dir, "run")
        cb = FrameWritingCallback(FrameFile(path); saveat = 5)
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        # a second run into the same FrameFile would replace the first: refused
        @test_throws ArgumentError solve(
            prob, SequentialCPM(); save_everystep = false, callback = cb
        )
        frames = PottsFrames(path)
        @test frames.t == [0, 5, 10]
        close(frames)
        # so is an ensemble whose trajectories share the callback
        ens = EnsembleProblem(prob)
        cb = FrameWritingCallback(FrameFile(joinpath(dir, "ens")); saveat = 5)
        @test_throws ArgumentError solve(
            ens, SequentialCPM(), EnsembleSerial(); trajectories = 2,
            save_everystep = false, callback = cb
        )
        # negative control: a callback per trajectory (built in `prob_func`) writes each
        function per_trajectory(p, ctx)
            path = joinpath(dir, "traj$(ctx.sim_id)")
            return remake(p; callback = FrameWritingCallback(FrameFile(path); saveat = 5))
        end
        sols = solve(
            EnsembleProblem(prob; prob_func = per_trajectory), SequentialCPM(),
            EnsembleSerial(); trajectories = 2, save_everystep = false
        )
        for i in 1:2
            frames = PottsFrames(joinpath(dir, "traj$i"))
            @test frames.t == [0, 5, 10]
            @test same_state(frames[end], sols.u[i].u[end])
            close(frames)
        end
    end
end

@testitem "frames: a FrameFile path is written by one FrameFile at a time" setup = [
    CP_frames,
] tags = [:corepotts] begin
    prob = frames_problem(; tf = 10)
    mktempdir() do dir
        path = joinpath(dir, "run")
        cb = FrameWritingCallback(FrameFile(path; checkpoint = 1); saveat = 1)
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        @test length(readdir(path)) == 11
        # a FrameFile that was read before its run reads the new run, not the old one
        w = FrameFile(path)
        @test frame_times(w) == 0:10
        cb = FrameWritingCallback(w; saveat = 5)
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        @test frame_times(w) == [0, 5, 10]
        @test readdir(path) == ["frames-000001.jld2"]
        close(w)
        # a second FrameFile at a path that a run writes is refused, and stays unclaimed
        integ = init(
            prob, SequentialCPM(); save_everystep = false,
            callback = FrameWritingCallback(FrameFile(path); saveat = 5)
        )
        w2 = FrameFile(path)
        cb2 = FrameWritingCallback(w2; saveat = 5)
        @test_throws ArgumentError solve(
            prob, SequentialCPM(); save_everystep = false, callback = cb2
        )
        # negative control: another path is written beside the open run
        other = FrameWritingCallback(FrameFile(joinpath(dir, "other")); saveat = 5)
        solve(prob, SequentialCPM(); save_everystep = false, callback = other)
        @test PottsFrames(joinpath(dir, "other")).t == [0, 5, 10]
        solve!(integ)
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb2)
        @test frame_times(w2) == [0, 5, 10]
        close(w2)
        # a failed path check leaves the FrameFile unclaimed
        file = joinpath(dir, "file")
        write(file, "x")
        w3 = FrameFile(file)
        cb3 = FrameWritingCallback(w3; saveat = 5)
        @test_throws ArgumentError solve(
            prob, SequentialCPM(); save_everystep = false, callback = cb3
        )
        rm(file)
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb3)
        @test frame_times(w3) == [0, 5, 10]
        close(w3)
    end
end

@testitem "frames: the buffers are unpinned when the final device wait fails" setup = [
    CP_frames,
] tags = [:corepotts] begin
    using CorePotts: KernelAbstractions as KA
    # a backend whose wait fails and whose unpin counts the leaves it is given
    struct FailingWait <: KA.Backend end
    KA.synchronize(::FailingWait) = error("the device wait failed")
    const UNPINNED = Ref(0)
    CorePotts._unpin!(::FailingWait, a::Array) = (UNPINNED[] += 1; nothing)

    u = frames_problem().u0
    pinned = count(a -> a isa Array && !isempty(a), CorePotts._frame_leaves(u))
    session() = CorePotts._FrameSession(
        (deepcopy(u), deepcopy(u)), nothing, FailingWait(), UInt(0),
        Channel{Int}(2),
        Channel{Tuple{Int, Int, Any}}(2), nothing, nothing, 0
    )
    fw = CorePotts._FrameWriting(
        nothing, 1, false, false, false, nothing, nothing, ReentrantLock(), Int[],
        nothing, nothing, false, false
    )
    fw.session = session()
    @test_throws "the device wait failed" CorePotts._finish_frames!(fw)
    @test pinned > 0
    @test UNPINNED[] == 2 * pinned          # both buffers, every leaf
    @test fw.session === nothing && fw.ended
    # negative control: without a session there is nothing to wait for or unpin
    UNPINNED[] = 0
    @test CorePotts._finish_frames!(fw) === nothing
    @test UNPINNED[] == 0
end

@testitem "frames: a region equals the slice of the whole frame" setup = [
    CP_frames,
] tags = [:corepotts] begin
    for (dims, regions) in (((16, 16), REGIONS_2D), ((16, 16, 16), REGIONS_3D))
        prob = region_problem(dims)
        for alg in (SequentialCPM(), CheckerboardCPM(; proposal = Moore(1)))
            sol = solve(prob, alg; saveat = 2)
            @test sol.u[end].site.c != sol.u[1].site.c
            @testset "$region" for (region, run) in regions
                w = MemoryFrames()
                cb = FrameWritingCallback(w; saveat = 2, region)
                solve(prob, alg; save_everystep = false, callback = cb)
                @test w.t == sol.t == 0:2:6
                @test all(same_region(w.u[i], cut_state(sol.u[i], region)) for i in 1:4)
                # negative control: the same region of another frame differs
                @test !same_region(w.u[1], cut_state(sol.u[4], region))
                axes = CorePotts._region_on(CorePotts._region_axes(region), dims)
                cuts = CorePotts._region_cuts(nothing, prob.u0, axes, dims)
                @test first(cuts).run == run
                @test count(!isnothing, cuts) == 4       # ownership, c, mark, c_hist
            end
        end
    end
end

@testitem "frames: a region with `save_idxs`, in a file" setup = [CP_frames] tags = [
    :corepotts,
] begin
    prob = region_problem((16, 16, 16))
    save_idxs = [:c, :volume]
    mktempdir() do dir
        for (k, region) in enumerate(((:, :, 8), (1:2:16, 1:2:16, 1:2:16)))
            path = joinpath(dir, "run$k")
            cb = FrameWritingCallback(FrameFile(path); saveat = 3, save_idxs, region)
            sol = solve(prob, SequentialCPM(); saveat = 3, save_idxs, callback = cb)
            frames = PottsFrames(path)
            @test frames.t == sol.t == [0, 3, 6]
            @test all(same_region(frames[i], cut_state(sol.u[i], region)) for i in 1:3)
            @test frames[1].ownership === nothing
            @test keys(frames[1].site) == (:c,)
            @test size(frames[1].site.c) == (k == 1 ? (16, 16) : (8, 8, 8))
            close(frames)
        end
        # a region frame is refused as the start of a run
        cb = FrameWritingCallback(
            FrameFile(joinpath(dir, "own")); saveat = 3, region = (:, :, 8)
        )
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        frames = PottsFrames(joinpath(dir, "own"))
        u0 = frames[end]
        @test_throws ArgumentError remake(prob; u0)
        @test_throws "state size (16, 16)" remake(prob; u0)
        close(frames)
    end
end

@testitem "frames: a region that does not fit is refused" setup = [CP_frames] tags = [
    :corepotts,
] begin
    prob = frames_problem(; tf = 4)
    w = MemoryFrames()
    # at construction: what needs no lattice
    for (region, msg) in (
            ((1:0, :), "selects no sites"), ((5:-1:1, :), "positive step"),
            ((:, 9:-2:1), "positive step"), ((x -> x, :), "axis 1 is a"),
            (([1, 2], :), "axis 1 is a"),
            ((:, 1.5), "axis 2 is a"), ((true, :), "axis 1 is a"),
            ((:, 1.0:3.0), "axis 2 is a"), ((0, :), "outside"), ((0:3, :), "outside"),
            ((-3:4:9, :), "outside"),
            # numbers that no `Int` holds, and a range whose length overflows to 0
            ((typemin(Int):typemax(Int), :), "outside"), ((typemax(UInt), :), "outside"),
            ((:, UInt(1):typemax(UInt)), "outside"), ((big(2)^70, :), "outside"),
            ((big(1):(big(2)^70), :), "outside"), ((1:(big(2)^69):(big(2)^70), :), "outside"),
            (identity, "give a tuple"), (1:4, "give a tuple"),
        )
        @test_throws ArgumentError FrameWritingCallback(w; region)
        @test_throws msg FrameWritingCallback(w; region)
    end
    # at the start of the run: the lattice's axes, before the writer is opened
    for (region, msg) in (
            ((:,), "1 axes"), ((:, :, 1), "3 axes"), ((), "0 axes"), ((:, 41), "outside"),
            ((:, 30:41), "outside"), ((1:4:44, :), "outside"),
            ((1:typemax(Int), :), "outside"), ((typemax(Int), :), "outside"),
        )
        cb = FrameWritingCallback(w; region)
        @test_throws ArgumentError init(prob, SequentialCPM(); callback = cb)
        @test_throws msg init(prob, SequentialCPM(); callback = cb)
    end
    @test w.opened == 0
    # negative control: regions up to the last site run
    for region in (
            (:, 40), (1:3:40, 40:40), (37:4:40, :), (1:(big(2)^70):5, UInt(3):UInt(9)),
        )
        cb = FrameWritingCallback(w; region)
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        @test size(w.u[1].ownership) == size(view(prob.u0.ownership, region...))
    end
end

@testitem "frames: a region leaves the history of a cell matrix whole" setup = [
    CP_frames,
] tags = [:corepotts] begin
    # 4 cells with 4 numbers each on a 4×4 lattice: the ring of the cell matrix has the
    # shape of a site array's ring
    σ = Int32[1 1 2 2; 1 1 2 2; 3 3 4 4; 3 3 4 4]
    region = (2:3, 2)
    function cuts(cell)
        history = (; h = CorePotts.history_buffer(rand(4, 4), 3))
        u = initial_state(σ, [1, 1, 2, 2]; cell, history)
        axes = CorePotts._region_on(CorePotts._region_axes(region), size(σ))
        b = CorePotts._PinnedBuffer(CorePotts.KernelAbstractions.CPU())
        buffer = CorePotts._region_buffer(b, u, axes, size(σ))
        return buffer, CorePotts._region_cuts(nothing, u, axes, size(σ))
    end
    buffer, c = cuts((; w = rand(4, 4)))
    @test size(buffer.history.h) == (4, 4, 3) && last(c) === nothing
    @test size(buffer.ownership) == (2,) && first(c) !== nothing
    # negative control: without a cell array of that shape the ring is a site array's
    buffer, c = cuts((; w = rand(2, 4)))
    @test size(buffer.history.h) == (2, 3) && last(c) !== nothing
end

@testitem "frames: a gather above the launch limit is refused at the start" setup = [
    CP_frames,
] tags = [:corepotts] begin
    using CorePotts: KernelAbstractions as KA
    struct LimitedDevice <: KA.Backend end
    CorePotts.Exec.launch_limit(::LimitedDevice) = 100
    # an array of the device with a size only
    struct SizeOnly{N} <: AbstractArray{Int32, N}
        dims::NTuple{N, Int}
    end
    Base.size(a::SizeOnly) = a.dims
    KA.get_backend(::SizeOnly) = LimitedDevice()
    function cut(region, dims)
        axes = CorePotts._region_on(CorePotts._region_axes(region), dims)
        return CorePotts._leaf_cut(LimitedDevice(), SizeOnly(dims), axes)
    end
    @test_throws ArgumentError cut((1:2:30, :), (30, 30))
    @test_throws "the gather of `region` has 450 work items" cut((1:2:30, :), (30, 30))
    # negative control: a direct copy launches no kernel, so it has no limit
    @test cut((:, 1:20), (30, 30)).run
end

@testitem "frames: a warm step without a frame allocates nothing" setup = [
    CP_frames,
] tags = [:corepotts] begin
    prob = frames_problem(; tf = 40)
    stepped(integ) = @allocated step!(integ)
    for region in (nothing, (:, 20), (1:4:40, 1:4:40))
        w = MemoryFrames()
        cb = FrameWritingCallback(w; saveat = [30], region)
        integ = init(prob, SequentialCPM(); save_everystep = false, callback = cb)
        foreach(_ -> stepped(integ), 1:5)
        # `@allocated` counts every thread: wait until the writer task has compiled and
        # written the first frame, and sleeps
        @test timedwait(() -> length(w.u) == 1, 60.0; pollint = 0.05) === :ok
        sleep(0.2)
        @test all(_ -> stepped(integ) == 0, 1:10)
        solve!(integ)
        @test w.t == [0, 30, 40]
    end
end

@testitem "frames: the reader indexes by frame and by MCS" setup = [CP_frames] tags = [
    :corepotts,
] begin
    prob = frames_problem()
    mktempdir() do dir
        path = joinpath(dir, "run.jld2")
        cb = FrameWritingCallback(FrameFile(path); saveat = 10)
        sol = solve(prob, SequentialCPM(); saveat = 10, callback = cb)
        frames = PottsFrames(path)
        @test length(frames) == 5
        @test same_state(frames(30), sol(30))
        @test same_state(frames[end], sol[end])
        @test same_state(frames.u[2], sol.u[2])
        @test length(frames[2:3]) == 2
        @test same_state(frames[2:3][2], sol[3])
        @test count(_ -> true, frames) == 5
        @test collect(eachindex(frames)) == 1:5
        @test occursin("5 frames", sprint(show, MIME"text/plain"(), frames))
        # negative controls: an MCS without a frame, a fraction of an MCS, past the end
        @test_throws ArgumentError frames(15)
        @test_throws ArgumentError frames(10.5)
        @test_throws BoundsError frames[6]
        close(frames)
        # negative controls: a JLD2 file, and a directory with a JLD2 segment that holds no
        # frames
        other = joinpath(dir, "other.jld2")
        jldsave(other; x = 1)
        @test_throws ArgumentError PottsFrames(other)
        mkdir(joinpath(dir, "fake"))
        jldsave(joinpath(dir, "fake", "frames-000001.jld2"); x = 1)
        @test_throws ArgumentError PottsFrames(joinpath(dir, "fake"))
    end
end

@testitem "device: frames read back equal to the in-memory saves" setup = [
    CP_frames,
] tags = [
    :corepotts, :gpu, :device, :gpu_only,
] begin
    if !PottsDevices.on_device()
        @test_skip "device (POTTS_GPU=metal|rocm)"
    else
        backend = PottsDevices.device_backend()
        σ, kinds = blocks((96, 96), 6)
        st = initial_state(
            σ, kinds; site = (; c = rand(MersenneTwister(1), Float32, 96, 96)),
            model = (; m = Float32[2.5])
        )
        prob = PottsProblem(
            GG, st, Lattice((96, 96)), (0, 30), gg_params(Float32); contact = Moore(1),
            seed = 5
        )
        alg = CheckerboardCPM(; proposal = Moore(1))
        mktempdir() do dir
            path = joinpath(dir, "run.jld2")
            for saveat in (10, 1)
                cb = FrameWritingCallback(FrameFile(path); saveat)
                sol = solve(prob, alg; backend, saveat, callback = cb)
                frames = PottsFrames(path)
                @test length(frames) == length(sol.t)
                @test same_states(frames, sol)
                close(frames)
            end
            # a writer slower than the run (both pinned buffers busy, the device copies in
            # flight): the frames equal the saves
            w = SlowFrames()
            sol = solve(prob, alg; backend, callback = FrameWritingCallback(w))
            @test same_states(PottsFrames(w), sol)
            # negative control: a writer that keeps the buffer sees it reused
            w = SlowFrames(; copy = false)
            solve(
                prob, alg; backend, save_everystep = false,
                callback = FrameWritingCallback(w)
            )
            @test !same_states(PottsFrames(w), sol)
            # a slow writer that fails while the run waits: the failure surfaces
            w = SlowFrames(; fail_at = 5)
            @test_throws FrameWriteError solve(
                prob, alg; backend, save_everystep = false,
                callback = FrameWritingCallback(w)
            )
            # a writer failure surfaces on the device path too, and the file stays valid
            cb = FrameWritingCallback(FailingWriter(path, 20); saveat = 10)
            @test_throws FrameWriteError solve(
                prob, alg; backend, save_everystep = false, callback = cb
            )
            frames = PottsFrames(path)
            @test frames.t == [0, 10]
            close(frames)
            # negative control: another seed's frames differ
            cb = FrameWritingCallback(FrameFile(path); saveat = 10)
            sol = solve(prob, alg; backend, saveat = 10)
            solve(
                remake(prob; seed = 6), alg; backend, save_everystep = false,
                callback = cb
            )
            frames = PottsFrames(path)
            @test !same_states(frames, sol)
            close(frames)
        end
    end
end

@testitem "device: frames of a region equal the slice of the saves" setup = [
    CP_frames,
] tags = [
    :corepotts, :gpu, :device, :gpu_only,
] begin
    if !PottsDevices.on_device()
        @test_skip "device (POTTS_GPU=metal|rocm)"
    else
        backend = PottsDevices.device_backend()
        alg = CheckerboardCPM(; proposal = Moore(1))
        # the region gathers compiled so far in this process
        function gathers()
            return count(PottsDevices.device_kernels()) do (F, tt)
                occursin("_region_gather_body!", string(F, tt))
            end
        end
        # leaves without a depth axis, so a region is one run of memory in all or in none
        for (dims, regions) in (((16, 16), REGIONS_2D), ((16, 16, 16), REGIONS_3D))
            prob = region_problem(dims; F = Float32)
            save_idxs = [:ownership, :c, :mark, :volume]
            sol = solve(prob, alg; backend, saveat = 2, save_idxs)
            whole = solve(prob, alg; backend, saveat = 2)
            # the direct copies first: they compile no gather
            n0 = gathers()
            for direct in (true, false), (region, run) in regions
                run == direct || continue
                w = SlowFrames()
                cb = FrameWritingCallback(w; saveat = 2, save_idxs, region)
                integ = init(prob, alg; backend, save_everystep = false, callback = cb)
                cuts = cb.affect!.session.cuts
                stages = [c.stage for c in cuts if c !== nothing]
                @test length(stages) == 3        # ownership, c, mark: one array per leaf
                @test all(isnothing, stages) == run
                @test run || !any(isnothing, stages)
                # the copies of one frame: a transfer per leaf, of the region's bytes only
                step!(integ)
                a = (integ.stats.transfers, integ.stats.transfer_bytes)
                step!(integ)
                b = (integ.stats.transfers, integ.stats.transfer_bytes)
                step!(integ)
                c = (integ.stats.transfers, integ.stats.transfer_bytes)
                solve!(integ)
                @test w.t == sol.t == 0:2:6
                @test all(same_region(w.u[i], cut_state(sol.u[i], region)) for i in 1:4)
                # (an MCS without a frame makes the transfers of the run itself)
                @test (b .- a) .- (c .- b) == (4, sum(sizeof, leaves(w.u[1])))
                @test (gathers() == n0) == run
            end
            # the whole state with its history rings, whose slices are gathered
            for (region, _) in regions
                w = SlowFrames()
                cb = FrameWritingCallback(w; saveat = 2, region)
                solve(prob, alg; backend, save_everystep = false, callback = cb)
                @test all(same_region(w.u[i], cut_state(whole.u[i], region)) for i in 1:4)
                # negative control: the same region of another frame differs
                @test !same_region(w.u[1], cut_state(whole.u[4], region))
            end
        end
    end
end
