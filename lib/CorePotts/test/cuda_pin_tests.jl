# The pinned host buffers of `FrameWritingCallback` on CUDA (`CorePottsCUDAExt`). Which
# buffers are pinned, and what a failure does, is a function without CUDA.jl, so the host
# checks every branch. The last item needs an NVIDIA GPU.

@testitem "CUDA: which frame buffers are pinned, and the fallback" tags = [
    :corepotts,
] begin
    module Pin
    include(joinpath(@__DIR__, "..", "ext", "cuda_pin.jl"))
    end
    using Logging: Warn
    pinned, asked = Any[], Ref(0)
    pin!(a) = push!(pinned, a)
    yes() = (asked[] += 1; true)
    no() = (asked[] += 1; false)
    refused(a) = error("CUDA error: out of memory (code 2)")
    unknown() = error("CUDA error: invalid argument (code 1)")
    never(args...) = error("called for a small array")
    @test Pin.PIN_MIN_BYTES == 65536
    big, limit = zeros(Int32, 160, 160), zeros(UInt8, 65536)

    @testset "the size, in bytes" begin
        # the limit itself is pinned, for every element type and shape
        for a in (big, limit, zeros(Float32, 128, 128), zeros(Float64, 8192))
            empty!(pinned)
            asked[] = 0
            @test (@test_logs min_level = Warn Pin._pin_or_warn!(pin!, yes, a)) === true
            @test length(pinned) == 1 && only(pinned) === a && asked[] == 1
        end
        # a smaller one is skipped before the device is asked, without a warning
        for a in (
                UInt8[], Float32[2.5], zeros(Int32, 100), zeros(UInt8, 65535),
                zeros(Int32, 128, 127), zeros(Float64, 8191),
            )
            @test (@test_logs min_level = Warn Pin._pin_or_warn!(never, never, a)) === false
        end
    end
    @testset "a device that cannot pin" begin
        empty!(pinned)
        @test (
            @test_logs (:warn, r"cannot pin host memory") Pin._pin_or_warn!(pin!, no, big)
        ) === false
        @test isempty(pinned)
    end
    @testset "a failure of the pin, or of the question" begin
        big .= 7
        for (p, s) in ((refused, yes), (never, unknown))
            @test (
                @test_logs (:warn, r"102400 bytes could.*CUDA\.reclaim") Pin._pin_or_warn!(
                    p, s, big
                )
            ) === false
        end
        @test all(==(7), big)                   # the buffer is as it was
        # the next buffer is tried again: there can be room for a smaller one
        empty!(pinned)
        @test Pin._pin_or_warn!(pin!, yes, limit) && only(pinned) === limit
        # an interrupt is not a failure of the pin
        stop(a) = throw(InterruptException())
        @test_throws InterruptException Pin._pin_or_warn!(stop, yes, big)
    end
    @testset "one warning per cause" begin
        @test_logs (:warn, r"could not be pinned") (:warn, r"cannot pin host memory") begin
            for _ in 1:5
                Pin._pin_or_warn!(refused, yes, big)
                Pin._pin_or_warn!(pin!, no, big)
            end
        end
    end
end

@testitem "CUDA: pinned frame buffers on the device" setup = [
    CP_gpu, CP_batch_frames,
] tags = [:corepotts, :gpu, :device, :gpu_only] begin
    if PottsDevices.device_name() != "cuda"
        @test_skip "the pinned buffers are those of CUDA"
    else
        using ZarrCore, ZarrZstd
        using Logging: Warn
        CP = CorePotts
        CUDA = PottsDevices.device_package()
        core = CUDA.CUDACore
        backend = PottsDevices.device_backend()
        attr = CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED
        @test CUDA.attribute(CUDA.device(), attr) == 1
        ispinned(a) = GC.@preserve a core.is_pinned(pointer(a))
        # the registrations that CUDA.jl holds, after it has dropped those of dead arrays
        registered() = (CUDA.reclaim(); length(core.__pinned_memory))
        ext = Base.get_extension(CP, :CorePottsCUDAExt)
        nmin = ext.PIN_MIN_BYTES
        isbig(a) = sizeof(a) >= nmin

        @testset "the size of a buffer" begin
            for n in (nmin, 10^6)
                a = fill(0x01, n)
                @test !ispinned(a)
                # no warning: the pin itself succeeds
                @test_logs min_level = Warn CP._pin!(backend, a)
                @test ispinned(a)
                @test_logs min_level = Warn CP._pin!(backend, a)    # again: no error
                copyto!(a, CUDA.fill(0x02, n))
                @test all(==(0x02), a)
            end
            n0 = length(core.__pinned_memory)
            small = [zeros(UInt8, n) for n in (1, 4096, nmin - 1)]
            foreach(a -> CP._pin!(backend, a), small)
            @test length(core.__pinned_memory) == n0
        end

        # The end of a pinned buffer can share its page with an array that is not pinned.
        # Unaligned copies into the bytes next to a registered range are correct on an
        # NVIDIA T4 (CUDA.jl 6.6.0). A copy across the end of a range is not tested: no
        # frame makes one, and CUDA's documentation does not support it.
        @testset "bytes next to a registered range" begin
            page = 4096
            host = fill(0xee, 64 * page)
            GC.@preserve host begin
                base = pointer(host)
                skip = Int(-UInt(base) & UInt(page - 1))    # to the first whole page
                lo, hi = skip + 8 * page + 1000, skip + 40 * page + 1234
                mem = core.register(core.HostMemory, base + lo, hi - lo)
                try
                    @test core.is_pinned(base + lo) && core.is_pinned(base + hi - 1)
                    for (what, at, n) in (
                            ("after the end, in its page", hi, 100),
                            ("after the end, to the end of its page", hi, page - 1234),
                            ("after the end, into the next pages", hi, 3 * page),
                            ("before the start, in its page", lo - 100, 100),
                            (
                                "before the start, from earlier pages", lo - 3 * page,
                                3 * page,
                            ),
                            ("control: all registered", lo, hi - lo),
                        )
                        @testset "$what" begin
                            fill!(host, 0xee)
                            x = UInt8.(mod.(1:n, 251))
                            dst = unsafe_wrap(Array, base + at, n)
                            CP._frame_copy_async!(backend, dst, CUDA.CuArray(x))
                            CP._wait_frame_copied(backend, CP._frame_copied(backend))
                            @test dst == x
                            # and no other byte changed
                            @test all(==(0xee), view(host, 1:at))
                            @test all(==(0xee), view(host, (at + n + 1):length(host)))
                        end
                    end
                finally
                    core.unregister(mem)
                end
            end
        end

        σ, kinds = blocks((160, 160), 6)
        # no volume term, so a run does not depend on the order of the work items
        p = (;
            J = SMatrix{3, 3, Float32}(gg_params().J), λ = 0.0f0, V0 = 36.0f0, T = 10.0f0,
        )
        u0 = initial_state(
            σ, kinds; site = (; c = rand(MersenneTwister(1), Float32, 160, 160)),
            model = (; m = Float32[2.5])
        )
        prob = PottsProblem(GG, u0, Lattice((160, 160)), (0, 24), p; seed = 2)
        alg = CheckerboardCPM(; proposal = Moore(1))
        nosave = (; backend, save_start = false, save_everystep = false, save_end = false)
        files = (
            (name -> FrameFile(name; checkpoint = 3)),
            (name -> ZarrFrames(string(name, ".zarr"))),
        )
        paths = (identity, name -> string(name, ".zarr"))

        # the reference is the saves of the same run, which do not use these buffers
        @testset "solo frames equal the saves" begin
            mktempdir() do dir
                for (k, file) in enumerate(files), saveat in (1, 6)
                    name = joinpath(dir, "solo$k-$saveat")
                    cb = FrameWritingCallback(file(name); saveat)
                    integ = init(prob, alg; backend, saveat, callback = cb)
                    for u in cb.affect!.session.buffers
                        big = filter(isbig, leaves(u))
                        @test length(big) == 2          # ownership and c
                        @test all(ispinned, big)
                    end
                    sol = solve!(integ)
                    t, u = frames_of(paths[k](name))
                    @test t == sol.t == 0:saveat:24
                    @test all(map(same_state, u, sol.u))
                    @test !same_state(u[1], u[end])     # negative control
                end
            end
        end
        @testset "a batch's frames equal its saves and the solo runs" begin
            mktempdir() do dir
                for (k, file) in enumerate(files)
                    function run(name, ens)
                        function prob_func(q, ctx)
                            w = file(joinpath(dir, "$name$k-$(ctx.sim_id)"))
                            return remake(q; callback = FrameWritingCallback(w; saveat = 6))
                        end
                        e = EnsembleProblem(prob; prob_func)
                        sol = solve(e, alg, ens; backend, trajectories = 5, saveat = 6)
                        fr = map(1:5) do r
                            frames_of(paths[k](joinpath(dir, "$name$k-$r")))
                        end
                        @test all(map((x, s) -> x[1] == s.t, fr, sol.u))
                        @test all(map((x, s) -> all(map(same_state, x[2], s.u)), fr, sol.u))
                        return fr
                    end
                    solo, batch = run("s", EnsembleSerial()), run("b", EnsembleBatched())
                    @test all(map(same_frames, solo, batch))
                    @test !same_frames(batch[1], batch[2])          # negative control
                end
            end
            # the slabs are pinned
            qs = map(1:5) do r
                cb = FrameWritingCallback(CountingFrames(); saveat = 6)
                return remake(prob; replica = UInt32(r), callback = cb)
            end
            B = CP._batch_build(qs, alg; backend)
            CP._start_batch_frames!(B.frames)
            slabs = B.frames.session.buffers
            @test all(s -> isbig(s.bytes) && ispinned(s.bytes), slabs)
            CP._abort_batch_frames!(B.frames)
        end
        @testset "opened and closed again and again" begin
            @noinline function cycle(r)
                ws = [CountingFrames() for _ in 1:2]
                qs = map(ws) do w
                    cb = FrameWritingCallback(w; saveat = 2)
                    q = remake(prob; tspan = (0, 4), callback = cb)
                    return remake(q; replica = UInt32(r))
                end
                if isodd(r)
                    foreach(q -> solve(q, alg; nosave...), qs)
                else
                    CP._batch_solve!(CP._batch_build(qs, alg; backend))
                end
                return all(w -> w.t == [0, 2, 4] && w.closed == 1, ws)
            end
            cycle(1), cycle(2)
            n0 = registered()
            @test all(cycle, 1:40)
            # A cycle pins 8 buffers (solo) or 2 (batch), so 200 in all. Those of the last
            # two cycles can still be referenced.
            @test registered() <= n0 + 10
            # all pinned at once: an address that is used again is no error
            as = [fill(0x01, nmin) for _ in 1:64]
            @test_logs min_level = Warn foreach(a -> CP._pin!(backend, a), as)
            @test all(ispinned, as)
        end
        @testset "a warm step without a frame allocates nothing" begin
            w = CountingFrames()
            cb = FrameWritingCallback(w; saveat = [20])
            integ = init(prob, alg; nosave..., callback = cb)
            stepped(integ) = @allocated step!(integ)
            steps(integ, n) = map(_ -> stepped(integ), 1:n)
            steps(integ, 5)
            # `@allocated` counts every thread: wait for the first frame's writer
            @test timedwait(() -> length(w.u) == 1, 60.0; pollint = 0.05) === :ok
            sleep(0.2)
            # the least of 10: `@allocated` also counts CUDA.jl's own task, which drains
            # dropped resources every second. An allocation of every step still fails.
            @test minimum(steps(integ, 10)) == 0
            solve!(integ)
            @test w.t == [0, 20, 24]
        end
    end
end
