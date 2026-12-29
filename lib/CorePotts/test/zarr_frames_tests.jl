# Frames in a Zarr group (`ZarrFrames`): the frames read back equal the in-memory saves in
# 2D and 3D, a frame of many chunks is written from several tasks, a slice is read without
# the rest, an uncommitted frame is never read, and the group's metadata are those of an
# OME-Zarr 0.5 label image. Each property has a negative control.

@testsetup module CP_zarr
using Test, CorePotts, Random, ZarrCore, ZarrZstd
using SciMLBase: SciMLBase, ReturnCode
include("shared/gg_model.jl")
include("shared/geometry.jl")
include("shared/lifecycle.jl")

function zarr_problem(dims; side = 6, tf = 20, seed = 3)
    σ, kinds = blocks(dims, side)
    st = initial_state(
        σ, kinds; site = (; c = rand(MersenneTwister(1), Float32, dims)),
        model = (; m = [2.5]), cell = (; pair = rand(MersenneTwister(2), 2, length(kinds)))
    )
    # in 3D, contacts weak enough for the 26 neighbors that the cells keep their volume
    p = gg_params()
    length(dims) == 3 && (p = merge(p, (; J = p.J / 8, V0 = Float64(side^3), λ = 0.1)))
    return PottsProblem(GG, st, Lattice(dims), (0, tf), p; contact = Moore(1), seed)
end

parts(u) = (; u.ownership, u.cell, u.site, u.model, u.history)
# the same arrays, bit for bit, with the same names in the same order and the same types
same_frame(a, b) = typeof(a) === typeof(b) && isequal(parts(a), parts(b))
same_run(fr, sol) = fr.t == sol.t && all(same_frame(fr[i], sol[i]) for i in eachindex(fr))

# a state for writing without a run
function plain_state(dims; seed = 1)
    rng = MersenneTwister(seed)
    return initial_state(
        rand(rng, Int32(0):Int32(3), dims), [1, 2, 1];
        site = (; c = randn(rng, Float32, dims))
    )
end
function write_frames(w, frames)
    open_frames!(w, last(first(frames)))
    foreach(((t, u),) -> write_frame!(w, t, u), frames)
    close(w)
    return w
end

# wait until the writer task of a running callback has written every frame sent to it and
# waits for the next one
function drain(cb)
    s = cb.affect!.session
    idle() = Base.n_avail(s.free) == 2 && !isempty(s.work.cond_take.waitq)
    return timedwait(idle, 60; pollint = 0.01) === :ok || error("the writer is not idle")
end

# a compressor that Zarr v3 has no codec for
struct OldCompressor <: ZarrCore.Compressor end

include("shared/export_all.jl")
end

@testitem "zarr frames: read-back equals the saves in 2D and 3D" setup = [CP_zarr] tags = [
    :corepotts,
] begin
    mktempdir() do dir
        for dims in ((40, 33), (20, 18, 16))
            prob = zarr_problem(dims)
            path = joinpath(dir, "run$(length(dims)).zarr")
            cb = FrameWritingCallback(ZarrFrames(path); saveat = 5)
            sol = solve(prob, SequentialCPM(); saveat = 5, callback = cb)
            frames = PottsFrames(path; prob)
            @test frames.source isa ZarrFrames
            @test frames.t == 0:5:20
            @test same_run(frames, sol)
            @test frames(10).cell.kind == prob.u0.cell.kind
            # (the run moved, and its cells are alive)
            @test sol[1].ownership != sol[end].ownership
            @test all(>(0), sol[end].cell.volume)
            @test_throws BoundsError frames[6]
            @test_throws ArgumentError frames(7)
            close(frames)
            # negative control: a new run at the path replaces the first, with other frames
            cb = FrameWritingCallback(ZarrFrames(path); saveat = 10)
            solve(
                SciMLBase.remake(prob; seed = 4), SequentialCPM(); callback = cb,
                save_everystep = false
            )
            frames = PottsFrames(path)
            @test frames.t == [0, 10, 20]
            @test frames[3].ownership != sol[end].ownership
        end
        # `save_idxs` with and without the ownership array
        prob = zarr_problem((40, 40))
        for idxs in ([:ownership], [:ownership, :kind, :c], [:c])
            path = joinpath(dir, join(idxs))
            cb = FrameWritingCallback(ZarrFrames(path); saveat = 10, save_idxs = idxs)
            sol = solve(prob, SequentialCPM(); saveat = 10, save_idxs = idxs, callback = cb)
            frames = PottsFrames(path)
            @test same_run(frames, sol)
            @test length(frames) == 3
            @test (frames[3].ownership === nothing) == !(:ownership in idxs)
            @test keys(frames[3].cell) == (:kind in idxs ? (:kind,) : ())
            @test keys(frames[3].site) == (:c in idxs ? (:c,) : ())
            @test haskey(zopen(path).attrs, "ome") == (:ownership in idxs)
        end
    end
end

@testitem "zarr frames: the frames of a region" setup = [CP_zarr] tags = [
    :corepotts,
] begin
    prob = zarr_problem((20, 18, 16))
    sol = solve(prob, SequentialCPM(); saveat = 10)
    # the oracle: the sites `region` of a saved state
    function cut(u, region)
        at(a) = collect(view(a, region...))
        return CPMState(
            at(u.ownership), u.cell; site = map(at, u.site), model = u.model
        )
    end
    # a plane, a plane across the memory, every second site, a line and one site
    regions = ((:, :, 8), (:, 8, :), (1:2:20, 1:2:18, 1:2:16), (:, 8, 8), (5, 5, 5))
    mktempdir() do dir
        @testset "$region" for (k, region) in enumerate(regions)
            path = joinpath(dir, "run$k.zarr")
            cb = FrameWritingCallback(ZarrFrames(path); saveat = 10, region)
            solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
            frames = PottsFrames(path)
            @test frames.t == sol.t == [0, 10, 20]
            @test all(same_frame(frames[i], cut(sol.u[i], region)) for i in 1:3)
            # negative control: the same region of another frame differs
            region == (5, 5, 5) ||
                @test !same_frame(frames[1], cut(sol.u[3], region))
            # a label image has 2 or 3 axes; its scale does not know the region
            group = zopen(path)
            N = ndims(frames[1].ownership)
            @test size(group["ownership"]) == (size(frames[1].ownership)..., 3)
            @test haskey(group.attrs, "ome") == (N in (2, 3))
            N in (2, 3) || continue
            level = only(only(group.attrs["ome"]["multiscales"])["datasets"])
            @test only(level["coordinateTransformations"])["scale"] == ones(N + 1)
        end
        # `chunks` has one entry per axis that remains
        path = joinpath(dir, "chunks.zarr")
        cb = FrameWritingCallback(
            ZarrFrames(path; chunks = (8, 8)); saveat = 10, region = (:, 8, :)
        )
        solve(prob, SequentialCPM(); save_everystep = false, callback = cb)
        @test same_frame(PottsFrames(path)[3], cut(sol.u[3], (:, 8, :)))
        cb = FrameWritingCallback(
            ZarrFrames(joinpath(dir, "bad.zarr"); chunks = (8, 8, 8)); region = (:, 8, :)
        )
        @test_throws "`chunks`" init(prob, SequentialCPM(); callback = cb)
    end
end

@testitem "zarr frames: element types, empty arrays and special values" setup = [
    CP_zarr,
] tags = [:corepotts] begin
    mktempdir() do dir
        σ = zeros(Int32, 12, 10)
        σ[3:5, 3:5] .= 1
        x = zeros(Float64, 12, 10)
        x[1:5] .= (NaN, -0.0, Inf, 5.0e-324, reinterpret(Float64, 0x7ff8000000000123))
        st = initial_state(
            σ, [1];
            site = (;
                x, z = zeros(Float32, 12, 10), b = Array(σ .== 1), coarse = rand(3, 2),
            ),
            cell = (; none = zeros(Int32, 0, 1), u = UInt32[7], h = Float16[1.5]),
            model = (; n = [3]), history = (; ring = rand(Float32, 2, 1, 4)),
            shapes = (; coarse = (3, 2))
        )
        path = joinpath(dir, "a.zarr")
        write_frames(ZarrFrames(path), [-2 => st, 9 => st])
        frames = PottsFrames(path)
        @test frames.t == [-2, 9]
        @test all(same_frame(u, st) for u in frames)
        # NaN payloads and the sign of zero
        @test reinterpret(UInt64, frames[2].site.x) == reinterpret(UInt64, x)
        # negative control: an element type that Zarr has no name for is refused, before
        # anything is written
        bad = CPMState(st.ownership, merge(st.cell, (; s = [(1, 2)])))
        w = ZarrFrames(joinpath(dir, "bad.zarr"))
        err = @test_throws ArgumentError open_frames!(w, bad)
        @test occursin("cell/s", err.value.msg)
        @test !ispath(w.path)
    end
end

@testitem "zarr frames: many chunks from several tasks, and a slice" setup = [
    CP_zarr,
] tags = [:corepotts] begin
    dims = (50, 37, 41)
    chunks = (16, 16, 8)            # 4 × 3 × 6 chunks, partial at the far faces
    mktempdir() do dir
        states = [t => plain_state(dims; seed = t) for t in 1:8]
        # two writers at once, each with its own tasks
        paths = [joinpath(dir, "w$k.zarr") for k in 1:2]
        @sync for path in paths
            Threads.@spawn write_frames(ZarrFrames(path; chunks), states)
        end
        for path in paths
            frames = PottsFrames(path)
            @test frames.t == 1:8
            @test all(same_frame(frames[i], last(states[i])) for i in 1:8)
            files = [
                f for (d, _, fs) in walkdir(joinpath(path, "ownership", "c")) for f in fs
            ]
            @test length(files) == 8 * 4 * 3 * 6        # no temporary file is left
        end
        # a slice out of core: right, and read from the chunks that it touches only
        path = first(paths)
        z = zopen(path)["ownership"]
        mid = dims[3] ÷ 2           # 20: the chunk 3 of the z axis (17:24)
        σ = last(states[end]).ownership
        @test size(z) == (dims..., 8)
        @test z[:, :, mid, end] == σ[:, :, mid]
        c = last(states[2]).site.c
        @test zopen(path)["site"]["c"][3:20, 5, mid, 2] == c[3:20, 5, mid]
        frame = joinpath(path, "ownership", "c", "7")
        foreach(k -> k == "2" || rm(joinpath(frame, k); recursive = true), readdir(frame))
        @test z[:, :, mid, end] == σ[:, :, mid]
        # negative control: a slice in a deleted chunk reads as the fill value
        @test σ[:, :, 1] != z[:, :, 1, end] == zeros(Int32, dims[1:2])
        # the default chunks
        small = ZarrFrames(joinpath(dir, "small.zarr"))
        write_frames(small, [0 => plain_state((130, 20, 20))])
        @test zopen(small.path)["ownership"].metadata.chunks == (128, 20, 20, 1)
        # a history ring of a site array has the lattice's chunks, one for each slot; a ring
        # of a cell array is one chunk
        u = plain_state((130, 20, 20))
        ring = cat(u.site.c, 2 .* u.site.c; dims = 4)
        u = CPMState(u.ownership, u.cell; history = (; ring, cells = rand(3, 5)))
        w = write_frames(ZarrFrames(joinpath(dir, "ring.zarr")), [0 => u])
        history = zopen(w.path)["history"]
        @test history["ring"].metadata.chunks == (128, 20, 20, 1, 1)
        @test ZarrCore.dimension_names(history["ring"]) == ("x", "y", "z", "slot", "t")
        @test history["cells"].metadata.chunks == (3, 5, 1)
        @test same_frame(PottsFrames(w)[1], u)
        # negative controls: a chunk shape of another dimension, and bad chunk shapes
        w = ZarrFrames(joinpath(dir, "c.zarr"); chunks = (8, 8))
        @test_throws ArgumentError open_frames!(w, plain_state(dims))
        @test_throws ArgumentError ZarrFrames("c"; chunks = (8, 0))
        @test_throws ArgumentError ZarrFrames("c"; chunks = 8)
    end
end

@testitem "zarr frames: an uncommitted frame is not read" setup = [CP_zarr] tags = [
    :corepotts,
] begin
    mktempdir() do dir
        states = [10t => plain_state((20, 20); seed = t) for t in 1:3]
        # a killed run: byte copies of the open group (its writer is never closed)
        w = ZarrFrames(joinpath(dir, "run.zarr"))
        open_frames!(w, last(states[1]))
        cp(w.path, joinpath(dir, "none.zarr"))
        write_frame!(w, states[1]...)
        write_frame!(w, states[2]...)
        @test_throws ArgumentError PottsFrames(w)           # (this writer still writes)
        # two kills in the next frame: after its ownership and before its other arrays, and
        # between the new length of `mcs` and its entry
        for (name, commit) in (("data", false), ("mcs", true))
            path = joinpath(dir, name * ".zarr")
            cp(w.path, path)
            z = zopen(path, "w"; path = "ownership")
            resize!(z, 20, 20, 3)
            z[:, :, 3] = fill(Int32(9), 20, 20)
            commit && resize!(zopen(path, "w"; path = "mcs"), 3)
            frames = PottsFrames(path)
            @test frames.t == [10, 20]
            @test all(same_frame(frames[i], last(states[i])) for i in 1:2)
            @test_throws BoundsError frames[3]
        end
        # negative control: with its entry in `mcs`, the third frame is read
        path = joinpath(dir, "mcs.zarr")
        zopen(path, "w"; path = "mcs")[3:3] = [30]
        @test PottsFrames(path).t == [10, 20, 30]
        # before the first commit: no frames, and a new run can replace the group
        path = joinpath(dir, "none.zarr")
        @test isempty(PottsFrames(path).t)
        write_frames(ZarrFrames(path), states)
        @test PottsFrames(path).t == [10, 20, 30]
        # a failed write leaves only the committed frames, in every array
        bad = CPMState(last(states[3]).ownership, last(states[3]).cell; site = (; c = "x"))
        @test_throws MethodError write_frame!(w, 30, bad)
        @test size(zopen(w.path)["ownership"], 3) == 3
        close(w)
        @test size(zopen(w.path)["ownership"], 3) == 2
        @test PottsFrames(w).t == [10, 20]
    end
end

@testitem "zarr frames: a copy of a running solve's group has its frames" setup = [
    CP_zarr,
] tags = [:corepotts] begin
    # a simulated kill: a copy of the open group at MCS 7, when the writer task is idle (the
    # item above copies partly written frames). No process is killed.
    prob = zarr_problem((40, 40); tf = 12)
    mktempdir() do dir
        path, late = joinpath(dir, "run.zarr"), joinpath(dir, "late.zarr")
        cb = FrameWritingCallback(ZarrFrames(path))
        snapshot = DiscreteCallback(
            (u, t, i) -> t == 7, i -> (drain(cb); cp(path, late));
            save_positions = (false, false)
        )
        sol = solve(prob, SequentialCPM(); callback = CallbackSet(cb, snapshot))
        frames = PottsFrames(late)
        @test frames.t == 0:7
        @test all(same_frame(frames[i], sol[i]) for i in eachindex(frames))
        @test same_run(PottsFrames(path), sol)
    end
end

@testitem "zarr frames: one run per writer and path, and foreign files are kept" setup = [
    CP_zarr,
] tags = [:corepotts] begin
    using JLD2: JLD2
    st = plain_state((12, 12))
    mktempdir() do dir
        path = joinpath(dir, "run.zarr")
        w = ZarrFrames(path)
        @test_throws ArgumentError write_frame!(w, 0, st)       # not open
        open_frames!(w, st)
        @test_throws ArgumentError open_frames!(w, st)
        @test_throws ArgumentError open_frames!(ZarrFrames(path), st)
        write_frame!(w, 0, st)
        close(w)
        @test_throws ArgumentError open_frames!(w, st)          # holds a run
        # a FrameFile there would be hidden by the Zarr group
        @test_throws ArgumentError open_frames!(FrameFile(path), st)
        # a FrameFile and a ZarrFrames cannot open one new directory, also by another name
        # of it (relative, a slash at the end, a link)
        new = joinpath(dir, "new")
        for (a, b) in ((FrameFile, ZarrFrames), (ZarrFrames, FrameFile))
            w = a(new)
            open_frames!(w, st)
            symlink(new, joinpath(dir, "link"))
            for name in (new, new * "/", relpath(new), joinpath(dir, "link"))
                @test_throws ArgumentError open_frames!(b(name), st)
            end
            close(w)
            rm(joinpath(dir, "link"))
            rm(new; recursive = true)
        end
        # a relative path is that of the construction, whatever `cd` follows
        w = cd(() -> ZarrFrames("rel.zarr"), dir)
        write_frames(w, [1 => st])
        @test PottsFrames(joinpath(dir, "rel.zarr")).t == [1]
        # another file in the group, another Zarr group, a plain directory and a file:
        # refused and unchanged
        write(joinpath(path, "notes.txt"), "mine")
        zgroup(ZarrCore.DirectoryStore(joinpath(dir, "other")), "", 3)
        mkdir(joinpath(dir, "plain"))
        write(joinpath(dir, "plain", "data"), "mine")
        write(joinpath(dir, "file"), "mine")
        for name in ("run.zarr", "other", "plain", "file")
            @test_throws ArgumentError open_frames!(ZarrFrames(joinpath(dir, name)), st)
        end
        @test read(joinpath(path, "notes.txt"), String) == "mine"
        @test read(joinpath(dir, "plain", "data"), String) == "mine"
        @test PottsFrames(path).t == [0]
        @test_throws ArgumentError PottsFrames(joinpath(dir, "other"))
        # negative control: without the foreign file, a new run replaces the old one
        rm(joinpath(path, "notes.txt"))
        write_frames(ZarrFrames(path), [5 => st])
        @test PottsFrames(path).t == [5]
        # files of the user's inside the group of a part or an array: refused, and the run
        # and the files are unchanged
        for inner in (("cell", "mine"), ("site", "mine"), ("cell", "kind", "notes.txt"))
            mine = joinpath(path, inner...)
            if last(inner) == "mine"        # an array that the user added
                z = zcreate(
                    Int32, ZarrCore.DirectoryStore(path), 2; path = join(inner, '/'),
                    zarr_format = 3, compressor = ZarrCore.NoCompressor()
                )
                z[:] = Int32[4, 5]
            else
                write(mine, "mine")
            end
            err = @test_throws ArgumentError open_frames!(ZarrFrames(path), st)
            @test occursin(joinpath(inner...), err.value.msg)
            @test ispath(mine)
            @test same_frame(PottsFrames(path)[1], st)
            rm(mine; recursive = true)
        end
        # an unsupported compressor or element type fails before the old run is removed
        w = ZarrFrames(path; compressor = OldCompressor())
        @test_throws ArgumentError open_frames!(w, st)
        @test_throws ArgumentError open_frames!(
            ZarrFrames(path), CPMState(st.ownership, (; s = [(1, 2)]))
        )
        @test PottsFrames(path).t == [5]
        # a name like a temporary file's: a directory, or a file with another length, is the
        # user's
        for (name, make) in (
                ("jl_aB3dE6gH9j", mkdir), ("jl_tracks", mkdir), ("jl_notes", touch),
            )
            mine = joinpath(path, "cell", name)
            make(mine)
            @test_throws ArgumentError open_frames!(ZarrFrames(path), st)
            @test ispath(mine)
            rm(mine)
        end
        @test PottsFrames(path).t == [5]
        # negative control: the temporary files that a kill leaves are not the user's
        foreach(d -> write(joinpath(path, d, "jl_aB3dE6gH9j"), "x"), ("", "cell", "mcs"))
        write_frames(ZarrFrames(path), [6 => st])
        @test PottsFrames(path).t == [6]
        # the path choice: a directory without `zarr.json` is a FrameFile's
        ff = joinpath(dir, "ff")
        write_frames(FrameFile(ff), [1 => st])
        @test PottsFrames(ff).source isa FrameFile
        # a compressor of the user's, and one that is not a compressor
        c = ZarrFrames(joinpath(dir, "c"); compressor = ZarrCore.NoCompressor())
        @test occursin("; compressor = ", repr(c))
        @test !occursin("compressor", repr(ZarrFrames("c"; chunks = (8, 8))))
        write_frames(c, [1 => st])
        @test same_frame(PottsFrames(c)[1], st)
        @test_throws ArgumentError open_frames!(ZarrFrames(ff * "2"; compressor = 1), st)
    end
end

@testitem "zarr frames: read-back across divisions and deaths" setup = [CP_zarr] tags = [
    :corepotts, :lifecycle,
] begin
    # cell 1 dies at MCS 2, cell 2 divides at MCS 4 (its daughter reuses slot 1) and both
    # halves divide at MCS 6, into unused slots
    σ = zeros(Int32, 30, 30)
    σ[3:8, 3:8] .= 1
    σ[14:25, 14:21] .= 2
    function event(st, p, ctx, key, mcs, c)
        mcs == 2 && c == 1 && return EVENT_REMOVE
        (mcs == 4 && c == 2 || mcs == 6) && return EVENT_DIVIDE
        return EVENT_NONE
    end
    lat = Lattice((30, 30))
    f = CPMFunction(
        gg_delta_H; commit! = gg_commit!, temperature = gg_temperature,
        lifecycle = Lifecycle(event)
    )
    prob = PottsProblem(f, lc_state(σ, [1, 2], lat; capacity = 6), lat, (0, 9), gg_params())
    mktempdir() do dir
        path = joinpath(dir, "run.zarr")
        cb = FrameWritingCallback(ZarrFrames(path))
        sol = solve(prob, SequentialCPM(); callback = cb)
        @test sol.stats.lifecycle.divisions == 3
        frames = PottsFrames(path; prob)
        @test same_run(frames, sol)
        # the run had the events: a death, a reused slot with a new generation, new slots
        volumes = [u.cell.volume for u in frames]
        @test any(v -> v[1] == 0, volumes)
        @test frames[end].cell.generation[1] > frames[1].cell.generation[1]
        @test count(>(0), volumes[end]) == 4
        @test maximum(frames[end].ownership) > 2 == maximum(frames[1].ownership)
    end
end

@testitem "zarr frames: OME-Zarr 0.5 metadata" setup = [CP_zarr] tags = [:corepotts] begin
    using ZarrCore: JSON
    readjson(path...) = JSON.parse(read(joinpath(path..., "zarr.json"), String))
    mktempdir() do dir
        for dims in ((14, 12), (14, 12, 10))
            axes = length(dims) == 2 ? ["t", "y", "x"] : ["t", "z", "y", "x"]
            path = joinpath(dir, "run$(length(dims)).zarr")
            write_frames(ZarrFrames(path), [t => plain_state(dims) for t in 0:1])
            group = readjson(path)
            @test (group["zarr_format"], group["node_type"]) == (3, "group")
            ome = group["attributes"]["ome"]
            @test ome["version"] == "0.5"
            @test haskey(ome, "image-label")
            image = only(ome["multiscales"])
            @test [a["name"] for a in image["axes"]] == axes
            types = [a["type"] for a in image["axes"]]
            @test types == ["time"; fill("space", length(dims))]
            level = only(image["datasets"])
            transform = only(level["coordinateTransformations"])
            @test transform["type"] == "scale"
            @test transform["scale"] == ones(length(axes))
            # the level is the ownership array, with the axes of the image
            array = readjson(path, level["path"])
            @test level["path"] == "ownership"
            @test array["node_type"] == "array"
            @test array["data_type"] == "int32"
            @test array["dimension_names"] == axes
            @test array["shape"] == [2; reverse(collect(dims))]
            @test array["chunk_grid"]["configuration"]["chunk_shape"][1] == 1
            zstd = array["codecs"][end]
            @test (zstd["name"], zstd["configuration"]["level"]) == ("zstd", 1)
            # the other arrays are plain arrays
            @test readjson(path, "site", "c")["dimension_names"] == axes
            @test readjson(path, "cell", "kind")["dimension_names"] == ["t", "cell"]
            @test group["attributes"]["potts"]["cell"] == ["kind", "volume", "generation"]
        end
        # negative control: a lattice axis is not lost or swapped by the reversal
        σ = zeros(Int32, 5, 4)
        σ[5, 1] = 1
        path = joinpath(dir, "order.zarr")
        write_frames(
            ZarrFrames(path; compressor = ZarrCore.NoCompressor()),
            [0 => initial_state(σ, [1])]
        )
        raw = reinterpret(Int32, read(joinpath(path, "ownership", "c", "0", "0", "0")))
        @test findall(==(1), raw) == [5]        # x varies fastest: C order of (t, y, x)
    end
end

@testitem "zarr frames: a warm step without a frame allocates nothing" setup = [
    CP_zarr,
] tags = [:corepotts] begin
    prob = zarr_problem((40, 40); tf = 100)
    mktempdir() do dir
        cb = FrameWritingCallback(ZarrFrames(joinpath(dir, "run.zarr")); saveat = 50)
        integ = init(prob, SequentialCPM(); callback = cb, save_everystep = false)
        bytes(integ) = @allocated step!(integ)
        step!(integ, 3)
        bytes(integ)
        drain(cb)                   # the writer task has finished the first frame
        @test bytes(integ) == 0
        @test bytes(integ) == 0
        step!(integ, 50 - integ.t - 1)
        # negative control: the step with a frame allocates
        @test bytes(integ) > 0
        solve!(integ)
        @test PottsFrames(joinpath(dir, "run.zarr")).t == [0, 50, 100]
    end
end
