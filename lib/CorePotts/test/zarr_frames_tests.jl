# Frames in a Zarr group (`ZarrFrames`): the frames read back equal the in-memory saves in
# 2D and 3D, a frame of many chunks is written from several tasks, a slice is read without the
# rest, an uncommitted frame is never read, and the group's metadata are those of an
# OME-Zarr 0.5 label image. Each property has a negative control.

@testsetup module CP_zarr
using Test, CorePotts, Random, ZarrCore, ZarrZstd
using SciMLBase: SciMLBase, ReturnCode
include("shared/gg_model.jl")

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
            site = (; x, z = zeros(Float32, 12, 10), b = Array(σ .== 1), coarse = rand(3, 2)),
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

@testitem "zarr frames: a killed process keeps its committed frames" setup = [
    CP_zarr,
] tags = [:corepotts] begin
    # byte copies of the group of a running solve, as in the FrameFile test
    prob = zarr_problem((40, 40); tf = 12)
    mktempdir() do dir
        path, late = joinpath(dir, "run.zarr"), joinpath(dir, "late.zarr")
        snapshot = DiscreteCallback(
            (u, t, i) -> t == 7, i -> (sleep(0.5); cp(path, late));
            save_positions = (false, false)
        )
        cb = FrameWritingCallback(ZarrFrames(path))
        sol = solve(prob, SequentialCPM(); callback = CallbackSet(cb, snapshot))
        frames = PottsFrames(late)
        @test 6 <= length(frames) <= 8      # frames 0–7, at most 2 in the buffers
        @test frames.t == 0:(length(frames) - 1)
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
        # the path choice: a directory without `zarr.json` is a FrameFile's
        ff = joinpath(dir, "ff")
        write_frames(FrameFile(ff), [1 => st])
        @test PottsFrames(ff).source isa FrameFile
        # a compressor of the user's, and one that is not a compressor
        c = ZarrFrames(joinpath(dir, "c"); compressor = ZarrCore.NoCompressor())
        write_frames(c, [1 => st])
        @test same_frame(PottsFrames(c)[1], st)
        @test_throws ArgumentError open_frames!(ZarrFrames(ff * "2"; compressor = 1), st)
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
        sleep(0.5)                  # the writer task finishes the first frame
        bytes(integ)
        @test bytes(integ) == 0
        @test bytes(integ) == 0
        step!(integ, 50 - integ.t - 1)
        # negative control: the step with a frame allocates
        @test bytes(integ) > 0
        solve!(integ)
        @test PottsFrames(joinpath(dir, "run.zarr")).t == [0, 50, 100]
    end
end
