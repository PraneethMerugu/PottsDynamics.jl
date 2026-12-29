# Frames as VTK and TIFF files (`VTKFrames`, `TiffFrames`): the files hold the saved states,
# read by a small parser of the VTK format (which is not the writer's code) and by
# TiffImages and `PottsFrames`; every committed frame survives a kill; and only an earlier
# run is replaced. Each property has a negative control.

@testsetup module CP_images
using Test, CorePotts, Random, TiffImages, WriteVTK
# (the extensions of the other two writers)
using JLD2: JLD2
using ZarrCore: ZarrCore
using ZarrZstd: ZarrZstd
using WriteVTK: LightXML
using SciMLBase: SciMLBase, ReturnCode
include("shared/gg_model.jl")

function image_problem(dims; side = 6, tf = 20, F = Float32)
    σ, kinds = blocks(dims, side)
    rng = MersenneTwister(1)
    st = initial_state(
        σ, kinds;
        site = (;
            c = rand(rng, F, dims), mark = rand(rng, Bool, dims),
            n = rand(rng, Int16, dims),
        ),
        model = (; m = [2.5]), cell = (; w = rand(rng, Float32, length(kinds)))
    )
    p = gg_params()
    length(dims) == 3 && (p = merge(p, (; J = p.J / 8, V0 = Float64(side^3), λ = 0.1)))
    return PottsProblem(GG, st, Lattice(dims), (0, tf), p; contact = Moore(1), seed = 3)
end

# a 16×16 lattice with a coarse array of 4×4
function coarse_problem()
    σ, kinds = blocks((16, 16), 4)
    rng = MersenneTwister(1)
    st = initial_state(
        σ, kinds; shapes = (; coarse = (4, 4)),
        site = (; c = rand(rng, Float32, 16, 16), coarse = rand(rng, Float32, 4, 4))
    )
    p = merge(gg_params(), (; λ = 0.0))
    return PottsProblem(GG, st, Lattice((16, 16)), (0, 4), p; contact = Moore(1), seed = 3)
end

# the value of the owner of each site, by a loop
function owners(u, a)
    out = zeros(eltype(a), size(u.ownership))
    for i in eachindex(out)
        c = u.ownership[i]
        c == 0 || (out[i] = a[c])
    end
    return out
end

const VTK_TYPES = Dict(
    string(T) => T for T in (
            Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64,
        )
)
# A `.vti` file without compression: its attributes and its arrays by name. Written from the
# format's description: raw data after `_`, each block a UInt64 length and the values.
function read_vti(path)
    bytes = read(path)
    mark = codeunits("<AppendedData encoding=\"raw\">\n_")
    at = first(findfirst(mark, bytes)) + length(mark)
    head = String(bytes[1:(at - length(mark) - 1)])
    attr(tag, name) = match(Regex("<$tag [^>]*$name=\"([^\"]*)\""), head)[1]
    arrays = Dict{String, Vector}()
    for m in eachmatch(r"<DataArray ([^>]*)/>", head)
        a = Dict(x[1] => x[2] for x in eachmatch(r"(\w+)=\"([^\"]*)\"", m[1]))
        o = at + parse(Int, a["offset"])
        n = Int(only(reinterpret(UInt64, bytes[o:(o + 7)])))
        T = VTK_TYPES[a["type"]]
        arrays[a["Name"]] = collect(reinterpret(T, bytes[(o + 8):(o + 7 + n)]))
    end
    numbers(name) = parse.(Float64, split(attr("ImageData", name)))
    return (;
        extent = Int.(numbers("WholeExtent")), origin = numbers("Origin"),
        spacing = numbers("Spacing"), arrays, celldata = occursin("<CellData>", head),
    )
end
# the time series: `(MCS, file)` of each frame, by an XML parser
function read_pvd(dir)
    doc = LightXML.parse_file(joinpath(dir, "frames.pvd"))
    sets = LightXML.find_element(LightXML.root(doc), "Collection")
    out = [
        (parse(Int, LightXML.attribute(e, "timestep")), LightXML.attribute(e, "file"))
            for e in LightXML.child_elements(sets)
    ]
    LightXML.free(doc)
    return out
end

function plain_state(dims; seed = 1, labels = Int32(0):Int32(3))
    rng = MersenneTwister(seed)
    return initial_state(
        rand(rng, labels, dims), ones(Int, last(labels));
        site = (; c = randn(rng, Float32, dims))
    )
end
function write_frames(w, frames)
    open_frames!(w, last(first(frames)))
    foreach(((t, u),) -> write_frame!(w, t, u), frames)
    close(w)
    return w
end
const WRITERS = (VTKFrames, TiffFrames)
# every file and directory at `path`, with the contents of the files
function tree(path)
    out = Dict{String, Vector{UInt8}}()
    for (d, ds, fs) in walkdir(path)
        foreach(x -> out[relpath(joinpath(d, x), path) * "/"] = UInt8[], ds)
        foreach(x -> out[relpath(joinpath(d, x), path)] = read(joinpath(d, x)), fs)
    end
    return out
end

include("shared/export_all.jl")
end

@testitem "image frames: the VTK files hold the saved states" setup = [CP_images] tags = [
    :corepotts,
] begin
    mktempdir() do dir
        for dims in ((40, 33), (20, 18, 16))
            path = joinpath(dir, "run$(length(dims))")
            w = VTKFrames(path; cells = [:kind, :w], compress = 0)
            cb = FrameWritingCallback(w; saveat = 5)
            sol = solve(image_problem(dims), SequentialCPM(); saveat = 5, callback = cb)
            @test sol[1].ownership != sol[end].ownership
            series = read_pvd(path)
            @test first.(series) == sol.t == frame_times(w) == 0:5:20
            for (u, (t, file)) in zip(sol.u, series)
                v = read_vti(joinpath(path, file))
                pad(x, z) = [x; fill(z, 3 - length(x))]
                @test v.extent == vec([zeros(Int, 3) pad([dims...], 0)]')
                # site 1 is centered at 1
                @test v.origin[1:length(dims)] == fill(0.5, length(dims))
                @test v.spacing == ones(3) && v.celldata
                a = v.arrays
                @test a["ownership"] == vec(u.ownership) && a["ownership"] isa Vector{Int32}
                @test a["c"] == vec(u.site.c) && a["c"] isa Vector{Float32}
                @test a["mark"] == vec(u.site.mark) && a["mark"] isa Vector{UInt8}
                @test a["n"] == vec(u.site.n) && a["n"] isa Vector{Int16}
                @test a["kind"] == vec(owners(u, u.cell.kind))
                @test a["w"] == vec(owners(u, u.cell.w))
                @test a["TimeValue"] == [t]
                @test length(a) == 7
            end
            # negative control: another frame differs
            v = read_vti(joinpath(path, last(series[1])))
            @test v.arrays["ownership"] != vec(sol[end].ownership)
        end
        # by default the arrays are compressed (`read_vti` reads files without compression)
        small = write_frames(VTKFrames(joinpath(dir, "z")), [0 => plain_state((64, 64))])
        big = write_frames(
            VTKFrames(joinpath(dir, "raw"); compress = 0), [0 => plain_state((64, 64))]
        )
        size_of(w) = filesize(joinpath(w.path, "frame_000001.vti"))
        @test size_of(small) < size_of(big)
        # the place and the spacing of a region
        w = VTKFrames(
            joinpath(dir, "cut"); spacing = (4, 2), origin = (3, 5), compress = 0,
            cells = Symbol[]
        )
        write_frames(w, [0 => plain_state((5, 6))])
        v = read_vti(joinpath(w.path, "frame_000001.vti"))
        @test v.origin[1:2] == [1, 4] && v.spacing[1:2] == [4, 2]
        @test !haskey(v.arrays, "kind")
        # a site array with an axis before the lattice's is a vector
        u = CPMState(ones(Int32, 4, 5), (;); site = (; v = rand(Float32, 2, 4, 5)))
        w = write_frames(VTKFrames(joinpath(dir, "vector"); compress = 0), [0 => u])
        file = joinpath(w.path, "frame_000001.vti")
        @test read_vti(file).arrays["v"] == vec(u.site.v)
        @test occursin("Name=\"v\" NumberOfComponents=\"2\"", read(file, String))
    end
end

@testitem "image frames: the TIFF images read back" setup = [CP_images] tags = [
    :corepotts,
] begin
    raw(T, file) = reinterpret(T, collect(TiffImages.load(file; verbose = false)))
    mktempdir() do dir
        for dims in ((40, 33), (20, 18, 16)), labels in (UInt16, Int32, Float32)
            path = joinpath(dir, "run$(length(dims))$labels")
            w = TiffFrames(path; labels, cells = [:kind, :w])
            cb = FrameWritingCallback(w; saveat = 10)
            sol = solve(image_problem(dims), SequentialCPM(); saveat = 10, callback = cb)
            frames = PottsFrames(path)
            @test frames.source isa TiffFrames && frames.t == sol.t == 0:10:20
            for (i, u) in enumerate(sol.u)
                v = frames[i]
                @test v.ownership == u.ownership && v.ownership isa Array{Int32}
                @test v.site.c == u.site.c && v.site.c isa Array{Float32}
                @test v.site.mark == u.site.mark && v.site.n == u.site.n
                @test isempty(v.cell) && isempty(v.model)
                file = "00000$i.tif"
                # the pixels: rows are y and columns are x, a page per z
                pixels = raw(labels, joinpath(path, "ownership", file))
                @test permutedims(pixels, (2, 1, 3:length(dims)...)) == u.ownership
                w = raw(Float32, joinpath(path, "cell", "w", file))
                @test permutedims(w, (2, 1, 3:length(dims)...)) == owners(u, u.cell.w)
                @test isfile(joinpath(path, "cell", "kind", file))
            end
            @test frames[1].ownership != sol[end].ownership     # negative control
            @test_throws BoundsError read_frame(frames.source, 4)
        end
        # grids whose last axes are 1, a line and a single site, and a Float64 array
        for dims in ((5, 1), (4, 3, 1), (1, 1, 2), (7,), ())
            σ = rand(Int32(0):Int32(2), dims...)
            σ isa Array || (σ = fill(σ))
            u = CPMState(σ, (;); site = (; c = fill(0.1, dims)))
            for W in WRITERS
                path = joinpath(dir, "$W$(length(dims))$(prod(dims))")
                w = write_frames(W(path), [3 => u])
                @test frame_times(w) == [3]
                W === TiffFrames || continue
                v = read_frame(w, 1)
                @test v.ownership == σ && size(v.site.c) == dims
                @test all(==(0.1f0), v.site.c)
            end
        end
        # a number that the image cannot hold: an error that names the way out
        u = CPMState(fill(Int32(70_000), 3, 3), (;))
        w = TiffFrames(joinpath(dir, "large"))
        open_frames!(w, u)
        @test_throws "labels = Int32" write_frame!(w, 0, u)
        close(w)
        @test isempty(frame_times(w)) && isempty(readdir(joinpath(w.path, "ownership")))
        w = write_frames(TiffFrames(joinpath(dir, "wide"); labels = Int32), [0 => u])
        @test read_frame(w, 1).ownership == u.ownership
    end
end

@testitem "image frames: a region, solo and in a batch" setup = [
    CP_batched, CP_images,
] tags = [:corepotts, :sciml] begin
    # every file of a directory, by its path in it
    function files(dir)
        out = Dict{String, Vector{UInt8}}()
        for (d, _, fs) in walkdir(dir), f in fs
            out[relpath(joinpath(d, f), dir)] = read(joinpath(d, f))
        end
        return out
    end
    alg = CheckerboardCPM()
    base = image_problem((60, 60); side = 5, tf = 12)
    base = remake(base; p = merge(base.p, (; λ = 0.0)))
    mktempdir() do dir
        for W in WRITERS, (k, region) in enumerate((nothing, (:, 7), (1:3:60, 2:3:60)))
            runs(name) = map(1:3) do r
                w = W(joinpath(dir, "$W$k$name$r"))
                cb = FrameWritingCallback(w; saveat = 4, region)
                return remake(base; replica = UInt32(r), callback = cb)
            end
            foreach(q -> solve(q, alg; save_everystep = false), runs("solo"))
            CorePotts._batch_solve!(host_batch(runs("batch"), alg; group = 64, fuse = 8))
            read_all(name) = [files(joinpath(dir, "$W$k$name$r")) for r in 1:3]
            xs, ys = read_all("batch"), read_all("solo")
            @test xs == ys && all(x -> length(x) >= 6, xs)
            @test xs[1] != xs[2]                    # negative control
            W === TiffFrames || continue
            ref = solve(remake(base; replica = UInt32(2)), alg; saveat = 4)
            at = something(region, (:, :))
            frames = PottsFrames(joinpath(dir, "$W$(k)batch2"))
            @test frames.t == ref.t
            @test all(i -> frames[i].ownership == ref[i].ownership[at...], 1:4)
        end
    end
end

@testitem "image frames: writers at once" setup = [CP_images] tags = [:corepotts] begin
    states = [t => plain_state((50, 60); seed = t) for t in 1:4]
    mktempdir() do dir
        for W in WRITERS
            @sync for k in 1:8
                Threads.@spawn write_frames(W(joinpath(dir, "$W$k")), states)
            end
            write_frames(W(joinpath(dir, "$(W)0")), states)
            sub = W === VTKFrames ? "" : "ownership"
            n = W === VTKFrames ? "frame_000004.vti" : "000004.tif"
            one = read(joinpath(dir, "$(W)0", sub, n))
            @test all(k -> read(joinpath(dir, "$W$k", sub, n)) == one, 1:8)
        end
    end
end

@testitem "image frames: a kill, a failure and an earlier run" setup = [CP_images] tags = [
    :corepotts,
] begin
    st = plain_state((9, 8))
    first_image(W) =
        W === VTKFrames ? "frame_000001.vti" : joinpath("ownership", "000001.tif")
    mktempdir() do dir
        for W in WRITERS
            at(name) = joinpath(dir, "$W$name")
            # the directory after each frame is a whole run: a copy of it reads
            w = W(at("a"))
            open_frames!(w, st)
            @test isempty(frame_times(w))
            for t in (-2, 0, 7)
                write_frame!(w, t, st)
                cp(at("a"), at("copy"); force = true)
                @test last(PottsFrames(at("copy")).t) == t
                W === VTKFrames && @test last(read_pvd(at("copy")))[1] == t
            end
            # a line of the index that a kill cut is no frame
            index = joinpath(at("copy"), "frames.csv")
            text = read(index, String)
            write(index, chop(text))
            @test PottsFrames(at("copy")).t == [-2, 0]
            write(index, text)
            @test PottsFrames(at("copy")).t == [-2, 0, 7]
            # a second writer of the path, also of the other format, while this one writes
            for V in WRITERS
                @test_throws "another frame writer" open_frames!(V(at("a")), st)
            end
            close(w)
            @test_throws "holds a run already" open_frames!(w, st)
            @test_throws "not open" write_frame!(w, 9, st)
            # a frame that fails leaves nothing, and the frames before it stay
            w = W(at("fail"))
            open_frames!(w, st)
            write_frame!(w, 1, st)
            before = [readdir(d) for (d, _, _) in walkdir(at("fail"))]
            bad = CPMState(st.ownership .+ Int32(100), st.cell; site = st.site)
            @test_throws Exception write_frame!(w, 2, bad)      # an owner with no kind
            @test [readdir(d) for (d, _, _) in walkdir(at("fail"))] == before
            write_frame!(w, 3, st)
            close(w)
            @test frame_times(w) == [1, 3]
            W === VTKFrames && @test first.(read_pvd(at("fail"))) == [1, 3]
            # a new run replaces the earlier one, whole
            write_frames(W(at("fail")), [5 => st])
            @test PottsFrames(at("fail")).t == [5]
            @test isfile(joinpath(at("fail"), first_image(W)))
            @test count(!isempty, [f for (_, _, f) in walkdir(at("fail"))]) ==
                (W === VTKFrames ? 1 : 4)       # the index and the folders of images
            # a kill while it removed the earlier run: the rest is still replaced
            index = joinpath(at("fail"), "frames.csv")
            folders = CorePotts._read_index(w).folders
            CorePotts._write_index(w, (9, 8), folders; removing = 1)
            @test isempty(PottsFrames(at("fail")).t)
            @test occursin("# removing 1\nframe,mcs\n", read(index, String))
            W === VTKFrames || rm(joinpath(at("fail"), "cell"); recursive = true)
            @test frame_times(write_frames(W(at("fail")), [6 => st])) == [6]
            # any other file is kept, and the directory refused
            keep = joinpath(at("fail"), "notes.txt")
            write(keep, "mine")
            for V in (WRITERS..., FrameFile, ZarrFrames)
                @test_throws "other files" open_frames!(V(at("fail")), st)
            end
            @test read(keep, String) == "mine" && PottsFrames(at("fail")).t == [6]
            rm(keep)
            # a directory with files that only look like ours
            mkpath(joinpath(at("look"), "ownership"))
            write(joinpath(at("look"), first_image(W)), "x")
            @test_throws "other files" open_frames!(W(at("look")), st)
            @test isfile(joinpath(at("look"), first_image(W)))
        end
    end
end

@testitem "image frames: what a frame needs, and messages" setup = [CP_images] tags = [
    :corepotts,
] begin
    σ = ones(Int32, 6, 5)
    c = rand(Float32, 6, 5)
    mktempdir() do dir
        for W in WRITERS
            w = W(joinpath(dir, "$W"))
            refused(msg, w, u) = begin
                @test_throws ArgumentError open_frames!(w, u)
                @test_throws msg open_frames!(w, u)
                @test !ispath(w.path)
            end
            # the grid of a frame without `ownership`
            refused("add `ownership`", w, CPMState(nothing, (; kind = [1])))
            two = CPMState(nothing, (;); site = (; c, d = rand(3, 3)))
            refused("add `ownership`", w, two)
            refused("no element type", w, CPMState(σ, (;); site = (; s = fill(1im, 6, 5))))
            refused("axes, above 3", w, CPMState(ones(Int32, 2, 2, 2, 2), (;)))
            v = W(joinpath(dir, "$W"); cells = [:nope])
            refused("no cell array `nope`", v, CPMState(σ, (; kind = [1])))
            v = W(joinpath(dir, "$W"); cells = [:kind])
            refused("needs `ownership`", v, CPMState(nothing, (; kind = [1]); site = (; c)))
            v = W(joinpath(dir, "$W"); cells = :pair)
            refused("more than one number", v, CPMState(σ, (; pair = rand(2, 1))))
            # site arrays without `ownership`, and a coarse one that is left out
            write_frames(w, [0 => CPMState(nothing, (;); site = (; c))])
            @test frame_times(w) == [0]
            u = CPMState(σ, (;); site = (; c, coarse = rand(3, 3)))
            w = W(joinpath(dir, "$(W)coarse"))
            msg = (:warn, r"coarse are not on the lattice's grid")
            @test_logs msg write_frames(w, [0 => u])
            W === TiffFrames && @test keys(read_frame(w, 1).site) == (:c,)
            # each run warns, not only the first
            w = W(joinpath(dir, "$(W)coarse"))
            @test_logs msg open_frames!(w, u)
            close(w)
            # a name that is no folder's
            bad = CPMState(σ, (;); site = NamedTuple{(Symbol("a/b"),)}((c,)))
            W === TiffFrames && refused("no valid folder name", W(joinpath(dir, "n")), bad)
            bad = CPMState(σ, (;); site = NamedTuple{(Symbol("a\n"),)}((c,)))
            W === TiffFrames && refused("no valid folder name", W(joinpath(dir, "n")), bad)
            file = joinpath(dir, "$(W)file")
            write(file, "x")
            @test_throws "is a file" open_frames!(W(file), u)
        end
        w = VTKFrames(joinpath(dir, "names"); cells = [:c])
        both = CPMState(σ, (; c = [1.0]); site = (; c))
        @test_throws "the same name" open_frames!(w, both)
        w = VTKFrames(joinpath(dir, "axes"); spacing = (1, 1, 1))
        @test_throws "`spacing` has 3 numbers" open_frames!(w, CPMState(σ, (;)))
        @test_throws "not read back" PottsFrames(joinpath(dir, "$VTKFrames"))[1]
        @test_throws ArgumentError VTKFrames("a"; compress = 10)
        @test_throws ArgumentError VTKFrames("a"; spacing = 0)
        @test_throws ArgumentError VTKFrames("a"; origin = (NaN, 1))
        @test_throws ArgumentError TiffFrames("a"; labels = UInt8)
        @test_throws "holds no frames" frame_times(TiffFrames(joinpath(dir, "none")))
        @test occursin("spacing = 0.5", repr(VTKFrames("a"; spacing = 0.5)))
        for (w, hint) in ((VTKFrames("a"), "WriteVTK"), (TiffFrames("a"), "TiffImages"))
            @test_throws hint CorePotts._no_frame_method(:open_frames!, w)
        end
    end
end

@testitem "image frames: a directory of one format refuses the others" setup = [
    CP_images,
] tags = [:corepotts] begin
    st = plain_state((9, 8))
    all4 = (FrameFile, ZarrFrames, VTKFrames, TiffFrames)
    mktempdir() do dir
        for W in all4
            path = joinpath(dir, "$W")
            write_frames(W(path), [4 => st])
            before = tree(path)
            @test CorePotts._frames_format(path)[1] === W
            for V in all4
                V === W && continue
                v = V(path)
                msg = "$(nameof(V)) replaces only a run that a $(nameof(V)) wrote"
                @test_throws msg open_frames!(v, st)
                @test_throws "other files" open_frames!(v, st)      # (not left claimed)
                @test tree(path) == before
            end
            @test PottsFrames(path).source isa W && PottsFrames(path).t == [4]
            # negative control: the same format replaces it
            @test frame_times(write_frames(W(path), [5 => st])) == [5]
        end
        # an index that no writer wrote
        path = joinpath(dir, "mine")
        mkpath(path)
        write(joinpath(path, "frames.csv"), "a,b\n1,2\n")
        for V in all4
            @test_throws "other files (frames.csv" open_frames!(V(path), st)
        end
        @test read(joinpath(path, "frames.csv"), String) == "a,b\n1,2\n"
    end
end

@testitem "image frames: only the files of the earlier run are removed" setup = [
    CP_images,
] tags = [:corepotts] begin
    st = plain_state((9, 8))
    mktempdir() do dir
        for W in WRITERS
            path = joinpath(dir, "$W")
            write_frames(W(path), [1 => st, 2 => st])
            image(n) = W === VTKFrames ? "frame_$n.vti" : "site/c/$n.tif"
            # files and folders of the user's: each blocks the run, which changes nothing
            mine = [
                "site/my_masks/000123.tif", "site/my_masks/000001.tif", "cell/w/000001.tif",
                "site/mine/", "mine/", "site/c/mine/", "ownership/mine/", "notes.txt",
                image("000004"), image("000000"), image("0000001"), "." * image("9"),
                "site/000001.tif", ".frames.csv",
            ]
            run = tree(path)
            for name in mine
                new = joinpath(path, name)
                mkpath(endswith(name, '/') ? new : dirname(new))
                endswith(name, '/') || write(new, "mine")
                before = tree(path)
                @test_throws "other files" open_frames!(W(path), st)
                @test tree(path) == before
                # (away again, a folder after what it holds)
                extra = sort!(collect(setdiff(keys(tree(path)), keys(run))); rev = true)
                foreach(x -> rm(rstrip(joinpath(path, x), '/')), extra)
                @test tree(path) == run
            end
            # a link is the user's, whatever its name and its target
            target = joinpath(dir, "target$W")
            mkpath(target)
            write(joinpath(target, "a"), "mine")
            for (name, to) in ((image("000003"), joinpath(target, "a")), ("link", target))
                symlink(to, joinpath(path, name))
                @test_throws "other files" open_frames!(W(path), st)
                @test read(joinpath(target, "a"), String) == "mine"
                rm(joinpath(path, name))
            end
            @test frame_times(W(path)) == [1, 2]
            # negative control: what a kill leaves of the frame after the last one, and of
            # the index, is the writer's
            write(joinpath(path, image("000003")), "x")
            inner, file = splitdir(image("000003"))
            write(joinpath(path, inner, "." * file), "x")
            write(joinpath(path, ".frames.csv"), "# PottsDyn")
            write_frames(W(path), [7 => st])
            @test frame_times(W(path)) == [7]
            clean = write_frames(W(joinpath(dir, "clean$W")), [7 => st])
            @test tree(path) == tree(clean.path)
            # a first index that a kill cut
            for text in ("", "# PottsDyn", read(joinpath(path, "frames.csv"), String))
                new = mkpath(joinpath(dir, "first$W"))
                write(joinpath(new, ".frames.csv"), text)
                write_frames(W(new), [7 => st])
                @test tree(new) == tree(clean.path)
                rm(new; recursive = true)
            end
            # a removal that a kill cut after some files: the next run finishes it
            w = W(path)
            write_frames(w, [t => st for t in 1:3])
            folders = CorePotts._read_index(w).folders
            CorePotts._write_index(w, (9, 8), folders; removing = 3)
            rm(joinpath(path, image("000001")))
            @test isempty(frame_times(w))
            write_frames(W(path), [7 => st])
            @test tree(path) == tree(clean.path)
        end
    end
end

@testitem "image frames: a coarse array of the size of the region" setup = [
    CP_batched, CP_images,
] tags = [:corepotts, :sciml] begin
    base = coarse_problem()
    alg = CheckerboardCPM()
    images(W, path) = W === TiffFrames ? readdir(joinpath(path, "site")) :
        filter(
            n -> haskey(read_vti(joinpath(path, "frame_000001.vti")).arrays, n),
            ["c", "coarse"]
        )
    mktempdir() do dir
        for W in WRITERS, (k, region) in enumerate(((1:4, 1:4), nothing))
            writer(path) = W === VTKFrames ? VTKFrames(path; compress = 0) : W(path)
            runs(name; kw...) = map(1:2) do r
                w = writer(joinpath(dir, "$W$k$name$r"))
                cb = FrameWritingCallback(w; saveat = 2, region, kw...)
                return remake(base; replica = UInt32(r), callback = cb)
            end
            msg = (:warn, r"the site arrays coarse are not on the lattice's grid")
            for q in runs("solo")
                @test_logs msg match_mode = :any solve(q, alg; save_everystep = false)
            end
            B = host_batch(runs("batch"), alg; group = 64, fuse = 4)
            @test_logs msg msg match_mode = :any CorePotts._batch_solve!(B)
            for r in 1:2
                solo, batch = joinpath(dir, "$W$(k)solo$r"), joinpath(dir, "$W$(k)batch$r")
                @test images(W, solo) == ["c"] == images(W, batch)
                @test tree(solo) == tree(batch)
                W === TiffFrames || continue
                ref = solve(remake(base; replica = UInt32(r)), alg; saveat = 2)
                at = something(region, (:, :))
                frames = PottsFrames(batch)
                @test all(i -> frames[i].site.c == ref[i].site.c[at...], 1:3)
            end
            # the coarse array alone has no image, also without `ownership`
            q = first(runs("alone"; save_idxs = [:coarse]))
            @test_throws "no site array on the lattice's grid" solve(q, alg)
        end
        # negative control: the writer of whole states keeps the coarse array
        path = joinpath(dir, "jld2")
        cb = FrameWritingCallback(FrameFile(path); saveat = 2, region = (1:4, 1:4))
        solve(remake(base; callback = cb), alg; save_everystep = false)
        @test PottsFrames(path)[1].site.coarse == base.u0.site.coarse
        # a vector's array is not cut by a region, also when it has the region's size
        u = CPMState(ones(Int32, 4, 4), (;); site = (; v = rand(Float32, 2, 4, 4)))
        whole = CPMState(ones(Int32, 16, 16), (;); site = u.site)
        @test CorePotts._image_sites(VTKFrames("a"), u, whole, (4, 4)) == Symbol[]
        @test CorePotts._image_sites(VTKFrames("a"), u, u, (4, 4)) == [:v]
    end
end

@testitem "image frames: the orientation of a TIFF image" setup = [CP_images] tags = [
    :corepotts,
] begin
    raw(file) = reinterpret(UInt16, collect(TiffImages.load(file; verbose = false)))
    mktempdir() do dir
        # site (x, y) has the number 10x + y
        σ = Int32[10x + y for x in 1:4, y in 1:3]
        w = write_frames(TiffFrames(joinpath(dir, "2")), [0 => CPMState(σ, (;))])
        image = raw(joinpath(w.path, "ownership", "000001.tif"))
        @test image == [10x + y for y in 1:3, x in 1:4]     # row y from the top, column x
        @test permutedims(image) == σ == read_frame(w, 1).ownership
        @test rotr90(image) == reverse(σ; dims = 2) != σ    # negative control: `y` flipped
        σ = Int32[100x + 10y + z for x in 1:4, y in 1:3, z in 1:2]
        w = write_frames(TiffFrames(joinpath(dir, "3")), [0 => CPMState(σ, (;))])
        stack = raw(joinpath(w.path, "ownership", "000001.tif"))
        @test permutedims(stack, (2, 1, 3)) == σ == read_frame(w, 1).ownership
    end
end

@testitem "image frames: a warning for cell numbers above the image's" setup = [
    CP_images,
] tags = [:corepotts] begin
    σ = ones(Int32, 4, 4)
    state(n) = CPMState(σ, (; kind = ones(Int32, n), pair = ones(Float32, 2, n)))
    mktempdir() do dir
        k = Ref(0)
        open_new(u; kw...) = begin
            w = TiffFrames(joinpath(dir, string(k[] += 1)); kw...)
            open_frames!(w, u)
            close(w)
        end
        msg = (:warn, r"room for 65536 cells.*`labels = Int32`"s)
        @test_logs msg open_new(state(65536))
        @test_logs msg open_new(state(65536))           # each run
        # negative controls: a number less, wider labels, and frames without cell numbers
        @test_logs open_new(state(65535))
        @test_logs open_new(state(65536); labels = Int32)
        @test_logs open_new(state(65536); labels = Float32)
        u = CPMState(nothing, state(65536).cell; site = (; c = rand(4, 4)))
        @test_logs open_new(u; cells = Symbol[])
        # a run whose frames hold only `ownership`: from the cells of the state
        p = image_problem((12, 12); side = 6, tf = 2)
        for (max_cells, logs) in ((70_000, 1), (100, 0))
            w = TiffFrames(joinpath(dir, "run$logs"))
            cb = FrameWritingCallback(w; saveat = 1, save_idxs = [:ownership])
            q = remake(p; callback = cb)
            st = initial_state(
                p.u0.ownership, ones(Int, max_cells); site = p.u0.site, model = p.u0.model,
                cell = (; w = zeros(Float32, max_cells))
            )
            logger = Test.TestLogger()
            Base.CoreLogging.with_logger(logger) do
                solve(remake(q; u0 = st), SequentialCPM(); save_everystep = false)
            end
            hit = count(l -> occursin("cannot hold every cell", l.message), logger.logs)
            @test hit == logs
        end
    end
end
