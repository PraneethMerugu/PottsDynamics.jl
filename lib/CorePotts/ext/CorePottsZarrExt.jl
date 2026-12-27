# The Zarr format of `ZarrFrames`: one Zarr v3 group per run, which is also an OME-Zarr 0.5
# label image.
#
#   zarr.json          the group: `ome` (multiscales and image-label) and `potts` (the
#                      format and the names of the arrays of each part of the state, in
#                      order)
#   mcs                the MCS of each committed frame: the commit marker
#   ownership          (x, y[, z], t), the one level of the multiscales image
#   cell/<name>, site/<name>, model/<name>, history/<name>
#                      the other arrays, each with the time as its last axis
#
# ZarrCore stores Julia's axes reversed, so on disk the axes are (t[, z], y, x), the order
# that OME-Zarr requires. A chunk of these arrays holds one frame, so it is written once
# (`mcs` has longer chunks, which each commit replaces).
#
# A frame is committed by its entry in `mcs`, written after every other array. `resize!`
# publishes a new length before the data arrive, so after a kill the arrays can be longer
# than `mcs`, and the last entry of `mcs` can still be its fill value (`UNCOMMITTED`): the
# reader stops there. ZarrCore writes each file under a temporary name and renames it.
# `resize!` rewrites an array's `zarr.json` without its attributes, so all metadata of our
# own are in the group's, which is written once.
module CorePottsZarrExt

using CorePotts: CorePotts, CPMState, ZarrFrames
using ZarrCore: ZarrCore, DirectoryStore, ZArray, zcreate, zgroup, zopen
using ZarrZstd: ZarrZstd

const FORMAT = "PottsDynamics.jl zarr frames 1"
const PARTS = (:cell, :site, :model, :history)
const UNCOMMITTED = typemin(Int64)

# the element types that Zarr v3 has a name for
const ZarrNumber = Union{
    Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float16, Float32,
    Float64,
}

# one array on disk: its place in the state, its frame shape and the chunk shape of a frame
struct Leaf
    part::Symbol                # :ownership, or one of PARTS
    name::Symbol
    dims::Dims
    chunks::Dims
    z::ZArray
end

mutable struct Writer
    const leaves::Vector{Leaf}
    const mcs::ZArray
    n::Int                      # the committed frames
end

struct Reader
    t::Vector{Int}
    ownership::Union{Nothing, ZArray}
    parts::NamedTuple           # part => name => ZArray
end

leaf_path(part, name) = part === :ownership ? "ownership" : string(part, '/', name)
leaf_array(u, l::Leaf) =
    l.part === :ownership ? u.ownership : getfield(getfield(u, l.part), l.name)

# ---------------------------------------------------------------------------------------
# Metadata

axis_names(N) = ("x", "y", "z")[1:N]

function default_chunks(dims::Dims{N}) where {N}
    return map(n -> clamp(n, 1, N >= 3 ? 128 : 1024), dims)
end

# The site shapes of a state: of its ownership and site arrays
function site_shapes(u)
    shapes = Any[size(a) for a in values(u.site)]
    u.ownership === nothing || push!(shapes, size(u.ownership))
    return shapes
end
# the lattice axes that an array starts with: all axes of an ownership or site array, all
# but the last (the slots) of a history ring of one, none of the other arrays
function lattice_axes(part, dims::Dims{N}, shapes) where {N}
    part in (:ownership, :site) && return N
    return part === :history && N >= 1 && dims[1:(N - 1)] in shapes ? N - 1 : 0
end

# The chunk shape of one frame of an array: `chunks` over the lattice axes, one slot of a
# lattice-shaped history ring, the whole frame of the small arrays
function leaf_chunks(dims::Dims{N}, L, chunks) where {N}
    L == 0 && return max.(dims, 1)
    space = dims[1:L]
    slots = ntuple(_ -> 1, N - L)
    chunks === nothing && return (default_chunks(space)..., slots...)
    length(chunks) == L || throw(
        ArgumentError(
            "ZarrFrames: `chunks` = $chunks has $(length(chunks)) axes, and an array of \
                the state has $L lattice axes"
        )
    )
    return (clamp.(chunks, 1, max.(space, 1))..., slots...)
end

function leaf_dimension_names(part, ::Dims{N}, L) where {N}
    1 <= L <= 3 && return (axis_names(L)..., ntuple(_ -> "slot", N - L)..., "t")
    part === :cell && return (ntuple(_ -> nothing, max(N - 1, 0))..., "cell", "t")
    return (ntuple(_ -> nothing, N)..., "t")
end

# OME-Zarr 0.5: one level, no units (a frame does not know the lattice spacing), and the
# time axis counts frames (their MCS are in `mcs`). No `colors`: the labels are not known
# when the metadata are written.
function ome_metadata(N)
    space = [Dict("name" => n, "type" => "space") for n in reverse(axis_names(N))]
    level = Dict(
        "path" => "ownership",
        "coordinateTransformations" => [Dict("type" => "scale", "scale" => ones(N + 1))]
    )
    image = Dict(
        "name" => "ownership", "axes" => [Dict("name" => "t", "type" => "time"); space],
        "datasets" => [level]
    )
    return Dict(
        "version" => "0.5", "multiscales" => [image],
        "image-label" => Dict("version" => "0.5")
    )
end

function group_attributes(u)
    potts = Dict{String, Any}("format" => FORMAT, "ownership" => u.ownership !== nothing)
    for part in PARTS
        potts[String(part)] = collect(String.(keys(getfield(u, part))))
    end
    attrs = Dict{String, Any}("potts" => potts)
    if u.ownership !== nothing && ndims(u.ownership) in (2, 3)
        attrs["ome"] = ome_metadata(ndims(u.ownership))
    end
    return attrs
end

# the `potts` metadata of a group that ZarrFrames wrote, or nothing
function potts_metadata(path)
    isfile(joinpath(path, "zarr.json")) || return nothing
    attrs = zopen(DirectoryStore(path), "r"; zarr_format = 3).attrs
    potts = get(attrs, "potts", nothing)
    potts isa AbstractDict && get(potts, "format", nothing) == FORMAT || return nothing
    return potts
end

# ---------------------------------------------------------------------------------------
# Writing

# the compressor of `w`, checked
function checked_compressor(w::ZarrFrames)
    c = w.compressor === nothing ? ZarrZstd.ZstdCompressor(; level = 1) : w.compressor
    c isa ZarrCore.Compressor || throw(
        ArgumentError(
            "ZarrFrames: `compressor` is a $(typeof(c)); give a ZarrCore compressor, for \
                example `ZarrZstd.ZstdCompressor(; level = 3)`"
        )
    )
    ZarrCore.v2_to_v3_codecs(c, 1)      # throws if Zarr v3 has no codec for it
    return c
end

# the arrays that `open_frames!` will create: (part, name, element type, dims, lattice axes,
# chunks)
function plan_leaves(w::ZarrFrames, u)
    plan = Tuple{Symbol, Symbol, DataType, Dims, Int, Dims}[]
    shapes = site_shapes(u)
    function add!(part, name, a)
        eltype(a) <: ZarrNumber || throw(
            ArgumentError(
                "ZarrFrames cannot store $(leaf_path(part, name)): Zarr has no element \
                    type $(eltype(a)). Leave it out with `save_idxs`, or write a FrameFile"
            )
        )
        L = lattice_axes(part, size(a), shapes)
        push!(plan, (part, name, eltype(a), size(a), L, leaf_chunks(size(a), L, w.chunks)))
        return nothing
    end
    u.ownership === nothing || add!(:ownership, :ownership, u.ownership)
    for part in PARTS, (name, a) in pairs(getfield(u, part))
        add!(part, name, a)
    end
    return plan
end

# ZarrCore writes a file under a temporary name (`tempname`) first, which a kill can leave
# behind
is_temporary(path) = occursin(r"^jl_[0-9A-Za-z]{10}$", basename(path)) && isfile(path)

# The files and directories at `path` that a ZarrFrames did not write, given the `potts`
# metadata of its group: looks at the group, the group of each part and each array, not at
# the chunks
function foreign_files(path, potts)
    foreign = String[]
    function check(dir, known)
        isdir(joinpath(path, dir)) || return nothing
        for name in readdir(joinpath(path, dir))
            name in known || is_temporary(joinpath(path, dir, name)) ||
                push!(foreign, joinpath(dir, name))
        end
        return nothing
    end
    check("", ("zarr.json", "mcs", "ownership", String.(PARTS)...))
    arrays = ["mcs", "ownership"]
    for part in String.(PARTS)
        check(part, ["zarr.json"; potts[part]])
        append!(arrays, joinpath.(part, potts[part]))
    end
    foreach(a -> check(a, ("zarr.json", "c")), arrays)
    return foreign
end

# Remove an earlier run at the path, if it is all there is. `mcs` goes first and the group's
# metadata last, so that a kill in between leaves a run with no frames, which the next run
# can replace.
function remove_old!(path)
    names = readdir(path)
    isempty(names) && return nothing
    potts = potts_metadata(path)
    foreign = potts === nothing ? names : foreign_files(path, potts)
    isempty(foreign) || throw(
        ArgumentError(
            "ZarrFrames replaces only a run that a ZarrFrames wrote, and $(repr(path)) \
                holds other files ($(join(first(foreign, 3), ", "))); give a new path"
        )
    )
    for name in ["mcs"; setdiff(names, ("mcs", "zarr.json")); "zarr.json"]
        rm(joinpath(path, name); recursive = true, force = true)
    end
    return nothing
end

function CorePotts.open_frames!(w::ZarrFrames, u)
    # every check of the arguments comes before anything on disk changes
    compressor = checked_compressor(w)
    plan = plan_leaves(w, u)
    CorePotts._claim_frames!(w)
    try
        w.reader = nothing
        remove_old!(w.path)
        store = DirectoryStore(w.path)
        zgroup(store, "", 3; attrs = group_attributes(u))
        mcs = zcreate(
            Int64, store, 0; path = "mcs", zarr_format = 3, chunks = (1024,), compressor,
            fill_value = UNCOMMITTED, dimension_names = ("t",)
        )
        for part in PARTS
            isempty(getfield(u, part)) || zgroup(store, String(part), 3)
        end
        leaves = map(plan) do (part, name, T, dims, L, chunks)
            z = zcreate(
                T, store, dims..., 0; path = leaf_path(part, name), zarr_format = 3,
                chunks = (chunks..., 1), compressor,
                dimension_names = leaf_dimension_names(part, dims, L)
            )
            Leaf(part, name, dims, chunks, z)
        end
        w.writer = Writer(leaves, mcs, 0)
    catch
        CorePotts._release_frames!(w, 0)
        rethrow()
    end
    return nothing
end

function CorePotts.write_frame!(w::ZarrFrames, t::Integer, u)
    (@atomic w.state) == 1 ||
        throw(ArgumentError("$w is not open for writing: call `open_frames!` first"))
    r = w.writer::Writer
    n = r.n + 1
    for l in r.leaves
        write_array!(l.z, leaf_array(u, l), n, l.dims, l.chunks)
    end
    # the commit
    resize!(r.mcs, (n,))
    r.mcs[n:n] = Int64[t]
    r.n = n
    return nothing
end

# Write `a` as frame `n` of `z`. ZarrCore encodes the chunks of one assignment one after the
# other, so several chunks are assigned from several tasks: each chunk is a file of its own,
# and no task writes metadata.
function write_array!(z, a::Array{T, N}, n, dims::Dims{N}, chunks::Dims{N}) where {T, N}
    size(a) == dims ||
        throw(DimensionMismatch("a frame array has size $(size(a)), expected $dims"))
    resize!(z, (dims..., n))
    isempty(a) && return nothing
    grid = CartesianIndices(cld.(dims, chunks))
    if length(grid) == 1
        z[axes(a)..., n:n] = reshape(a, dims..., 1)
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:min(length(grid), Threads.nthreads())
        Threads.@spawn while true
            k = Threads.atomic_add!(next, 1)
            k <= length(grid) || break
            write_chunk!(z, a, n, dims, chunks, Tuple(grid[k]))
        end
    end
    return nothing
end

function write_chunk!(z, a::Array{T, N}, n, dims, chunks, I) where {T, N}
    r = map((i, c, d) -> ((i - 1) * c + 1):min(i * c, d), I, chunks, dims)
    z[r..., n:n] = reshape(a[r...], length.(r)..., 1)
    return nothing
end

function Base.close(w::ZarrFrames)
    if (@atomic w.state) == 1
        try
            # after a failed write: drop the frame that was not committed
            r = w.writer::Writer
            for z in (r.mcs, (l.z for l in r.leaves)...)
                size(z, ndims(z)) > r.n &&
                    resize!(z, (size(z)[1:(ndims(z) - 1)]..., r.n))
            end
        finally
            w.writer = nothing
            CorePotts._release_frames!(w, 2)
        end
    end
    w.reader = nothing
    return nothing
end

# ---------------------------------------------------------------------------------------
# Reading

function reader(w::ZarrFrames)
    (@atomic w.state) == 1 &&
        throw(ArgumentError("$w is open for writing; read it after the run"))
    w.reader === nothing || return w.reader::Reader
    potts = potts_metadata(w.path)
    potts === nothing && throw(
        ArgumentError(
            "$(repr(w.path)) is not a frame group (a ZarrFrames writes one; its `potts` \
                attribute has `format` = $(repr(FORMAT)))"
        )
    )
    store = DirectoryStore(w.path)
    # a run killed while it replaced an earlier one has no `mcs` yet: no frames
    t = Int[]
    if isfile(joinpath(w.path, "mcs", "zarr.json"))
        for x in zopen(store, "r"; path = "mcs", zarr_format = 3)[:]
            x == UNCOMMITTED && break
            push!(t, x)
        end
    end
    open_array(path) = zopen(store, "r"; path, zarr_format = 3)
    # without frames, a killed run can also lack arrays
    names(part) = isempty(t) ? () : Tuple(Symbol.(potts[String(part)]))
    ownership = !isempty(t) && potts["ownership"] ? open_array("ownership") : nothing
    parts = NamedTuple{PARTS}(
        map(PARTS) do part
            ns = names(part)
            NamedTuple{ns}(map(n -> open_array(leaf_path(part, n)), ns))
        end
    )
    return w.reader = Reader(t, ownership, parts)
end

CorePotts.frame_times(w::ZarrFrames) = copy(reader(w).t)

function CorePotts.read_frame(w::ZarrFrames, i::Integer)
    r = reader(w)
    checkbounds(Bool, r.t, i) || throw(BoundsError(w, i))
    parts = map(part -> map(z -> read_array(z, i), part), r.parts)
    ownership = r.ownership === nothing ? nothing : read_array(r.ownership, i)
    return CPMState(ownership, parts.cell, parts.site, parts.model, parts.history)
end

function read_array(z::ZArray{T, M}, i) where {T, M}
    dims = size(z)[1:(M - 1)]
    any(iszero, dims) && return Array{T}(undef, dims)
    return reshape(z[ntuple(_ -> Colon(), M - 1)..., i:i], dims)
end

end # module CorePottsZarrExt
