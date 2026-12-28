# Frames as files that image and visualization programs open: `VTKFrames` (ParaView) and
# `TiffFrames` (Fiji). Each frame is a set of images, arrays with one value per site
# (`_image_plan`): `ownership`, the site arrays on the lattice's grid, and cell arrays with
# the value of each site's owner. The extensions (WriteVTK, TiffImages) write the image
# files; what both share is here, without a dependency.
#
# The index. `frames.csv` in the writer's directory has one line per committed frame, its
# number and its MCS, written after the frame's images: a killed run keeps every committed
# frame. Its first line names the format, so that a new run replaces only a directory that
# such a writer wrote.

"""
    VTKFrames(path; cells = nothing, spacing = nothing, origin = nothing, compress = 1)

Construct a frame writer of VTK files for ParaView: a directory at `path` with one image
data file (`.vti`) per frame, and the time series `frames.pvd`.

Load WriteVTK (`using WriteVTK`) to write one. Open `frames.pvd` in ParaView: its time is
the MCS. The file is complete after every frame, so it can be opened while the run
continues, or after a killed run.

Each site is one voxel (a pixel in 2D) with these cell data in VTK's sense, one value per
site:
- `ownership`: the cell number of the site, 0 for the medium;
- each site array on the lattice's grid, under its own name; a site array with one more
  axis before the lattice's, such as a size of `(2, X, Y)`, is a vector;
- each cell array of `cells`: the value of the site's owner, 0 for the medium.

Element types are kept (`Bool` is written as `UInt8`, `Float16` as `Float32`). A site array
on another grid, such as a coarse field, is left out with a warning. The other cell arrays,
the model arrays and the history are left out without one. To keep the whole state, write a
[`FrameFile`](@ref) too.

VTK files are for viewing: [`read_frame`](@ref) refuses a `VTKFrames`, and
[`frame_times`](@ref) returns the MCS of the frames. As for a `FrameFile`, a `VTKFrames`
holds one run, a second writer at a path that is being written is refused, and a new
`VTKFrames` at the path of an earlier run replaces that run. A directory that holds other
files is refused.

# Arguments
- `path::AbstractString`: the directory of the files. A relative path is resolved here,
  against the current directory.

# Keywords
- `cells = nothing`: the names of the cell arrays to write, for example `[:kind, :volume]`.
  They need `ownership` in the frame. The default is `kind`, when the frame has it and
  `ownership`.
- `spacing = nothing`: the distance between neighboring sites, a number or one number per
  axis of the frame. The default is 1. For a `region` with a step, give the step times the
  lattice's spacing.
- `origin = nothing`: the position of the frame's first site, a number per axis of the
  frame. The default is the spacing on each axis, so that site `(i, j)` lies at
  `(i, j) .* spacing`.
- `compress::Integer = 1`: the zlib level, from 0 (no compression) to 9.

A frame does not know its lattice's geometry: a hexagonal lattice appears as its index grid.

# Examples
```jldoctest
julia> using CorePotts

julia> VTKFrames("/data/run1"; cells = [:kind, :volume])
VTKFrames("/data/run1"; cells = [:kind, :volume])
```

See also [`FrameWritingCallback`](@ref), [`TiffFrames`](@ref), [`ZarrFrames`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
mutable struct VTKFrames <: AbstractFrameWriter
    const path::String
    const cells::Union{Nothing, Vector{Symbol}}
    const spacing::Union{Nothing, Float64, Vector{Float64}}
    const origin::Union{Nothing, Vector{Float64}}
    const compress::Int
    @atomic state::Int      # 0 new, 1 writing, 2 written (set when the writing starts)
    dims::Dims              # the frames' grid
    n::Int                  # the committed frames
end
function VTKFrames(
        path::AbstractString; cells = nothing, spacing = nothing, origin = nothing,
        compress::Integer = 1
    )
    0 <= compress <= 9 ||
        throw(ArgumentError("VTKFrames: `compress` = $compress; give a level from 0 to 9"))
    if spacing !== nothing
        spacing = spacing isa Real ? Float64(spacing) : collect(Float64, spacing)
        all(x -> isfinite(x) && x > 0, spacing) ||
            throw(ArgumentError("VTKFrames: `spacing` = $spacing; give positive numbers"))
    end
    if origin !== nothing
        origin = collect(Float64, origin)
        all(isfinite, origin) ||
            throw(ArgumentError("VTKFrames: `origin` = $origin; give finite numbers"))
    end
    return VTKFrames(
        _frame_dir(path), _image_cells(cells), spacing, origin, Int(compress), 0, (), 0
    )
end

"""
    TiffFrames(path; labels = UInt16, cells = nothing)

Construct a frame writer and reader of TIFF images, for Fiji (ImageJ) and other image
programs: a directory at `path` with one folder of images per array.

Load TiffImages (`using TiffImages`) to write or read one. Each folder has one file per
frame, named by the frame's number: `ownership/000001.tif`, `site/<name>/000001.tif` and
`cell/<name>/000001.tif`. A 3D frame is a stack with one page per `z`. Open a folder in Fiji
with *File › Import › Image Sequence*. The table `frames.csv` holds the MCS of each frame.

The images are:
- `ownership`: the cell number of each site, 0 for the medium, as `labels` numbers;
- `site/<name>`: each site array on the lattice's grid;
- `cell/<name>`: each cell array of `cells`, with the value of each site's owner, 0 for the
  medium.

The `x` axis points right and the `y` axis points down, as image programs draw them. The
files are not compressed. `Bool` and `UInt8` arrays are written as 8-bit images, `UInt16` as
16-bit, the other integers as signed 32-bit and floats as `Float32`: a `Float64` array is
rounded. A number that its image cannot hold is an error. A site array on another grid, such
as a coarse field, or with more axes than the lattice is left out with a warning. The other
cell arrays, the model arrays and the history are left out without one.

`PottsFrames(path)` reads back `ownership` (as `Int32`) and the site arrays, not the cell
arrays, so such a frame cannot restart a run or be drawn by kind. To keep the whole state,
write a [`FrameFile`](@ref) too.

As for a `FrameFile`, a `TiffFrames` holds one run, a second writer at a path that is being
written is refused, and a new `TiffFrames` at the path of an earlier run replaces that run.
A directory that holds other files is refused. A killed run keeps every frame that
`frames.csv` lists.

# Arguments
- `path::AbstractString`: the directory of the images. A relative path is resolved here,
  against the current directory.

# Keywords
- `labels = UInt16`: the number type of the `ownership` image: `UInt16` (cell numbers up to
  65535), `Int32`, or `Float32` (up to 16777216), which ImageJ shows without a conversion.
- `cells = nothing`: the names of the cell arrays to write, for example `[:kind, :volume]`.
  They need `ownership` in the frame. The default is `kind`, when the frame has it and
  `ownership`.

# Examples
```jldoctest
julia> using CorePotts

julia> TiffFrames("/data/run1"; labels = Int32)
TiffFrames("/data/run1"; labels = Int32)
```

See also [`FrameWritingCallback`](@ref), [`PottsFrames`](@ref), [`VTKFrames`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
mutable struct TiffFrames <: AbstractFrameWriter
    const path::String
    const labels::DataType
    const cells::Union{Nothing, Vector{Symbol}}
    @atomic state::Int      # 0 new, 1 writing, 2 written (set when the writing starts)
    dims::Dims              # the frames' grid
    n::Int                  # the committed frames
end
function TiffFrames(path::AbstractString; labels = UInt16, cells = nothing)
    labels in (UInt16, Int32, Float32) || throw(
        ArgumentError("TiffFrames: `labels` = $labels; give `UInt16`, `Int32` or `Float32`")
    )
    return TiffFrames(_frame_dir(path), labels, _image_cells(cells), 0, (), 0)
end

const _ImageFrames = Union{VTKFrames, TiffFrames}

_image_cells(::Nothing) = nothing
_image_cells(name::Symbol) = [name]
_image_cells(names) = unique!(collect(Symbol, names))

function _show_writer(io::IO, w, defaults)
    print(io, nameof(typeof(w)), "(", repr(w.path))
    sep = "; "
    for (name, default) in pairs(defaults)
        x = getfield(w, name)
        x == default && continue
        print(io, sep, name, " = ", x)
        sep = ", "
    end
    return print(io, ")")
end
function Base.show(io::IO, w::VTKFrames)
    defaults = (; cells = nothing, spacing = nothing, origin = nothing, compress = 1)
    return _show_writer(io, w, defaults)
end
function Base.show(io::IO, w::TiffFrames)
    return _show_writer(io, w, (; labels = UInt16, cells = nothing))
end

# ---------------------------------------------------------------------------------------
# The images of a frame

# the grid of a frame: its ownership array's, or the one that its site arrays share
function _image_grid(w, u)
    u.ownership === nothing || return size(u.ownership)
    grids = unique(Any[size(a) for a in values(u.site)])
    length(grids) == 1 && return only(grids)
    throw(
        ArgumentError(
            "$(nameof(typeof(w))): the frame has no `ownership`, and its site arrays have \
                $(isempty(grids) ? "no" : "more than one") size, so its grid is not known; \
                add `ownership` to `save_idxs`"
        )
    )
end

# the site arrays of a frame that have an image on `grid`, and the names of the others
function _image_sites(w, u, grid::Dims{N}) where {N}
    shown, hidden = Symbol[], Symbol[]
    for (name, a) in pairs(u.site)
        vector = w isa VTKFrames && ndims(a) == N + 1 && size(a)[2:end] == grid
        push!(size(a) == grid || vector ? shown : hidden, name)
    end
    return shown, hidden
end

# the cell arrays of `w.cells`, checked
function _image_cell_names(w, u)
    w.cells === nothing &&
        return u.ownership !== nothing && haskey(u.cell, :kind) ? [:kind] : Symbol[]
    isempty(w.cells) && return w.cells
    what = nameof(typeof(w))
    u.ownership === nothing && throw(
        ArgumentError("$what: `cells` needs `ownership` in the frame (`save_idxs`)")
    )
    for name in w.cells
        haskey(u.cell, name) || throw(
            ArgumentError(
                "$what: the frame has no cell array `$name` (`cells`); it has \
                    $(join(keys(u.cell), ", "))"
            )
        )
        ndims(u.cell[name]) == 1 || throw(
            ArgumentError("$what: the cell array `$name` has more than one number per cell")
        )
    end
    return w.cells
end

# The images of the frames shaped like `u`, as `(part, name, element type)`: read from the
# arrays' types and sizes only, so it also holds for the frame of `open_frames!`, whose
# values are not defined
function _image_plan(w, u)
    grid = _image_grid(w, u)
    plan = Tuple{Symbol, Symbol, DataType}[]
    u.ownership === nothing ||
        push!(plan, (:ownership, :ownership, eltype(u.ownership)))
    for name in first(_image_sites(w, u, grid))
        push!(plan, (:site, name, eltype(u.site[name])))
    end
    for name in _image_cell_names(w, u)
        push!(plan, (:cell, name, eltype(u.cell[name])))
    end
    return plan
end

# one image of the frame `u`
function _site_image(u, part::Symbol, name::Symbol)
    part === :ownership && return u.ownership
    part === :site && return u.site[name]
    return _owner_values(u.ownership, u.cell[name])
end

# the value `a[c]` of the owner `c` of each site, 0 for the medium
function _owner_values(σ::AbstractArray, a::AbstractVector{T}) where {T}
    return T[c > 0 ? a[c] : zero(T) for c in σ]
end

# ---------------------------------------------------------------------------------------
# The index and the directory

const _IMAGE_INDEX = "frames.csv"
_image_format(::VTKFrames) = "# PottsDynamics.jl VTK frames 1"
_image_format(::TiffFrames) = "# PottsDynamics.jl TIFF frames 1"
# the files that a writer makes, by their path in its directory (with `/`)
_image_files(::VTKFrames) = r"^(frames\.pvd|\.?frame_\d{6,}\.vti)$"
_image_files(::TiffFrames) = r"^(ownership|site/[^/]+|cell/[^/]+)/\.?\d{6,}\.tif$"

_image_number(n::Integer) = lpad(n, 6, '0')
# start the index of frames of the size `grid`, with no frame
function _write_index(w, grid::Dims)
    head = "$(_image_format(w)), size $(join(grid, " x "))\nframe,mcs\n"
    _write_renamed(tmp -> write(tmp, head), joinpath(w.path, _IMAGE_INDEX))
    return nothing
end

# Claim the writer's directory for the frames of states like `u`: check the frame, and
# remove an earlier run
function _open_images!(w::_ImageFrames, u)
    # every check of the arguments comes before anything on disk changes
    grid = _image_grid(w, u)
    _image_plan(w, u)
    length(grid) <= 3 || throw(
        ArgumentError("$(nameof(typeof(w))): the frames have $(length(grid)) axes, above 3")
    )
    _, hidden = _image_sites(w, u, grid)
    isempty(hidden) || @warn "$(nameof(typeof(w))): the site arrays $(join(hidden, ", ")) \
        are not on the grid $grid of the frames and are not written" maxlog = 1
    _claim_frames!(w)
    try
        _clear_images!(w)
        _write_index(w, grid)
        w.dims, w.n = grid, 0
    catch
        _release_frames!(w, 0)
        rethrow()
    end
    return nothing
end

# Remove an earlier run of the same format, if it is all that the directory holds. The
# index goes to 0 frames first and stays until the new one replaces it, so that a kill in
# between leaves a directory that the next run can replace.
function _clear_images!(w)
    names = String[]
    for (dir, dirs, files) in walkdir(w.path)
        for file in [files; filter(d -> islink(joinpath(dir, d)), dirs)]
            push!(names, replace(relpath(joinpath(dir, file), w.path), '\\' => '/'))
        end
    end
    isempty(names) && isempty(readdir(w.path)) && return nothing
    foreign = filter(names) do name
        !(name in (_IMAGE_INDEX, "." * _IMAGE_INDEX)) && !occursin(_image_files(w), name)
    end
    ours = _IMAGE_INDEX in names && _read_index(w) !== nothing
    others = first(ours ? foreign : readdir(w.path), 3)
    ours && isempty(foreign) || throw(
        ArgumentError(
            "$(nameof(typeof(w))) replaces only a run that a $(nameof(typeof(w))) wrote, \
                and $(repr(w.path)) holds other files ($(join(others, ", "))); give a new \
                path"
        )
    )
    _write_index(w, ())
    for name in names
        name == _IMAGE_INDEX || rm(joinpath(w.path, name))
    end
    # (the folders, now empty)
    foreach(readdir(w.path; join = true)) do dir
        isdir(dir) && rm(dir; recursive = true)
    end
    return nothing
end

# The frames' grid and MCS from the index, or `nothing` when `w` did not write it. A line
# without its end was cut by a kill.
function _read_index(w)
    path = joinpath(w.path, _IMAGE_INDEX)
    isfile(path) || return nothing
    text = read(path, String)
    startswith(text, _image_format(w)) || return nothing
    lines = split(text[1:something(findlast('\n', text), 0)], '\n'; keepempty = false)
    head = match(r", size ([0-9x ]*)$", first(lines))
    head === nothing && return nothing
    grid = Tuple(parse.(Int, split(head[1], " x "; keepempty = false)))
    return grid, Int[parse(Int, last(split(l, ','))) for l in lines[3:end]]
end

# Write frame `t` with `save(n)`, which returns the files of frame number `n`, and commit
# it. After a failure, `files(n)` are removed: no image lies outside the index.
function _commit_images!(save::F, files::G, w::_ImageFrames, t) where {F, G}
    (@atomic w.state) == 1 ||
        throw(ArgumentError("$w is not open for writing: call `open_frames!` first"))
    n = w.n + 1
    try
        save(n)
        open(io -> write(io, "$n,$t\n"), joinpath(w.path, _IMAGE_INDEX), "a")
    catch
        foreach(f -> rm(f; force = true), files(n))
        rethrow()
    end
    w.n = n
    return nothing
end
# write a file under a hidden name and rename it, so that a kill leaves no partial image
function _write_renamed(save::F, path) where {F}
    tmp = joinpath(dirname(path), "." * basename(path))
    try
        save(tmp)
        mv(tmp, path; force = true)
    catch
        rm(tmp; force = true)
        rethrow()
    end
    return nothing
end

function Base.close(w::_ImageFrames)
    (@atomic w.state) == 1 && _release_frames!(w, 2)
    return nothing
end

function _image_index(w::_ImageFrames)
    index = _read_index(w)
    index === nothing && throw(
        ArgumentError(
            "$(repr(w.path)) holds no frames of a $(nameof(typeof(w))): no \
                `$_IMAGE_INDEX` that starts with $(repr(_image_format(w)))"
        )
    )
    return index
end

frame_times(w::_ImageFrames) = last(_image_index(w))
function read_frame(w::VTKFrames, i::Integer)
    throw(
        ArgumentError(
            "a VTKFrames is written for ParaView and not read back; write a FrameFile or \
                a ZarrFrames too (two callbacks in a `CallbackSet`) to read the frames"
        )
    )
end

# the reader of the frames at `path`, for `PottsFrames(path)`
function _frame_source(path)
    isfile(joinpath(path, "zarr.json")) && return ZarrFrames(path)
    index = joinpath(path, _IMAGE_INDEX)
    if isfile(index)
        head = readline(index)
        for w in (VTKFrames(path), TiffFrames(path))
            startswith(head, _image_format(w)) && return w
        end
    end
    return FrameFile(path)
end
