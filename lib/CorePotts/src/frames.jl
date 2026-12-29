# Frames written to disk while a run continues (`FrameWritingCallback`), and a lazy reader
# of written frames (`PottsFrames`).
#
# At a frame, the callback copies the state (or the leaves of `save_idxs`) into one of two
# reused host buffers and hands the buffer to a writer task on the run's device, which
# appends it to the file and gives the buffer back. The AMDGPU and CUDA extensions pin the
# buffers (`KernelAbstractions.pagelock!`; on CUDA only those of 64 KiB or more, and a pin
# that fails leaves the buffer pageable). On Metal they are not pinned. The copy is
# `KernelAbstractions.copyto!`, which a backend may run asynchronously or not (AMDGPU 2.13 uses
# `hipMemcpyWithStream`, which blocks the host until the copy is done), followed by an event
# (`record_event`) that the writer task waits for (`wait_event`, then `synchronize`) before
# it writes. So the design moves the file write off the run's thread; whether the copy also
# overlaps the run is up to the backend. The run waits for a buffer only when both are still
# in use. A failure of the writer task is raised on the run's task at the next frame or at
# the end of the run (`FrameWriteError`); the writer task closes the writer whatever
# happens, and `solve!` stops the writer task when the run fails or is interrupted. Before
# the buffers are unpinned, the run's device queue is waited for, so that no copy is still
# writing into them. `FrameFile` writes segment files that it closes every `checkpoint`
# frames, so that a killed process keeps the frames of the closed segments (D-300).
# `ZarrFrames` writes a Zarr group and commits each frame by itself.
#
# With `region`, the buffers hold only the selected sites of each lattice-shaped leaf. A
# region that is one run of the leaf's memory (a slice along the last axis) is copied
# straight from the leaf; any other region is first gathered by a kernel into a device
# array of the region's size, one per leaf. The writer sees an ordinary host state,
# so every `AbstractFrameWriter` works with regions.

"""
    AbstractFrameWriter

The supertype of the destinations that [`FrameWritingCallback`](@ref) writes frames to.

A writer implements:

- [`open_frames!(w, u)`](@ref open_frames!): start a new set of frames. `u` is a host
  state shaped like every frame; its values are not defined. It is called on the run's
  task when the run starts.
- [`write_frame!(w, t, u)`](@ref write_frame!): append the frame `u` (a host `CPMState`)
  saved at MCS `t`. `u` is a reused buffer: do not write to it, and copy what you keep
  before returning.
- `close(w)`: finish the frames. The default does nothing.

`write_frame!` and `close` run on the writer task, in order and never at the same time.
To be read back by [`PottsFrames`](@ref), a writer or a reader object implements
[`frame_times(source)`](@ref frame_times) and [`read_frame(source, i)`](@ref read_frame).
[`FrameFile`](@ref) and [`ZarrFrames`](@ref) are the built-in writers and readers of whole
states. [`TiffFrames`](@ref) and [`VTKFrames`](@ref) write images of the lattice for other
programs.

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
abstract type AbstractFrameWriter end

"""
    open_frames!(writer, u) -> nothing

Start a new set of frames in `writer`.

[`FrameWritingCallback`](@ref) calls it once per run, on the run's task. The generic
method throws an `ArgumentError` that names the missing method. For a
[`FrameFile`](@ref), the method comes from the JLD2 extension (`using JLD2`). It throws
an `ArgumentError` if the `FrameFile` already holds a run, if another `FrameFile` in this
process writes the same path, or if the path is a file. It replaces the segments of an
earlier run at the path.

# Arguments
- `writer`: an [`AbstractFrameWriter`](@ref).
- `u`: a host state shaped like every frame that follows; its values are not defined.

# Returns
- `nothing`.

See also [`write_frame!`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function open_frames!(w, u)
    return _no_frame_method(:open_frames!, w)
end

# `open_frames!` of a run: the frames `u` hold arrays of `state`, on a region of the size
# `grid`. The writers of images (frames_images.jl) add a method, because the frame alone
# does not tell which of its site arrays were on the lattice.
_open_frames!(w, u, state, grid) = open_frames!(w, u)

"""
    write_frame!(writer, t, u) -> nothing

Append the frame `u`, saved at MCS `t`, to `writer`.

[`FrameWritingCallback`](@ref) calls it on the writer task. `u` is a reused buffer: a
writer copies what it keeps. `u` is also read-only: a writer must not change its arrays,
because two writers of one trajectory in a batch get the same memory. The generic method
throws an `ArgumentError` that names the missing method. For a [`FrameFile`](@ref), the
method comes from the JLD2 extension (`using JLD2`); it closes the open segment when the
segment holds `checkpoint` frames.

# Arguments
- `writer`: an [`AbstractFrameWriter`](@ref).
- `t`: the MCS of the frame.
- `u`: the frame, a host `CPMState`.

# Returns
- `nothing`.

See also [`open_frames!`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function write_frame!(w, t, u)
    return _no_frame_method(:write_frame!, w)
end

"""
    frame_times(source) -> Vector{Int}

Return the MCS of the frames in `source`, in the order they were written.

This is part of the reader interface of [`PottsFrames`](@ref). The generic method throws
an `ArgumentError` that names the missing method. For a [`FrameFile`](@ref), the method
comes from the JLD2 extension (`using JLD2`), and for a [`ZarrFrames`](@ref) from the Zarr
extension (`using ZarrCore, ZarrZstd`).

# Arguments
- `source`: a [`FrameFile`](@ref), a [`ZarrFrames`](@ref) or another frame source.

# Returns
- `Vector{Int}`: the MCS of every frame.

See also [`read_frame`](@ref).
"""
function frame_times(source)
    return _no_frame_method(:frame_times, source)
end

"""
    read_frame(source, i) -> CPMState

Read the `i`-th frame of `source` as a host state.

This is part of the reader interface of [`PottsFrames`](@ref). The generic method throws
an `ArgumentError` that names the missing method. For a [`FrameFile`](@ref), the method
comes from the JLD2 extension (`using JLD2`), and for a [`ZarrFrames`](@ref) from the Zarr
extension (`using ZarrCore, ZarrZstd`).

# Arguments
- `source`: a [`FrameFile`](@ref), a [`ZarrFrames`](@ref) or another frame source.
- `i`: the frame number, in `1:length(frame_times(source))`.

# Returns
- `CPMState`: the frame.

See also [`frame_times`](@ref).
"""
function read_frame(source, i)
    return _no_frame_method(:read_frame, source)
end

Base.close(::AbstractFrameWriter) = nothing

# ---------------------------------------------------------------------------------------
# The paths of the built-in writers (each has `path` and `state`: 0 new, 1 writing, 2
# written)

# the directory of `path`, absolute (a later `cd` does not move it), without a last slash
_frame_dir(path) = dirname(joinpath(abspath(path), ""))

# the open writers of this process and the real paths they write; other processes are not
# checked
const _OPEN_FRAMES = IdDict{AbstractFrameWriter, String}()
const _OPEN_FRAMES_LOCK = ReentrantLock()

# the number of a segment file of a `FrameFile`, or `nothing` for another file
function _segment_number(name::AbstractString)
    m = match(r"^frames-(\d{6,})\.jld2$", name)
    return m === nothing ? nothing : parse(Int, m.captures[1])
end

# The built-in writer whose format the directory `path` holds, and the file that shows it:
# `(nothing, nothing)` without such a file, and `(nothing, file)` for an index of no known
# format
function _frames_format(path)
    isfile(joinpath(path, "zarr.json")) && return ZarrFrames, "zarr.json"
    index = joinpath(path, _IMAGE_INDEX)
    if isfile(index)
        head = readline(index)
        for W in (VTKFrames, TiffFrames)
            startswith(head, _image_format(W)) && return W, _IMAGE_INDEX
        end
        return nothing, _IMAGE_INDEX
    end
    names = isdir(path) ? readdir(path) : String[]
    k = findfirst(n -> _segment_number(n) !== nothing, names)
    return k === nothing ? (nothing, nothing) : (FrameFile, names[k])
end

# the reader of the frames at `path`, for `PottsFrames(path)`
function _frame_source(path)
    W, _ = _frames_format(path)
    return W === nothing ? FrameFile(path) : W(path)
end

# refuse the directory of `w`, for the files `others` in it
function _refuse_files(w, others)
    name = nameof(typeof(w))
    throw(
        ArgumentError(
            "$name replaces only a run that a $name wrote, and $(repr(w.path)) holds \
                other files ($(join(first(others, 3), ", "))); give a new path"
        )
    )
end

# Claim `w` and its directory (created here) for one run, or throw, also when the directory
# holds the format of another writer. `_release_frames!` gives the directory back.
function _claim_frames!(w)
    name = nameof(typeof(w))
    ispath(w.path) && !isdir(w.path) && throw(
        ArgumentError("$name writes a directory, and $(repr(w.path)) is a file")
    )
    (@atomicreplace w.state 0 => 1).success || throw(
        ArgumentError(
            "$w holds a run already (or is writing one); give each run (each `solve`, \
                `reinit!` or trajectory) its own $name"
        )
    )
    try
        mkpath(w.path)
        dir = realpath(w.path)
        @lock _OPEN_FRAMES_LOCK begin
            dir in values(_OPEN_FRAMES) && throw(
                ArgumentError(
                    "another frame writer writes $(repr(w.path)); give each run its \
                        own path"
                )
            )
            W, file = _frames_format(dir)
            file === nothing || (W !== nothing && w isa W) || _refuse_files(w, [file])
            _OPEN_FRAMES[w] = dir
        end
    catch
        @atomic w.state = 0
        rethrow()
    end
    return nothing
end
function _release_frames!(w, state)
    @lock _OPEN_FRAMES_LOCK delete!(_OPEN_FRAMES, w)
    @atomic w.state = state
    return nothing
end

"""
    FrameFile(path; checkpoint = 10)

Construct the built-in frame writer and reader: a directory at `path` of JLD2 files
(segments), each holding up to `checkpoint` frames as `CPMState`s with their MCS.

Load JLD2 (`using JLD2`) to write or read one. `PottsFrames(path)` reads the segments as
one run.

A segment is closed when it holds `checkpoint` frames, and a closed segment is not written
again. If the process is killed (a `SIGKILL`, an out-of-memory kill or a device reset), the
closed segments stay readable: the run loses at most `checkpoint` + 2 frames (the frames of
the segment that is open or closing, and the frames still in the host buffers). A crash of
the operating system can also lose data that it had not yet written to the disk. After a
normal finish, an error or an interrupt, every segment is closed.

A `FrameFile` holds one run. A second start (another `solve` with the same callback,
`reinit!`, another trajectory of an ensemble) is refused: give each run its own
`FrameFile`. In one Julia process, a second `FrameFile` or [`ZarrFrames`](@ref) at a path
that is being written is also refused; give each trajectory its own path. A new `FrameFile`
at the path of an earlier, finished run replaces that run's segments. A directory that holds
the frames of another built-in writer is refused.

To share frames with other programs or to read parts of a frame, write
[`ZarrFrames`](@ref).

# Arguments
- `path::AbstractString`: the directory of the segments. A relative path is resolved here,
  against the current directory.

# Keywords
- `checkpoint::Integer = 10`: the number of frames per segment, at least 1.

# Examples
```jldoctest
julia> using CorePotts

julia> FrameFile("/data/run1"; checkpoint = 50)
FrameFile("/data/run1"; checkpoint = 50)
```

See also [`FrameWritingCallback`](@ref), [`PottsFrames`](@ref), [`ZarrFrames`](@ref).
"""
mutable struct FrameFile <: AbstractFrameWriter
    const path::String
    const checkpoint::Int
    @atomic state::Int      # 0 new, 1 writing, 2 written (set when the writing starts)
    io::Any                 # the segment open for writing, or nothing
    segment::Int            # the number of the last segment started
    count::Int              # frames in the open segment
    reader::Any             # the index and open segment of a reader (JLD2 extension)
end
function FrameFile(path::AbstractString; checkpoint::Integer = 10)
    checkpoint >= 1 || throw(
        ArgumentError("FrameFile: `checkpoint` = $checkpoint; give at least 1 frame")
    )
    return FrameFile(_frame_dir(path), Int(checkpoint), 0, nothing, 0, 0, nothing)
end

function Base.show(io::IO, w::FrameFile)
    return print(io, "FrameFile(", repr(w.path), "; checkpoint = ", w.checkpoint, ")")
end

"""
    ZarrFrames(path; chunks = nothing, compressor = nothing)

Construct a frame writer and reader of a Zarr group: a directory at `path` of compressed
arrays that other programs can read.

Load ZarrCore and ZarrZstd (`using ZarrCore, ZarrZstd`), or Zarr (`using Zarr`), to write or
read one. `PottsFrames(path)` reads the group as one run.

The group is Zarr v3. The array `ownership` has the axes `(x, y[, z], t)` in Julia and
`(t[, z], y, x)` on disk. The other arrays of the state are in the groups `cell`, `site`,
`model` and `history`, also with the time as the last axis, and `mcs` holds the MCS of each
frame. The group has the metadata of an OME-Zarr 0.5 label image, for image viewers
(napari's OME-Zarr reader loads it as a labels layer that is hidden at first). That image
has no units, its time axis counts frames, and a hexagonal lattice appears as its index
grid.

Any part of a frame can be read without the rest: `zopen(path)["ownership"][:, :, 64, 3]` is
the slice `z = 64` of frame 3. Take the number of frames from `mcs` or `PottsFrames`, not
from the size of another array, when the run was killed or still writes.

Each frame is committed when its MCS is added to `mcs`, after all its arrays. If the process
is killed, every committed frame stays readable, and the run loses at most the 2 frames in
the host buffers (one of them can be partly written). A crash of the operating system can
also lose data that it had not yet written to the disk. Zarr reads a missing chunk as zeros,
without an error: after such a crash, or in an incomplete copy of the group, a part of a
frame can read as medium.

The chunks of a large frame are compressed on all threads of Julia (`julia -t 4`). A state
array whose elements are not real numbers or `Bool`s is refused; leave it out with
`save_idxs`, or use a [`FrameFile`](@ref).

As for a `FrameFile`, a `ZarrFrames` holds one run. In one Julia process, a second
`ZarrFrames` or `FrameFile` at a path that is being written is refused. Other processes are
not checked: two processes or cluster jobs that write one path at the same time destroy each
other's frames, so give each job its own path. A new `ZarrFrames` at the path of an earlier,
finished run replaces that run; a directory that holds other files is refused.

# Arguments
- `path::AbstractString`: the directory of the group, for example `"run.zarr"`. A relative
  path is resolved here, against the current directory.

# Keywords
- `chunks = nothing`: the sites per lattice axis of a chunk, a tuple such as `(256, 256)`.
  Each chunk is a file of one frame. The default is the whole lattice, up to 1024 sites per
  axis in 2D and 128 in 3D. A history ring of a site array has the same chunks, one for each
  slot of the ring.
- `compressor = nothing`: a ZarrCore compressor that Zarr v3 supports. The default is
  `ZarrZstd.ZstdCompressor(; level = 1)`.

# Examples
```jldoctest
julia> using CorePotts

julia> ZarrFrames("/data/run1.zarr"; chunks = (256, 256))
ZarrFrames("/data/run1.zarr"; chunks = (256, 256))
```

See also [`FrameWritingCallback`](@ref), [`PottsFrames`](@ref), [`FrameFile`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
mutable struct ZarrFrames <: AbstractFrameWriter
    const path::String
    const chunks::Any       # nothing or a Dims
    const compressor::Any   # nothing or a ZarrCore compressor
    @atomic state::Int      # 0 new, 1 writing, 2 written (set when the writing starts)
    writer::Any             # the open arrays of a writer (Zarr extension), or nothing
    reader::Any             # the open arrays of a reader (Zarr extension), or nothing
end
function ZarrFrames(path::AbstractString; chunks = nothing, compressor = nothing)
    chunks === nothing ||
        (chunks isa Tuple{Vararg{Integer}} && !isempty(chunks) && all(>=(1), chunks)) ||
        throw(
        ArgumentError(
            "ZarrFrames: `chunks` = $chunks; give a tuple of positive integers, one for \
                each lattice axis"
        )
    )
    return ZarrFrames(
        _frame_dir(path), chunks === nothing ? nothing : Int.(chunks), compressor, 0,
        nothing, nothing
    )
end

function Base.show(io::IO, w::ZarrFrames)
    print(io, "ZarrFrames(", repr(w.path))
    sep = "; "
    for (name, x) in (("chunks", w.chunks), ("compressor", w.compressor))
        x === nothing && continue
        print(io, sep, name, " = ", x)
        sep = ", "
    end
    return print(io, ")")
end

@noinline function _no_frame_method(name::Symbol, w)
    hint = if w isa FrameFile
        "FrameFile writes and reads JLD2 files: load JLD2 (`using JLD2`)"
    elseif w isa ZarrFrames
        "ZarrFrames writes and reads Zarr arrays: load ZarrCore and ZarrZstd (`using \
            ZarrCore, ZarrZstd`), or Zarr (`using Zarr`)"
    elseif w isa VTKFrames
        "VTKFrames writes VTK files: load WriteVTK (`using WriteVTK`)"
    elseif w isa TiffFrames
        "TiffFrames writes and reads TIFF images: load TiffImages (`using TiffImages`)"
    else
        "a frame writer implements `open_frames!`, `write_frame!` and `close`, and a frame \
            source `frame_times` and `read_frame`"
    end
    throw(ArgumentError("`$name` has no method for $(typeof(w)); $hint"))
end

"""
    FrameWriteError(error::CapturedException)

The exception raised on the run's task when writing frames failed on the writer task.

The frames written before the failure stay in the file, which is closed.

# Fields
- `error::CapturedException`: the writer's exception and its backtrace.

See also [`FrameWritingCallback`](@ref).
"""
struct FrameWriteError <: Exception
    error::CapturedException
end
function Base.showerror(io::IO, e::FrameWriteError)
    print(io, "FrameWriteError: writing frames failed on the writer task: ")
    return showerror(io, e.error)
end

# ---------------------------------------------------------------------------------------
# Device copies and their wait (KernelAbstractions, every backend)

# `dst` (a host buffer) gets the values of `src`: enqueued on this task's queue, finished
# once the token of `_frame_copied` is waited for (on the CPU, finished on return)
function _frame_copy_async!(backend, dst::Array, src::AbstractArray)
    KernelAbstractions.copyto!(backend, dst, src)
    return nothing
end
# a token for the work enqueued so far on this task's queue (`record_event`)
_frame_copied(backend) = KernelAbstractions.record_event(backend)
# wait (on the writer task) until the work of `token` is done: the writer's queue is
# ordered after it, then waited for
function _wait_frame_copied(backend, token)
    KernelAbstractions.wait_event(backend, token)
    KernelAbstractions.synchronize(backend)
    return nothing
end
# Pin a host buffer for fast device copies, and release it: a no-op here (CPU, Metal).
# KernelAbstractions has no release, so a backend pins only where the pin is released: the
# AMDGPU extension unpins, and CUDA.jl unpins a dropped buffer itself (so the CUDA extension
# has no `_unpin!`). `_pin!` may leave a buffer pageable (CUDA: under 64 KiB, or a failure).
_pin!(backend, a::Array) = nothing
_unpin!(backend, a::Array) = nothing

# ---------------------------------------------------------------------------------------
# Host buffers

"""Adaptor: each array leaf becomes an uninitialized host array of its shape, pinned for
`backend` where `_pin!` does so (ROCm; CUDA from 64 KiB)."""
struct _PinnedBuffer{B}
    backend::B
end
function Adapt.adapt_storage(b::_PinnedBuffer, a::AbstractArray)
    return _host_buffer(b, eltype(a), size(a))
end
function _host_buffer(b::_PinnedBuffer, ::Type{T}, dims::Dims) where {T}
    h = Array{T}(undef, dims)
    # (pinning an empty array is not allowed on every backend; an empty copy needs none)
    isempty(h) || _pin!(b.backend, h)
    return h
end

# the array leaves of a state, in a fixed order (an unselected ownership is `nothing`)
function _frame_leaves(st::CPMState)
    return (
        st.ownership, values(st.cell)..., values(st.site)..., values(st.model)...,
        values(st.history)...,
    )
end

struct _LeafCopy{B, S}
    backend::B
    stats::S
end
(c::_LeafCopy)(::Nothing, ::Nothing) = nothing
function (c::_LeafCopy)(dst::Array, src::AbstractArray)
    if _ondevice(src)
        # No drain before the copy, unlike `to_host`: the library's kernels make no
        # hostcalls, and a drain would stop a truly async copy from overlapping the run
        _count_transfer!(c.stats, 0, 1, _nbytes(src))
        _frame_copy_async!(c.backend, dst, src)
    else
        copyto!(dst, src)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Regions: the sites of a frame

# One axis of a `region`: its first site, step and number of sites, and whether the axis is
# dropped (a single index, as in `a[:, :, 5]`)
struct _AxisCut
    first::Int
    step::Int
    len::Int            # 0: the whole axis (`:`)
    drop::Bool
end
_axis_cut(::Colon, d) = _AxisCut(1, 1, 0, false)
function _axis_cut(i::Integer, d)
    i isa Bool && _bad_axis_cut(i, d)
    _check_axis_sites(i, i, i, d)
    return _AxisCut(i, 1, 1, true)
end
function _axis_cut(r::Union{AbstractUnitRange{<:Integer}, StepRange{<:Integer}}, d)
    eltype(r) === Bool && _bad_axis_cut(r, d)
    step(r) > 0 ||
        throw(ArgumentError("`region`: axis $d has step $(step(r)); give a positive step"))
    isempty(r) && throw(ArgumentError("`region`: axis $d selects no sites ($r)"))
    _check_axis_sites(r, first(r), last(r), d)
    # (the step of a single site has no use, and need not fit an `Int`)
    n = length(r)
    return _AxisCut(first(r), n == 1 ? 1 : step(r), n, false)
end
# sites are numbered from 1 in `Int`: so the numbers convert, and a range has at most
# `typemax(Int)` sites (`length` does not overflow to 0, which means `:`)
function _check_axis_sites(x, lo, hi, d)
    1 <= lo && hi <= typemax(Int) || throw(
        ArgumentError("`region`: axis $d is $x, outside every lattice axis (1:n)")
    )
    return nothing
end
_axis_cut(x, d) = _bad_axis_cut(x, d)
@noinline function _bad_axis_cut(x, d)
    throw(
        ArgumentError(
            "`region`: axis $d is a $(typeof(x)); give `:`, an index, or a range of \
                integers such as `10:50` or `1:4:512`"
        )
    )
end

# the axes of `region`, checked for all that needs no lattice (at construction)
_region_axes(::Nothing) = nothing
_region_axes(region::Tuple) = _AxisCut[_axis_cut(x, d) for (d, x) in enumerate(region)]
function _region_axes(region)
    throw(
        ArgumentError(
            "`region` is a $(typeof(region)); give a tuple with one index, range or `:` \
                per lattice axis, such as `(:, :, 256)`"
        )
    )
end

# the axes of a region on a lattice of size `dims`: checked, whole axes with their length
function _region_on(axes::Vector{_AxisCut}, dims::Dims{N}) where {N}
    length(axes) == N || throw(
        ArgumentError("`region` has $(length(axes)) axes, and the lattice $dims has $N")
    )
    return ntuple(Val(N)) do d
        a = axes[d]
        n = dims[d]
        a.len == 0 && return _AxisCut(1, 1, n, false)
        # (compared without the last index's product, which can overflow)
        a.first <= n && a.len - 1 <= div(n - a.first, a.step) || throw(
            ArgumentError("`region`: axis $d reaches outside the lattice axis 1:$n")
        )
        return a
    end
end

# the size of a region of the lattice
_cut_grid(axes::Tuple) = Tuple(x.len for x in axes if !x.drop)

# The region of one leaf with `M` axes: element `i` of the output is the leaf's element
# `first + Σ kᵈ strides[d]`, with `k` the 0-based output index over `lens`. `stage` is the
# device array that a gather writes, or `nothing`: the region is one run of the leaf's
# memory, or the leaf is on the host.
struct _LeafCut{M, D}
    first::Int
    lens::NTuple{M, Int}
    strides::NTuple{M, Int}
    run::Bool
    stage::D
end

# the leaf's axes after the lattice's (a history ring's depth) are whole
function _leaf_axes(a::AbstractArray, axes::NTuple{N, _AxisCut}) where {N}
    return ntuple(Val(ndims(a))) do d
        d <= N ? axes[d] : _AxisCut(1, 1, size(a, d), false)
    end
end
function _cut_size(a::AbstractArray, axes::NTuple{N, _AxisCut}) where {N}
    return Tuple(x.len for x in _leaf_axes(a, axes) if !x.drop)
end

# (one `stage` serves both host buffers: the gathers and copies of successive frames are
# queued in order by the run's task)
function _leaf_cut(backend, a::AbstractArray, axes::NTuple{N, _AxisCut}) where {N}
    ax = _leaf_axes(a, axes)
    lens = map(x -> x.len, ax)
    s = ntuple(d -> prod(k -> size(a, k), 1:(d - 1); init = 1), Val(ndims(a)))
    strides = map((x, st) -> x.step * st, ax, s)
    first = 1 + sum(map((x, st) -> (x.first - 1) * st, ax, s))
    # one run of memory: each axis with 2 or more elements continues where the ones before
    # it end
    run, n = true, 1
    for d in eachindex(lens)
        run &= lens[d] <= 1 || strides[d] == n
        n *= lens[d]
    end
    stage = if run || n == 0 || !_ondevice(a)
        nothing
    else
        Exec._check_launch(backend, n, "the gather of `region`")
        KernelAbstractions.allocate(backend, eltype(a), n)
    end
    return _LeafCut(first, lens, strides, run, stage)
end

# `f(a)` for each lattice-shaped leaf of `src`, `g(a)` for every other one, as a state. A
# site array is lattice-shaped if its leading axes are the lattice's (a coarse field is
# not); a history ring has a depth axis after them. Cell and model arrays never are, and a
# ring that could be of a cell array, by its shape, is taken for one: a state does not name
# the source of a ring, and a ring written whole loses nothing.
function _map_region(f::F, g::G, src::CPMState, dims::Dims{N}) where {F, G, N}
    on(a) = ndims(a) >= N && size(a)[1:N] == dims
    of_cells(ring) = any(c -> size(c) == size(ring)[1:(end - 1)], values(src.cell))
    return CPMState(
        src.ownership === nothing ? nothing : f(src.ownership),
        map(g, src.cell),
        map(a -> on(a) ? f(a) : g(a), src.site),
        map(g, src.model),
        map(a -> ndims(a) > N && on(a) && !of_cells(a) ? f(a) : g(a), src.history),
    )
end

# a host buffer shaped like the region of `src`: `b` makes its arrays (`_host_buffer`)
function _region_buffer(b, src, axes, dims)
    cut(a) = _host_buffer(b, eltype(a), _cut_size(a, axes))
    return _map_region(cut, a -> Adapt.adapt(b, a), src, dims)
end
# the cut of each leaf in the order of `_frame_leaves`: a `_LeafCut`, or `nothing` for a
# leaf that is copied whole
function _region_cuts(backend, src, axes, dims)
    return _frame_leaves(
        _map_region(a -> _leaf_cut(backend, a, axes), Returns(nothing), src, dims)
    )
end

# bounds: i ≤ prod(lens) = length(dst), so each axis's 0-based index is < lens[d] and `j`
# is an element of the region, which `_region_on` checked to lie in `src`; prod(lens) ≥ 1
# where the body runs, so no `lens[d]` is 0 (`_udiv`: no zero-divisor check)
@inline function _region_gather_body!(
        i, dst, src, first, lens::NTuple{M, Int}, strides::NTuple{M, Int}
    ) where {M}
    r = (i - 1) % UInt
    j = first
    for d in 1:M
        n = @inbounds(lens[d]) % UInt
        q = _udiv(r, n)
        j += ((r - q * n) % Int) * @inbounds(strides[d])
        r = q
    end
    @inbounds dst[i] = src[j]
    return nothing
end

(c::_LeafCopy)(::Nothing, ::Nothing, ::Nothing) = nothing
(c::_LeafCopy)(dst::Array, src::AbstractArray, ::Nothing) = c(dst, src)
function (c::_LeafCopy)(dst::Array, src::AbstractArray, cut::_LeafCut)
    n = length(dst)
    n == 0 && return nothing
    gather(to) = Exec.launch!(
        c.backend, _region_gather_body!, n, (to, src, cut.first, cut.lens, cut.strides)
    )
    if _ondevice(src)
        _count_transfer!(c.stats, 0, 1, _nbytes(dst))
        if cut.run
            part = view(src, cut.first:(cut.first + n - 1))
            _frame_copy_async!(c.backend, dst, part)
        else
            # (the copy is queued after the gather, on the same queue)
            gather(cut.stage)
            _frame_copy_async!(c.backend, dst, cut.stage)
        end
    elseif cut.run
        copyto!(dst, 1, src, cut.first, n)
    else
        gather(dst)
    end
    return nothing
end

# copy the state `src` into the host state `dst`: whole, or the region `cuts`
function _copy_frame!(c::_LeafCopy, dst, src, ::Nothing)
    map(c, _frame_leaves(dst), _frame_leaves(src))
    return nothing
end
function _copy_frame!(c::_LeafCopy, dst, src, cuts::Tuple)
    map(c, _frame_leaves(dst), _frame_leaves(src), cuts)
    return nothing
end

struct _Unpin{B}
    backend::B
end
(u::_Unpin)(::Nothing) = nothing
(u::_Unpin)(a::Array) = (isempty(a) || _unpin!(u.backend, a); nothing)

# ---------------------------------------------------------------------------------------
# The callback

# One run's writing: the two buffers, the channels of free buffers and of frames to write,
# and the writer task. `failure` is set by the writer task before it closes the channels.
mutable struct _FrameSession{B, K, C}
    const buffers::Tuple{B, B}
    const cuts::C                       # the leaves' `_region_cuts`, or `nothing`
    const backend::K
    const owner::UInt                   # objectid of the integrator
    const free::Channel{Int}
    const work::Channel{Tuple{Int, Int, Any}}
    task::Union{Nothing, Task}
    @atomic failure::Union{Nothing, CapturedException}
    last::Int                           # the MCS of the last frame sent
end

mutable struct _FrameWriting{W}
    const writer::W
    const saveat::Any
    const save_everystep::Bool
    const save_start::Bool
    const save_end::Bool
    const save_idxs::Any
    const region::Union{Nothing, Vector{_AxisCut}}
    const lock::ReentrantLock           # makes the start of a run atomic
    times::Vector{Int}                  # the `saveat` MCS of the current run
    leaves::Any                         # the resolved `save_idxs` (or nothing)
    session::Any                        # a `_FrameSession` while a run writes, or nothing
    ended::Bool                         # a run's writing ended (no restart since)
    warned::Bool                        # the "no frames" warning of `_FrameDue` was given
end

struct _FrameDue{F}
    fw::F
end
function (d::_FrameDue)(u, t, integ)
    fw = d.fw
    if fw.session === nothing
        # a run restarted without `initialize` (`reinit!(…; reinit_callbacks = false)`)
        fw.ended && !fw.warned && _warn_no_frames(fw, t)
        return false
    end
    return fw.save_everystep || insorted(t, fw.times)
end

@noinline function _warn_no_frames(fw, t)
    fw.warned = true
    @warn "FrameWritingCallback: the run continues at MCS $t after its frames ended, and \
        writes no frames. Restart a run with `reinit!(integ)` (`reinit_callbacks = true`) \
        to write its frames"
    return nothing
end

(fw::_FrameWriting)(integ) = (_send_frame!(fw, integ); nothing)

"""
    FrameWritingCallback(writer; saveat = Int[], save_everystep = isempty(saveat),
        save_start = true, save_end = true, save_idxs = nothing, region = nothing)

Construct a `DiscreteCallback` that writes frames of a `PottsProblem` run to `writer`
while the run continues.

The callback saves nothing in the solution (`save_positions = (false, false)`): pass
`save_everystep = false` or `saveat` to `solve` so that the solution holds few states.

A frame is copied into one of two reused host buffers, and a writer task on the run's
device appends it to the file. The buffers are pinned on ROCm and, for arrays of 64 KiB or
more, on CUDA; they are not pinned on Metal. The GPU package decides whether the run waits
for the copy. The run waits for the file only when both buffers are still being written.
Start Julia with 2 or more threads (`julia -t 2`) to write while the run continues.

A frame is the state when the callback runs. Put this callback first in a `CallbackSet`:
then a callback that changes the state at the same MCS changes it after the frame, as it
does after the solution's save at that MCS.

A failure of the writer is raised as a [`FrameWriteError`](@ref) at the next frame or at
the end of the run. The writer is closed at the end of the run, after a writer failure and
when `solve` fails or is interrupted. A hand-driven integrator (`init` and `step!`) writes
until `solve!(integ)` ends the run; to stop early, call `terminate!(integ)` and then
`solve!(integ)`. One callback writes one run at a time; give each trajectory of an ensemble
its own callback and writer (build them in `prob_func`). This works with every ensemble
algorithm. The trajectories of a batch ([`EnsembleBatched`](@ref)) share two host buffers
and one writer task, and a failure of one writer stops them all. Runs with derivative parts
are refused. A warning is given when `save_everystep` is on and the frames of a run are more
than 16 GiB in total. With `verbose` on, a warning is given for `saveat` times outside the
run.

With `region`, a frame holds only some of the sites: `(:, :, 256)` is a plane of a 3D
lattice, and `(1:4:512, 1:4:512, 1:4:512)` is every fourth site along each axis. Each
lattice-shaped array of the frame (`ownership`, the site arrays and their history) is cut
as `a[region...]`, so an axis with a single index is dropped; a single index on every axis,
such as `(5, 5)`, gives 0-dimensional arrays. Only 2D and 3D frames can be plotted.

Written whole are the cell and model arrays, the site arrays on a coarser grid, the site
arrays with an axis before the lattice's (such as a size of `(2, X, Y)`), and a history of
the shape of a cell array's history.

Only the region is copied to the host. A slice along the last axis is copied directly;
another region, and any slice of a history, is first gathered on the device into one device
array of the region's size per array. In a batch ([`EnsembleBatched`](@ref)), the
trajectories with one region share these device arrays, and the host buffers hold only the
regions.

!!! note "A region is an excerpt, not a state to restart from"
    A frame of a region does not hold the whole lattice, so it cannot restart a run, and
    its cell arrays (such as `volume`) still count every site of a cell. A step larger than
    1 keeps single sites and does not average: a cell or a gap thinner than the step can be
    missing from `ownership`, so do not measure volumes, surfaces or contacts on such
    frames. Read the frames without `prob` in [`PottsFrames`](@ref): plots refuse frames
    whose size is not that of the problem's lattice.

!!! note "Frames do not record their region"
    Neither the frames nor the file hold the `region`. Record it yourself, for example the
    number of the plane, or the first site and the step of each axis. You need it to
    compute positions and lengths, above all in an external viewer, which takes the sites
    of a frame for neighbors. The metadata of a [`ZarrFrames`](@ref) group do not know the
    region either: the scale of each axis stays 1, and the axes that remain are named `x`,
    `y` and `z` in order, so the axes of the plane `(:, 8, :)` are `x` and `y`, not `x` and
    `z`. A [`VTKFrames`](@ref) takes the `spacing` and `origin` of the region as keywords.

# Arguments
- `writer`: a [`FrameFile`](@ref), a [`ZarrFrames`](@ref), a [`VTKFrames`](@ref), a
  [`TiffFrames`](@ref) or another [`AbstractFrameWriter`](@ref).

# Keywords
The saving keywords read as `solve`'s:
- `saveat = Int[]`: the MCS of the frames, or a positive number: a frame every that many
  MCS from `t0`.
- `save_everystep::Bool = isempty(saveat)`: write a frame at every MCS.
- `save_start::Bool = true`: write the frame at the start.
- `save_end::Bool = true`: write the frame at the end.
- `save_idxs = nothing`: the state leaves to write; `nothing` writes the whole state.

And one of its own:
- `region = nothing`: the sites to write, a tuple with one selector per lattice axis: `:`,
  an index, or a range of integers with a positive step. `nothing` writes every site. An
  `ArgumentError` is thrown for any other selector or an empty range, and at the start of
  the run for a region that does not fit the lattice.

# Returns
- `DiscreteCallback`: pass it to `solve` or `init` with `callback`.

# Examples
```julia
using JLD2
cb = FrameWritingCallback(FrameFile("run1"); saveat = 0:100:10_000)
sol = solve(prob, alg; callback = cb, save_everystep = false)
frames = PottsFrames("run1"; prob)
```

See also [`PottsFrames`](@ref), [`FrameFile`](@ref), [`ZarrFrames`](@ref).
"""
function FrameWritingCallback(
        writer; saveat = Int[], save_everystep::Bool = isempty(saveat),
        save_start::Bool = true, save_end::Bool = true, save_idxs = nothing,
        region = nothing
    )
    if saveat isa Number
        _mcs(saveat, "saveat") > 0 || throw(
            ArgumentError("`saveat`: a step of $saveat MCS; give a positive number of MCS")
        )
    else
        foreach(s -> _mcs(s, "saveat"), saveat)
    end
    fw = _FrameWriting(
        writer, saveat, save_everystep, save_start, save_end, save_idxs,
        _region_axes(region), ReentrantLock(), Int[], nothing, nothing, false, false
    )
    return DiscreteCallback(
        _FrameDue(fw), fw; initialize = _frames_initialize, finalize = _frames_finalize,
        save_positions = (false, false)
    )
end

function _frames_initialize(cb, u, t, integ)
    fw = cb.affect!
    integ isa PottsIntegrator ||
        throw(ArgumentError("FrameWritingCallback writes the frames of a PottsProblem run"))
    lock(fw.lock)
    try
        _start_frames!(fw, integ)
    finally
        unlock(fw.lock)
    end
    fw.save_start && _send_frame!(fw, integ)
    return nothing
end

# frames above this many bytes in a run with `save_everystep` get a warning
const LARGE_FRAMES_BYTES = 16 * 2^30

function _start_frames!(fw::_FrameWriting, integ)
    s = fw.session
    if s !== nothing
        s.owner == objectid(integ) || throw(
            ArgumentError(
                "this FrameWritingCallback is writing another run; give each run (each \
                    trajectory of an ensemble) its own callback and writer"
            )
        )
        # `reinit!` of the run that writes: its frames end here, the new run's start
        _finish_frames!(fw)
    end
    _refuse_tangent_frames(integ)
    fw.times = fw.save_everystep ? Int[] : _saveat_list(fw.saveat, integ.t, integ.tstop)
    fw.leaves = _saved_leaves(integ.prob, fw.save_idxs)
    src = _select(integ.state, fw.leaves)
    b = _PinnedBuffer(integ.backend)
    dims = size(integ.state.ownership)
    grid = dims
    if fw.region === nothing
        buffers = (Adapt.adapt(b, src), Adapt.adapt(b, src))
        cuts = nothing
    else
        axes = _region_on(fw.region, dims)
        grid = _cut_grid(axes)
        # (the device arrays first: a failed allocation leaves no pinned buffer)
        cuts = _region_cuts(integ.backend, src, axes, dims)
        buffers = ntuple(_ -> _region_buffer(b, src, axes, dims), Val(2))
    end
    try
        _warn_frames(fw, integ, buffers[1])
        _open_frames!(fw.writer, buffers[1], integ.state, grid)
    catch err
        _unpin_buffers!(integ.backend, buffers)
        rethrow()
    end
    s = _FrameSession(
        buffers, cuts, integ.backend, objectid(integ), Channel{Int}(2),
        Channel{Tuple{Int, Int, Any}}(2), nothing, nothing, typemin(Int)
    )
    put!(s.free, 1)
    put!(s.free, 2)
    # on the run's device, whose queue the writer task synchronizes
    s.task = KernelAbstractions.@spawn integ.backend _frame_writer_loop($(fw.writer), $s)
    fw.session = s
    fw.ended = false
    fw.warned = false
    return nothing
end

function _refuse_tangent_frames(integ)
    tangent_on(integ.ctx) isa Val{true} && throw(
        ArgumentError(
            "FrameWritingCallback: this run has derivative parts, which frames do not hold"
        )
    )
    return nothing
end

# the warnings of `solve` on saves, for frames: `saveat` times outside the run, and a large
# total with `save_everystep` (`frame` is a host buffer)
function _warn_frames(fw::_FrameWriting, integ, frame)
    t0, t1 = integ.t, integ.tstop
    outside = filter(t -> !(t0 <= t <= t1), fw.times)
    isempty(outside) || !integ.opts.verbose ||
        @warn "FrameWritingCallback: `saveat` times outside the run ($t0, $t1) are never \
            reached: $outside"
    fw.save_everystep || return nothing
    bytes = (t1 - t0 + 1) * Base.summarysize(frame)
    bytes > LARGE_FRAMES_BYTES || return nothing
    @warn string(
        "FrameWritingCallback: this run writes ", t1 - t0 + 1, " frames, about ",
        round(bytes / 2^30; digits = 1), " GiB (every MCS: `save_everystep` is true when \
            `saveat` is empty, as in SciML). Give `saveat`, `save_idxs` or `region`"
    ) maxlog = 1
    return nothing
end

function _frames_finalize(cb, u, t, integ)
    fw = cb.affect!
    fw.session === nothing && return nothing
    fw.save_end && _send_frame!(fw, integ)
    _finish_frames!(fw)
    return nothing
end

# Copy the frame at `integ.t` into a free buffer and hand it to the writer task (once per
# MCS). Raises the writer's failure, if any.
function _send_frame!(fw::_FrameWriting, integ)
    s = fw.session::_FrameSession
    integ.t == s.last && return nothing
    (@atomic s.failure) === nothing || _finish_frames!(fw)
    if integ.t < s.last
        # a restart without `initialize`: the frames would go back in time
        _abort_frames!(fw)
        throw(
            ArgumentError(
                "FrameWritingCallback: the run went back from MCS $(s.last) to \
                    $(integ.t) without a new start of its frames; restart a run with \
                    `reinit!(integ)` (`reinit_callbacks = true`)"
            )
        )
    end
    i = try
        take!(s.free)
    catch e
        # the writer task failed and closed the channel
        e isa InvalidStateException || (_abort_frames!(fw); rethrow())
        _finish_frames!(fw)
        rethrow()
    end
    try
        _copy_frame!(
            _LeafCopy(integ.backend, _stats(integ)), s.buffers[i],
            _select(integ.state, fw.leaves), s.cuts
        )
        token = _frame_copied(integ.backend)
        s.last = integ.t
        put!(s.work, (i, integ.t, token))
    catch e
        e isa InvalidStateException || (_abort_frames!(fw); rethrow())
        _finish_frames!(fw)
        rethrow()
    end
    return nothing
end

# The writer task: write each frame once its copy is done, give its buffer back; close the
# writer at the end, after a failure too. Never throws: a failure is kept in the session.
function _frame_writer_loop(w::W, s::_FrameSession) where {W}
    try
        for (i, t, token) in s.work
            _wait_frame_copied(s.backend, token)
            write_frame!(w, t, s.buffers[i])
            put!(s.free, i)
        end
    catch e
        @atomic s.failure = CapturedException(e, catch_backtrace())
    finally
        try
            close(w)
        catch e
            (@atomic s.failure) === nothing &&
                (@atomic s.failure = CapturedException(e, catch_backtrace()))
        end
        close(s.free)
        close(s.work)
    end
    return nothing
end

function _unpin_buffers!(backend, buffers)
    for b in buffers
        foreach(_Unpin(backend), _frame_leaves(b))
    end
    return nothing
end

# The end of a run's writing: the writer task writes the frames sent so far and closes the
# writer; a failure of it is raised here. Does nothing when no run writes. Runs on the
# run's task: the device wait covers every copy that the run enqueued into the buffers,
# also those that the writer task never waited for (after its failure, or a copy whose
# frame was not handed over), before the buffers are unpinned and can be freed. The buffers
# are unpinned also when that wait fails.
function _finish_frames!(fw::_FrameWriting)
    s = fw.session
    s === nothing && return nothing
    fw.session = nothing
    fw.ended = true
    return _end_session!(s)
end
# the end of a session, of one run or of a batch (frames_batch.jl)
function _end_session!(s::_FrameSession)
    close(s.work)
    try
        s.task === nothing || wait(s.task)
    finally
        try
            _device_wait(s.backend)
        finally
            _unpin_buffers!(s.backend, s.buffers)
        end
    end
    f = @atomic s.failure
    f === nothing || throw(FrameWriteError(f))
    return nothing
end

# The run failed or was interrupted: the writing ends as `_finish_frames!`, and any error
# of it is logged, not raised (the run's own error is the one to see). Never throws.
_abort_frames!(fw::_FrameWriting) = _log_frame_errors(() -> _finish_frames!(fw))
function _log_frame_errors(f::F) where {F}
    try
        f()
    catch e
        if e isa FrameWriteError
            @error "writing frames also failed" exception = e.error
        else
            @error "ending the frames of a failed run failed" exception = (
                e, catch_backtrace(),
            )
        end
    end
    return nothing
end

# `solve!` calls this for each callback when the run fails or is interrupted
_abort_callback!(cb) = (_abort_affect!(cb.affect!); nothing)
_abort_affect!(affect) = nothing
_abort_affect!(fw::_FrameWriting) = _abort_frames!(fw)

# ---------------------------------------------------------------------------------------
# The lazy reader

"""The frames of a source as a lazy vector: element `i` is read when it is indexed."""
struct LazyFrames{S} <: AbstractVector{Any}
    source::S
    n::Int
end
Base.size(v::LazyFrames) = (v.n,)
Base.IndexStyle(::Type{<:LazyFrames}) = IndexLinear()
function Base.getindex(v::LazyFrames, i::Int)
    @boundscheck checkbounds(v, i)
    return read_frame(v.source, i)
end

"""
    PottsFrames(path::AbstractString; prob = nothing)
    PottsFrames(source; prob = nothing)

Construct a reader of written frames that reads like a solution.

Each frame is read from disk only when it is indexed. `frames[i]` is the `i`-th frame,
`frames(t)` is the frame written at MCS `t`, `frames.t` holds the MCS of every frame and
`frames.u` holds the frames as a lazy vector. `close(frames)` closes the file. The
constructor throws an `ArgumentError` if the frames' MCS are not in order, and `frames(t)`
throws one if no frame was written at `t`.

# Arguments
- `path::AbstractString`: the directory of a [`FrameFile`](@ref), a
  [`ZarrFrames`](@ref) or a [`TiffFrames`](@ref); the files in it tell which. Reading it
  needs the packages that write it: `using JLD2`, `using ZarrCore, ZarrZstd` or `using
  TiffImages`. A [`VTKFrames`](@ref) gives the times `t` only.
- `source`: any object with [`frame_times`](@ref) and [`read_frame`](@ref) methods.

# Keywords
- `prob = nothing`: the problem of the run. Plots and videos read it to draw
  each frame's frozen sites and the lattice spacing, as for a solution.

# Fields
- `t::Vector{Int}`: the MCS of every frame.
- `u`: the frames, as a lazy vector.
- `source`: the frame source.
- `prob`: the problem given with `prob`.

# Examples
A source that is not a file only needs the reader interface:
```jldoctest
julia> using CorePotts

julia> struct TwoFrames end

julia> CorePotts.frame_times(::TwoFrames) = [0, 5];

julia> CorePotts.read_frame(::TwoFrames, i) = "frame \$i";

julia> f = PottsFrames(TwoFrames());

julia> f.t, f(5), length(f)
([0, 5], "frame 2", 2)
```

See also [`FrameWritingCallback`](@ref), [`FrameFile`](@ref), [`ZarrFrames`](@ref).
"""
struct PottsFrames{S, P}
    source::S
    t::Vector{Int}
    u::LazyFrames{S}
    prob::P
end
function PottsFrames(path::AbstractString; prob = nothing)
    return PottsFrames(_frame_source(path); prob)
end
function PottsFrames(source; prob = nothing)
    t = Vector{Int}(frame_times(source))
    issorted(t) || throw(ArgumentError("the frames' MCS are not in order: $t"))
    return PottsFrames(source, t, LazyFrames(source, length(t)), prob)
end

Base.length(f::PottsFrames) = length(f.t)
Base.firstindex(f::PottsFrames) = 1
Base.lastindex(f::PottsFrames) = length(f.t)
Base.eachindex(f::PottsFrames) = eachindex(f.t)
Base.getindex(f::PottsFrames, i::Int) = f.u[i]
Base.getindex(f::PottsFrames, i::AbstractVector{<:Integer}) = [f.u[j] for j in i]
function Base.iterate(f::PottsFrames, i::Int = 1)
    return i > length(f) ? nothing : (f.u[i], i + 1)
end
Base.eltype(::Type{<:PottsFrames}) = Any
Base.close(f::PottsFrames) = close(f.source)

function (f::PottsFrames)(t::Real)
    r = isinteger(t) ? searchsorted(f.t, t) : 1:0
    isempty(r) && throw(
        ArgumentError(
            string(
                "frames(t): no frame was written at MCS t = ", t, "; frames at ",
                length(f.t) <= 12 ? f.t :
                    "[$(join(f.t[1:5], ", ")), …, $(join(f.t[(end - 4):end], ", "))]"
            )
        )
    )
    return f.u[first(r)]
end

function Base.show(io::IO, f::PottsFrames)
    return print(io, "PottsFrames(", length(f), " frames)")
end
function Base.show(io::IO, ::MIME"text/plain", f::PottsFrames)
    n = length(f)
    print(io, "PottsFrames: ", n, " frame", n == 1 ? "" : "s", " of ", f.source)
    n == 0 && return nothing
    return print(
        io, "\nt: ", n <= 12 ? f.t :
            "[$(join(f.t[1:5], ", ")), …, $(join(f.t[(end - 4):end], ", "))]"
    )
end
