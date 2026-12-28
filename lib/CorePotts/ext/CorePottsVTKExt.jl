# The VTK format of `VTKFrames`: `frame_<n>.vti` per frame (VTK XML image data, written by
# WriteVTK) and `frames.pvd`, the time series that ParaView opens.
#
# A site is a VTK cell, so its label is not interpolated: the grid has one more point than
# sites on each axis, and site 1 is centered at `origin`. WriteVTK writes a `.pvd` file as a
# whole when it is closed, so a killed run would have none. Here each frame replaces the
# file's last lines by its entry and the same last lines, in one write.
module CorePottsVTKExt

using CorePotts: CorePotts, VTKFrames
using WriteVTK: WriteVTK, VTKCellData, VTKFieldData, vtk_grid

const PVD = "frames.pvd"
const PVD_HEAD = """
<?xml version="1.0"?>
<VTKFile type="Collection" version="1.0">
  <Collection>
"""
const PVD_TAIL = """
  </Collection>
</VTKFile>
"""

const VTKNumber = Union{
    Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64,
}
# the array that is written for `a`
vtk_data(a::AbstractArray{<:VTKNumber}) = a
vtk_data(a::AbstractArray{Bool}) = map(UInt8, a)
vtk_data(a::AbstractArray{Float16}) = map(Float32, a)
vtk_type(::Type{T}) where {T} = T <: Union{VTKNumber, Bool, Float16}

# the points of the grid along each axis of the frames
function axis_points(w::VTKFrames, grid::Dims{N}) where {N}
    s = w.spacing === nothing ? ones(N) :
        w.spacing isa Float64 ? fill(w.spacing, N) : w.spacing
    x = w.origin === nothing ? s : w.origin
    for (name, v) in (("spacing", s), ("origin", x))
        length(v) == N || throw(
            ArgumentError(
                "VTKFrames: `$name` has $(length(v)) numbers, and the frames have $N axes"
            )
        )
    end
    return ntuple(d -> range(x[d] - s[d] / 2; step = s[d], length = grid[d] + 1), Val(N))
end
# (a single site has no axis: one pixel, at the origin)
axis_points(::VTKFrames, ::Dims{0}) = (range(0.5; step = 1.0, length = 2),)

function CorePotts.open_frames!(w::VTKFrames, u)
    return CorePotts._open_frames!(w, u, u, CorePotts._image_grid(w, u))
end
function CorePotts._open_frames!(w::VTKFrames, u, state, grid)
    plan = CorePotts._image_plan(w, u, CorePotts._image_sites(w, u, state, grid))
    length(grid) <= 3 && axis_points(w, grid)
    names = [name for (_, name, _) in plan]
    allunique(names) || throw(
        ArgumentError(
            "VTKFrames: a site array and a cell array have the same name (among \
                $(join(names, ", "))); choose other `cells`"
        )
    )
    for (_, name, T) in plan
        vtk_type(T) || throw(
            ArgumentError(
                "VTKFrames cannot store `$name`: VTK has no element type $T. Leave it out \
                    with `save_idxs`"
            )
        )
    end
    CorePotts._open_images!(w, u, state, grid)
    try
        write(joinpath(w.path, PVD), PVD_HEAD, PVD_TAIL)
    catch
        CorePotts._release_frames!(w, 0)
        rethrow()
    end
    return nothing
end

function CorePotts.write_frame!(w::VTKFrames, t::Integer, u)
    pvd = joinpath(w.path, PVD)
    files(n) = (joinpath(w.path, CorePotts._image_file(w, n)),)
    size0 = filesize(pvd)
    try
        CorePotts._commit_images!(files, w, t) do n
            CorePotts._write_renamed(tmp -> write_vti(w, tmp, t, u), only(files(n)))
            file = CorePotts._image_file(w, n)
            entry = "    <DataSet timestep=\"$t\" part=\"0\" file=\"$file\"/>\n"
            end_pvd(pvd, size0, entry * PVD_TAIL)
        end
    catch
        # (the series lists no frame whose file was removed)
        filesize(pvd) > size0 && end_pvd(pvd, size0, PVD_TAIL)
        rethrow()
    end
    return nothing
end

function write_vti(w::VTKFrames, path, t, u)
    vtk = vtk_grid(path, axis_points(w, w.dims)...; w.compress)
    for (part, name, _) in CorePotts._image_plan(w, u)
        vtk[String(name), VTKCellData()] = vtk_data(CorePotts._site_image(u, part, name))
    end
    # the time of a single file (the time series has its own)
    vtk["TimeValue", VTKFieldData()] = Float64(t)
    close(vtk)
    return nothing
end

# end the series of `size0` bytes with `lines`, in place of its last lines
function end_pvd(path, size0, lines)
    open(path, "r+") do io
        at = size0 - sizeof(PVD_TAIL)
        seek(io, at)
        write(io, lines)
        truncate(io, at + sizeof(lines))
    end
    return nothing
end

end # module CorePottsVTKExt
