# The TIFF format of `TiffFrames`: one file per image and frame, `<array>/<n>.tif`, a stack
# with a page per z in 3D. A pixel's row is the site's y and its column the site's x.
#
# TiffImages stores colors, so an image is a `Gray` of the number type that has the same
# bits: a normalized `UInt8` or `UInt16`, a `Fixed` `Int32`, or `Float32`. The files hold
# the numbers themselves. ColorTypes and FixedPointNumbers, which own these types, are
# dependencies of TiffImages, so `using TiffImages` loads this extension.
module CorePottsTiffExt

using ColorTypes: Gray
using CorePotts: CorePotts, CPMState, TiffFrames
using FixedPointNumbers: Fixed, N0f16, N0f8
using TiffImages: TiffImages

# the number type of the image of an array of `T`, or nothing
tiff_type(::Type{T}) where {T} =
    T <: Union{Bool, UInt8} ? UInt8 : T === UInt16 ? UInt16 : T <: Integer ? Int32 :
    T <: AbstractFloat ? Float32 : nothing
image_type(w::TiffFrames, part, T) = part === :ownership ? w.labels : tiff_type(T)

pixel(::Type{UInt8}) = Gray{N0f8}
pixel(::Type{UInt16}) = Gray{N0f16}
pixel(::Type{Int32}) = Gray{Fixed{Int32, 31}}
pixel(::Type{Float32}) = Gray{Float32}
number(::Type{Gray{N0f8}}) = UInt8
number(::Type{Gray{N0f16}}) = UInt16
number(::Type{Gray{Fixed{Int32, 31}}}) = Int32
number(::Type{Gray{Float32}}) = Float32
number(::Type{T}) where {T} =
    throw(ArgumentError("an image of pixels $T is not one that TiffFrames writes"))

# `v` as the number that is stored: exact for an integer, rounded for a float
holds(::Type{S}, v::Integer) where {S <: Integer} = typemin(S) <= v <= typemax(S)
holds(::Type{S}, v::Integer) where {S <: AbstractFloat} = abs(v) <= maxintfloat(S)
holds(::Type{S}, v::AbstractFloat) where {S <: AbstractFloat} =
    isfinite(S(v)) || !isfinite(v)

folder(w::TiffFrames, part, name) =
    part === :ownership ? joinpath(w.path, "ownership") :
    joinpath(w.path, String(part), String(name))
tif_name(n) = "$(CorePotts._image_number(n)).tif"

function CorePotts.open_frames!(w::TiffFrames, u)
    plan = CorePotts._image_plan(w, u)
    for (part, name, T) in plan
        image_type(w, part, T) === nothing && throw(
            ArgumentError(
                "TiffFrames cannot store `$name`: an image has no element type $T. Leave \
                    it out with `save_idxs`"
            )
        )
    end
    CorePotts._open_images!(w, u)
    try
        foreach(((part, name, _),) -> mkpath(folder(w, part, name)), plan)
    catch
        CorePotts._release_frames!(w, 0)
        rethrow()
    end
    return nothing
end

function CorePotts.write_frame!(w::TiffFrames, t::Integer, u)
    plan = CorePotts._image_plan(w, u)
    files(n) = [joinpath(folder(w, part, name), tif_name(n)) for (part, name, _) in plan]
    CorePotts._commit_images!(files, w, t) do n
        for ((part, name, T), file) in zip(plan, files(n))
            a = CorePotts._site_image(u, part, name)
            image = tiff_image(image_type(w, part, T), a, name)
            CorePotts._write_renamed(tmp -> TiffImages.save(tmp, image), file)
        end
    end
    return nothing
end

# the pixels of the site array `a` as `S` numbers: rows y, columns x, pages z
function tiff_image(::Type{S}, a::AbstractArray, name) where {S}
    bad = findfirst(v -> !holds(S, v), a)
    bad === nothing || throw(
        ArgumentError(
            "TiffFrames: `$name` is $(a[bad]) at a site, which an image of $S numbers \
                cannot hold$(name === :ownership ? "; give `labels = Int32`" : "")"
        )
    )
    nx, ny, nz = size(a, 1), size(a, 2), size(a, 3)
    pixels = permutedims(reshape(map(S, a), nx, ny, nz), (2, 1, 3))
    image = collect(reinterpret(pixel(S), pixels))
    return ndims(a) == 3 ? image : image[:, :, 1]
end

function CorePotts.read_frame(w::TiffFrames, i::Integer)
    grid, t = CorePotts._image_index(w)
    checkbounds(Bool, t, i) || throw(BoundsError(w, i))
    image(part, name) = read_image(joinpath(folder(w, part, name), tif_name(i)), grid)
    ownership = isdir(folder(w, :ownership, :ownership)) ?
        map(Int32, image(:ownership, :ownership)) : nothing
    sites = joinpath(w.path, "site")
    names = isdir(sites) ? Tuple(Symbol.(readdir(sites))) : ()
    return CPMState(
        ownership, (;); site = NamedTuple{names}(map(n -> image(:site, n), names))
    )
end

function read_image(file, grid::Dims)
    pixels = TiffImages.load(file; verbose = false)
    S = number(eltype(pixels))
    a = collect(reinterpret(S, collect(pixels)))
    return reshape(permutedims(reshape(a, size(a, 1), size(a, 2), :), (2, 1, 3)), grid)
end

end # module CorePottsTiffExt
