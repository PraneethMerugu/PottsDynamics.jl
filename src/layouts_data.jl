# Layout layers read from data: a label image (`FromImage`), a mask (`FromMask`) and a table
# of cells (`FromTable`). They take plain arrays and tables, so no image or CSV package is a
# dependency: the caller loads the file with a package of their choice.
#
# An array is indexed as the lattice is, `labels[x, y]` or `labels[x, y, z]`. An image that
# an image package loads is a matrix of rows from the top; `rotr90` turns it. (An image of
# `TiffFrames` has its first row at `y = 1`, and `permutedims` turns it.)

# ------------------------------------------------------------------------------------------
# Images
# ------------------------------------------------------------------------------------------

# a layer's own copy of its array, indexed from 1
function _image_arg(a::AbstractArray, what)
    Base.has_offset_axes(a) &&
        throw(ArgumentError("$what: the array's indices do not start at 1"))
    isempty(a) && throw(ArgumentError("$what: the array is empty"))
    return collect(a)
end
function _image_arg(a, what)
    throw(ArgumentError("$what: takes an array with one value per site, got \
        a $(typeof(a)); load an image file with an image package first"))
end

function _check_image_size(a, lat::LatticeSpec, what)
    size(a) == size(lat) && return nothing
    turned = ndims(a) == 2 && reverse(size(a)) == size(lat)
    throw(
        ArgumentError(
            string(
                what, ": the array has size ", size(a), ", the lattice ", size(lat),
                turned ? "; an image has its rows from the top: pass `rotr90(image)`" :
                    "; give one value per site"
            )
        )
    )
end

"""
    FromImage(labels; kinds, medium = 0, splits = :warn)

A layer of the cells of a label image: every site whose value is not `medium` belongs to the
cell of that value, one cell per distinct value.

`labels` is indexed as the lattice, `labels[x, y]` or `labels[x, y, z]`, and has its size.
A segmentation (from ImageJ, Cellpose or `ImageMorphology.label_components`) is such an
array. The layer paints over earlier layers where the image has a cell, and keeps them where
it has `medium`.

Cell numbers follow the values in ascending order, or, for values that are not real numbers
(colors), the order of their first site in the array. The values need not be consecutive.
Sites outside the lattice's domain are left out and counted as `clipped`. The report row has
`requested = painted =` the distinct values.

!!! note "Rows and columns"
    An image that a package loads from a file is a matrix of rows from the top. Pass
    `rotr90(image)`: then `x` points right and `y` up, as in the plots. For a square image,
    `layout` cannot find that this step is missing.

A value in two places of the image makes one cell of two pieces, without a warning. Throws
an `ArgumentError` for a missing or NaN value, and `layout` throws one for an image of
another size than the lattice.

# Arguments
- `labels::AbstractArray`: one value per site: numbers, `Bool`s or colors.

# Keywords
- `kinds`: a collection of kinds, cycled over the cells in the order of their numbers, or a
  dictionary `value => kind` with an entry for each value but `medium`.
- `medium = 0`: the value of the medium. For values that are not real numbers it has no
  default: give the color of the medium.
- `splits = :warn`: `:warn` or `:allow` (see [`overlay`](@ref)).

# Examples
```jldoctest
julia> using PottsDynamics

julia> labels = [0 7 7; 0 7 3; 0 0 3];

julia> op = PottsDynamics.layout(
           PottsDynamics.FromImage(labels; kinds = Dict(3 => :light, 7 => :dark)), (3, 3)
       );

julia> last(op[1])
3×3 Matrix{Int32}:
 0  2  2
 0  2  1
 0  0  1

julia> last(op[2])
2-element Vector{Symbol}:
 :light
 :dark
```

See also [`FromMask`](@ref), [`FromTable`](@ref), [`layout`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct FromImage{A <: Array, M, K} <: AbstractLayout
    labels::A
    kinds::K                # a vector, or a dictionary value => kind
    medium::M
    splits::Symbol
end
function FromImage(labels; kinds, medium = nothing, splits::Symbol = :warn)
    a = _image_arg(labels, "FromImage")
    if medium === nothing
        eltype(a) <: Real || throw(
            ArgumentError(
                "FromImage: the values are $(eltype(a)), not real numbers; give `medium`, \
                    the value of the medium"
            )
        )
        medium = 0
    end
    # (NaN and missing do not equal themselves)
    all(v -> (v == v) === true, a) ||
        throw(ArgumentError("FromImage: the array has a missing or NaN value"))
    k = kinds isa AbstractDict ? Dict{Any, Any}(kinds) : _kinds_arg(kinds, "FromImage")
    return FromImage(a, k, medium, _splits_arg(splits, "FromImage"))
end
_splits(l::FromImage) = l.splits
function _layout_args(l::FromImage)
    return (FromImage, (:labels,), (; l.labels, l.kinds, l.medium, l.splits))
end
_layer_kinds(l::FromImage) = l.kinds isa AbstractDict ? values(l.kinds) : l.kinds

# the distinct values but the medium's, in the order of their cell numbers
function _image_labels(a::Array{T}, medium) where {T}
    labels = filter!(!=(medium), unique(a))
    return T <: Real ? sort!(labels) : labels
end

function paint!(op::LayoutState, l::FromImage, lat::LatticeSpec)
    a = l.labels
    _check_image_size(a, lat, "FromImage")
    labels = _image_labels(a, l.medium)
    if l.kinds isa AbstractDict
        missed = filter(v -> !haskey(l.kinds, v), labels)
        isempty(missed) || throw(
            ArgumentError(
                "FromImage: `kinds` has no entry for the values \
                    $(join(first(missed, 5), ", "))$(length(missed) > 5 ? ", …" : "") of \
                    the image"
            )
        )
        kinds = Any[l.kinds[v] for v in labels]
    else
        kinds = Any[l.kinds[mod1(k, length(l.kinds))] for k in eachindex(labels)]
    end
    ids = Dict(v => new_cell!(op, k) for (v, k) in zip(labels, kinds))
    clipped = _paint_labels!(op, a, l.medium, ids, lat)
    n = length(labels)
    record!(op; requested = n, painted = n, clipped)
    return nothing
end
# paint each site with the cell of its value; returns the sites outside the domain
function _paint_labels!(op::LayoutState, a::Array, medium, ids::Dict, lat::LatticeSpec)
    clipped = 0
    for x in CartesianIndices(a)
        v = a[x]
        v == medium && continue
        indomain(lat, x) ? assign!(op, x, ids[v]) : (clipped += 1)
    end
    return clipped
end

"""
    FromMask(mask; kind, splits = :warn)

A layer of one cell of `kind` that owns every in-domain site where `mask` is true: a wall, a
scaffold or a tissue outline from an image.

`mask` is indexed as the lattice, `mask[x, y]` or `mask[x, y, z]`, and has its size. It
holds `Bool`s or numbers, where every number but 0 is true. The layer paints over earlier
layers, as [`Fill`](@ref) does. For an image that a package loads from a file, pass
`rotr90(image)` and compare it with a threshold: `rotr90(image) .> 0.5`.

To limit the cells to the inside of a mask, give the mask to the lattice and not to a layer:
`Lattice(size(mask); domain = mask)` takes the same `Bool` array.

The report row has `requested = painted = 1`, and `clipped` counts the true sites outside
the domain. `layout` throws an `ArgumentError` for a mask of another size than the lattice
and for one with no true site in the domain.

# Arguments
- `mask::AbstractArray`: one `Bool` or number per site.

# Keywords
- `kind`: the kind of the cell, one kind.
- `splits = :warn`: `:warn` or `:allow` (see [`overlay`](@ref)).

# Examples
```jldoctest
julia> using PottsDynamics

julia> wall = PottsDynamics.FromMask([1 1 1; 1 0 0; 1 0 0]; kind = :wall);

julia> last(PottsDynamics.layout(wall, (3, 3))[1])
3×3 Matrix{Int32}:
 1  1  1
 1  0  0
 1  0  0
```

See also [`FromImage`](@ref), [`Fill`](@ref), [`Border`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct FromMask{N, K} <: AbstractLayout
    mask::Array{Bool, N}
    kind::K
    splits::Symbol
end
function FromMask(mask; kind, splits::Symbol = :warn)
    a = _image_arg(mask, "FromMask")
    eltype(a) <: Real || throw(
        ArgumentError(
            "FromMask: the values are $(eltype(a)); give `Bool`s or numbers, for example \
                `image .== color`"
        )
    )
    any(isnan, a) && throw(ArgumentError("FromMask: the array has a NaN value"))
    kind isa Union{AbstractArray, Tuple} &&
        throw(ArgumentError("FromMask: paints one cell, so `kind` is one kind, \
            got $(repr(kind))"))
    return FromMask(Array(a .!= 0), kind, _splits_arg(splits, "FromMask"))
end
_splits(l::FromMask) = l.splits
_layout_args(l::FromMask) = (FromMask, (:mask,), (; l.mask, l.kind, l.splits))
_layer_kinds(l::FromMask) = (l.kind,)

function paint!(op::LayoutState, l::FromMask, lat::LatticeSpec)
    _check_image_size(l.mask, lat, "FromMask")
    sites = findall(l.mask)
    n = length(sites)
    filter!(x -> indomain(lat, x), sites)
    isempty(sites) &&
        throw(ArgumentError("FromMask: the mask has no true site in the lattice's domain"))
    id = new_cell!(op, l.kind)
    foreach(x -> assign!(op, x, id), sites)
    record!(op; requested = 1, painted = 1, clipped = n - length(sites))
    return nothing
end

# ------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------

"""
    FromTable(table; radius = nothing, kinds = nothing, columns = (), splits = :warn)

A layer of one cell per row of a table, at the row's position: cell positions, kinds and
properties from a CSV file or another program.

A table is a `NamedTuple` of vectors of equal length or a vector of `NamedTuple`s, one per
row. Its columns `x`, `y` and `z`, as many as the lattice has axes, are the cells' centers
in the lattice's Cartesian coordinates, as the `Point`s of [`Objects`](@ref). To load a file
with CSV.jl, use `CSV.read(path, Tables.columntable)`; to use other column names, build the
table from the columns: `(; x = t.cx, y = t.cy, kind = t.type)`.

Each cell is the ball of `radius` around its center, or one site, the nearest to the center,
without `radius`. Balls wrap through periodic edges and are clipped at closed edges and the
domain. The layer paints over earlier layers, and within it the first row wins, so a cell
never takes a site of an earlier row. Cell numbers follow the rows. The report row has
`requested = painted =` the rows, `dropped` the cells left with no site, and `clipped` the
points of the balls that are not in-domain sites.

# Arguments
- `table`: the table. Throws an `ArgumentError` for another type, columns of different
  lengths, a missing column and a position or radius that is not a finite number.

# Keywords
- `radius = nothing`: the radius of every cell in sites, the name of the column that holds
  the cells' radii, or `nothing` for cells of one site.
- `kinds = nothing`: a collection of kinds, cycled over the rows. By default, the column
  `kind` holds the kinds, as `Symbol`s or strings.
- `columns = ()`: the names of the columns to pass on as initial values of the model's cell
  variables of the same names, for example `(:V_target,)` (see
  [`PottsDynamics.set_column!`](@ref)). Every cell of the whole layout then needs a value.
  `:cluster` makes one compartment cell of the rows with equal values.
- `splits = :warn`: `:warn` or `:allow` (see [`overlay`](@ref)).

# Examples
```jldoctest
julia> using PottsDynamics

julia> table = (; x = [2, 5], y = [2, 4], kind = ["dark", "light"], V_target = [5.0, 9.0]);

julia> op = PottsDynamics.layout(
           PottsDynamics.FromTable(table; radius = 1, columns = (:V_target,)), (6, 5)
       );

julia> last(op[1])
6×5 Matrix{Int32}:
 0  1  0  0  0
 1  1  1  0  0
 0  1  0  0  0
 0  0  0  2  0
 0  0  2  2  2
 0  0  0  2  0

julia> last(op[2]), last(op[3])        # the kinds, and the values of `V_target`
([:dark, :light], [5.0, 9.0])
```

See also [`Objects`](@ref), [`FromImage`](@ref), [`layout`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
struct FromTable{T <: NamedTuple, R, K} <: AbstractLayout
    table::T                # columns
    radius::R
    kinds::K
    columns::Vector{Symbol}
    splits::Symbol
end
function FromTable(
        table; radius = nothing, kinds = nothing, columns = (), splits::Symbol = :warn
    )
    t = CorePotts._columns("FromTable: the table", table)
    names = columns isa Symbol ? [columns] : collect(Symbol, columns)
    kinds === nothing && _table_column(t, :kind, "; or give `kinds`")
    radius isa Symbol && _table_column(t, radius, " (`radius`)")
    foreach(n -> _table_column(t, n, " (`columns`)"), names)
    axes = _table_axes(t)
    isempty(axes) && _table_column(t, :x, "")
    for n in (axes..., (radius isa Symbol ? (radius,) : ())...), v in t[n]
        v isa Real && isfinite(v) || throw(
            ArgumentError("FromTable: the column `$n` holds $(repr(v)), not a finite number")
        )
    end
    radii = radius isa Symbol ? t[radius] : (radius,)
    all(r -> r === nothing || (r isa Real && isfinite(r) && r >= 0), radii) || throw(
        ArgumentError("FromTable: a `radius` is a finite number, at least 0, got \
            $(radius isa Symbol ? "a negative one in `$radius`" : repr(radius))")
    )
    ks = kinds === nothing ? nothing : _kinds_arg(kinds, "FromTable")
    return FromTable(t, radius, ks, names, _splits_arg(splits, "FromTable"))
end
function _table_column(t::NamedTuple, name::Symbol, hint)
    haskey(t, name) || throw(
        ArgumentError(
            "FromTable: the table has no column `$name`$hint; its columns are \
                $(isempty(t) ? "none" : join(keys(t), ", "))"
        )
    )
    return t[name]
end
# the position columns: `x`, then `y`, then `z`
_table_axes(t::NamedTuple) = Tuple(Iterators.takewhile(n -> haskey(t, n), (:x, :y, :z)))

_splits(l::FromTable) = l.splits
function _layout_args(l::FromTable)
    args = (; l.table, l.radius, l.kinds, l.columns, l.splits)
    return (FromTable, (:table,), args)
end
_kind_name(k) = k
_kind_name(k::AbstractString) = Symbol(k)
_layer_kinds(l::FromTable) = l.kinds === nothing ? map(_kind_name, l.table.kind) : l.kinds

function paint!(op::LayoutState, l::FromTable, lat::LatticeSpec{N}) where {N}
    t = l.table
    axes = _table_axes(t)
    length(axes) == N || throw(
        ArgumentError(
            "FromTable: the table has the positions $(join(axes, ", ")), the lattice \
                is $(N)D"
        )
    )
    centers = Point{N, Float64}[Point{N, Float64}(p) for p in zip(map(n -> t[n], axes)...)]
    kinds = _layer_kinds(l)
    radii = l.radius isa Symbol ? t[l.radius] : l.radius
    base = ncells(op)                            # this layer's cells are base + row
    clipped = 0
    for (k, p) in enumerate(centers)
        id = new_cell!(op, kinds[mod1(k, length(kinds))])
        r = radii isa AbstractVector ? radii[k] : radii
        sites, c = r === nothing ? _nearest_site(p, lat) :
            _region_sites(HyperSphere{N, Float64}(p, r), lat, "FromTable")
        clipped += c
        for x in sites
            owner(op, x) > base || assign!(op, x, id)       # the first row wins
        end
    end
    for name in l.columns, k in eachindex(centers)
        set_column!(op, name, base + k, t[name][k])
    end
    n = length(centers)
    record!(op; requested = n, painted = n, clipped)
    return nothing
end

# the lattice site nearest to the point `p` in index coordinates, and 1 when it is lost to a
# closed edge or the domain
function _nearest_site(p::Point{N}, lat::LatticeSpec{N}) where {N}
    y = only(_index_points([p], lat, "FromTable"))
    clat, per, dims = core_lattice(lat), _periodic(lat), size(lat)
    # The axes of a hexagonal lattice are not orthogonal, so rounding each index can miss the
    # nearest site. That one is at most 1 away from the rounded one on each axis: it lies
    # within 1/√3 of `p`, so its index is within 2/3 of `y`, and the rounded one within 1/2.
    # (On a square lattice the rounded site is a nearest one.) Among equally near sites, up
    # to the rounding of floats, the first index wins.
    corner = CartesianIndex(map(i -> round(Int, i), y))
    near, best = corner, Inf
    for o in CartesianIndices(ntuple(_ -> -1:1, Val(N)))
        i = corner + o
        d = sum(abs2, _cart(clat, Tuple(i)) - p)
        d < best * (1 - 1.0e-12) && ((near, best) = (i, d))
    end
    x = CartesianIndex(ntuple(d -> per[d] ? mod1(near[d], dims[d]) : near[d], Val(N)))
    return indomain(lat, x) ? ([x], 0) : (CartesianIndex{N}[], 1)
end
