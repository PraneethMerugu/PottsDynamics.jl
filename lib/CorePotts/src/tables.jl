# Tables of an ensemble written to disk while it runs: a SciML `reduction` that writes one
# file per batch of `batch_size` trajectories and keeps nothing in memory. The format is the
# caller's function `write(path, table)`, so no table package is a dependency. SciMLBase
# calls a reduction on the calling task, one batch after another, so nothing here locks.

# the trajectories of one batch above which `table_reduction` warns
const LARGE_TABLE_BATCH = 4096

"""
    table_reduction(write, dir; ext)

Construct the `reduction` of an `EnsembleProblem` that writes the tables of its trajectories
to disk, one file per table and batch of `batch_size` trajectories.

The `output_func` of the ensemble returns a `NamedTuple` of tables. A table is a
`NamedTuple` of vectors of equal length, such as `sol.observables` of a batch with
`observe`, or a vector of `NamedTuple`s, one per row, such as [`division_log`](@ref)`(sol)`.
The trajectories of a batch return the same table names, and their tables of one name have
the same columns. This is checked within each batch, not from one batch to the next.

After each batch, the tables of one name are joined in the order of the trajectories, with a
first column `trajectory`, the number of the trajectory in the ensemble (`ctx.sim_id`). The
result, a `NamedTuple` of vectors, goes to `write(path, table)`. A trajectory with an empty
table adds no rows. A batch without any rows still writes a file, with its columns when the
type of the empty tables names them.

The files are `dir/<table>/part-<n>.<ext>`, where `n` is the first trajectory of the batch,
padded with zeros to 9 digits, so that the order of the names is the order of the
trajectories. `write` gets the path of a hidden file, `.part-<n>.<ext>`, which gets its
final name when `write` returns. A killed process therefore keeps every finished file. If
`write` throws, the hidden file is removed and the ensemble stops with that error. The
tables of the batch that were written before it stay on disk: a batch is complete only when
every table has its part.

!!! warning "Set `batch_size`"
    The files are written after each batch, and SciMLBase's default is one batch of all the
    trajectories. Pass `batch_size` to `solve`: host memory then does not grow with the
    number of trajectories. At its peak, the host holds the outputs of one batch and a
    joined copy of one table, or two copies of a table of rows: about two or three times the
    batch when one table holds most of it. A round of [`EnsembleBatched`](@ref) also holds
    its solutions until it ends. A batch of more than $(LARGE_TABLE_BATCH) trajectories
    gives one warning.

The solution of the ensemble holds no outputs (`sol.u` is empty). A `dir` that already holds
part files is refused, here and in each `solve`: give each run its own directory and its own
`table_reduction`. A second `solve` with the same one fails only after its first batch ran,
which is the whole run at the default `batch_size`.

# Arguments
- `write`: a function `write(path, table)`, such as `Arrow.write` or `CSV.write`.
- `dir::AbstractString`: the directory of the tables. It is made when needed.

# Keywords
- `ext::AbstractString`: the file extension, without the dot.

# Returns
- A function `(u, data, I) -> (u, false)`: pass it to `EnsembleProblem` with `reduction`.

# Examples
```julia
using Arrow
ens = EnsembleProblem(prob;
    output_func = (sol, ctx) -> ((; divisions = division_log(sol)), false),
    reduction = table_reduction(Arrow.write, "campaign"; ext = "arrow"))
solve(ens, SequentialCPM(); trajectories = 10_000, batch_size = 500,
    save_everystep = false)
# campaign/divisions/part-000000001.arrow, part-000000501.arrow, …
```

See also [`EnsembleBatched`](@ref), [`division_log`](@ref),
[`FrameWritingCallback`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function table_reduction(write::F, dir::AbstractString; ext::AbstractString) where {F}
    root = abspath(dir)     # a later `cd` does not move the tables
    _refuse_parts(root)
    warned = Ref(false)
    return function (u, data, I)
        first(I) == 1 && _refuse_parts(root)
        if length(I) > LARGE_TABLE_BATCH && !warned[]
            warned[] = true
            @warn "table_reduction: one batch held the outputs of $(length(I)) \
                trajectories in memory. If you did not set `batch_size`, pass it to \
                `solve` to write the tables while the ensemble runs: SciMLBase's default \
                is one batch of all the trajectories"
        end
        _write_tables(write, root, ext, data, I)
        return u, false
    end
end

function _refuse_parts(dir)
    isdir(dir) || return nothing
    for sub in readdir(dir; join = true)
        isdir(sub) && any(startswith("part-"), readdir(sub)) && throw(
            ArgumentError(
                "table_reduction: $(repr(sub)) already holds part files; give each run \
                    its own directory"
            )
        )
    end
    return nothing
end

function _write_tables(write::F, dir, ext, data, I) where {F}
    names = first(data) isa NamedTuple ? keys(first(data)) : ()
    all(x -> x isa NamedTuple && keys(x) == names, data) && !isempty(names) || throw(
        ArgumentError(
            "table_reduction: `output_func` must return the same `NamedTuple` of tables \
                for every trajectory, as in `((; divisions = division_log(sol)), false)`"
        )
    )
    file = "part-$(lpad(first(I), 9, '0')).$ext"
    for name in names
        table = _join_tables(name, [_columns(name, x[name]) for x in data], I)
        sub = mkpath(joinpath(dir, string(name)))
        tmp = joinpath(sub, "." * file)
        try
            write(tmp, table)
            mv(tmp, joinpath(sub, file))
        finally
            rm(tmp; force = true, recursive = true)
        end
    end
    return nothing
end

# A table as a `NamedTuple` of columns
_columns(name, t) = throw(
    ArgumentError(
        "table_reduction: the table `$name` is a $(typeof(t)); a table is a `NamedTuple` \
            of vectors of equal length or a vector of `NamedTuple`s"
    )
)
function _columns(name, t::NamedTuple{<:Any, <:Tuple{Vararg{AbstractVector}}})
    allequal(map(length, values(t))) || throw(
        ArgumentError(
            "table_reduction: the columns of the table `$name` have the lengths \
                $(map(length, t))"
        )
    )
    return t
end
function _columns(name, rows::AbstractVector)
    T = eltype(rows)
    if T <: NamedTuple && isconcretetype(T)
        cols = fieldnames(T)
    elseif isempty(rows)
        return (;)      # the type names no columns
    else
        cols = first(rows) isa NamedTuple ? keys(first(rows)) : ()
        all(r -> r isa NamedTuple && keys(r) == cols, rows) || throw(
            ArgumentError(
                "table_reduction: the rows of the table `$name` must be `NamedTuple`s \
                    with the same names"
            )
        )
    end
    return NamedTuple{cols}(map(c -> _column(rows, Val(c)), cols))
end
# (an empty column keeps the type of its field, and mixed rows get a common type)
function _column(rows::AbstractVector{T}, ::Val{c}) where {T, c}
    S = isconcretetype(T) ? fieldtype(T, c) :
        mapreduce(r -> typeof(getfield(r, c)), promote_type, rows)
    return S[getfield(r, c) for r in rows]
end

_nrows(t::NamedTuple) = isempty(t) ? 0 : length(first(t))

# The tables of the trajectories `I` as one, with the column `trajectory`. An empty table
# counts only when all are empty, for its columns.
function _join_tables(name, tables, I)
    ns = map(_nrows, tables)
    parts = any(>(0), ns) ? tables[ns .> 0] :
        [tables[something(findfirst(!isempty, tables), 1)]]
    cols = keys(first(parts))
    all(t -> keys(t) == cols, parts) || throw(
        ArgumentError(
            "table_reduction: the columns of the table `$name` differ between trajectories"
        )
    )
    :trajectory in cols && throw(
        ArgumentError(
            "table_reduction: the table `$name` has a column `trajectory`, the name of \
                the column that `table_reduction` adds"
        )
    )
    trajectory = reduce(vcat, map(fill, I, ns))
    return merge((; trajectory), NamedTuple{cols}(map(c -> _stack(parts, c), cols)))
end
_stack(parts, c) = reduce(vcat, [t[c] for t in parts])
