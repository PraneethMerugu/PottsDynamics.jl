# Between-sweep neighbor folds (#172, W5.3b): `fold(body(n) for n in neighbors(r) if
# cond(n))` and `common_surface_area(a, b)` read a contact table, the columns of
# `CorePotts.empty_contacts`, rebuilt from σ by `CorePotts.ContactPhase(:contact)`. The
# table is one more item of the integral refresh (`_phases_parts`): it is rebuilt after each
# σ-moving entry when a later entry of the MCS reads it, at the MCS boundary and at init, so
# every read sees the σ it is read at. It runs between sweeps only, one lockless launch on
# every backend (D-389). A model that reads neither name has no table, no phase and no
# status bit, so its generated code is unchanged. A model that reads them only in
# `@observed` stores no table: `getu` rebuilds one from the saved σ.

"""The default `max_neighbors` on a lattice of `dims` dimensions."""
_default_max_neighbors(dims::Integer) = dims >= 3 ? 32 : 16

# whether `y` is a neighbor fold or a contact read
function _is_neighbor_op(y)
    iscall(y) || return false
    op = operation(y)
    return op === neighbor_fold || op === cell_contact || op isa ContactRead
end
# the neighborhood whose contact table the neighbor op `y` reads
function _contact_relation(y)
    op = operation(y)
    op isa ContactRead && return _relation_of(op)
    op === cell_contact && return :contact
    return get(info(arguments(y)[1]).options, :relation, :contact)::Symbol
end
# the neighborhoods whose tables `x` reads
function _contact_relations_read(x)
    out = Symbol[]
    _walk(x) do y
        _is_neighbor_op(y) || return
        r = _contact_relation(y)
        r in out || push!(out, r)
    end
    return out
end
_is_point(y) = iscall(y) && operation(y) isa ContactRead && operation(y).what === :point
_reads_points(x) = (f = Ref(false); _walk(y -> (_is_point(y) && (f[] = true)), x); f[])
# `x` with each `common_surface_area(a, b; per_length = true)` as the measure over
# `scale(relation)`, and each measure over `contact` as `cell_contact`, its one form after
# this pass (`relation = contact` marks a read in a fold over another neighborhood)
function _fold_contact_lengths(scale::F, x) where {F}
    _unwrap(x) isa SymbolicUtils.BasicSymbolic || return x
    sub = Dict{Any, Any}()
    _walk(_unwrap(x)) do y
        iscall(y) && operation(y) isa ContactRead || return
        q, r = operation(y), _relation_of(operation(y))
        q.what === :length || (q.what === :measure && r === :contact) || return
        op = r === :contact ? cell_contact : ContactRead(:measure, r)
        m = SymbolicUtils.term(op, arguments(y)...)
        sub[y] = q.what === :length ? _unwrap(Symbolics.wrap(m) / scale(r)) : m
    end
    isempty(sub) && return x
    return Symbolics.substitute(x, sub; fold = Val(false))
end
function _reads_neighbors(x)
    f = Ref(false)
    _walk(y -> (_is_neighbor_op(y) && (f[] = true)), x)
    return f[]
end

"""
The contact tables a model reads, `contact` first and the others by name: for each its
neighborhood `relation`, its slots per cell `slots` (the largest `max_neighbors` that a read
names, or the lattice default) and whether it keeps contact points. With `observed = false`,
reads in `@observed` alone do not count: such a model stores no table.
"""
function _contact_tables(sys::PottsSystem; observed::Bool = false)
    out = NamedTuple{(:relation, :slots, :points), Tuple{Symbol, Int, Bool}}[]
    _may_have(sys, :folds) || return out
    slots, points = Dict{Symbol, Int}(), Set{Symbol}()
    for x in _statement_exprs(sys; observed)
        _walk(x) do y
            _is_neighbor_op(y) || return
            r = _contact_relation(y)
            n = operation(y) === neighbor_fold ?
                info(arguments(y)[1]).options.neighbors : 0
            slots[r] = max(get(slots, r, 0), n)
            _is_point(y) && push!(points, r)
        end
    end
    default = _default_max_neighbors(length(_p(sys, :lattice).dims))
    for r in sort!(collect(keys(slots)); by = r -> (r !== :contact, r))
        n = slots[r] == 0 ? default : slots[r]
        push!(out, (; relation = r, slots = n, points = r in points))
    end
    return out
end

"""The cell-state columns of the contact table a model that reads `neighbors` stores."""
const _NEIGHBOR_COLUMNS = values(CorePotts.contact_columns())[1:4]

"""
Check the neighbor folds of `sys` at `mtkcompile`: each neighborhood they read is declared,
is symmetric and excludes the origin; the sweep's temperature, division state rules and
`@create` values do not read them; and no cell variable takes the name of a table column.
"""
function _check_neighbor_folds(sys::PottsSystem, contact_spec, lat)
    tables = _contact_tables(sys; observed = true)
    isempty(tables) && return nothing
    # a lifecycle round reads the table refreshed before it: a division state rule runs
    # after the split (the parent's row predates it, the daughter slot's row is empty)
    for d in _p(sys, :divisions), (_, r) in d.rules
        r isa Halve || !_reads_neighbors(r) || throw(_lifecycle_value_error("a division \
            state rule", "the rule runs after the split: the parent's row lists the \
            neighbors before it, and the daughter's row is empty until the next refresh"))
    end
    for r in _p(sys, :creates), (_, v) in r.rules
        _reads_neighbors(v) && throw(_lifecycle_value_error("a @create value", "the new \
            cell has no row until the next refresh"))
    end
    _check_replay_reads(sys)
    if any(t -> t.relation === :contact, _contact_tables(sys))
        for x in _p(sys, :variables)
            i = info(x)
            i.role === :cell && i.name in _NEIGHBOR_COLUMNS && throw(
                PottsCompileError(
                    "the cell variable `$(i.name)` takes the name of a contact-table \
                        column, which a model that reads `neighbors(…)` or \
                        `common_surface_area(a, b)` stores in the cell state \
                        ($(join(_NEIGHBOR_COLUMNS, ", "))): rename the variable"
                )
            )
        end
    end
    _reads_neighbors(_p(sys, :sweep).temperature) && throw(
        PottsCompileError(
            "`neighbors(…)` and `common_surface_area(a, b)` are not available in the " *
                "@sweep temperature: they are read between sweeps, and the temperature is \
                    read during the sweep"
        )
    )
    for t in tables
        named = t.relation === :contact ? "the contact neighborhood" :
            "the neighborhood `$(t.relation)`"
        r = CorePotts.relation(_table_spec(sys, contact_spec, t.relation), lat)
        CorePotts.has_origin(r) && throw(
            PottsCompileError(
                "`neighbors(…)` and `common_surface_area(a, b)` read $named, which \
                    includes the origin (a site is not its own neighbor)"
            )
        )
        CorePotts.is_symmetric(r) || throw(
            PottsCompileError(
                "`neighbors(…)` and `common_surface_area(a, b)` read $named, which is not \
                    symmetric (each offset needs its negation)"
            )
        )
    end
    return nothing
end
# the relation spec of the contact table over the neighborhood `r`
function _table_spec(sys::PottsSystem, contact_spec, r::Symbol)
    r === :contact && return contact_spec
    rels = _p(sys, :relations)
    haskey(rels, r) && !(r in (:proposal, :surface)) && return rels[r]
    throw(
        PottsCompileError(
            "`relation = $r`: a contact read names a neighborhood that `@neighborhoods` \
                declares, other than `proposal` and `surface`"
        )
    )
end
# the resolved relation of each contact table of `c`, by name
function _contact_relations(c::CompiledPottsSystem, lat)
    sys = getfield(c, :sys)
    return r -> CorePotts.relation(_table_spec(sys, getfield(c, :contact_spec), r), lat)
end

function _lifecycle_value_error(what, why)
    return PottsCompileError(
        "`neighbors(…)` and `common_surface_area(a, b)` are not available in $what: it \
            runs in a lifecycle round, which reads the contact table from before the \
            round, and $why. Lifecycle conditions and `@remove` destinations may read \
            them, and so may division planes and `@transition` values in a model without \
            a `@remove … sites => ref` rule"
    )
end

# A `@remove … sites => ref` rule is the one source of a replay round: a destination with
# its own division or transition is held and replays it in a second round of the MCS
# (`CorePotts.RemoveTo`), after the first round's joins, with the table from before the
# first round. Its row still lists the removed cell, so its plane and its transition
# values would read a dead cell (as the medium).
function _check_replay_reads(sys::PottsSystem)
    rs = _p(sys, :removals)
    j = findfirst(_retire_ref, rs)
    j === nothing && return nothing
    rule = "@remove $(_domain_string(rs[j].domain, _p(sys, :kinds))) … sites => …"
    why = "this model has a replay round: a cell that takes a removed cell's sites \
        (`$rule`) and divides or changes kind in the same MCS does so in a second \
        lifecycle round, after the join, and its row still lists the removed cell"
    for d in _p(sys, :divisions)
        any(_reads_neighbors, _along_exprs(d)) || continue
        _located(sys, d) do
            throw(_lifecycle_value_error("a division plane", why))
        end
    end
    for r in _p(sys, :transitions), (_, v) in r.rules
        _reads_neighbors(v) || continue
        _located(sys, r) do
            throw(_lifecycle_value_error("a @transition value", why))
        end
    end
    return nothing
end

# the columns of a table `t` (`_contact_tables`) for `ncell` cells that `ContactPhase` over
# its resolved relation `rel` reads in a state of number type T: the `#ct_` scratch only
# when it sums in integer units (a weighted relation in a float table, or Float16)
function _contact_columns(t, ::Type{T}, rel, ncell, N) where {T}
    cols = CorePotts.empty_contacts(
        t.slots, ncell; T, table = t.relation, points = t.points ? N : 0
    )
    CorePotts.contact_scratch(T, rel) && return cols
    names = CorePotts.contact_columns(t.relation)
    keep = (values(names)[1:4]..., names.filled, (t.points ? (names.point,) : ())...)
    return NamedTuple{keep}(map(k -> getfield(cols, k), keep))
end

"""The contact tables' columns for `ncell` cells (`resolved(r)`: the relation of `r`)."""
function _neighbor_columns(sys::PottsSystem, T, resolved::F, lat, ncell) where {F}
    N = length(_p(sys, :lattice).dims)
    return Pair{Symbol, Any}[
        k => v for t in _contact_tables(sys)
            for (k, v) in pairs(_contact_columns(t, T, resolved(t.relation), ncell, N))
    ]
end

# ---------------------------------------------------------------------------------------
# Lowering

# The fold over the neighbors of `anchor`: the slots of its contact row, in order until
# the first empty one (a row is filled from slot 1 with no gap: an insertion claims a slot
# only after reading every earlier one as taken). The body is lowered in the enclosing
# scope, with the bound neighbor `n` a cell id; `common_surface_area(anchor, n)` there
# reads the slot. With `medium = true` the medium (`n = 0`) comes first, when the anchor
# touches it, and `common_surface_area(anchor, n)` there reads the medium column.
function _lower_neighbor_fold(args, env)
    n, anchor, element, cond = args
    env.mode in (:proposal, :contact, :angle) && throw(_neighbor_scope_error(env))
    ni = info(n)
    T = env.T
    nsym = Symbol(nameof(_unwrap(n)))
    acc, cnt, v, k, a = map(p -> Symbol(p, :_, nsym), (:acc, :cnt, :v, :k, :a))
    op = ni.options.op
    rel = get(ni.options, :relation, :contact)::Symbol
    cols = CorePotts.contact_columns(rel)
    # a weighted mean: its value, its weight, and the value of a zero total weight, read in
    # the enclosing scope
    body, weight, default = op === :weighted_mean ? arguments(_unwrap(element)) :
        (element, nothing, nothing)
    init, step, fin, extra = _fold_steps(ni, n, body, T, nsym, acc, cnt, v, nothing)
    # an `argmax` over no neighbors is 0 (no cell): a cell without neighbors is a valid
    # state, so it does not fail the run as an `argmax` over an empty population does
    op === :argmax && (fin = :($cnt == 0 ? Int32(0) : $(Symbol(:best_, nsym))))
    init === nothing && (
        (init, step, fin) = if op === :sum
            :(zero($T)), :($acc += $v), acc
        elseif op === :mean
            :(zero($T)), :($acc += $v), :($cnt == 0 ? zero($T) : $acc / $T($cnt))
        elseif op === :weighted_mean
            wt, tot = Symbol(:wt_, nsym), Symbol(:tot_, nsym)
            extra = (:($tot = zero($T)),)
            :(zero($T)), :($acc += $T($v) * $wt; $tot += $wt),
                :($tot == 0 ? $T($(lower(default, env))) : $acc / $tot)
        elseif op === :minimum
            :(typemax($T)), :($acc = min($acc, $T($v))), acc
        elseif op === :maximum
            :(typemin($T)), :($acc = max($acc, $T($v))), acc
        elseif op === :count
            :(Int32(0)), :($acc += Int32($v)), acc
        elseif op === :any
            false, :($acc |= $v), acc
        elseif op === :all
            true, :($acc &= $v), acc
        end
    )
    # the environment of the body at slot `kk` of the row (`nothing`: the medium)
    function inner(kk)
        bind = copy(env.bind)
        bind[:__neighbor] = (_unwrap(n), _unwrap(anchor), kk, a, rel)
        return LowerEnv(T, env.mode, bind, env.relname, env.keys)
    end
    st = _refst(env)
    col(k) = _contact_column(st, cols, k)
    # the weight of the element, read at its slot
    weigh(e) = weight === nothing ? nothing :
        :($(Symbol(:wt_, nsym)) = $T($(lower(weight, e))))
    med = if get(ni.options, :medium, false) === true
        im = inner(nothing)
        quote
            # bounds: 0 < a ≤ the columns of contact_nbr = length(contact_medium) (above)
            if @inbounds $(col(:medium))[$a] > 0
                let $nsym = Int32(0)
                    if $(lower(cond, im))
                        $v = $(lower(body, im))
                        $(weigh(im))
                        $step
                        $cnt += 1
                    end
                end
            end
        end
    else
        nothing
    end
    ik = inner(k)
    return quote
        let $a = PottsDynamics._as_slot($(lower(anchor, env))), $acc = $init, $cnt = 0,
                $(extra...)

            if (0 < $a) & ($a <= size($(col(:nbr)), 2))
                $med
                for $k in 1:size($(col(:nbr)), 1)
                    # bounds: k ≤ the rows of contact_nbr; 0 < a ≤ its columns (above)
                    $nsym = @inbounds $(col(:nbr))[$k, $a]
                    $nsym == 0 && break
                    if $(lower(cond, ik))
                        $v = $(lower(body, ik))
                        $(weigh(ik))
                        $step
                        $cnt += 1
                    end
                end
            end
            $fin
        end
    end
end

# column `k` (a name of `CorePotts.contact_columns`) of the table `cols` in state `st`
_contact_column(st, cols, k::Symbol) = Expr(:., :($st.cell), QuoteNode(getfield(cols, k)))

function _neighbor_scope_error(env)
    return PottsCompileError(
        "`neighbors(…)` and `common_surface_area(a, b)` are read between sweeps (cell \
            updates and equations, lifecycle rules, link rules, @observed), not in \
            $(_MODE_NAMES[env.mode])"
    )
end

# `common_surface_area(a, b)` over the neighborhood `rel`: inside a fold over `neighbors(a)`
# of the same neighborhood, `common_surface_area(a, n)` (either order) reads the bound
# neighbor's slot; elsewhere a search of `a`'s row
function _lower_cell_contact(args, env, rel::Symbol = :contact)
    env.mode in (:proposal, :contact, :angle) && throw(_neighbor_scope_error(env))
    x, y = _unwrap(args[1]), _unwrap(args[2])
    st = _refst(env)
    cols = CorePotts.contact_columns(rel)
    col(k) = _contact_column(st, cols, k)
    slot = _bound_slot(x, y, env, rel)
    if slot !== nothing
        k, a = slot
        # bounds: k and a index the slot the fold reads (k === nothing: the medium,
        # a ≤ length(contact_medium))
        k === nothing && return :($(env.T)(@inbounds $(col(:medium))[$a]))
        return :($(env.T)(@inbounds $(col(:measure))[$k, $a]))
    end
    table = rel === :contact ? :($st.cell) :
        :(
            (;
                contact_nbr = $(col(:nbr)), contact_measure = $(col(:measure)),
                contact_medium = $(col(:medium)),
            )
        )
    return :(
        PottsDynamics._contact(
            $(env.T), $table, PottsDynamics._as_slot($(lower(x, env))),
            PottsDynamics._as_slot($(lower(y, env)))
        )
    )
end
# the slot `(k, a)` of the pair (x, y) in the row an enclosing fold over `rel` reads
# (`k === nothing`: the medium), or `nothing`
function _bound_slot(x, y, env, rel)
    haskey(env.bind, :__neighbor) || return nothing
    n, anchor, k, a, r = env.bind[:__neighbor]
    r === rel || return nothing
    (isequal(x, anchor) && isequal(y, n)) || (isequal(y, anchor) && isequal(x, n)) ||
        return nothing
    return k, a
end

# a contact read over a named neighborhood, or a contact point
function _lower_contact_read(q::ContactRead, args, env)
    rel = _relation_of(q)
    q.what === :measure && return _lower_cell_contact(args, env, rel)
    q.what === :point || throw(
        PottsCompileError(
            "`common_surface_area(a, b; per_length = true)` is read in a model's \
                statements only; name it in `@observed` and read that"
        )
    )
    env.mode in (:proposal, :contact, :angle) && throw(_neighbor_scope_error(env))
    x, y = _unwrap(args[1]), _unwrap(args[2])
    d = _literal_axis("contact_point", args[3])
    st = _refst(env)
    cols = CorePotts.contact_columns(rel)
    col(k) = _contact_column(st, cols, k)
    slot = _bound_slot(x, y, env, rel)
    if slot !== nothing
        k, a = slot
        j = something(k, :(size($(col(:nbr)), 1) + 1))
        return :(
            CorePotts.contact_position(
                $(env.T), $(col(:point)), $st.cell, ctx.lattice, $a, $j
            )[$d]
        )
    end
    return :(
        PottsDynamics._contact_point(
            $(env.T),
            (; contact_nbr = $(col(:nbr)), contact_point = $(col(:point))), $st.cell,
            ctx.lattice, PottsDynamics._as_slot($(lower(x, env))),
            PottsDynamics._as_slot($(lower(y, env)))
        )[$d]
    )
end

"""
The contact measure of slots `a` and `b` in the contact table of `cell`, in `T`: a slot
outside the capacity reads as the medium (0), `common_surface_area(0, b)` is
`common_surface_area(b, 0)`, and equal slots or two media give 0.
"""
@inline function _contact(::Type{T}, cell, a::Int32, b::Int32) where {T}
    a, b = _contact_pair(a, b, length(cell.contact_medium))
    (a == 0) | (a == b) && return zero(T)
    return T(CorePotts.contact_measure(cell, a, b))
end
# the slots `a` and `b` of a table of `m` cells, a medium second
@inline function _contact_pair(a::Int32, b::Int32, m)
    a = ifelse((0 < a) & (a <= m), a, Int32(0))
    b = ifelse((0 < b) & (b <= m), b, Int32(0))
    return ifelse(a == 0, (b, a), (a, b))
end
"""
The mean contact point of slots `a` and `b` (`contact_point(a, b)`), with the slots read as
`_contact` reads them; zeros without a contact.
"""
@inline function _contact_point(
        ::Type{T}, table, cell, lat::CorePotts.Lattice{N}, a::Int32, b::Int32
    ) where {T, N}
    a, b = _contact_pair(a, b, size(table.contact_nbr, 2))
    none = ntuple(_ -> zero(T), Val(N))
    (a == 0) | (a == b) && return none
    j = b == 0 ? size(table.contact_nbr, 1) + 1 : CorePotts.contact_slot(table, a, b)
    j == 0 && return none
    return CorePotts.contact_position(T, table.contact_point, cell, lat, a, j)
end

# ---------------------------------------------------------------------------------------
# Observed

"""
A copy of state `u` with the contact tables `tables` (`_contact_tables`) rebuilt from its σ
on the host, for `@observed` reads of `neighbors`, `common_surface_area` and
`contact_point` (`u` is left unchanged).
"""
function _fresh_contacts(::Type{T}, u, ctx, tables) where {T}
    N = ndims(u.ownership)
    cols = map(tables) do t
        _contact_columns(t, T, getfield(ctx, t.relation), length(u.cell.kind), N)
    end
    cell = merge(u.cell, cols...)
    # without the status word: an overflow throws below and leaves the saved state as it was
    model = NamedTuple{filter(!=(CorePotts.MODEL_STATUS), keys(u.model))}(u.model)
    st = CorePotts.CPMState(u.ownership, cell, u.site, model, u.history)
    key = CorePotts.RNGKey(0)
    for t in tables
        ph = CorePotts.ContactPhase(t.relation; table = t.relation)
        ph(st, nothing, ctx, key, 0, CorePotts.CPU())
        any(>(0), getfield(cell, CorePotts.contact_columns(t.relation).overflow)) && throw(
            ArgumentError(
                "an @observed `neighbors(…)` read: a cell touches more than \
                    `max_neighbors = $(t.slots)` cells; give a larger `max_neighbors`"
            )
        )
    end
    return st
end
