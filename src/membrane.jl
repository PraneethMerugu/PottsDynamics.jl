# `@membrane m[1:N] = pdesys (s => expr, …)` (#217): a 1D periodic PDESystem on `(t, φ)`
# per cell of a 2D lattice, `φ` the angle at the cell's centroid. The unknown is a cell
# column of size `(N, capacity)` (role `:membrane`). The system is stepped as one 2D grid,
# `φ` on the first axis and the cell slot on the second, with flux along the first only, so
# it runs through the field compiler and `CorePotts.FieldPhase` as a field does.
#
# The grid has unit spacing along `φ`. A length on the membrane is an arc length, so
# `laplacian(m)` is `∂²m/∂s²` with `s = R φ`: `g · ∂²m/∂x²` on the grid,
# `g = 1 / (R Δφ)²`, and `R` the radius of the disc of the cell's area. `g` is an input of
# the grid's system, filled once per step (`CorePotts.MembraneFill`).
#
# No term differentiates along the slots, but the stability bound of a face coefficient sums
# `1 / h²` over both axes. The wide slot spacing leaves the angle's part alone, which halves
# the explicit substeps.
const _MEMBRANE_SLOT = 1024.0

_membranes(sys::PottsSystem) = _p(sys, :membranes)
_membrane_exprs(sys::PottsSystem) = Any[ex for m in _membranes(sys) for (_, ex, _) in m.inputs]
_membrane_label(m::MembraneSpec) =
    "@membrane $(join(("$n[1:$(m.bins)]" for n in m.names), ", "))"

# the state arrays of a membrane beside the unknowns: scratch, which no daughter copies
_membrane_next(n::Symbol) = Symbol("#cr_", n, "_next")
_membrane_metric(m::MembraneSpec) = Symbol("#cr_", first(m.names), "_metric")
_membrane_input(m::MembraneSpec, k::Symbol) = Symbol("#cr_", first(m.names), "_in_", k)

# ---------------------------------------------------------------------------------------
# The declaration

const _MEMBRANE_X = _unwrap(FIELD_NAMES.x)
const _MEMBRANE_Y = _unwrap(FIELD_NAMES.y)
const _MEMBRANE_G = :membrane__metric

function _membrane_length(name, r)
    n = r isa AbstractUnitRange && first(r) == 1 ? length(r) : 0
    n >= 3 || throw(
        ArgumentError(
            "@membrane $name: the bins are a range `1:N` with N ≥ 3, `$name[1:16]`; got \
                `$r`"
        )
    )
    return n
end

"""
    _membrane_content(name, lattice, kinds, bases, params, vars, decls, f, inputs, values)

What a line `@membrane decls = f (inputs)` adds to model `name`: `(; variables, parameters,
spec)`. `decls` are pairs `name => 1:N`. An `ArgumentError` names what does not fit.
"""
function _membrane_content(
        name::Symbol, lattice, kinds, bases, params, vars, decls, f, inputs, values
    )
    what = "@membrane"
    lattice === nothing && !isempty(bases) && (lattice = _p(first(bases), :lattice))
    lattice === nothing && throw(
        ArgumentError(
            "@membrane: model `$name` has no lattice yet; write `@membrane` after `@lattice`"
        )
    )
    isempty(kinds) && !isempty(bases) && (kinds = _p(first(bases), :kinds))
    length(lattice.dims) == 2 || throw(
        ArgumentError(
            "@membrane: a membrane is the outline of a 2D cell, and the lattice of model \
                `$name` has $(length(lattice.dims)) axes; 3D membranes are not supported. \
                Hold the quantity in a site variable, or in cell variables"
        )
    )
    lattice.geometry isa CorePotts.Hexagonal && throw(
        ArgumentError(
            "@membrane: the lattice of model `$name` is hexagonal; a membrane needs a \
                square lattice"
        )
    )
    f isa ModelingToolkitBase.PDESystem || throw(
        ArgumentError("@membrane takes a `PDESystem` on `(t, φ)`; got a `$(typeof(f))`")
    )
    names = Symbol[first(d) for d in decls]
    lens = unique([_membrane_length(d...) for d in decls])
    length(lens) == 1 || throw(
        ArgumentError(
            "@membrane $(join(names, ", ")): the unknowns of one PDESystem have the same \
                bins; got $(join(lens, ", ", " and ")) bins"
        )
    )
    N = only(lens)
    pname = "the PDESystem `$(nameof(f))`"
    ivs = Any[_unwrap(v) for v in ModelingToolkitBase.get_ivs(f)]
    length(ivs) == 2 || throw(
        ArgumentError(
            "@membrane: $pname has the independent variables \
                $(join(("`$v`" for v in ivs), ", ")); a membrane's are the time and one \
                angle, `[t, φ]`"
        )
    )
    _check_membrane_domain(f, ivs, pname)
    unknowns = _check_membrane_unknowns(f, ivs, names, pname)
    f1, start = _membrane_conditions(f, ivs, unknowns, pname)
    # the ring's grid equations: refuse what has no meaning on a ring, by name
    h = something(lattice.spacing, (1.0, 1.0))
    gmax = N^2 / (4π * Float64(h[1]) * Float64(h[2]))
    tr = _membrane_terms(f, ivs, N, gmax, pname)
    eqs = Equation[
        Symbolics.wrap(tr(eq.lhs)) ~ Symbolics.wrap(tr(eq.rhs))
            for eq in ModelingToolkitBase.get_eqs(f)
    ]
    # the parameters, their keywords and the input bindings, as `@fields` takes them, on a
    # host whose one axis is the ring (without the components: an input of a membrane reads
    # none of their unknowns)
    ring = (; dims = (N,), spacing = (2π / N,))
    host = (;
        name, lattice = ring, kinds, parameters = params, variables = vars, components = (),
    )
    c = _pde_content(host, f1, nothing, what; inputs = collect(Any, inputs), values)
    variables = map(c.variables) do v
        i = info(v)
        u = unknowns[i.name]
        opts = (;
            bins = N,
            (haskey(start, i.name) ? (; initial = start[i.name]) : (;))...,
            (haskey(i.options, :bounds) ? (; i.options.bounds) : (;))...,
        )
        x = only(Symbolics.@variables $(i.name)(t))
        w = something(_unit_of(u), _unit_of(operation(u)), Some(nothing))
        return _with_unit(_tag(x, Entity(:membrane, i.name, i.default, opts)), w)
    end
    dvs = Any[tr(_unwrap(v)) for v in ModelingToolkitBase.get_dvs(f)]
    ins = Tuple{Symbol, Any, Type}[(k, ex, E) for (k, ex, E, _) in c.inputs]
    ps = ModelingToolkitBase.get_ps(f)
    spec = MembraneSpec(
        names, N, f, eqs, Any[dvs; tr.metric],
        ps isa SciMLBase.NullParameters ? Any[] : collect(Any, ps), ins
    )
    return (; variables = Any[variables...], c.parameters, spec)
end

_membrane_name(c, n::Symbol) = only(x for x in c.variables if info(x).name === n)

# the declared unit of input `k`, or `nothing`
function _membrane_input_unit(m::MembraneSpec, k::Symbol)
    for dv in ModelingToolkitBase.get_dvs(m.source)
        u = _unwrap(dv)
        Symbol(_input_key(u, operation(u))) === k || continue
        return something(_unit_of(u), _unit_of(operation(u)), Some(nothing))
    end
    return nothing
end

# the angle spans the circle, when the PDESystem gives it an interval
function _check_membrane_domain(f, ivs, pname)
    for e in ModelingToolkitBase.get_domain(f)
        isequal(_unwrap(e.variables), ivs[2]) || continue
        lo, hi = Float64(minimum(e.domain)), Float64(maximum(e.domain))
        iszero(lo) && isapprox(hi, 2π; rtol = 1.0e-6) || throw(
            ArgumentError(
                "@membrane: $pname spans `$(ivs[2]) ∈ [$lo, $hi]`; the angle of a membrane \
                    spans the circle: give `$(ivs[2]) ∈ Interval(0, 2π)`, or leave the \
                    interval out"
            )
        )
    end
    return nothing
end

# name → dependent variable of the unknowns, each with one rate equation
function _check_membrane_unknowns(f, ivs, names, pname)
    out = Dict{Symbol, Any}()
    for dv in ModelingToolkitBase.get_dvs(f)
        u = _unwrap(dv)
        (iscall(u) && length(arguments(u)) == 2 && all(isequal.(arguments(u), ivs))) ||
            throw(
            ArgumentError(
                "@membrane: the dependent variable `$u` of $pname is not applied to its \
                    independent variables ($(join(ivs, ", ")))"
            )
        )
        SymbolicUtils.symtype(u) <: AbstractArray && throw(
            ArgumentError(
                "@membrane: `$u` of $pname is an array; write one unknown per component"
            )
        )
        ModelingToolkitBase.isinput(u) || (out[nameof(operation(u))] = u)
    end
    Set(names) == Set(keys(out)) && allunique(names) || throw(
        ArgumentError(
            "@membrane: the names before `=` are the unknowns of $pname, \
                `@membrane $(join(("$n[1:N]" for n in sort!(collect(keys(out)))), ", ")) = \
                …`; got $(join(("`$n`" for n in names), ", "))"
        )
    )
    seen = Set{Symbol}()
    for eq in ModelingToolkitBase.get_eqs(f)
        l = _unwrap(eq.lhs)
        rate = iscall(l) && operation(l) isa Differential &&
            isequal(_unwrap(operation(l).x), ivs[1])
        x = rate ? _unwrap(only(arguments(l))) : nothing
        n = x !== nothing && iscall(x) ? nameof(operation(x)) : nothing
        haskey(out, n) && !(n in seen) || throw(
            ArgumentError(
                "@membrane: $pname has the equation `$eq`; a membrane takes one rate \
                    equation per unknown, `Differential($(ivs[1]))(m($(ivs[1]), \
                    $(ivs[2]))) ~ rhs`"
            )
        )
        push!(seen, n)
    end
    missed = sort!(collect(setdiff(keys(out), seen)))
    isempty(missed) || throw(
        ArgumentError(
            "@membrane: $pname has no equation for $(join(("`$n`" for n in missed), ", "))"
        )
    )
    return out
end

# The conditions of a membrane: initial values, and the periodic pair of the ring, which
# may be left out. Returns the PDESystem without the periodic pair and without the initial
# values that read the angle, which are given per bin (name → a function of the angle)
function _membrane_conditions(f, ivs, unknowns, pname)
    keep = Equation[]
    start = Dict{Symbol, Any}()
    M = ModelingToolkitBase
    isunknown(u) = iscall(u) && any(v -> isequal(operation(v), operation(u)), values(unknowns))
    at(u) = map(a -> (n = _unwrap_number(a); n isa Real ? Float64(n) : a), arguments(u))
    for b in M.get_bcs(f)
        l, r = _unwrap(b.lhs), _unwrap(b.rhs)
        if isunknown(l) && isequal(arguments(l)[2], ivs[2])
            if any(v -> isequal(v, ivs[2]), Symbolics.get_variables(r))
                start[nameof(operation(l))] = _angle_start(l, r, ivs[2], pname)
            else
                push!(keep, b)
            end
            continue
        end
        if isunknown(l) && isunknown(r) && isequal(operation(l), operation(r)) &&
                isequal(arguments(l)[1], ivs[1]) && isequal(arguments(r)[1], ivs[1])
            ends = (at(l)[2], at(r)[2])
            all(e -> e isa Float64, ends) &&
                isapprox(minimum(ends), 0; atol = 1.0e-6) &&
                isapprox(maximum(ends), 2π; rtol = 1.0e-6) && continue
        end
        throw(
            ArgumentError(
                "@membrane: $pname has the condition `$b`; a membrane is closed, so it \
                    takes initial values and the periodic condition `m(t, 0) ~ m(t, 2π)`, \
                    which may be left out"
            )
        )
    end
    ps = M.get_ps(f)
    g = M.PDESystem(
        M.get_eqs(f), keep, M.get_domain(f), M.get_ivs(f), M.get_dvs(f),
        ps isa SciMLBase.NullParameters ? Num[] : ps;
        name = nameof(f), initial_conditions = M.get_initial_conditions(f)
    )
    return g, start
end
function _angle_start(l, r, φ, pname)
    vs = filter(v -> !isequal(v, φ), Symbolics.get_variables(r))
    isempty(vs) || throw(
        ArgumentError(
            "@membrane: the initial value `$l ~ $r` of $pname reads the angle and \
                $(join(("`$v`" for v in vs), ", ")); an initial value of the angle reads \
                numbers only (give the bins in the operating point)"
        )
    )
    return (; angle = φ, value = r)
end
# the initial value of bin `k` of `N`, at the middle of the bin
function _membrane_starts(i::Entity)
    s = get(i.options, :initial, nothing)
    s === nothing && return nothing
    N = i.options.bins
    return Float64[
        Float64(
            _unwrap_number(
                Symbolics.substitute(
                    s.value, Dict(s.angle => (k - 0.5) * 2π / N); fold = Val(true)
                )
            )
        ) for k in 1:N
    ]
end

# A term of the PDESystem on `(t, φ)` as a term of the grid's system on `(t, x, y)`
struct _MembraneTerms
    ivs::Vector{Any}
    ops::Dict{Any, Any}
    metric::Any
    bins::Int
    pname::String
end
function _membrane_terms(f, ivs, N, gmax, pname)
    ops = Dict{Any, Any}()
    for dv in ModelingToolkitBase.get_dvs(f)
        op = operation(_unwrap(dv))
        n = nameof(op)
        v = _unwrap(only(Symbolics.@variables $n(..)))
        T = SymbolicUtils.symtype(_unwrap(dv))
        T <: Bool && (v = _unwrap(only(Symbolics.@variables $n(..)::Bool)))
        T <: Integer && !(T <: Bool) &&
            (v = _unwrap(only(Symbolics.@variables $n(..)::Int32)))
        for key in (
                ModelingToolkitBase.VariableInput, ModelingToolkitBase.VariableBounds,
                LatticePDE.LatticeInputName,
            )
            m = _dv_meta(_unwrap(dv), op, key)
            m === nothing || (v = SymbolicUtils.setmetadata(v, key, m))
        end
        ops[op] = v
    end
    g = _unwrap(only(Symbolics.@variables $(_MEMBRANE_G)(..)))
    g = SymbolicUtils.setmetadata(g, ModelingToolkitBase.VariableInput, true)
    g = SymbolicUtils.setmetadata(g, ModelingToolkitBase.VariableBounds, (0.0, gmax))
    return _MembraneTerms(
        ivs, ops, _unwrap(g(ivs[1], _MEMBRANE_X, _MEMBRANE_Y)), N, pname
    )
end
function (r::_MembraneTerms)(x)
    u = _unwrap(x)
    u isa SymbolicUtils.BasicSymbolic || return u
    SymbolicUtils.isconst(u) && return u
    # the angle at the middle of a bin: the grid's coordinate is `k - 1/2` there
    isequal(u, r.ivs[2]) && return _unwrap(Symbolics.wrap(_MEMBRANE_X) * (2π / r.bins))
    iscall(u) || return u
    op, args = operation(u), arguments(u)
    if haskey(r.ops, op)
        all(isequal.(args, r.ivs)) || throw(
            ArgumentError(
                "@membrane: $(r.pname) reads `$u`; an equation reads an unknown or an \
                    input at `($(join(r.ivs, ", ")))`"
            )
        )
        v = _unwrap(r.ops[op](args[1], _MEMBRANE_X, _MEMBRANE_Y))
        for key in (ModelingToolkitBase.VariableInput, ModelingToolkitBase.VariableBounds)
            m = SymbolicUtils.getmetadata(r.ops[op], key, nothing)
            m === nothing || (v = SymbolicUtils.setmetadata(v, key, m))
        end
        return v
    end
    Dx = Differential(Symbolics.wrap(_MEMBRANE_X))
    g = Symbolics.wrap(r.metric)
    if op isa Differential
        isequal(_unwrap(op.x), r.ivs[1]) && return _unwrap(op(Symbolics.wrap(r(args[1]))))
        throw(
            ArgumentError(
                "@membrane: $(r.pname) has the derivative `$u` along the angle; write \
                    diffusion along the membrane as `laplacian(m($(join(r.ivs, ", "))))` \
                    or `DivKGrad(:harmonic)(K, m($(join(r.ivs, ", "))))`, whose lengths \
                    are arc lengths. Other derivatives are not supported"
            )
        )
    elseif op === laplacian
        return _unwrap(Dx(g * Dx(Symbolics.wrap(r(args[1])))))
    elseif op isa LatticePDE.DivKGrad
        op.mean === :harmonic || throw(
            ArgumentError(
                "@membrane: $(r.pname) has `$u`; a membrane takes the harmonic face \
                    mean, `DivKGrad(:harmonic)(K, m)`"
            )
        )
        # a raw flux takes the harmonic face mean; `g` is uniform along a ring, so the mean
        # of `g K` is `g` times that of `K`
        K = Symbolics.wrap(r(args[1]))
        return _unwrap(Dx(g * K * Dx(Symbolics.wrap(r(args[2])))))
    elseif op isa Union{LatticePDE.Advect, ModelingToolkitBase.Shift} ||
            op === LatticePDE.masked || op === value_at
        throw(
            ArgumentError(
                "@membrane: $(r.pname) has the term `$u`, which a membrane does not take: \
                    its terms are `laplacian`, `DivKGrad(:harmonic)` and expressions of \
                    the unknowns, inputs, parameters, the time and the angle"
            )
        )
    end
    return _unwrap(op(map(r, args)...))
end


"""The 2D `PDESystem` of membrane `m` on the grid of `m.bins` by `capacity` points."""
function _membrane_system(m::MembraneSpec, capacity::Int)
    ivs = Any[
        _unwrap(first(ModelingToolkitBase.get_ivs(m.source))), _MEMBRANE_X, _MEMBRANE_Y,
    ]
    tt = Symbolics.wrap(ivs[1])
    y = Symbolics.wrap(_MEMBRANE_Y)
    dims = (m.bins, capacity)
    bcs = Equation[]
    for dv in m.dvs
        op = operation(_unwrap(dv))
        nameof(op) in m.names || continue
        push!(
            bcs,
            Symbolics.wrap(op(tt, 0.0, y)) ~ Symbolics.wrap(op(tt, Float64(m.bins), y))
        )
    end
    dom = LatticePDE.lattice_domain(
        tt, (Symbolics.wrap(_MEMBRANE_X), y), dims; spacing = (1.0, _MEMBRANE_SLOT)
    )
    return ModelingToolkitBase.PDESystem(
        m.eqs, bcs, dom, Symbolics.wrap.(ivs), Symbolics.wrap.(m.dvs),
        isempty(m.ps) ? Num[] : Symbolics.wrap.(_unwrap.(m.ps));
        name = nameof(m.source)
    )
end

# ---------------------------------------------------------------------------------------
# Checks at `mtkcompile`

function _check_membranes(sys::PottsSystem, rn)
    for m in _membranes(sys)
        what = _membrane_label(m)
        for (k, ex, _) in m.inputs
            _check_names(ex, _SITE_BUILTINS, "the input `$k` of $what"; between_copies = true)
            any(op -> _has_op(ex, op), (history_lag, history_window)) && throw(
                PottsCompileError(
                    "$what: the input `$k` reads a history ring (`lag`, `window_mean`); \
                        store the value in a variable updated `@after_mcs`, and read that"
                )
            )
            _check_geometry(ex, _p(sys, :lattice))
            lower(ex, _site_env(Float64, :i, rn; mcs = :mcs, key = :key))
        end
    end
    return nothing
end

# where a bin may be read: `m[k]` between sweeps in cell scope, `m[site]` in drives
function _check_membrane_reads(x, what; drive::Bool = false)
    _has_op(x, membrane_read) && throw(
        PottsCompileError(
            "`m[k]`, a bin of a membrane quantity, is not available in $what: it is read \
                between sweeps, in cell updates and equations, lifecycle rules and \
                @observed" * (drive ? "; a drive reads `m[target]`" : "")
        )
    )
    drive || _check_membrane_sites(x, what)
    return nothing
end
function _check_membrane_sites(x, what)
    _has_op(x, membrane_at) && throw(
        PottsCompileError(
            "a membrane quantity read at a site, `m[target]`, is not available in $what: \
                it is read only in drives"
        )
    )
    return nothing
end

# ---------------------------------------------------------------------------------------
# Lowering of the reads

"""Bin `k` of membrane column `col` of cell `c`; 0 for the medium."""
@inline function _membrane_bin(::Type{T}, col, c, k) where {T}
    (c <= 0 || c > size(col, 2)) && return zero(T)
    # bounds: c ≤ capacity (tested), k ≤ the bins (`_membrane_index`)
    return T(@inbounds col[k, c])
end

function _lower_membrane(op, args, env)
    i = info(args[1])
    if op === membrane_read
        haskey(env.bind, :__cell) || throw(
            PottsCompileError(
                "`$(i.name)[k]` is a bin of a cell's membrane: it needs a cell. Use it in \
                    cell updates and equations, division conditions or observed \
                    quantities; a drive reads `$(i.name)[target]`"
            )
        )
        k = Int(SymbolicUtils.unwrap_const(_unwrap(args[2])))
        return :(
            PottsDynamics._membrane_bin(
                $(env.T), st.cell.$(i.name), $(env.bind[:__cell]), $k
            )
        )
    end
    env.mode === :proposal || throw(
        PottsCompileError(
            "`$(i.name)[site]`, a membrane quantity at a site, is available in drives, not \
                in $(_MODE_NAMES[env.mode]); read a bin `$(i.name)[k]` there"
        )
    )
    return :(
        CorePotts.membrane_value(
            $(env.T), st.cell.$(i.name), st, ctx, $(lower(args[3], env)),
            $(lower(args[2], env)), Val($(i.options.bins))
        )
    )
end

# ---------------------------------------------------------------------------------------
# State

"""
The initial bins of membrane variable `i` for `ncell` cells: `v` is a number, a vector of
one value per bin (every cell), or a bins × cells matrix.
"""
function _membrane_column(i::Entity, v, ncell, ::Type{T}) where {T}
    N = i.options.bins
    v isa Number && return fill(T(v), N, ncell)
    v isa AbstractVector && length(v) == N && return repeat(T.(v), 1, ncell)
    v isa AbstractMatrix && size(v) == (N, ncell) && return Matrix{T}(v)
    got = v isa AbstractArray ? "an array of size $(size(v))" : repr(v)
    throw(
        ArgumentError(
            "the membrane quantity `$(i.name)` takes a number, a vector of its $N bins, or \
                a $N × $ncell matrix (bins × cells); got $got"
        )
    )
end

# The scratch columns of a model's membranes on state `st`, which holds the unknowns
function _membrane_layout(st::CorePotts.CPMState, c::CompiledPottsSystem, T)
    ms = _membranes(getfield(c, :sys))
    isempty(ms) && return st
    cap = length(st.cell.kind)
    cell, site = Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    model = st.model
    for m in ms
        foreach(n -> push!(cell, _membrane_next(n) => zeros(T, m.bins, cap)), m.names)
        push!(cell, _membrane_metric(m) => zeros(T, m.bins, cap))
        isempty(m.inputs) && continue
        for (k, _, _) in m.inputs
            push!(cell, _membrane_input(m, k) => zeros(T, m.bins, cap))
        end
        sc = CorePotts.membrane_scratch(T, m.bins, cap, size(st.ownership))
        append!(cell, pairs(sc.cell))
        append!(site, pairs(sc.site))
        haskey(model, CorePotts.REDUCE_STATUS) || (model = merge(model, sc.model))
    end
    return CorePotts.CPMState(
        st.ownership, merge(st.cell, NamedTuple(cell)), merge(st.site, NamedTuple(site)),
        model, st.history
    )
end

# A state for a problem whose membrane grid has `cap` cell slots
function _check_membrane_capacity(c::CompiledPottsSystem, cap::Int, new::Int)
    (isempty(_membranes(getfield(c, :sys))) || cap == new) && return nothing
    throw(
        ArgumentError(
            "the new state has $new cell slots and the problem $cap: the grid of a \
                `@membrane` has the problem's slots, so build a new problem, \
                `PottsProblem(sys, op, tspan; capacity = $(max(cap, new)))`"
        )
    )
end

# the statements that give a new cell `d` its bins, for `_cell_default_inits`
function _membrane_init(i::Entity, T, env)
    N = i.options.bins
    s = _membrane_starts(i)
    val = if s !== nothing
        :($(Expr(:tuple, T.(s)...))[b])
    elseif i.default isa Real && !_is_symbolic(i.default)
        T(i.default)
    else
        :($T($(lower(i.default, env))))
    end
    return quote
        for b in 1:$N
            # d ∈ 1:capacity (a free slot), b ∈ 1:N
            @inbounds st.cell.$(i.name)[b, d] = $val
        end
    end
end

# ---------------------------------------------------------------------------------------
# Solvers and phases

const _MEMBRANE_SOLVERS = Union{ExplicitEuler, BackwardEuler}
_membrane_names(sys::PottsSystem) = Symbol[n for m in _membranes(sys) for n in m.names]

function _check_membrane_solver(sys::PottsSystem, n::Symbol, s)
    (s isa _MEMBRANE_SOLVERS && !LatticeFields.Problems.starts_steady(s)) || throw(
        ArgumentError(
            "`solvers`: the membrane quantity `$n` takes `ExplicitEuler(…)` or \
                `BackwardEuler(…)`, from its initial value; got $(repr(s))"
        )
    )
    return s
end
function _check_membrane_solvers(sys::PottsSystem, resolved)
    for m in _membranes(sys)
        allequal(_canonical(resolved[n]) for n in m.names) || throw(
            ArgumentError(
                "`solvers`: $(join(("`$n`" for n in m.names), ", ")) are unknowns of one \
                    `@membrane` system and take the same solver"
            )
        )
    end
    return nothing
end

# the texts of the substep rule: a field group's, with the route of a membrane
struct _MembraneTexts <: LatticeFields.Problems.AbstractPolicyTexts
    fields::_PottsTexts
end
function _membrane_text(t::_MembraneTexts, s::AbstractString)
    n = first(t.fields.names)
    return replace(
        s, r"`PottsProblem` `field_solver = (.*?)`" =>
            SubstitutionString("`PottsProblem` `solvers = [:$n => \\1]`"),
        r"`field_solver = (.*?)`" => SubstitutionString("`solvers = [:$n => \\1]`"),
        "of the field" => "of the membrane quantity", "step the field" => "step it"
    )
end
for f in (:unbounded_text, :uncovered_text)
    @eval LatticeFields.Problems.$f(t::_MembraneTexts, c) =
        _membrane_text(t, LatticeFields.Problems.$f(t.fields, c))
end
LatticeFields.Problems.refuse_parameters(t::_MembraneTexts, c) =
    LatticeFields.Problems.refuse_parameters(t.fields, c)

# the group of membrane `j` on a grid of `cap` cell slots (cached on `c`)
function _membrane_spec(c::CompiledPottsSystem, j::Int, T, cap::Int)
    return _field_cached(c, (:membrane, j, T, cap)) do
        m = _membranes(getfield(c, :sys))[j]
        LatticePDE.lower_group(
            _membrane_system(m, cap),
            LatticePDE.LatticeDiscretization(
                LatticePDE.Grid((m.bins, cap)); T,
                clock = Float64(_p(getfield(c, :sys), :sweep).mcs_duration)
            );
            values = false,
            filled = Any[[string(k) for (k, _, _) in m.inputs]; string(_MEMBRANE_G)]
        )
    end
end

# The grid of a nominal model, whose program the fingerprint holds: the code of a membrane
# does not depend on the number of cell slots
const _MEMBRANE_NOMINAL = 4

"""
The phases of the model's membranes, after the fields: for each, the fill of its metric and
inputs, then the step of its grid of `cap` cell slots.
"""
function _membrane_phases(c::CompiledPottsSystem, T, spec::SolverSpec, cap::Int)
    sys = getfield(c, :sys)
    out = Any[]
    rn = getfield(c, :gather_names)
    dt = _field_dt(sys)
    period = Float64(_p(sys, :sweep).mcs_duration)
    log = _GENERATED[]
    for (j, m) in enumerate(_membranes(sys))
        env = _site_env(T, :i, rn; mcs = :mcs, key = :key)
        fills = Tuple(
            _membrane_input(m, k) =>
                _rgf(:((st, p, ctx, key, mcs, i) -> $T($(_lower_site(ex, env)))))
                for (k, ex, _) in m.inputs
        )
        push!(
            out, CorePotts.MembraneFill{m.bins}(Tuple(m.names), _membrane_metric(m), fills)
        )
        solver = spec.resolved[first(m.names)]
        build(n) = _membrane_group(c, j, m, T, solver, spec.fuse, n)
        g = build(cap)
        log === nothing || push!(
            log, Expr(
                :membrane_program, (cap == _MEMBRANE_NOMINAL ? g : build(_MEMBRANE_NOMINAL)).text,
                string(g.arrays), string(g.params), _canonical_value(_least(g.rule)),
                string(_bounded(g.rule))
            )
        )
        push!(
            out, CorePotts.FieldPhase{Symbol(:__membrane, j)}(
                g.group, solver, g.arrays; g.params, substeps = g.rule, dt, period,
                g.options, T
            )
        )
    end
    return out
end

function _membrane_group(c, j, m::MembraneSpec, T, solver, fuse, cap::Int)
    gspec = _membrane_spec(c, j, T, cap)
    P, C = LatticeFields.Problems, LatticeFields.Compile
    options = _field_options(c, T, solver, gspec.rate; fuse)
    fused = C.fuse_update(gspec.rate, P.update_rule(solver))
    group = P.FieldGroup(gspec; alg = solver, program = C.semantic(fused))
    text = C.fingerprint_text(
        solver isa P.AbstractImplicitFieldAlgorithm ?
            C.fuse_residual(gspec.rate, P.residual_rule(solver); widen16 = true) : fused; T
    )
    part(n) = CorePotts.Part((:cell, n))
    arrays = Tuple(
        begin
            k = Symbol(f.key)
            if k in m.names
                (part(k), part(_membrane_next(k)))
            elseif k === _MEMBRANE_G
                (part(_membrane_metric(m)), nothing)
            elseif any(e -> first(e) === k, m.inputs)
                (part(_membrane_input(m, k)), nothing)
            else
                (CorePotts.BindingScratch(), nothing)
            end
        end for f in group.program.fields
    )
    params = Symbol[Symbol(s.name) for s in gspec.params]
    rule = P.GroupSubsteps(
        gspec, solver, _field_dt(getfield(c, :sys)); key = text,
        texts = _MembraneTexts(
            _PottsTexts(m.names, (; filled = m.inputs, infinite = Symbol[]))
        ), coupling = nothing
    )
    return (; group, arrays, params, rule, options, text)
end
