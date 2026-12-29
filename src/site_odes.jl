# Site ODEs: `D(N) ~ rhs` in `@equations` for a site variable `N(site)`, integrated over the
# MCS for all sites of a cell together, in one `CorePotts.CellSitePhase` per solver.
#
# Live cell sums. A stored cell variable is held over the phase, as in every ODE solver. An
# algebraic cell variable (`N_a ~ N_m - integral(N)`) has no stored value: a site ODE reads
# it as `N_a[owner]`, and gets its definition at the site's cell, with every reduction of a
# site-ODE unknown (`integral`, `maximum`, `minimum`) taken again from the stage values at
# every solver stage. `_compile_odes` writes that read as `at_owner(definition)`, with the
# live reductions as `live_integral(x)`, … in it, so the rest of the compiler finds no
# stored reduction for them.
#
# Only sites with an owner are integrated: a site of the medium keeps its value.
#
# The generated function runs in each lane of a cell (`CorePotts.CellWork`). It holds no
# closure (a `RuntimeGeneratedFunction` boxes the captured variables): a term of a sum is
# stored in the scratch of the phase and summed with `AtPosition`. The names in it are `y_i`
# (unknown i at a site), `z_q` (live definition q of the cell), `S_k` (live reduction k).

"""`at_owner(x)`: the cell expression `x` at the cell of the site (`_live_definition`)."""
at_owner(x) = throw(ArgumentError("`at_owner` is symbolic-only"))
Symbolics.@register_symbolic at_owner(x)
"""`live_integral(x)`: `integral(x)` of the stage values of a site ODE."""
live_integral(x) = throw(ArgumentError("`live_integral` is symbolic-only"))
Symbolics.@register_symbolic live_integral(x)
"""`live_maximum(x)`: `maximum(x)` of the stage values of a site ODE."""
live_maximum(x) = throw(ArgumentError("`live_maximum` is symbolic-only"))
Symbolics.@register_symbolic live_maximum(x)
"""`live_minimum(x)`: `minimum(x)` of the stage values of a site ODE."""
live_minimum(x) = throw(ArgumentError("`live_minimum` is symbolic-only"))
Symbolics.@register_symbolic live_minimum(x)

_live_reduction(op) = op === cell_maximum ? live_maximum :
    op === cell_minimum ? live_minimum : live_integral
_is_live(op) = op === live_integral || op === live_maximum || op === live_minimum

# an expression in a message: a live definition in parentheses, and the cell sums with the
# user's names (every refusal and warning of the site ODEs and of the live field sums)
_live_text(s) = replace(
    s, "PottsDynamics.at_owner" => "", "at_owner(" => "(",
    # (a number may stand before it: `0.1PottsDynamics.cell_integral(N)`)
    r"(?:PottsDynamics\.)?(?<![\p{L}_])(?:live|cell)_(integral|maximum|minimum)\b" => s"\1"
)

# ---------------------------------------------------------------------------------------
# The front end (`_compile_odes`)

# the name of the site variable of `D(N) ~ …`, or `nothing`
function _site_ode_name(eq)
    l = _unwrap(eq.lhs)
    _is_derivative(l) || return nothing
    i = info(arguments(l)[1])
    return i !== nothing && i.role === :site ? i.name : nothing
end

# `y[owner]`, the read of a cell variable at the site's cell: the variable, or `nothing`
function _owner_read(y)
    (iscall(y) && operation(y) === value_at && length(arguments(y)) == 2) || return nothing
    v, at = arguments(y)
    i = info(_unwrap(v))
    return i !== nothing && i.role === :cell && isequal(at, _unwrap(B.owner)) ?
        _unwrap(v) : nothing
end

# whether `x` reads the current value of one of the variables `names` (not a lag's)
_reads_any(x, names) = any(r -> r[1] in names, _reads(x))

# `x` reads the unknowns `names` at its own site only. The value at another site may be a
# solved one or not, as the cells run in any order.
function _check_own_site(x, names, what)
    _walk_all(first(_strip_populations(x))) do y
        (iscall(y) && operation(y) === value_at && length(arguments(y)) == 2) || return
        i = info(_unwrap(arguments(y)[1]))
        (i !== nothing && i.role === :site && i.name in names) || return
        isequal(arguments(y)[2], _unwrap(B.site)) && return
        throw(
            PottsCompileError(
                "$what reads `$(i.name)` at another site (`$y`); a site ODE reads its \
                    unknowns at its own site, and over its cell through an algebraic cell \
                    variable. Hold a copy in another site variable (`@after_mcs \
                    $(i.name)_old ~ $(i.name)`) and read that at the other site"
            )
        )
    end
    return nothing
end

# What a site ODE `D(N) ~ rhs` may not read, by name (`names`: the unknowns of the site
# equations `eqs`)
function _check_site_ode(eq, names, eqs)
    n = _site_ode_name(eq)
    what = "the site equation of `$n`"
    count(e -> _site_ode_name(e) === n, eqs) == 1 || throw(
        PottsCompileError(
            "`D($n)` is given by several equations; one equation per variable (add the \
                terms)"
        )
    )
    ws = _brownians_in(eq.rhs)
    isempty(ws) || throw(
        PottsCompileError(
            "$what reads the brownian `$(info(first(ws)).name)`; noise is available in \
                cell and model equations only"
        )
    )
    x = first(_strip_populations(eq.rhs))
    for y in _calls(op -> _is_cell_reduction(op) || op === cluster_integral_sum, x)
        text = _reduction_text(y)
        throw(
            PottsCompileError(
                "$what reads `$text`, a value of a cell; define an algebraic cell variable \
                    (`@variables S(cell)`, `S ~ $text` in @equations) and read `S[owner]`, \
                    which follows the unknowns at every solver stage"
            )
        )
    end
    for v in _bare_vars(x)
        info(v).role === :cell || continue
        m = info(v).name
        throw(
            PottsCompileError(
                "$what reads the cell variable `$m` bare; read it at the site's cell, \
                    `$m[owner]`"
            )
        )
    end
    _check_own_site(eq.rhs, names, what)
    return nothing
end

# `sys` with the reads `y[owner]` of the algebraic cell variables `alg` left out of the site
# and field equations (`_check_algebraic` refuses every other indexed read)
function _blank_live_reads(sys::PottsSystem, alg)
    takes(eq) = _site_ode_name(eq) !== nothing || _is_field_equation(eq)
    any(takes, _p(sys, :equations)) || return sys
    sources = copy(_p(sys, :sources))
    live(y) = (v = _owner_read(y); v !== nothing && haskey(alg, v))
    equations = map(_p(sys, :equations)) do eq
        takes(eq) || return eq
        reads = Any[]
        _walk_all(y -> (live(y) && push!(reads, y); nothing), eq.rhs)
        isempty(reads) && return eq
        new = eq.lhs ~ Symbolics.wrap(_blank(eq.rhs, reads))
        haskey(sources, eq) && (sources[new] = sources[eq])
        return new
    end
    return _replace(sys; equations, sources)
end

# The definition `d` of the algebraic cell variable `name` as a site ODE reads it: each of
# its reductions of a site-ODE unknown (`names`) is live. (A fold over other cells is held.)
function _live_definition(name, d, names)
    sub = Dict{Any, Any}()
    function visit(y)
        y = _unwrap(y)
        (y isa SymbolicUtils.BasicSymbolic && iscall(y)) || return
        op = operation(y)
        op === population && return
        op === cluster_integral_sum && _reads_any(y, names) && throw(
            PottsCompileError(
                "a site ODE reads `$name[owner]`, and `$name` sums a site-ODE unknown over \
                    a cluster; only a sum over the site's own cell can follow the solver"
            )
        )
        if _is_cell_reduction(op) && _reads_any(y, names)
            x = arguments(y)[1]
            _check_own_site(x, names, "the definition of `$name`")
            sub[y] = _unwrap(_live_reduction(op)(Symbolics.wrap(x)))
            return
        end
        return foreach(visit, arguments(y))
    end
    visit(d)
    x = isempty(sub) ? _unwrap(d) : _unwrap(
            Symbolics.substitute(
                d, sub; fold = Val(false), filterer = _outside_cell_populations
            )
        )
    return _unwrap(at_owner(Symbolics.wrap(x)))
end
_outside_cell_populations(ex) = !(iscall(ex) && operation(ex) === population) &&
    SymbolicUtils.default_substitute_filter(ex)

# `rate` of a site ODE with its reads `y[owner]` of algebraic variables as definitions.
# `defs` holds the definitions, with the algebraic variables expanded in them.
function _live_rate(rate, defs, names)
    sub = Dict{Any, Any}()
    _walk(rate) do y
        v = _owner_read(y)
        v !== nothing && haskey(defs, v) &&
            (sub[y] = _live_definition(info(v).name, defs[v], names))
    end
    isempty(sub) && return rate
    return _unwrap(Symbolics.substitute(rate, sub; fold = Val(false)))
end

# After hoisting: a fold left in the kernel sees other cells while they are integrated
function _check_site_folds(rate, names, n)
    for y in _calls(==(population), rate)
        _reads_any(y, names) && throw(
            PottsCompileError(
                "the site equation of `$n` reads a site-ODE unknown in a fold that cannot \
                    be computed before the phase (`$y`): the fold reads the site, its cell \
                    or the time"
            )
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Solvers

const _SiteSolver = Union{ExplicitEuler, RK4, Rosenbrock23}
const _SITE_SOLVERS = "`PottsDynamics.Rosenbrock23(; reltol, abstol, maxiters)`, \
    `PottsDynamics.RK4(; substeps)` or `ExplicitEuler(; substeps)`"

function _check_site_solver(n, s)
    s isa _SiteSolver && return nothing
    throw(
        ArgumentError(
            "`solvers`: the site ODE of `$n` takes $_SITE_SOLVERS, which advance all sites \
                of a cell together; got $(repr(s))"
        )
    )
end

# Every site ODE has a solver of its own choice (`named`: the keys of `solvers`)
function _check_site_solvers(c::CompiledPottsSystem, named, resolved)
    odes = getfield(c, :site_odes)
    isempty(odes) && return nothing
    names = [info(x).name for (x, _) in odes]
    left = [n for n in names if !(n in named)]
    isempty(left) || throw(
        ArgumentError(
            "the site ODE$(length(left) == 1 ? "" : "s") of \
                $(join(("`$n`" for n in left), ", ")) \
                $(length(left) == 1 ? "has" : "have") no solver, and there is no default \
                (`ode_solver` is for cell and model ODEs): give `solvers = \
                [$(join((":$n => PottsDynamics.Rosenbrock23()" for n in left), ", "))]`. \
                A site ODE takes $_SITE_SOLVERS"
        )
    )
    # unknowns that read each other advance together
    for (x, r) in odes, y in names
        n = info(x).name
        (y != n && _reads_any(r, (y,))) || continue
        a, b = _canonical(resolved[n]), _canonical(resolved[y])
        a == b || throw(
            ArgumentError(
                "`solvers`: the site ODE of `$n` reads `$y`, so they need one solver; got \
                    `$a` and `$b`"
            )
        )
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# The parts of the site ODEs `odes` of one phase, on locals

# `x` with the site unknowns replaced by `locals` (bare and as `N[site]`), but not in a lag
function _on_site_locals(x, locals)
    subs = Dict{Any, Any}(locals)
    for (v, l) in locals
        subs[_unwrap(value_at(Symbolics.wrap(v), B.site))] = l
    end
    lags = Dict{Any, Any}(
        y => _unwrap(_sym(Symbol(:lag_, k)))
            for (k, y) in enumerate(unique(_calls(_is_history_op, x)))
    )
    isempty(lags) && return _substitute_cell(x, subs)
    y = _substitute_cell(Symbolics.substitute(x, lags; fold = Val(false)), subs)
    back = Dict{Any, Any}(v => k for (k, v) in lags)
    return _unwrap(Symbolics.substitute(y, back; fold = Val(false)))
end

# a local of generated code as a symbol that lowers to `code`
function _site_local!(bind, name::Symbol, code::Symbol)
    bind[name] = code
    return _unwrap(_tag(_sym(name), Entity(:builtin, name, nothing, (;))))
end
_sorted_calls(pred::F, xs) where {F} =
    sort!(unique(Any[y for x in xs for y in _calls(pred, x)]); by = _symkey)

# `ys`, `zs`, `ss` are the names in the code. `rates` (on the unknowns `vs` and the live
# definitions `zv`), `defs` (on the reductions `sv`) and `terms` (the reduced site
# expressions, on `vs`; negated for a minimum) are symbolic. `site` and `cell` lower a site
# and a cell expression.
function _site_parts(odes, T, rn)
    ys, locals, bind = _ode_locals(odes)
    vs = Any[locals[_unwrap(x)] for (x, _) in odes]
    rates = Any[_unwrap(r) for (_, r) in odes]
    owners = _sorted_calls(==(at_owner), rates)
    zs = [Symbol(:z_, q) for q in eachindex(owners)]
    zv = Any[_site_local!(bind, Symbol(:__z, q), z) for (q, z) in enumerate(zs)]
    defs = Any[_unwrap(arguments(y)[1]) for y in owners]
    lives = _sorted_calls(_is_live, defs)
    ss = [Symbol(:S_, k) for k in eachindex(lives)]
    sv = Any[_site_local!(bind, Symbol(:__S, k), s) for (k, s) in enumerate(ss)]
    replace(x, from, to) = isempty(from) ? x : _unwrap(
            Symbolics.substitute(x, Dict{Any, Any}(zip(from, to)); fold = Val(false))
        )
    rates = Any[_on_site_locals(replace(r, owners, zv), locals) for r in rates]
    defs = Any[replace(d, lives, sv) for d in defs]
    ops = Any[operation(y) for y in lives]
    terms = Any[
        _on_site_locals(
            op === live_minimum ? _unwrap(-Symbolics.wrap(arguments(y)[1])) :
                _unwrap(arguments(y)[1]), locals
        ) for (op, y) in zip(ops, lives)
    ]
    site = _site_env(T, :i, rn; mcs = :mcs, key = :key)
    merge!(site.bind, bind, Dict{Symbol, Any}(:time => :tt))
    cell = _cell_env(T, :c, rn; mcs = :mcs, extra = (bind..., :time => :tt))
    return (;
        names = [info(x).name for (x, _) in odes], ys, vs, zs, zv, ss, sv, rates, defs,
        ops, terms, site, cell, owners, lives,
    )
end

# every expression of the site ODE `D(x) ~ r` lowered once (`_dry_lower`)
function _dry_lower_site_ode(x, r, T, rn)
    m = _site_parts([(x, r)], T, rn)
    foreach(e -> lower(e, m.site), m.rates)
    foreach(e -> lower(e, m.site), m.terms)
    foreach(e -> lower(e, m.cell), m.defs)
    return nothing
end

# ---------------------------------------------------------------------------------------
# Generated code

# Every scratch array has one value per position of the site list, and `st.site` one per
# site: `j` is a position of the list and `i` its site (`CorePotts.cell_positions`).
_at(name::Symbol) = :(@inbounds scratch.$name[j])
_put(name::Symbol, x) = :(@inbounds scratch.$name[j] = $x)
function _site_loop(body...)
    return quote
        for j in CorePotts.cell_positions(w)
            i = CorePotts.cell_site(w, j)
            $(body...)
        end
    end
end

# The code that several solvers share: the parts `m`, lowered once
struct _SiteCode
    m::NamedTuple
    T::Type
    rates::Vector{Any}
    defs::Vector{Any}
    terms::Vector{Any}
    scratch::Vector{Symbol}                       # the scratch arrays used so far
end
function _SiteCode(m, T)
    return _SiteCode(
        m, T, Any[lower(x, m.site) for x in m.rates], Any[lower(x, m.cell) for x in m.defs],
        Any[lower(x, m.site) for x in m.terms], Symbol[]
    )
end
# the scratch arrays `name_1`, `name_2`, … (`n` of them)
function _arrays!(s::_SiteCode, name::Symbol, n::Int = length(s.m.ys))
    xs = [Symbol(name, :_, i) for i in 1:n]
    union!(s.scratch, xs)
    return xs
end
_unknowns(s::_SiteCode, X) = Any[:($y = $(_at(x))) for (y, x) in zip(s.m.ys, X)]

# The live reductions and definitions at the stage values `X`: `S_k`, then `z_q`. `fine` is
# false when a reduction is not finite: an overflow, which a rate could hide
# (`max(N_a, 0)`).
function _live_values(s::_SiteCode, X)
    (; m, T) = s
    isempty(m.zs) && return Any[]
    isempty(m.ss) && return Any[:($z = $d) for (z, d) in zip(m.zs, s.defs)]
    own = [findfirst(v -> isequal(v, t), m.vs) for t in m.terms]
    stored = [k for k in eachindex(own) if own[k] === nothing]
    g = isempty(stored) ? Symbol[] : _arrays!(s, :g, length(m.ss))
    out = Any[]
    puts = [_put(g[k], :($T($(s.terms[k])))) for k in stored]
    isempty(stored) || push!(out, _site_loop(_unknowns(s, X)..., puts...))
    for (k, op) in enumerate(m.ops)
        x = :(CorePotts.AtPosition(scratch.$(own[k] === nothing ? g[k] : X[own[k]])))
        value = op === live_integral ? :(CorePotts.cell_sum($x, w, $T)) :
            :(CorePotts.cell_max($x, w, $T))
        push!(out, :($(m.ss[k]) = $(op === live_minimum ? :(-$value) : value)))
    end
    push!(out, :(fine &= $(foldl((a, b) -> :($a & $b), [:(isfinite($x)) for x in m.ss]))))
    append!(out, [:($z = $d) for (z, d) in zip(m.zs, s.defs)])
    return out
end

# One site phase of the ODEs `odes` of `solver`, the `k`-th
function _site_ode_phase(c::CompiledPottsSystem, T, dt, odes, solver, k::Int)
    m = _site_parts(odes, T, getfield(c, :gather_names))
    s = _SiteCode(m, T)
    u = _arrays!(s, :u)
    steps = _site_steps(solver, s, u, dt)
    store = [:(@inbounds st.site.$n[i] = $(_at(x))) for (x, n) in zip(u, m.names)]
    ex = :(
        (w, st, p, ctx, key, mcs, c) -> begin
            scratch = w.scratch
            fine = true
            $(_site_loop((_put(x, :($T(st.site.$n[i]))) for (x, n) in zip(u, m.names))...))
            $steps
            $(_site_loop(store...))
            return nothing
        end
    )
    scratch = NamedTuple{Tuple(s.scratch)}(ntuple(_ -> T, length(s.scratch)))
    return CorePotts.CellSitePhase(Symbol(:site_odes_, k), _rgf(ex); scratch)
end
# (every lane calls it: `failed` is a value of the cell)
_site_failure(failed) = :(
    $failed &&
        CorePotts.raise_status!(w, $(_status_word()), $(CorePotts.STATUS_ODE_STEPS))
)

# `substeps` steps of explicit Euler or RK4, the live values taken again at every stage. A
# lane notes a value that is not finite in `bad`; the cell reduces it once, at the end.
function _site_steps(solver::Union{ExplicitEuler, RK4}, s::_SiteCode, u, dt)
    (; m, T) = s
    n = length(u)
    substeps = something(solver.substeps, 1)
    r = [Symbol(:r_, i) for i in 1:n]
    rates = :(($(r...),) = ($((:($T($x)) for x in s.rates)...),))
    lower_bound = solver isa ExplicitEuler ? solver.lower_bound : nothing
    clip(v) = lower_bound === nothing ? v : :(max($v, $(T(lower_bound))))
    finish(i, new) = Any[:(v = $new), :(bad |= !isfinite(v)), _put(u[i], clip(:v))]
    # the unknowns at the start of the step, while `y_i` holds those of the stage
    y0(i) = _at(u[i])
    step = if solver isa RK4
        x, sum = _arrays!(s, :x), _arrays!(s, :k)
        function stage(X, j)
            after = j == 4 ? Iterators.flatten(
                    finish(i, :($(y0(i)) + h / 6 * ($(_at(sum[i])) + $(r[i])))) for i in 1:n
                ) :
                Iterators.flatten(
                    (
                        _put(sum[i], j == 1 ? r[i] : :($(_at(sum[i])) + 2 * $(r[i]))),
                        _put(x[i], :($(y0(i)) + $(j == 3 ? :h : :(h / 2)) * $(r[i]))),
                    ) for i in 1:n
                )
            return Any[
                j == 1 ? nothing : :(tt = t0 + $(j == 4 ? :h : :(h / 2)));
                _live_values(s, X); _site_loop(_unknowns(s, X)..., rates, after...)
            ]
        end
        Any[stage(u, 1); stage(x, 2); stage(x, 3); stage(x, 4)]
    else
        next = Iterators.flatten(finish(i, :($(m.ys[i]) + h * $(r[i]))) for i in 1:n)
        Any[_live_values(s, u); _site_loop(_unknowns(s, u)..., rates, next...)]
    end
    e = only(_arrays!(s, :e, 1))
    return quote
        h = $(T(dt / substeps))
        bad = false
        for s in 1:($substeps)
            t0 = $T(mcs) * $(T(dt)) + $T(s - 1) * h
            tt = t0
            $(step...)
        end
        $(_site_loop(_put(e, :(ifelse(bad, $(one(T)), $(zero(T)))))))
        failed = !fine | (CorePotts.cell_max(CorePotts.AtPosition(scratch.$e), w, $T) > 0)
        $(_site_failure(:failed))
    end
end

# ---------------------------------------------------------------------------------------
# `Rosenbrock23` for a cell: the method and the step control of `_rosenbrock_block`
# (rosenbrock.jl), with one step size, one error norm and one set of live values for all
# sites of the cell.
#
# The Jacobian of the cell is a block per site (the unknowns of one site, the live
# definitions held) plus a term of low rank through the live sums: with `S_k = Σ g_k(y)`,
#
#     W = D - γh Σ_k U_k V_k',    D = I - γh ∂f/∂y,  U_k = ∂f/∂z ∂z/∂S_k,  V_k = ∂g_k/∂y
#
# and, with `P = D⁻¹ U` and the small matrix `C = I - γh V'P` (Woodbury),
#
#     W⁻¹ r = q + γh P C⁻¹ (V'q),    q = D⁻¹ r.
#
# The method has order 2 without the second term too, but its steps are then limited by the
# stability of an explicit method on the pool: for `dN/dt = a (P - ΣN)` with `n` sites, by
# `a n h`. `V'q` and `V'P` are sums over the cell. A live maximum or minimum is held in `W`.
_cw(i, j) = Symbol(:cw_, i, :_, j)
_cd(i) = Symbol(:cd_, i)

# The error of `_no_derivative` for a site ODE, which cannot use `Adaptive`. `x` has no
# derivative in `vs` (`shown` in the message). A fold over neighbors is opaque to Symbolics,
# but what it reads of the site itself can often be written outside.
function _no_site_derivative(what, x, vs, shown)
    named = Pair{Any, String}[vs .=> shown; _unwrap(B.time) => "time"]
    folds = _calls(op -> op === gather || op === neighbor_fold, x)
    reads = _rate_reads(folds, first.(named))
    inside = [last(named[j]) for j in eachindex(named) if any(reads[:, j])]
    isempty(inside) || throw(
        ArgumentError(
            "`Rosenbrock23` needs the derivative of $what, and a fold over neighbors in \
                it reads $(join(("`$n`" for n in inside), ", ")), so it has none. Write a \
                factor that is the same for all neighbors outside the fold: \
                `N * sum(c[n] for n in …)` in place of `sum(c[n] * N for n in …)`, and \
                `S[owner] * sum(…)` alike. If that is not possible, use \
                `PottsDynamics.RK4(; substeps)`"
        )
    )
    text = _live_text(_key_string(x))
    for (v, n) in named
        text = replace(text, Regex("\\b\\Q$v\\E(?!\\w)") => n)
    end
    throw(
        ArgumentError(
            "`Rosenbrock23` needs the derivative of $what, and `$text` has none in the \
                unknowns or the time: use `PottsDynamics.RK4(; substeps)`, or register \
                the derivative of the function with `Symbolics.@register_derivative`"
        )
    )
end

function _site_steps(solver::Rosenbrock23, s::_SiteCode, u, dt)
    (; m, T) = s
    _check_tolerances(solver, T)
    n = length(u)
    γ, e₃₂ = T(1 / (2 + sqrt(2))), T(6 + sqrt(2))
    rtol, atol = T(solver.reltol), T(solver.abstol)
    iszero_(x) = SymbolicUtils._iszero(x)
    texts(xs) = [_live_text(string(x)) for x in xs]
    J, Jt = _rate_derivatives(
        m.names, m.rates, Any[m.vs; m.zv]; shown = [string.(m.names); texts(m.owners)]
    )
    Fy, Fz = J[:, 1:n], J[:, (n + 1):end]
    # (the text of a refusal: `_no_derivative`)
    def = "an algebraic cell variable that a site ODE reads"
    Zs, Zt = _rate_derivatives(
        fill(def, length(m.zs)), m.defs, m.sv; shown = texts(m.lives)
    )
    sums = [k for k in eachindex(m.ops) if m.ops[k] === live_integral]
    operand = "the operand of an `integral` that a site ODE follows"
    Gy = first(
        _rate_derivatives(
            fill(operand, length(sums)), m.terms[sums], m.vs; shown = string.(m.names)
        )
    )
    # the sums that couple the sites
    drives(k) = any(
        !iszero_(Fz[i, q]) && !iszero_(Zs[q, k]) for i in 1:n, q in eachindex(m.zs)
    )
    keep = [
        a for a in eachindex(sums) if drives(sums[a]) && any(!iszero_, Gy[a, :])
    ]
    L, V = sums[keep], Gy[keep, :]
    r = length(L)
    # ∂z_q/∂S_k, ∂z_q/∂t: values of the cell
    slope(q, a) = Symbol(:dz_, q, :_, a)
    drift(q) = Symbol(:dzt_, q)
    slopes = Any[
        :($(slope(q, a)) = $(_usable(T, lower(Zs[q, L[a]], m.cell))))
            for q in eachindex(m.zs), a in 1:r if !iszero_(Zs[q, L[a]])
    ]
    append!(
        slopes, [
            :($(drift(q)) = $(_usable(T, lower(Zt[q], m.cell))))
                for q in eachindex(m.zs) if !iszero_(Zt[q])
        ]
    )
    total(xs) = isempty(xs) ? nothing : foldl((a, b) -> :($a + $b), xs)
    site(x) = lower(x, m.site)
    # ∂f_i/∂S_k and ∂f_i/∂t through the live definitions
    through(i, factor, zero_) = total(
        Any[
            :($(site(Fz[i, q])) * $(factor(q)))
                for q in eachindex(m.zs) if !iszero_(Fz[i, q]) && !zero_(q)
        ]
    )
    U = Any[through(i, q -> slope(q, a), q -> iszero_(Zs[q, L[a]])) for i in 1:n, a in 1:r]
    Ft = map(1:n) do i
        direct = iszero_(Jt[i]) ? Any[] : Any[site(Jt[i])]
        z = through(i, drift, q -> iszero_(Zt[q]))
        total(z === nothing ? direct : Any[direct; z])
    end

    x, f0, k1, f1, k2, f2, k3 = (_arrays!(s, a) for a in (:x, :f0, :k1, :f1, :k2, :f2, :k3))
    e = only(_arrays!(s, :e, 1))
    ds = _arrays!(s, :d)
    ts = [i for i in 1:n if Ft[i] !== nothing]
    ft = isempty(ts) ? Symbol[] : _arrays!(s, :ft)
    # the block of a site, factored in place: `w_i_j` with its fill-in, and `d_i`
    nz = [i == j || !iszero_(Fy[i, j]) for i in 1:n, j in 1:n]
    entries = [(i, j) for i in 1:n for j in 1:n if nz[i, j]]
    factor = Any[
        :($(_w(i, j)) = $(_usable(T, site(Fy[i, j])))) for (i, j) in entries
    ]
    append!(
        factor, [
            :($(_w(i, j)) = $(i == j ? one(T) : zero(T)) - $γ * h * $(_w(i, j)))
                for (i, j) in entries
        ]
    )
    _lu_code!(factor, nz)
    off = [(i, j) for i in 1:n for j in 1:n if i != j && nz[i, j]]
    ws = [_w(i, j) for (i, j) in off]
    union!(s.scratch, ws)
    factors = Any[
        (:($(_d(i)) = $(_at(ds[i]))) for i in 1:n)...,
        (:($a = $(_at(a))) for a in ws)...,
    ]
    append!(factor, [_put(ds[i], _d(i)) for i in 1:n])
    append!(factor, [_put(a, a) for a in ws])
    # `P = D⁻¹ U`, a column per coupling sum
    P = [Symbol(:p_, i, :_, a) for i in 1:n, a in 1:r]
    union!(s.scratch, vec(P))
    for a in 1:r
        append!(
            factor, [
                :($(P[i, a]) = $(U[i, a] === nothing ? zero(T) : _usable(T, U[i, a])))
                    for i in 1:n
            ]
        )
        _lu_solve!(factor, nz, P[:, a])
        append!(factor, [_put(P[i, a], P[i, a]) for i in 1:n])
    end
    append!(factor, [_put(ft[i], :($γ * h * $(_usable(T, Ft[i])))) for i in ts])
    # `V`: numbers in the code, or stored at the start of the step
    number(v) = v isa Number || SymbolicUtils.isconst(v)
    vs = [Symbol(:v_, a, :_, i) for a in 1:r, i in 1:n]
    for a in 1:r, i in 1:n
        number(V[a, i]) && continue
        union!(s.scratch, (vs[a, i],))
        push!(factor, _put(vs[a, i], _usable(T, site(V[a, i]))))
    end
    # `Σ_sites V_a' X` over the cell, for scratch arrays `X`
    function project(a, X)
        on = [i for i in 1:n if !iszero_(V[a, i])]
        i = first(on)
        total_of(name) = :(CorePotts.cell_sum(CorePotts.AtPosition(scratch.$name), w, $T))
        length(on) == 1 && number(V[a, i]) && isone(SymbolicUtils.unwrap_const(V[a, i])) &&
            return Any[], total_of(X[i])
        q = only(_arrays!(s, :q, 1))
        term(i) = number(V[a, i]) ?
            :($(T(SymbolicUtils.unwrap_const(V[a, i]))) * $(_at(X[i]))) :
            :($(_at(vs[a, i])) * $(_at(X[i])))
        return Any[_site_loop(_put(q, total([term(i) for i in on])))], total_of(q)
    end
    # the small matrix `C`, factored; `sound` is false when a pivot is lost
    small = Any[]
    for b in 1:r, a in 1:r
        code, value = project(a, P[:, b])
        append!(small, code)
        push!(small, :($(_cw(a, b)) = $(a == b ? one(T) : zero(T)) - $γ * h * $value))
    end
    cnz = trues(r, r)
    _lu_code!(small, cnz; w = _cw, d = _cd)
    r == 0 || push!(
        small, :(
            fine &= $(
                foldl((a, b) -> :($a & $b), [:($(_cd(a)) != 0) for a in 1:r])
            )
        )
    )
    # `W⁻¹ X` in place of the scratch arrays `X`, which hold `D⁻¹ X` already
    function couple(X)
        r == 0 && return Any[]
        out, bs = Any[], [Symbol(:b_, a) for a in 1:r]
        for a in 1:r
            code, value = project(a, X)
            append!(out, code)
            push!(out, :($(bs[a]) = $value))
        end
        _lu_solve!(out, cnz, bs; w = _cw, d = _cd)
        push!(
            out, _site_loop(
                (
                    _put(
                        X[i], :(
                            $(_at(X[i])) + $γ * h *
                                $(total(Any[:($(_at(P[i, a])) * $(bs[a])) for a in 1:r]))
                        )
                    ) for i in 1:n
                )...
            )
        )
        return out
    end
    # one stage: the rates at `X` into `F`, and `D⁻¹ rhs` into `K`
    rs = [Symbol(:r_, i) for i in 1:n]
    rates = :(($(rs...),) = ($((:($T($a)) for a in s.rates)...),))
    plus(a, i) = i in ts ? :($a + $(_at(ft[i]))) : a
    function stage(X, F, K, rhs::R; before = Any[]) where {R}
        solve = Any[:($(rs[i]) = $(rhs(i))) for i in 1:n]
        _lu_solve!(solve, nz, rs)
        return _site_loop(
            _unknowns(s, X)..., rates, (_put(F[i], rs[i]) for i in 1:n)..., before...,
            solve..., (_put(K[i], rs[i]) for i in 1:n)...
        )
    end
    worst(xs) = foldl((a, b) -> :(max($a, $b)), xs)
    # (Inf in place of a NaN, which a `max` of a device may drop)
    finite(a) = :(
        let a = $a
            isfinite(a) ? a : $(T(Inf))
        end
    )
    reduce_e = :(CorePotts.cell_max(CorePotts.AtPosition(scratch.$e), w, $T))
    error = [
        :(
            (isfinite($(_at(x[i]))) & ($(_at(ds[i])) != 0)) ?
                abs(h / 6 * ($(_at(k1[i])) - 2 * $(_at(k2[i])) + $(_at(k3[i])))) /
                ($atol + $rtol * max(abs($(_at(u[i]))), abs($(_at(x[i]))))) : $(T(Inf))
        ) for i in 1:n
    ]
    slow = [
        :(
            isfinite($(_at(x[i]))) & ($(_at(ds[i])) != 0) &
                (
                abs($(_at(k1[i])) - $(_at(f0[i]))) <=
                    $(T(0.1)) * max(abs($(_at(f0[i]))), abs($(_at(f2[i]))))
            )
        ) for i in 1:n
    ]
    first_step = [
        :(abs($(rs[i])) / max(abs($(m.ys[i])), $(T(solver.abstol / solver.reltol))))
            for i in 1:n
    ]
    shortest = T(dt * 8 * eps(float(T)))
    return quote
        t0 = $T(mcs) * $(T(dt))
        tt = t0
        left = $(T(dt))
        $(_live_values(s, u)...)
        $(_site_loop(_unknowns(s, u)..., rates, _put(e, worst(finite.(first_step)))))
        fastest = $reduce_e
        h = fastest > 0 ? min(left, $(T(0.8 * cbrt(solver.reltol))) / fastest) : left
        arrived = false
        for _ in 1:($(solver.maxiters))
            last = $(T(1.01)) * h >= left             # no sliver of a step at the end
            h = last ? left : h
            t1 = tt                                   # the start of the step
            # stage 1, with the matrices
            fine = true
            $(_live_values(s, u)...)
            fine || break                             # a sum of the state overflows
            $(slopes...)
            $(stage(u, f0, k1, i -> plus(rs[i], i); before = factor))
            $(small...)
            $(couple(k1)...)
            # stage 2
            $(
                _site_loop(
                    (_put(x[i], :($(_at(u[i])) + h / 2 * $(_at(k1[i])))) for i in 1:n)...
                )
            )
            tt = t1 + h / 2
            $(_live_values(s, x)...)
            $(stage(x, f1, k2, i -> :($(rs[i]) - $(_at(k1[i]))); before = factors))
            $(couple(k2)...)
            $(
                _site_loop(
                    Iterators.flatten(
                        (
                            _put(k2[i], :($(_at(k2[i])) + $(_at(k1[i])))),
                            _put(x[i], :($(_at(u[i])) + h * $(_at(k2[i])))),
                        ) for i in 1:n
                    )...
                )
            )
            # the error estimate
            tt = t1 + h
            $(_live_values(s, x)...)
            $(
                stage(
                    x, f2, k3, i -> plus(
                        :(
                            $(rs[i]) - $e₃₂ * ($(_at(k2[i])) - $(_at(f1[i]))) -
                                2 * ($(_at(k1[i])) - $(_at(f0[i])))
                        ), i
                    ); before = factors
                )
            )
            $(couple(k3)...)
            $(_site_loop(_put(e, worst(finite.(error)))))
            err = $reduce_e
            accepted = fine & (err <= 1)
            if !accepted & (h <= $shortest)
                # a jump of a rate, where the solution is slow (`_rosenbrock_block`)
                $(
                    _site_loop(
                        _put(
                            e, :(
                                ifelse(
                                    $(foldl((a, b) -> :($a & $b), slow)), $(zero(T)),
                                    $(one(T))
                                )
                            )
                        )
                    )
                )
                (fine & ($reduce_e == 0)) || break
                accepted = true
            end
            if accepted
                $(_site_loop((_put(u[i], _at(x[i])) for i in 1:n)...))
                if last
                    arrived = true
                    break
                end
                left -= h
            end
            tt = accepted ? t0 + ($(T(dt)) - left) : t1
            grow = $(T(0.9)) * cbrt(inv(err))
            grow = isfinite(grow) ? clamp(grow, $(T(0.2)), $(T(5))) :
                accepted ? $(T(5)) : $(T(0.2))
            h = max(h * (accepted ? grow : min(grow, $(T(0.5)))), $shortest)
        end
        $(_site_failure(:(!arrived)))
    end
end
