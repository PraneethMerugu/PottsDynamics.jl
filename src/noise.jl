# Noise in the cell and model ODEs (#175): `D(x) ~ f + g * W` with a brownian `W`, Itô, as
# ModelingToolkit writes a stochastic differential equation. `W` is an MTK `@brownians`
# symbol: of a component's System (`ou₊W` in the model) or of the model's own `@brownians`.
#
# The noise stays in the right side as the term `g * W` through every pass of the compiler
# (component binding, fold hoisting, gather numbering), so its amplitude `g` is an ordinary
# expression of the equation's scope. The solver's codegen splits it (`_split_noise`) and
# draws one standard normal per brownian, cell and substep (`_euler_maruyama_steps`).

"""`brownian(name)`: the brownian `name` of a model's cell or model equations."""
function brownian(name::Symbol)
    w = ModelingToolkitBase.tobrownian(_sym(name))
    return _tag(w, Entity(:brownian, name, nothing, (;)))
end
_is_brownian(x) = (i = info(x); i !== nothing && i.role === :brownian)

"""The brownians `x` reads, each once, by name."""
function _brownians_in(x)
    out = Set{Any}()
    _walk_all(y -> (_is_brownian(y) && push!(out, y)), x)
    return sort!(collect(Any, out); by = w -> info(w).name)
end

"""
The right side `x = f + Σ g W` as `(f, [W => g, …])` for the brownians `ws`, or `nothing`
when it is not linear in them (`W^2`, `W₁ * W₂`, a condition on `W`).
"""
function _split_noise(x, ws = _brownians_in(x))
    drift = _unwrap(x)
    terms = Pair{Any, Any}[]
    isempty(ws) && return drift, terms
    for w in ws
        g, drift, linear = Symbolics.linear_expansion(drift, w)
        linear || return nothing
        SymbolicUtils._iszero(g) || push!(terms, w => g)
    end
    hit = Ref(false)
    foreach(
        e -> _walk_all(y -> (any(w -> isequal(w, y), ws) && (hit[] = true)), e),
        Any[drift; last.(terms)]
    )
    return hit[] ? nothing : (drift, terms)
end
# (`what`: a string, or a function that builds it, as printing an equation is slow)
function _split_noise_checked(x, what, ws = _brownians_in(x))
    s = _split_noise(x, ws)
    s === nothing && throw(
        PottsCompileError(
            "$(what isa Function ? what() : what): the noise is not linear in \
                $(join(("`$w`" for w in ws), ", ")); write \
                `D(x) ~ f + g * W`, where `f` and `g` read no brownian"
        )
    )
    return s
end

"""
The expressions of a right side without its brownians and jumps: the drift and each
amplitude, or the rate and the new value of each jump.
"""
function _rate_parts(x)
    terms = _jump_terms(x)
    isempty(terms) || return Any[y for e in terms for y in (e.rate, e.new)]
    f, gs = _split_noise_checked(x, "an equation")
    return Any[f; last.(gs)]
end

"""
    _compile_noisy(sys) -> (compiled, names)

`mtkcompile` of an MTK System with noise (`brownians`, or a flat `SDESystem`'s
`noise_eqs`), with each brownian kept in the equations as a parameter of its name, listed
in `names`.

MTK's own result moves the noise to `get_noise_eqs`. Its vector form (one entry per
equation) means independent noise, but MTKBase also gives it to equations that share a
brownian (each row has one entry, 1.84), which loses their correlation. So the amplitudes
are read from the simplified equations instead.
"""
function _compile_noisy(sys)
    M = ModelingToolkitBase
    flat = M.flatten(sys)
    M.get_noise_eqs(flat) === nothing ||
        (flat = M.noise_to_brownians(flat; names = :αₘₜₖ))
    ws = M.brownians(flat)
    subs = Dict{Any, Any}(_unwrap(w) => _unwrap(M.toparam(w)) for w in ws)
    keep(eq) = eq.lhs ~ Symbolics.substitute(eq.rhs, subs; fold = Val(false))
    det = ConstructionBase.setproperties(
        flat, (;
            eqs = map(keep, M.get_eqs(flat)), observed = map(keep, M.get_observed(flat)),
            ps = [M.get_ps(flat); [subs[_unwrap(w)] for w in ws]],
            brownians = empty(ws),
        )
    )
    names = Set{Symbol}(SymbolicIndexingInterface.getname(w) for w in ws)
    return M.mtkcompile(det), names
end
function _has_noise(sys)
    return !isempty(ModelingToolkitBase.brownians(sys)) ||
        ModelingToolkitBase.get_noise_eqs(sys) !== nothing
end

# Where a brownian may stand: a cell or model rate, linearly, in equations of one scope (a
# cell's noise and the model's are different processes).
function _check_brownians(sys::PottsSystem)
    isempty(_p(sys, :brownians)) && return nothing
    rest = _statement_exprs(_replace(sys; equations = Equation[]))
    for eq in _p(sys, :initialization_eqs)
        push!(rest, eq.lhs, eq.rhs)
    end
    for x in rest, w in _brownians_in(x)
        throw(
            PottsCompileError(
                "`$w` is a brownian (white noise), which has no value at a time: only a \
                    rate `D(x) ~ f + g * $w` reads it; got `$x`. In an update, draw \
                    `randn()`"
            )
        )
    end
    scopes = Dict{Symbol, Symbol}()
    for eq in _p(sys, :equations)
        ws = _brownians_in(eq.rhs)
        isempty(ws) && continue
        _located(sys, eq) do
            l = _unwrap(eq.lhs)
            i = _is_derivative(l) ? info(arguments(l)[1]) : nothing
            i !== nothing && i.role in _ODE_SCOPES || throw(
                PottsCompileError(
                    "`$eq`: noise is available in the rate `D(x) ~ f + g * W` of a cell or \
                        model variable `x` only"
                )
            )
            _split_noise_checked(eq.rhs, () -> "`$eq`", ws)
            for w in ws
                get!(scopes, info(w).name, i.role) === i.role || throw(
                    PottsCompileError(
                        "the brownian `$w` is in a cell equation and in a model equation; \
                            a cell's noise and the model's are different processes: \
                            declare one brownian for each"
                    )
                )
            end
        end
    end
    return nothing
end

"""The ODE unknowns `(x, rate)` with noise: name → the names of the brownians it reads."""
function _noisy_odes(odes)
    return Dict{Symbol, Vector{Symbol}}(
        info(x).name => [info(w).name for w in ws]
            for (x, r) in odes for ws in (_brownians_in(r),) if !isempty(ws)
    )
end

# Noise is integrated by `EulerMaruyama` alone, and the equations that share a brownian by
# one solver: with other substeps they would read other increments of it.
function _check_noise_solvers(c, resolved)
    for scope in (:cell_odes, :model_odes)
        solver_of = Dict{Symbol, Tuple{Symbol, String}}()
        for (x, ws) in sort!(collect(_noisy_odes(getfield(c, scope))); by = first)
            s = resolved[x]
            s isa EulerMaruyama || throw(
                ArgumentError(
                    "`$x` has noise (the brownian$(length(ws) == 1 ? "" : "s") \
                        $(join(("`$w`" for w in ws), ", "))), which \
                        `$(nameof(typeof(s)))` cannot integrate: use \
                        `EulerMaruyama(; substeps)`. It is the default of `ode_solver` \
                        for a model with noise; beside another `ode_solver`, give \
                        `solvers = [:$x => EulerMaruyama()]`"
                )
            )
            for w in ws
                y, k = get!(solver_of, w, (x, _canonical(s)))
                k == _canonical(s) || throw(
                    ArgumentError(
                        "`$y` and `$x` share the brownian `$w`, so they need one solver; \
                            got `$k` and `$(_canonical(s))`"
                    )
                )
            end
        end
    end
    return nothing
end

# The stream of a brownian. Its draws are addressed by (cell, generation), or 0 for the
# model, the MCS and the substep (`local`), so they depend on neither thread nor backend.
_brownian_stream(w::Symbol) = CorePotts.stream_id("Potts.brownian.$w")

# `substeps` Euler–Maruyama steps over one MCS (`dt`) on locals `ys`: `y + h f + √h g ξ`,
# with every `f` and `g` read at the start of the substep (Itô) and one standard normal `ξ`
# per brownian and substep, shared by the equations that read it. `noise` holds `(i, w, g)`:
# the lowered amplitude `g` of brownian `w` in equation `i`. The rates are expanded in place
# in one `let`, as in `_ode_steps`.
function _euler_maruyama_steps(solver, T, dt, ys, drifts, noise, draw)
    n = length(ys)
    substeps = solver.substeps
    ks = [Symbol(:k1_, i) for i in 1:n]
    gs = [Symbol(:g_, j) for j in eachindex(noise)]
    ws = unique(w for (_, w, _) in noise)
    ξ = Dict(w => Symbol(:ξ_, j) for (j, w) in enumerate(ws))
    draws = Any[]
    if !isempty(ws)
        key, mcs, entity = draw
        for w in ws
            push!(
                draws, :(
                    $(ξ[w]) = CorePotts.gaussian(
                        $T, CorePotts.draw(
                            $key, $mcs, $entity, $(_brownian_stream(w)), s - 1
                        )
                    )
                )
            )
        end
    end
    function increment(i)
        terms = [:($(gs[j]) * $(ξ[w])) for (j, (k, w, _)) in enumerate(noise) if k == i]
        isempty(terms) && return :($(ys[i]) + h * $(ks[i]))
        sum = foldl((a, b) -> :($a + $b), terms)
        return :($(ys[i]) + h * $(ks[i]) + sqrth * $sum)
    end
    rates = Expr(:tuple, drifts..., (g for (_, _, g) in noise)...)
    return quote
        h = $T($dt / $substeps)
        sqrth = $T($(sqrt(dt / substeps)))
        for s in 1:($substeps)
            tt = $T(mcs) * $T($dt) + $T(s - 1) * h
            $(draws...)
            ($(ks...), $(gs...)) = $rates
            ($(ys...),) = ($([increment(i) for i in 1:n]...),)
        end
    end
end

# The steps of the ODEs or jumps `odes` of one solver on locals `ys`, in the kernel: each
# rate, noise amplitude and new value is put on the locals (`on_locals`) and lowered (`low`)
function _kernel_steps(
        solver, T, dt, ys, odes, vs, on_locals::G, lower_::H, draw
    ) where {G, H}
    low(x) = lower_(on_locals(x))
    status = :(st.model.$(CorePotts.MODEL_STATUS))
    if solver isa SSA
        channels = map(_jump_channels(odes)) do (rate, news)
            (low(rate), Pair{Int, Any}[i => low(new) for (i, new) in news])
        end
        stream = _jump_stream(_jump_component(last(first(odes))))
        return _ssa_steps(solver, T, dt, ys, channels, stream, draw, status)
    elseif solver isa Rosenbrock23
        return _rosenbrock_steps(
            solver, T, dt, ys, [info(x).name for (x, _) in odes],
            Any[_unwrap(on_locals(rate)) for (_, rate) in odes], vs, lower_, status
        )
    elseif !(solver isa EulerMaruyama)
        return _ode_steps(solver, T, dt, ys, [low(rate) for (_, rate) in odes])
    end
    drifts = Any[]
    noise = Tuple{Int, Symbol, Any}[]
    for (i, (x, rate)) in enumerate(odes)
        f, terms = _split_noise_checked(rate, "`D($(info(x).name))`")
        push!(drifts, low(f))
        append!(noise, [(i, info(w).name, low(g)) for (w, g) in terms])
    end
    return _euler_maruyama_steps(solver, T, dt, ys, drifts, noise, draw)
end
