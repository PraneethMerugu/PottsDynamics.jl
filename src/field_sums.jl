# Live cell sums in the fields of `@fields`: the rule of the site ODEs (site_odes.jl), for a
# PDE. An input bound to a stored cell variable (`pool => S[owner]`) is written once per
# MCS. An algebraic cell variable (`b ~ total - integral(a) / volume`) has no stored value:
# its read `b[owner]` is its definition at the site's cell. When the definition reads a
# field that the equations step, the input is live: its sums and its values are taken again
# before every substep, from the fields as the last substep left them.
#
# `_compile_odes` writes the read as `at_owner(definition)`. Unlike in a site ODE, the
# reductions in it keep their columns (`cell_integral(a)`: the stored sums, refreshed by the
# phase), so `at_owner` alone marks what is live. `_live_inputs` finds the live inputs of a
# solver group, and `CorePotts.LiveInputs` runs them.

# Whether `eq` is an equation of the fields' PDESystem
_is_field_equation(eq) = _field_lhs(eq) !== nothing

# The reads `y[owner]` of the algebraic cell variables `defs` in the field equation `eq`,
# replaced by the definitions. `stepped` are the fields with a rate, a map or a steady row,
# `aux` those with a definition `K ~ rhs`.
function _field_owner_reads(x, defs, stepped, aux)
    sub = Dict{Any, Any}()
    _walk_all(x) do y
        v = _owner_read(y)
        (v !== nothing && haskey(defs, v)) || return
        _check_field_definition(info(v).name, defs[v], stepped, aux)
        sub[y] = _unwrap(at_owner(Symbolics.wrap(defs[v])))
    end
    isempty(sub) && return _unwrap(x)
    return _unwrap(Symbolics.substitute(_unwrap(x), sub; fold = Val(false)))
end

# What the definition `d` of the algebraic cell variable `name` may not read when a field
# equation reads `name[owner]`
function _check_field_definition(name, d, stepped, aux)
    for y in _calls(op -> op === population || op === cluster_integral_sum, d)
        _reads_any(y, stepped) || continue
        what = operation(y) === population ? "in a fold over cells" : "over a cluster"
        throw(
            PottsCompileError(
                "a field equation reads `$name[owner]`, and the definition of `$name` \
                    reads a field of the equations $what (`$(_key_string(y))`); only a \
                    sum over the site's own cell can follow the field from substep to \
                    substep. Store the value in a cell or model variable (`@after_mcs`), \
                    which the fields read once per MCS"
            )
        )
    end
    for (n, _, _) in _reads(d)
        n in aux && throw(
            PottsCompileError(
                "a field equation reads `$name[owner]`, and the definition of `$name` \
                    reads the field `$n`, which is given by its value (`$n ~ …`). Write \
                    the expression of `$n` in the definition of `$name`"
            )
        )
    end
    return nothing
end

# A cell reduction that no `at_owner` holds is a value of a cell, not of a site
function _check_field_reductions(x)
    x = _blank(_unwrap(x), _calls(op -> op === at_owner || op === population, _unwrap(x)))
    for y in _calls(op -> _is_cell_reduction(op) || op === cluster_integral_sum, x)
        text = _reduction_text(y)
        throw(
            PottsCompileError(
                "a field equation reads `$text`, a value of a cell; define an algebraic \
                    cell variable (`@variables S(cell)`, `S ~ $text` in @equations) and \
                    bind the input to `S[owner]`, which follows the fields at every \
                    substep"
            )
        )
    end
    return nothing
end

# The conditions are set once per field step, so none reads an algebraic cell variable
function _check_condition_reads(sys::PottsSystem, alg)
    for b in _p(sys, :bcs)
        _walk_all(Symbolics.wrap(b.lhs) - Symbolics.wrap(b.rhs)) do y
            v = _owner_read(y)
            v !== nothing && haskey(alg, v) || return
            n = info(v).name
            _located(sys, _BcsLine(b)) do
                throw(
                    PottsCompileError(
                        "a condition of a field reads `$n[owner]`, and `$n` is defined by \
                            an algebraic equation (`$(alg[v].eq)`); a condition is set \
                            once per field step. Store the value in a cell variable \
                            (`@after_mcs`) and read that"
                    )
                )
            end
        end
    end
    return nothing
end

# Whether the fill expression `ex` changes during a field step: a definition in it reads a
# stepped field (`stepped`)
function _is_live_fill(ex, stepped)
    return any(y -> _reads_any(y, stepped), _calls(==(at_owner), ex))
end

# The stepped fields that the definitions in the fill `ex` read
function _live_fill_reads(ex, stepped)
    return unique!(
        Symbol[
            n for y in _calls(==(at_owner), ex) for (n, _, _) in _reads(y)
                if n in stepped
        ]
    )
end

_stepped_names(sys::PottsSystem) =
    Set{Symbol}(info(x).name for (x, _) in _field_equations(sys))

# whether a field step of compiled model `c` follows a cell sum
function _has_live_fields(c::CompiledPottsSystem, T = Float64)
    any(eq -> _has_op(eq.rhs, at_owner), _p(getfield(c, :sys), :equations)) || return false
    stepped = _stepped_names(getfield(c, :sys))
    return any(e -> _is_live_fill(e[2], stepped), _field_inputs(c, T))
end

# an input as the model writes it, in a message
_live_input_text(ex) = _live_text(_cpm_read_text(ex))

# The live inputs that the group of the fields `names` reads, as `_field_inputs` lists them.
# `keys` are the fields of the group's program. Refuses what cannot follow the substeps.
function _live_inputs(c::CompiledPottsSystem, T, names, keys, solver)
    stepped = _stepped_names(getfield(c, :sys))
    out = [
        e for e in _field_inputs(c, T)
            if string(e[1]) in keys && _is_live_fill(e[2], stepped)
    ]
    isempty(out) && return out
    fs = string("the field", length(names) == 1 ? " " : "s ", _fieldlist(names))
    for (_, ex, _) in out
        text = _live_input_text(ex)
        others = [n for n in _live_fill_reads(ex, stepped) if !(n in names)]
        isempty(others) || throw(
            ArgumentError(
                string(
                    "`solvers`: ", fs, " read", length(names) == 1 ? "s" : "", " `", text,
                    "`, a cell sum of ", _fieldlist(others),
                    ", which another solver group steps. The sum can follow the substeps \
                        only of the group that reads it: give these fields one solver \
                        (one group), or store the sum in a cell variable (`@after_mcs`), \
                        which the fields read once per MCS"
                )
            )
        )
        solver isa LatticeFields.Problems.AbstractImplicitFieldAlgorithm && throw(
            ArgumentError(
                string(
                    "`", nameof(typeof(solver)), "` cannot step ", fs, ": the equations \
                        read `", text, "`, which changes during the field step, and an \
                        implicit step has no equation for it. Use `ExplicitEuler(; \
                        substeps = 100)`, which takes it again before each substep, or \
                        store the value in a cell variable (`@after_mcs`), which the \
                        fields read once per MCS"
                )
            )
        )
        solver isa ExplicitEuler && solver.init !== nothing && throw(
            ArgumentError(
                string(
                    "`ExplicitEuler(; init)`: ", fs, " cannot start from a steady state: \
                        the equations read `", text, "`, which depends on the fields. \
                        Leave `init` out"
                )
            )
        )
        solver isa ExplicitEuler && solver.substeps === nothing && throw(
            ArgumentError(
                string(
                    "`ExplicitEuler()` needs `substeps` for ", fs, ": the equations read `",
                    text, "`, which is taken again before each substep. The automatic \
                        count bounds each site alone, and the feedback through a cell sum \
                        grows with the number of sites of the cell, so that count could \
                        be unstable. Give a count, for example `ExplicitEuler(; substeps \
                        = 100)`, and check that the result does not change with twice as \
                        many"
                )
            )
        )
    end
    return out
end

# `at_owner(d)` at the site of `env`: the definition at the site's cell, 0 in the medium (as
# a stored cell variable reads there)
function _lower_at_owner(d, env)
    haskey(env.bind, :__site) || throw(
        PottsCompileError(
            "an algebraic cell variable is read at `[owner]` in a site or field equation \
                only, not in $(_MODE_NAMES[env.mode])"
        )
    )
    cell = _cell_env(env.T, :c_own, env.relname; mcs = get(env.bind, :mcs, nothing))
    return quote
        let c_own = $(env.bind[:owner])
            c_own == 0 ? $(zero(env.T)) : $(env.T)($(lower(d, cell)))
        end
    end
end

# The `CorePotts.LiveInputs` of a group for its live inputs `live`: the reductions
# `reduces` that they read, then the fill
function _live_phase(c::CompiledPottsSystem, T, names, live, reduces)
    env = _site_env(T, :i, getfield(c, :gather_names); mcs = :mcs, key = :key)
    log = _GENERATED[]
    log === nothing ||
        push!(log, Expr(:live_fields, names..., (e[1] for e in live)...))
    fill! = _rgf(
        :(
            (st, p, ctx, key, mcs, i) -> begin
                $(_fill_stores(live, env)...)
                return nothing
            end
        )
    )
    pairs = [n => Symbol(n, :__next) for n in names]
    return CorePotts.LiveInputs(Tuple(reduces), fill!, pairs)
end
