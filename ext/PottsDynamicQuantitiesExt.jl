# Units: dimensional analysis of `@potts_model`s whose parameters or variables carry
# `[unit = …]` metadata, on ModelingToolkitBase's DynamicQuantities unit inference.
# PottsDynamics' symbolic operations get their unit rules here; `mtkcompile` calls
# `_check_units`.
module PottsDynamicQuantitiesExt

using DynamicQuantities: DynamicQuantities as DQ
using ModelingToolkitBase: ModelingToolkitBase as MTK, get_unit, VariableUnit,
    ValidationError
using PottsDynamics: PottsDynamics, PottsSystem, Halve, info
using Symbolics: Symbolics
using SymbolicUtils: SymbolicUtils
using TermInterface: TermInterface

const UNITLESS = DQ.Quantity(1.0)
_isunitless(u) = iszero(DQ.dimension(u))
_same(a, b) = DQ.dimension(a) == DQ.dimension(b)

# unit rules for PottsDynamics' symbolic operations
function MTK.get_unit(
        ::Union{
            typeof(PottsDynamics.history_lag), typeof(PottsDynamics.cell_integral),
            typeof(PottsDynamics.cell_maximum), typeof(PottsDynamics.cell_minimum),
            typeof(PottsDynamics.membrane_read), typeof(PottsDynamics.membrane_at),
            typeof(PottsDynamics.at_owner), typeof(PottsDynamics.live_integral),
            typeof(PottsDynamics.live_maximum), typeof(PottsDynamics.live_minimum),
        }, args
    )
    return get_unit(args[1])
end
function MTK.get_unit(
        ::Union{
            typeof(PottsDynamics.cell_centroid), typeof(PottsDynamics.copy_displacement),
            typeof(PottsDynamics.random_uniform), typeof(PottsDynamics.bond_weight),
            typeof(PottsDynamics.bond_offset), typeof(PottsDynamics.site_normal),
            typeof(PottsDynamics.ref_centroid), typeof(PottsDynamics.ref_separation),
        }, args
    )
    return UNITLESS
end                    # lattice units
# the period is a plain number (sites, or sites times the lattice's `spacing`), so the
# wrapped difference is one too
function MTK.get_unit(::typeof(PottsDynamics.axis_minimum_image), args)
    u = get_unit(args[1])
    _isunitless(u) || throw(
        ValidationError(", in minimum_image, [$u] is not dimensionless: positions, \
            centroids and the lattice's `spacing` are plain numbers. Scale the result \
            and not the argument: `μ * minimum_image(position[1] - a0 / μ, 1)`.")
    )
    return UNITLESS
end
# contact measures and points are in lattice units too, as `surface` and `centroid` are
MTK.get_unit(::typeof(PottsDynamics.cell_contact), args) = UNITLESS
MTK.get_unit(::PottsDynamics.ContactRead, args) = UNITLESS
MTK.get_unit(::typeof(PottsDynamics.neighbor_fold), args) = _fold_unit(args[1], args[3])
# `mean(x …; weights = w, default = d)`: `d` has the unit of `x`, or is a literal zero
function MTK.get_unit(::typeof(PottsDynamics.neighbor_weighted), args)
    u = get_unit(args[1])
    get_unit(args[2])
    _iszeroconst(args[3]) || _same(get_unit(args[3]), u) || throw(
        ValidationError(", the `default` of a mean has units [$(get_unit(args[3]))], \
            expected [$u].")
    )
    return u
end
MTK.get_unit(::typeof(PottsDynamics.gather), args) = _fold_unit(args[1], args[3])
MTK.get_unit(::typeof(PottsDynamics.population), args) = _fold_unit(args[1], args[2])

# a fresh symbol of type `T` whose unit is `u`
function _with_unit(u, ::Type{T}) where {T}
    return SymbolicUtils.setmetadata(
        Symbolics.unwrap(Symbolics.variable(gensym(:pre); T)),
        VariableUnit, u
    )
end

function _fold_unit(n, body)
    op = info(n).options.op
    op in (:count, :any, :all) && return UNITLESS
    u = get_unit(body)
    op in (:prod, :geomean_shifted) && !_isunitless(u) &&
        throw(ValidationError(", `$op` of a quantity with units [$u]."))
    return u
end

function _hasunit(x)
    return SymbolicUtils.getmetadata(Symbolics.unwrap(x), VariableUnit, nothing) !== nothing
end

# A literal zero takes any unit: `ifelse(c, x, 0)`, `max(x, 0)`, `min(0, x)` have x's unit.
_iszeroconst(x) = SymbolicUtils.isconst(x) && iszero(SymbolicUtils.unwrap_const(x))
# The rewrite before MTK's `get_unit` (PottsDynamics' own unit rules for operations that MTK
# owns, so the extension adds no method to MTK's function for MTK's types, which would be
# piracy): `Pre(x)` has x's unit, so it is a fresh symbol with that unit (not `x` itself,
# which would cancel in `x - Pre(x)`); a logic operation (`&`, `|`, `!`, `xor`) takes
# dimensionless operands and is dimensionless, so it is its first operand once each is
# checked.
const _LOGIC_OPS = (&, |, !, xor)
function _zero_free(x)
    x = Symbolics.unwrap(x)
    x isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(x) || return x
    op = SymbolicUtils.operation(x)
    args = map(_zero_free, SymbolicUtils.arguments(x))
    op isa MTK.Pre && return _with_unit(get_unit(args[1]), SymbolicUtils.symtype(x))
    if any(f -> op === f, _LOGIC_OPS)
        for a in args
            u = get_unit(a)
            _isunitless(u) || throw(ValidationError(", in $op, [$u] is not dimensionless."))
        end
        return args[1]
    end
    # `atan(y, x)`: two quantities of one unit give an angle, which has none
    if op === atan && length(args) == 2
        if !any(_iszeroconst, args)
            u, v = get_unit(args[1]), get_unit(args[2])
            _same(u, v) || throw(ValidationError(", in atan, units [$u] and [$v] differ."))
        end
        return _with_unit(UNITLESS, SymbolicUtils.symtype(x))
    end
    # keep the condition (it must be unitless)
    if op === ifelse && length(args) == 3
        _iszeroconst(args[3]) && (args = [args[1], args[2], args[2]])
        _iszeroconst(args[2]) && (args = [args[1], args[3], args[3]])
    elseif (op === max || op === min) && length(args) == 2
        _iszeroconst(args[2]) && return args[1]
        _iszeroconst(args[1]) && return args[2]
    elseif op in (<, <=, >, >=, ==, !=) && length(args) == 2     # `clock >= 0`
        _iszeroconst(args[2]) && (args = [args[1], args[1]])
        _iszeroconst(args[1]) && (args = [args[2], args[2]])
    end
    return TermInterface.maketerm(typeof(x), op, args, TermInterface.metadata(x))
end

function _unit(label, x)
    try
        return get_unit(_zero_free(x))
    catch err
        msg = if err isa ValidationError
            err.message
        elseif err isa DQ.DimensionError
            ": $(err.q1) and $(err.q2) are not dimensionally compatible."
        else
            nothing
        end
        msg === nothing && rethrow()
        throw(
            PottsDynamics.PottsCompileError(
                PottsDynamics._live_text("units: in $label$msg")
            )
        )
    end
end

# a literal zero on the right side takes the unit of the left (`clock => 0.0`)
_literal_zero(x) = (x isa Number && iszero(x)) || _iszeroconst(Symbolics.unwrap(x))

function _require(label, u, want, what)
    _same(u, want) ||
        throw(PottsDynamics.PottsCompileError("units: in $label, $what has units [$u], \
            expected [$want]"))
    return nothing
end

function PottsDynamics._check_units(sys::PottsSystem)
    any(_hasunit, PottsDynamics._p(sys, :parameters)) ||
        any(_hasunit, PottsDynamics._p(sys, :variables)) ||
        return nothing
    # H: every energy term, drive and the temperature share one unit
    terms = Any[
        (PottsDynamics._describe(e), e.expr) for e in PottsDynamics._p(sys, :energies)
    ]
    append!(
        terms, [
            (PottsDynamics._describe(d), d.expr) for d in PottsDynamics._p(sys, :drives)
        ]
    )
    push!(terms, ("@sweep temperature", PottsDynamics._p(sys, :sweep).temperature))
    first_term = nothing
    for (label, x) in terms
        u = _unit(label, x)
        SymbolicUtils._iszero(Symbolics.unwrap(x)) && continue
        if first_term === nothing
            first_term = (label, u)
        else
            _same(u, first_term[2]) || throw(
                PottsDynamics.PottsCompileError(
                    "units: the terms of H disagree: [$(first_term[2])] \
                        in $(first_term[1]), [$u] in $label"
                )
            )
        end
    end
    # the acceptance probability: `ΔH` and `temperature` have the unit of H
    accept = PottsDynamics._p(sys, :sweep).acceptance
    if accept !== nothing
        H = first_term === nothing ? UNITLESS : first_term[2]
        sub = Dict{Any, Any}(
            x => _with_unit(H, SymbolicUtils.symtype(x)) for x in Symbolics.unwrap.(
                    (PottsDynamics.ACCEPT_DH, PottsDynamics.ACCEPT_TEMPERATURE)
                )
        )
        label = "@sweep Acceptance($accept)"
        x = Symbolics.substitute(Symbolics.unwrap(accept), sub; fold = Val(false))
        _require(label, _unit(label, x), UNITLESS, "the acceptance probability")
    end
    for u in PottsDynamics._p(sys, :updates)
        label = PottsDynamics._describe(u)
        _literal_zero(u.eq.rhs) ||
            _require(label, _unit(label, u.eq.rhs), _unit(label, u.eq.lhs), "the right \
                side")
    end
    # `D(x) ~ rhs`: the clock is the MCS (`mcs_duration` is a plain number), so a rate has
    # x's units per unit of time in whatever time unit its parameters use: [rhs]/[x] must be
    # dimensionless or a pure inverse time
    for eq in PottsDynamics._p(sys, :equations)
        label = PottsDynamics._describe(eq)
        x = SymbolicUtils.arguments(Symbolics.unwrap(eq.lhs))[1]
        # [y]/[x] is dimensionless or a pure power `p` of time
        function per_time(y, p)
            q = DQ.dimension(_unit(label, y) / _unit(label, x))
            return iszero(q) || q.time == p &&
                all(f -> f === :time || iszero(getfield(q, f)), fieldnames(typeof(q)))
        end
        # a jump: its rate is per unit of time (or a plain number), and it sets `x` to a
        # value in the unit of `x`
        jumps = PottsDynamics._jump_terms(eq.rhs)
        for (j, rate, new) in jumps
            q = DQ.dimension(_unit(label, rate))
            iszero(q) || q.time == -1 &&
                all(f -> f === :time || iszero(getfield(q, f)), fieldnames(typeof(q))) ||
                throw(PottsDynamics.PottsCompileError("units: in $label, the rate of `$j` \
                    has units [$(_unit(label, rate))]; expected a number per unit of time"))
            _literal_zero(new) ||
                _require(label, _unit(label, new), _unit(label, x), "the value `$j` sets")
        end
        isempty(jumps) || continue
        f, noise = PottsDynamics._split_noise_checked(eq.rhs, label)
        _literal_zero(f) || per_time(f, -1) ||
            throw(PottsDynamics.PottsCompileError("units: in $label, the rate has units \
                [$(_unit(label, f))]; expected [$(_unit(label, x))] per unit of time"))
        # `D(x) ~ f + g W`: the variance of x grows by g² per unit of time
        for (w, g) in noise
            per_time(g, -1 // 2) ||
                throw(PottsDynamics.PottsCompileError("units: in $label, the amplitude of \
                    `$w` has units [$(_unit(label, g))]; expected [$(_unit(label, x))] per \
                    square root of a unit of time"))
        end
    end
    for c in PottsDynamics._p(sys, :constraints)
        c.kind === :expr &&
            _require(
            PottsDynamics._describe(c), _unit(PottsDynamics._describe(c), c.expr), UNITLESS,
            "the condition"
        )
    end
    for d in PottsDynamics._p(sys, :divisions)
        label = PottsDynamics._describe(d)
        _require(label, _unit(label, d.when), UNITLESS, "the condition")
        for (x, r) in d.rules
            r isa Halve || _literal_zero(r) ||
                _require(label, _unit(label, r), _unit(label, x), "the rule \
                    for $(info(x).name)")
        end
    end
    # an input of a `@membrane` PDESystem that declares a unit takes an expression of it
    for m in PottsDynamics._p(sys, :membranes), (k, x, _) in m.inputs
        label = "the input `$k` of $(PottsDynamics._membrane_label(m))"
        u = _unit(label, x)
        want = PottsDynamics._membrane_input_unit(m, k)
        want === nothing || _literal_zero(x) || _require(label, u, want, "the expression")
    end
    for r in PottsDynamics._p(sys, :terminations)
        label = PottsDynamics._describe(r)
        _require(label, _unit(label, r.when), UNITLESS, "the condition")
    end
    for o in PottsDynamics._p(sys, :observed)
        _unit(PottsDynamics._describe(o), o.rhs)
    end
    return nothing
end

end
