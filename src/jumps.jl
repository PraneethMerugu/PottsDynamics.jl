# Jumps in components (#175): an MTK `JumpSystem` (or a System with `@poissonians`) per cell
# or for the model, simulated exactly by Gillespie's direct method (`SSA`).
#
# A jump `j` with rate `r` that sets `x` to `x′` is the term `jump_event(j, r, x′)` of the
# right side `D(x) ~ …`, through every pass of the compiler (couplings, fold hoisting,
# gather numbering), as the noise term `g * W` is (noise.jl). `j` is a symbol tagged with
# the component and the jump's number in it, so the jumps of several unknowns are found
# again by the solver's codegen (`_ssa_steps`). The rates and the new values are ordinary
# expressions: a jump whose rate or affect is a Julia function is refused by name.

"""
`jump_event(j, rate, new)`: the part of the right side `D(x) ~ …` of the jump `j`, which
sets `x` to `new` at the rate `rate`.
"""
jump_event(j, rate, new) = throw(ArgumentError("`jump_event` is symbolic-only"))
Symbolics.@register_symbolic jump_event(j, rate, new)

_jump_name(component::Symbol, k::Int) = Symbol(component, :₊jump_, k)
function _jump_symbol(component::Symbol, k::Int)
    n = _jump_name(component, k)
    return _tag(_sym(n), Entity(:jump, n, nothing, (; component, index = k)))
end

"""The jump terms `(j, rate, new)` of a right side, in the order of their component."""
function _jump_terms(x)
    out = NamedTuple{(:jump, :rate, :new), Tuple{Any, Any, Any}}[]
    _walk(x) do y
        iscall(y) && operation(y) === jump_event || return
        j, rate, new = arguments(y)
        push!(out, (; jump = _unwrap(j), rate = _unwrap(rate), new = _unwrap(new)))
    end
    return sort!(out; by = e -> info(e.jump).options.index)
end

"""The component whose jumps drive a right side, or `nothing` for an ODE."""
function _jump_component(x)
    terms = _jump_terms(x)
    return isempty(terms) ? nothing : info(first(terms).jump).options.component
end

_has_jumps(sys) =
    !isempty(ModelingToolkitBase.jumps(sys)) || !isempty(_all_poissonians(sys))

const _MassAction = JumpProcesses.MassActionJump
const _RateJump = Union{JumpProcesses.ConstantRateJump, JumpProcesses.VariableRateJump}

_symbolic_part(x) = x isa Union{Number, SymbolicUtils.BasicSymbolic}

# ---------------------------------------------------------------------------------------
# Reading the jumps of a component

# A rate or an affect that is a Julia function is opaque: nothing could read the model from
# it, nor compile it for every backend. (JumpProcesses accepts both.)
function _check_jump_functions(name, sys)
    sys isa ModelingToolkitBase.System || return nothing
    for (k, j) in enumerate(ModelingToolkitBase.get_jumps(sys))
        j isa _RateJump || continue
        _symbolic_part(_unwrap(j.rate)) || throw(
            PottsCompileError(
                "component `$name`: the rate of jump $k is the Julia function \
                    `$(j.rate)`; write it as a symbolic expression, so that the model \
                    stays readable and compiles for every backend"
            )
        )
        j.affect! isa AbstractVector && all(eq -> eq isa Equation, j.affect!) || throw(
            PottsCompileError(
                "component `$name`: the affect of jump $k is the Julia function or object \
                    `$(j.affect!)`; write it as equations, `[N ~ Pre(N) + 1]`"
            )
        )
    end
    foreach(s -> _check_jump_functions(name, s), ModelingToolkitBase.get_systems(sys))
    return nothing
end

"""
The jumps of a compiled component as `(rate, [unknown => new value, …])`, in MTK's order and
MTK's symbols, with `Pre(x)` written `x`: every rate and new value is read before the event.
`expand` replaces observed variables by their definitions.
"""
function _component_jumps(comp, cs, expand::F) where {F}
    name = comp.name
    fail(msg) = throw(PottsCompileError("component `$name`: $msg"))
    for eq in ModelingToolkitBase.equations(cs)
        SymbolicUtils._iszero(_unwrap(eq.rhs)) || fail(
            "a component with jumps (or `@poissonians`) has no ODEs (hybrid systems are \
                not supported); make two components, one with the jumps and one \
                continuous, coupled with `@equations`; got $eq"
        )
    end
    # MTKBase (1.84) names the variables of a subsystem's affects without the subsystem
    # (`N`, not `gene₊N`), so such an event could write another variable of that name
    for s in ModelingToolkitBase.get_systems(comp.system)
        any(j -> j isa _RateJump, ModelingToolkitBase.jumps(s)) && fail(
            "the subsystem `$(nameof(s))` has a `ConstantRateJump` or `VariableRateJump`, \
                whose affect ModelingToolkitBase does not rename for the system around it; \
                give the subsystem as its own component, or write `MassActionJump`s"
        )
    end
    unknowns = Set{Any}(_unwrap(u) for u in ModelingToolkitBase.unknowns(cs))
    now = _unwrap(t)
    function checked(x, what)
        y = _unwrap(expand(x))
        any(v -> isequal(_unwrap(v), now), Symbolics.get_variables(y)) && fail(
            "$what reads the time `t`, and the rates of the exact simulation are constant \
                between events; couple a parameter to it (`@equations $name.p ~ f(time)`), \
                which is held over each MCS"
        )
        return y
    end
    out = Tuple{Any, Vector{Pair{Any, Any}}}[]
    for (k, j) in enumerate(ModelingToolkitBase.jumps(cs))
        push!(out, _component_jump(j, k, unknowns, checked, fail))
    end
    return out
end

function _component_jump(j::_MassAction, k, unknowns, checked::C, fail::F) where {C, F}
    rate = j.scaled_rates
    _symbolic_part(_unwrap(rate)) || fail(
        "the rate of the mass-action jump $k is `$rate`; give one symbolic rate or number \
            per `MassActionJump`"
    )
    x = Symbolics.wrap(checked(rate, "the rate of jump $k"))
    reactants = Any[]
    for (s, n) in j.reactant_stoch
        s = _unwrap(s)
        (s isa Number || SymbolicUtils._iszero(s)) && continue       # `0 => 1`: a source
        # (JumpProcesses gives `[N => 1, N => 1]` the rate `N * N`, so that one molecule
        # reacts with itself)
        any(isequal(s), reactants) && fail(
            "the mass-action jump $k has the reactant `$s` twice; write `$s => n` once, \
                with the total `n`"
        )
        push!(reactants, s)
        s in unknowns || fail("the mass-action jump $k has the reactant `$s`, which is not \
            an unknown of the component")
        # `X (X - 1) …`: the scaled rate holds the `1/n!`. The guard keeps a count that is
        # no integer (a halved one) from falling below 0
        y = Symbolics.wrap(s)
        x *= ifelse(y >= n, prod(y - i for i in 0:(n - 1)), 0)
    end
    changes = Pair{Any, Any}[]           # one per unknown: `[N => 1, N => 1]` adds 2
    for (s, n) in j.net_stoch
        s = _unwrap(s)
        s in unknowns || fail("the mass-action jump $k changes `$s`, which is not an \
            unknown of the component")
        i = findfirst(c -> isequal(first(c), s), changes)
        i === nothing ? push!(changes, s => n) : (changes[i] = s => last(changes[i]) + n)
    end
    return _unwrap(x), Pair{Any, Any}[
            s => _unwrap(Symbolics.wrap(s) + n) for (s, n) in changes if !iszero(n)
        ]
end

function _component_jump(j::_RateJump, k, unknowns, checked::C, fail::F) where {C, F}
    affects = Pair{Any, Any}[]
    for eq in j.affect!
        x = _unwrap(eq.lhs)
        x in unknowns || fail("`$eq` in the affect of jump $k: the left side is an unknown \
            of the component (`N ~ Pre(N) + 1`)")
        any(p -> isequal(first(p), x), affects) &&
            fail("the affect of jump $k sets `$x` twice")
        for v in _reads_after(eq.rhs)
            ModelingToolkitBase.isparameter(v) || isequal(v, _unwrap(t)) || fail(
                "`$eq` in the affect of jump $k reads `$v` after the event; write \
                    `Pre($v)`, its value before the event"
            )
        end
        new = checked(_without_pre(eq.rhs), "`$eq` in the affect of jump $k")
        isequal(new, x) || push!(affects, x => new)
    end
    return checked(_without_pre(j.rate), "the rate of jump $k"), affects
end

# the variables `x` reads outside `Pre(…)`
function _reads_after(x, out = Any[])
    x = _unwrap(x)
    x isa SymbolicUtils.BasicSymbolic && !SymbolicUtils.isconst(x) || return out
    if iscall(x) && operation(x) isa Union{Function, ModelingToolkitBase.Pre}
        _is_pre(x) || foreach(a -> _reads_after(a, out), arguments(x))
    else
        push!(out, x)
    end
    return out
end
function _without_pre(x)
    x = _unwrap(x)
    subs = Dict{Any, Any}()
    _walk_all(y -> (_is_pre(y) && (subs[y] = _without_pre(arguments(y)[1]))), x)
    return isempty(subs) ? x : _unwrap(Symbolics.substitute(x, subs; fold = Val(false)))
end

# ---------------------------------------------------------------------------------------
# The solver

# Jumps are integrated by `SSA` alone and `SSA` integrates nothing else; the unknowns of one
# component change in the same events, so they take one solver.
function _check_jump_solvers(c, resolved)
    for scope in (:cell_odes, :model_odes)
        solver_of = Dict{Symbol, Tuple{Symbol, String}}()
        for (x, r) in getfield(c, scope)
            n = info(x).name
            s = resolved[n]
            comp = _jump_component(r)
            if comp === nothing
                s isa SSA && throw(
                    ArgumentError(
                        "`SSA` simulates the jumps of a component, and `$n` has an ODE \
                            (`D($n) ~ …`): give the ODE solver as `ode_solver`, and `SSA` \
                            in `solvers = [model.component => PottsDynamics.SSA(…)]`"
                    )
                )
                continue
            end
            s isa SSA || throw(
                ArgumentError(
                    "`$n` changes by the jumps of the component `$comp`, which \
                        `$(nameof(typeof(s)))` cannot integrate: use \
                        `PottsDynamics.SSA(; max_events)`, its default"
                )
            )
            why = "change in the jumps of one component, `$comp`"
            _share_solver!(solver_of, comp, n, s, why)
        end
    end
    return nothing
end

"""
The channels of the jumps in the right sides of `odes`: `(rate, [i => new, …])`, where `i`
is the position of the unknown.
"""
function _jump_channels(odes)
    channels = Dict{Int, Tuple{Any, Vector{Pair{Int, Any}}}}()
    for (i, (_, r)) in enumerate(odes), e in _jump_terms(r)
        _, news = get!(
            () -> (e.rate, Pair{Int, Any}[]), channels, info(e.jump).options.index
        )
        push!(news, i => e.new)
    end
    return [channels[k] for k in sort!(collect(keys(channels)))]
end

# The stream of a component's events, drawn per (cell, generation) or 0 for the model, MCS
# and event number.
_jump_stream(component::Symbol) = CorePotts.stream_id("Potts.jumps.$component")

# Gillespie's direct method over one MCS (`dt`) on locals `ys`: the rates at the current
# state, an exponential waiting time with their sum (word 1 of the event's draw, all 32 bits
# in `Float32` too), and the channel in proportion to its rate (word 2: 23 bits in
# `Float32`, so a channel with less than about 1e-7 of the sum is not resolved). An event
# past the end of the MCS does not happen: the waiting time has no memory, so the next MCS
# draws anew. `max_events` events are the most; one more, or a rate that is negative or not
# finite, sets a status bit and leaves the loop. `uniform < 1`, so `pick` is below the last
# partial sum and the chosen channel has a positive rate.
function _ssa_steps(solver::SSA, T, dt, ys, channels, stream, draw, status)
    m = length(channels)
    rs = [Symbol(:r_, j) for j in 1:m]
    sums = [Symbol(:sum_, j) for j in 1:m]
    key, mcs, entity = draw
    event(j) = Expr(
        :block,
        :(
            ($((ys[i] for (i, _) in channels[j][2])...),) =
                ($((:($T($new)) for (_, new) in channels[j][2])...),)
        )
    )
    choose = event(m)
    for j in (m - 1):-1:1
        choose = Expr(:if, :(pick < $(sums[j])), event(j), choose)
    end
    return quote
        tt = $T(mcs) * $T($dt)
        left = $T($dt)
        for s in 1:($(solver.max_events + 1))
            ($(rs...),) = ($((:($T($(r))) for (r, _) in channels)...),)
            $(sums[1]) = $(rs[1])
            $((:($(sums[j]) = $(sums[j - 1]) + $(rs[j])) for j in 2:m)...)
            if !(
                    $(foldl((a, b) -> :($a & $b), [:($r >= 0) for r in rs])) &
                        ($(sums[m]) < $T(Inf))
                )
                CorePotts.raise_status!($status, $(CorePotts.STATUS_JUMP_RATE))
                break
            end
            $(sums[m]) > 0 || break
            words = CorePotts.draw($key, $mcs, $entity, $stream, s - 1)
            left -= CorePotts.exponential($T, words[1]) / $(sums[m])
            left > 0 || break
            if s > $(solver.max_events)
                CorePotts.raise_status!($status, $(CorePotts.STATUS_JUMP_EVENTS))
                break
            end
            pick = CorePotts.uniform($T, words[2]) * $(sums[m])
            $choose
        end
    end
end
