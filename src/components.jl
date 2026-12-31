# Components (D-017/D-038): MTK systems instantiated per cell. A component's
# unknowns become cell variables (`clock.m` is the cell variable `clock₊m`), its parameters
# become model parameters (`clock₊τ`) unless coupled to a cell-scope expression with
# `@equations clock.τ ~ …`, and its equations become cell ODEs, advanced for every cell of
# the component's kinds by the problem's `ode_solver` (or its `solvers` entry) in one
# batched kernel (CPU or GPU).
#
# A discrete-time component (clocked, `Shift`; D-065 Q9) is `mtkcompile`d the same
# way; each of its discrete variables `x` becomes the cell variable `name₊x` holding the
# value of the latest tick (a `Bool` node as exact 0/1 in the model's scalar type), and its
# rules become a `DiscreteBlock`: one tick per period of its clock, after the ODEs
# (codegen.jl).

"""
`@components cells(kinds…) name = system`: an MTK system instantiated per cell;
`@components model name = system`: one instance for the whole model (model variables and
parameters, couplings to model-scope expressions such as `sum(volume for c in cells)`).
The system is continuous (`D(x) ~ f`, or `D(x) ~ f + g * W` with `@brownians W`: cell or
model ODEs, with noise), a `JumpSystem` (symbolic rates and affects, simulated exactly by
`SSA`; also a system of `@poissonians`) or discrete-time (clocked,
`Shift`: Boolean and discrete networks, ticking after the ODEs of each period of its clock).
Values are plain numbers: a system with `initialization_eqs`, `discrete_events`,
`continuous_events`, `tstops` or `assertions` (also in a subsystem),
or whose quantities PottsDynamics reads (unknowns, parameters, discrete nodes, names the
model reads as `comp.x`) are bound to expressions (`y(t) = 2k`, `k2 = 2k`,
`initial_conditions = [y => 2k]`, a discrete `X(t) = !Y`), is rejected by name. Bindings of
observed variables and of parameters nothing reads are ignored, as by MTK; `guesses` are
ignored too (MTK initialization is not run).
"""
struct ComponentSpec
    name::Symbol
    system::Any
    domain::Union{CellDomain, Symbol}           # a cell domain, or `:model`
    function ComponentSpec(name, system, domain)
        # (here, as ModelingToolkitBase cannot walk a jump that holds a Julia function)
        _check_jump_functions(name, system)
        return new(name, system, domain)
    end
end

"""
The system of the component `name` of a model: `sys` under that name, with namespacing on,
so that `name.x` is `name₊x`. A completed system (`complete(sys)`, as SBMLToolkit's
`readSBML` returns by default) has it off.
"""
function _component_system(name::Symbol, sys)
    if sys isa ModelingToolkitBase.PDESystem
        throw(
            PottsCompileError(
                "component `$name` is a `PDESystem`; declare its fields with `@fields`"
            )
        )
    elseif sys isa ModelingToolkitBase.AbstractSystem &&
            !(sys isa Union{ModelingToolkitBase.System, PottsSystem})
        throw(
            PottsCompileError(
                "component `$name` is a `$(nameof(typeof(sys)))`, not a ModelingToolkit \
                    `System`; convert it first (a Catalyst reaction network `rn` with \
                    `ode_model(complete(rn))`, `sde_model(complete(rn))` or \
                    `jump_model(complete(rn))`)"
            )
        )
    end
    sys isa ModelingToolkitBase.System || return Symbolics.rename(sys, name)
    sys = _written_system(name, sys)
    nameof(sys) === name || (sys = Symbolics.rename(sys, name))
    return ModelingToolkitBase.toggle_namespacing(sys, true)
end

"""
The system of the component `name` as it was written, with `_wrapped_reactants`. A completed
system reads `name.x` from its parent, the system before `complete`, which a `rename` leaves
as it is. So the parent is the component, as in MTK's `compose`. An edit of the completed
system is not in the parent, and is refused.
"""
function _written_system(name::Symbol, sys::ModelingToolkitBase.System)
    M = ModelingToolkitBase
    M.isscheduled(sys) && throw(
        PottsCompileError(
            "component `$name` is already simplified (`mtkcompile`); give the system as it \
                was before"
        )
    )
    parent = M.get_parent(sys)
    parent === nothing && return _wrapped_reactants(sys)
    edits = _edits(sys, M.complete(parent; allow_parameter_eqs = true))
    isempty(edits) || throw(
        PottsCompileError(
            "component `$name` was changed after `complete`, and the change would be lost: \
                $(join(edits, "; ")). Change the system before `complete`, or give the \
                value in the operating point or with `remake`"
        )
    )
    # (a system completed twice has a parent with a parent)
    written = ConstructionBase.setproperties(parent, (; complete = false))
    return _written_system(name, written)
end

# What differs between a completed system and its parent completed again. Events are
# compared by number, as MTK completes them too; a component with events is refused anyway.
# Noise is read from the systems themselves (`_hierarchy` is the parent of `sys`), each row
# with its place and its equation, as the order of the rows matters.
function _edits(sys, ref)
    M = ModelingToolkitBase
    function noise_rows(s)
        noise = M.get_noise_eqs(s)
        noise === nothing && return String[]
        eqs = M.get_eqs(s)
        return [
            "row $i, `$(get(eqs, i, nothing))`: [$(join(noise[i, :], ", "))]"
                for i in axes(noise, 1)
        ]
    end
    pairs_of(f) = s -> (string(k) * " => " * string(v) for (k, v) in f(s))
    checks = (
        _system_contents()..., "guesses" => pairs_of(M.guesses),
        "poissonians" => _all_poissonians, "noise equations" => noise_rows,
        "continuous events" => s -> (length(M.continuous_events(s)),),
        "discrete events" => s -> (length(M.discrete_events(s)),),
    )
    out = String[]
    for (label, f) in checks
        now, before = (Set{String}(string(x) for x in f(s)) for s in (sys, ref))
        now == before && continue
        change = [
            ["+ " * x for x in sort!(collect(setdiff(now, before)))];
            ["- " * x for x in sort!(collect(setdiff(before, now)))]
        ]
        push!(out, "$label ($(join(first(change, 4), ", ")))")
    end
    return out
end

# The mass-action jumps of `sys` with wrapped species (`Num`). ModelingToolkitBase (1.86)
# cannot namespace a jump `X → …` of an unwrapped `X`, as Catalyst's `jump_model` writes it:
# it asks JumpProcesses whether `X` is zero, and gets an expression, not a `Bool`. The
# subsystems have the same need.
function _wrapped_reactants(sys::ModelingToolkitBase.System)
    systems = ModelingToolkitBase.get_systems(sys)
    inner = map(_wrapped_reactants, systems)
    all(splat(===), zip(inner, systems)) ||
        (sys = ConstructionBase.setproperties(sys, (; systems = inner)))
    jumps = ModelingToolkitBase.get_jumps(sys)
    bare((x, _)) = x isa SymbolicUtils.BasicSymbolic
    any(j -> j isa _MassAction && any(bare, j.reactant_stoch), jumps) || return sys
    wrapped(stoich) = [Symbolics.wrap(x) => n for (x, n) in stoich]
    new = map(jumps) do j
        j isa _MassAction || return j
        JumpProcesses.MassActionJump(
            j.scaled_rates, wrapped(j.reactant_stoch), wrapped(j.net_stoch);
            scale_rates = false
        )
    end
    return ConstructionBase.setproperties(sys, (; jumps = convert(typeof(jumps), new)))
end

"""
A continuous system with its equations solved for what they define, as `mtkcompile` of
ModelingToolkitBase needs them (it does not rearrange an equation): `f ~ D(x)` is
`D(x) ~ f`, and `0 ~ f - y` is `y ~ f` when `y` is the only variable without an equation of
its own that has a constant coefficient there. SBMLToolkit writes each rate rule and each
assignment rule of an SBML file in these forms. Any other implicit equation stays as it is
(and is refused later). `noise_eqs` belong to the equations as written, so noise in an
equation that changes here is refused.
"""
function _solved_equations(name::Symbol, sys)
    sys isa ModelingToolkitBase.System || return sys
    M = ModelingToolkitBase
    is_rate(x) = _is_derivative(_unwrap(x))
    unknowns = Set{Any}(_unwrap(u) for u in M.unknowns(sys))
    solved(eq) = is_rate(eq.lhs) || _unwrap(eq.lhs) in unknowns
    all(solved, M.equations(sys)) || _is_discrete(sys) || return _solve_equations(name, sys)
    return sys
end
function _solve_equations(name::Symbol, sys)
    M = ModelingToolkitBase
    flat = M.flatten(sys)
    eqs = copy(M.get_eqs(flat))
    free = Set{Any}(_unwrap(u) for u in M.unknowns(flat))
    noise = M.get_noise_eqs(flat)
    function rewrite!(i, eq)
        noise === nothing || all(g -> SymbolicUtils._iszero(_unwrap(g)), noise[i, :]) ||
            throw(
            PottsCompileError(
                "component `$name`: `$(eqs[i])` has noise (a nonzero row of `noise_eqs`), \
                    but it is not solved for a variable; write it as `$eq` with its noise, \
                    or write the noise with `@brownians`"
            )
        )
        return eqs[i] = eq
    end
    pending = Int[]                                     # the implicit algebraic equations
    for (i, eq) in enumerate(eqs)
        if _is_derivative(_unwrap(eq.rhs)) && !_has_operator(eq.lhs, Differential)
            eq = rewrite!(i, eq.rhs ~ eq.lhs)
        end
        lhs = _unwrap(eq.lhs)
        if _is_derivative(lhs)
            delete!(free, _unwrap(arguments(lhs)[1]))
        elseif lhs in free
            delete!(free, lhs)
        elseif !any(x -> _has_operator(x, Differential), (eq.lhs, eq.rhs)) &&
                !SymbolicUtils.is_array_shape(SymbolicUtils.shape(_unwrap(eq.rhs)))
            push!(pending, i)
        end
    end
    # `y => f` for each free variable `y` that equation `i` gives as `y = f`
    function solutions(i)
        f = _unwrap(eqs[i].rhs - eqs[i].lhs)
        out = Pair{Any, Any}[]
        for v in Symbolics.get_variables(f)
            y = _unwrap(v)
            y in free || continue
            a, b, linear = Symbolics.linear_expansion(f, y)
            linear || continue
            c = SymbolicUtils.unwrap_const(_unwrap(a))
            c isa Number && !iszero(c) && push!(out, y => -b / c)
        end
        return out
    end
    # an equation with one such variable defines it; that can leave one in another equation
    while true
        k = findfirst(i -> length(solutions(i)) == 1, pending)
        k === nothing && break
        i = popat!(pending, k)
        y, f = only(solutions(i))
        delete!(free, y)
        rewrite!(i, Symbolics.wrap(y) ~ Symbolics.wrap(f))
    end
    return ConstructionBase.setproperties(flat, (; eqs))
end

function _mtkname(x)
    (
        u = _unwrap(x);
        if SymbolicIndexingInterface.hasname(u) && info(u) === nothing
            _slot_name(u)
        else
            nothing
        end
    )
end

"""
Name of an MTK variable as a Potts quantity: its name, or `z_i` for element `i` of an array
variable `z` (`z_i_j` for a matrix), the convention of vector quantities.
"""
function _slot_name(u)
    u = _unwrap(u)
    if iscall(u) && operation(u) === getindex
        idx = arguments(u)[2:end]
        all(i -> SymbolicUtils.unwrap_const(_unwrap(i)) isa Integer, idx) &&
            return Symbol(
            SymbolicIndexingInterface.getname(arguments(u)[1]), "_",
            join((SymbolicUtils.unwrap_const(_unwrap(i)) for i in idx), "_")
        )
    end
    return SymbolicIndexingInterface.getname(u)
end

# Replace every expression of a model with `f(expr)`, keeping source locations.
# `seen` (an `IdDict`), when given, maps each new statement to the one it replaces.
function _map_statements(f, sys::PottsSystem; seen = nothing)
    src = IdDict{Any, LineNumberNode}()
    function keep(old, new)
        haskey(_p(sys, :sources), old) && (src[new] = _p(sys, :sources)[old])
        seen === nothing || (seen[new] = old)
        return new
    end
    fe(e::EnergyTerm) = keep(e, EnergyTerm(e.domain, f(e.expr)))
    fd(d::Drive) = keep(d, Drive(f(d.expr)))
    function fc(c::Constraint)
        return keep(
            c, if c.kind === :expr
                Constraint(c.kind, c.kinds, f(c.expr))
            else
                c
            end
        )
    end
    fu(u::Update) = keep(u, Update(u.phase, f(u.eq.lhs) ~ f(u.eq.rhs), u.every))
    fq(eq::Equation) = keep(eq, f(eq.lhs) ~ f(eq.rhs))
    # a plane's components: a number stays one (a numeric plane's code is unchanged)
    fa(x) = x isa Real && !(x isa Num) ? x : f(x)
    function fv(d::DivideRule)
        return keep(
            d, DivideRule(
                d.domain, f(d.when), d.along isa Tuple ? map(fa, d.along) : d.along,
                d.side,
                Pair{Any, Any}[f(k) => (r isa Halve ? r : f(r)) for (k, r) in d.rules],
                d.every
            )
        )
    end
    function ft(r::TransitionRule)
        return keep(
            r, TransitionRule(
                r.domain, r.to, f(r.when),
                Pair{Any, Any}[f(k) => f(v) for (k, v) in r.rules], r.every
            )
        )
    end
    function fr(r::RemoveRule)
        return keep(
            r, RemoveRule(
                r.domain, f(r.when), r.every, _retire_ref(r) ? f(r.to) : r.to,
                Pair{Any, Any}[f(x) => f(v) for (x, v) in r.writes]
            )
        )
    end
    function fk(r::CreateRule)
        return keep(
            r, CreateRule(
                r.kind, f(r.when), Any[f(x) for x in r.center], f(r.radius),
                Pair{Any, Any}[f(k) => f(v) for (k, v) in r.rules], r.every, r.frozen,
                r.weight === nothing ? nothing : f(r.weight),
                r.reach === nothing ? nothing : f(r.reach)
            )
        )
    end
    fend(r::TerminateRule) = keep(r, TerminateRule(f(r.when), r.check_every))
    fl(r::LinkRule) = keep(r, LinkRule(r.relationship, r.action, f(r.when), r.every))
    fo(o::Equation) = keep(o, Equation(o.lhs, _unwrap(f(o.rhs))))
    function fb(b::DiscreteBlock)
        return DiscreteBlock(
            b.name, b.scope, b.kinds, b.slots, Any[f(x) for x in b.next], b.every, b.offset
        )
    end
    fx(x) = x isa Union{Nothing, Real} ? x : f(x)
    function fcv(v::ConvertSpec)
        return keep(
            v, ConvertSpec(
                v.name, v.domain, f(v.from), f(v.to), v.fresh, fx(v.at), fx(v.p),
                ConvertTransfer[
                    ConvertTransfer(f(t.var), f(t.from), f(t.to), fx(t.per_site))
                        for t in v.transfers
                ],
                Pair{Any, Any}[f(a) => fx(b) for (a, b) in v.writes]
            )
        )
    end
    function fm(spec::MembraneSpec)
        ins = Tuple{Symbol, Any, Type}[
            (k, _unwrap(f(ex)), E) for (k, ex, E) in spec.inputs
        ]
        return keep(
            spec,
            MembraneSpec(
                spec.names, spec.bins, spec.source, getfield(spec, :eqs), spec.dvs,
                getfield(spec, :ps), ins
            )
        )
    end
    fs = _p(sys, :sweep)
    sweep = SweepSpec(
        fs.law, f(fs.temperature), fs.combine, fs.offset, fs.mcs_duration, fs.attempts,
        fx(fs.acceptance)
    )
    return (;
        energies = map(fe, _p(sys, :energies)), drives = map(fd, _p(sys, :drives)),
        constraints = map(fc, _p(sys, :constraints)), updates = map(fu, _p(sys, :updates)),
        equations = map(fq, _p(sys, :equations)), divisions = map(fv, _p(sys, :divisions)),
        transitions = map(ft, _p(sys, :transitions)),
        removals = map(fr, _p(sys, :removals)), creates = map(fk, _p(sys, :creates)),
        terminations = map(fend, _p(sys, :terminations)),
        link_rules = map(fl, _p(sys, :link_rules)), observed = map(fo, _p(sys, :observed)),
        discrete = map(fb, _p(sys, :discrete)), converts = map(fcv, _p(sys, :converts)),
        membranes = map(fm, _p(sys, :membranes)),
        sweep, sources = src,
    )
end

"""The model with its components expanded into cell variables, parameters and cell ODEs."""
function _bind_components(sys::PottsSystem)
    isempty(_p(sys, :components)) && return sys
    params = copy(_p(sys, :parameters))
    vars = copy(_p(sys, :variables))
    brownians = copy(_p(sys, :brownians))
    odes = Equation[]
    # namespaced name (`clock₊m`) → the Potts quantity or expression it stands for
    names = Dict{Symbol, Any}()
    # couplings `clock.τ ~ expr` (component parameter ← cell-scope expression)
    couplings = Dict{Symbol, Any}()
    rest = Equation[]
    for eq in _p(sys, :equations)
        lhs = _unwrap(eq.lhs)
        n = if (iscall(lhs) && operation(lhs) isa Differential) || _field_lhs(eq) !==
                nothing
            nothing
        else
            _mtkname(lhs)
        end
        n === nothing ? push!(rest, eq) : (couplings[n] = eq.rhs)
    end
    time = _unwrap(B.time)
    # component parameters (the only coupling targets)
    coupleable = Set{Symbol}()
    blocks = copy(_p(sys, :discrete))
    # every discrete slot (`Pre` of one is the slot)
    slotnames_all = Set{Symbol}()
    # bound names no component equation reads → their error
    unread = Dict{Symbol, String}()
    for written in _p(sys, :components)
        # (first, as solving the equations flattens the system, which drops the noise
        # equations of a subsystem)
        _reject_ignored_features(written)
        comp = ComponentSpec(
            written.name, _solved_equations(written.name, written.system), written.domain
        )
        discrete = _is_discrete(comp.system)
        noise = Set{Symbol}()                       # the component's brownians
        cs = if discrete
            _compile_discrete(comp)
        elseif _has_noise(comp.system)
            compiled, noise = _compile_noisy(comp.system)
            compiled
        else
            ModelingToolkitBase.mtkcompile(comp.system)
        end
        _reject_coupled_bindings(comp, cs, couplings)
        _reject_bindings(comp, cs, discrete, unread)
        ics = ModelingToolkitBase.initial_conditions(cs)
        bnd = Dict{Any, Any}(
            _unwrap(x) => _unwrap(v)
                for (x, v) in ModelingToolkitBase.bindings(cs)
        )
        local_sub = Dict{Any, Any}(_unwrap(t) => time)
        # a missing value stays `nothing`: the operating point must give it (checked there)
        # an MTK value; else, for a quantity of a composed Potts model, its written numeric
        # default; an expression of the component's parameters (an initial value `y => 2k`
        # or a binding `y(t) = 2k`) is the default `2 comp₊k`, evaluated when a problem is
        # built
        function value(x)
            v = get(ics, _unwrap(x), nothing)
            v === nothing && (v = get(bnd, _unwrap(x), nothing))
            if v === nothing
                i = info(x)
                return if i !== nothing && _written(x) && i.default isa Real
                    Float64(i.default)
                else
                    nothing
                end
            end
            w = _unwrap(v)
            SymbolicUtils.isconst(w) && return Float64(SymbolicUtils.unwrap_const(w))
            return if _reads_params_only(w)
                _unwrap(Symbolics.substitute(w, local_sub; fold = Val(false)))
            else
                w
            end
        end
        scope = comp.domain === :model ? :model : :cell
        plan = discrete ? _discrete_plan(comp, cs, _p(sys, :sweep).mcs_duration) : nothing
        # the parameters first (an initial value may read them): each a model parameter,
        # unless coupled
        for p in ModelingToolkitBase.parameters(cs)
            nm = Symbol(comp.name, :₊, SymbolicIndexingInterface.getname(p))
            if SymbolicIndexingInterface.getname(p) in noise
                w = brownian(nm)
                push!(brownians, w)
                local_sub[_unwrap(p)] = _unwrap(w)
                continue
            end
            push!(coupleable, nm)
            if haskey(couplings, nm)
                names[nm] = _unwrap(couplings[nm])
            else
                q = parameter(nm, value(p); unit = _unit_of(p), _meta_of(p)...)
                push!(params, q)
                names[nm] = _unwrap(q)
            end
            # a `Bool` parameter of a discrete component reads its stored 0/1 (or a Real
            # coupling) as a Bool; a Real one reads a Bool coupling as 0/1
            discrete &&
                (names[nm] = _as_symtype(names[nm], SymbolicUtils.symtype(_unwrap(p))))
            local_sub[_unwrap(p)] = names[nm]
        end
        # a bound parameter (`k2 = 2k`, an MTK binding) is a computed model
        # parameter `comp₊k2 = 2 comp₊k`, in the order its inputs allow (`k3 = 3k2` after
        # `k2`)
        pending = [
            (x, v)
                for (x, v) in bnd
                if ModelingToolkitBase.isparameter(x) && _reads_params_only(v)
        ]
        while !isempty(pending)
            k = findfirst(
                ((x, v),) ->
                all(u -> haskey(local_sub, u), _unwrap.(Symbolics.get_variables(v))),
                pending
            )
            k === nothing && throw(
                PottsCompileError(
                    "component `$(comp.name)`: the bindings " *
                        join(("`$x = $v`" for (x, v) in pending), ", ") *
                        " read one another in a cycle"
                )
            )
            x, v = popat!(pending, k)
            nm = Symbol(comp.name, :₊, SymbolicIndexingInterface.getname(x))
            push!(coupleable, nm)
            q = parameter(
                nm, _unwrap(Symbolics.substitute(v, local_sub; fold = Val(false)));
                unit = _unit_of(x), _meta_of(x)...,
                origin = (comp.name, SymbolicIndexingInterface.getname(x))
            )
            push!(params, q)
            names[nm] = _unwrap(q)
            discrete && (names[nm] = _as_symtype(names[nm], SymbolicUtils.symtype(x)))
            local_sub[x] = names[nm]
        end
        if discrete
            # one slot per discrete variable (and per older lag): the value of its latest
            # tick
            for (x, standin) in zip(plan.slots, plan.standins)
                nm = Symbol(comp.name, :₊, _slot_name(x))
                haskey(names, nm) &&
                    throw(PottsCompileError("component `$(comp.name)`: two discrete \
                        variables are both stored as `$nm`"))
                v = variable(
                    only(Symbolics.@variables $nm(t)), scope;
                    default = _element_default(ics, x)
                )
                push!(vars, v)
                names[nm] = standin(_unwrap(v))
                push!(slotnames_all, nm)
            end
        else
            for u in ModelingToolkitBase.unknowns(cs)
                nm = Symbol(comp.name, :₊, SymbolicIndexingInterface.getname(u))
                v = variable(
                    only(Symbolics.@variables $nm(t)), scope; default = value(u),
                    unit = _unit_of(u), guess = _guess_of(u)
                )
                push!(vars, v)
                names[nm] = _unwrap(v)
                local_sub[_unwrap(u)] = _unwrap(v)
            end
        end
        if discrete
            # lags read the pre-tick slot of their source; rules become the tick's new
            # values
            slotnames = [Symbol(comp.name, :₊, _slot_name(x)) for x in plan.slots]
            for (ℓ, j) in plan.lags
                local_sub[ℓ] = names[slotnames[j]]
            end
            next = Any[
                _unwrap(Symbolics.substitute(r, local_sub; fold = Val(false)))
                    for r in plan.rules
            ]
            slots = Any[_standin_var(names[n]) for n in slotnames]
            kinds = comp.domain isa CellDomain ? _all_kinds(sys, comp.domain.kinds) : Int[]
            push!(
                blocks, DiscreteBlock(
                    comp.name, scope, kinds, slots, next, plan.every, plan.offset
                )
            )
            continue
        end
        obs = Dict{Any, Any}(
            _unwrap(o.lhs) => _unwrap(o.rhs)
                for o in ModelingToolkitBase.observed(cs)
        )
        function expand(x)
            return _fixpoint(
                y -> Symbolics.substitute(y, obs; fold = Val(false)),
                _unwrap(x)
            )
        end
        for o in ModelingToolkitBase.observed(cs)          # `comp.y` for an observed y
            oname = Symbol(comp.name, :₊, SymbolicIndexingInterface.getname(o.lhs))
            _check_internal_suffix("component observed quantity", oname)    # D-130
            y = _unwrap(
                Symbolics.substitute(expand(o.rhs), local_sub; fold = Val(false))
            )
            if isempty(_brownians_in(y))
                names[oname] = y
            else
                unread[oname] = "`$oname` is defined by `$o`, which reads a brownian \
                    (white noise), so it has no value at a time; read an unknown of the \
                    component `$(comp.name)` instead"
            end
        end
        # the drift, each noise amplitude and each jump rate are 0 in a cell of another kind
        # (a zero drift stays a literal 0, which has every unit)
        gate = if comp.domain isa CellDomain && !isempty(comp.domain.kinds)
            y -> if SymbolicUtils._iszero(y)
                y
            else
                _unwrap(ifelse(_kind_in(comp.domain.kinds), Symbolics.wrap(y), 0.0))
            end
        else
            identity
        end
        if _has_jumps(comp.system)
            bind(x) = Symbolics.substitute(x, local_sub; fold = Val(false))
            sides = Dict{Any, Any}()                 # unknown → the sum of its jump terms
            for (k, (rate, affects)) in enumerate(_component_jumps(comp, cs, expand))
                j = Symbolics.wrap(_jump_symbol(comp.name, k))
                r = Symbolics.wrap(gate(_unwrap(bind(rate))))
                for (u, new) in affects
                    e = jump_event(j, r, Symbolics.wrap(_unwrap(bind(new))))
                    sides[u] = haskey(sides, u) ? sides[u] + e : e
                end
            end
            for u in map(_unwrap, ModelingToolkitBase.unknowns(cs))
                haskey(sides, u) &&
                    push!(odes, D(Symbolics.wrap(local_sub[u])) ~ sides[u])
            end
            continue
        end
        for eq in ModelingToolkitBase.equations(cs)
            lhs = _unwrap(eq.lhs)
            (iscall(lhs) && operation(lhs) isa Differential) ||
                throw(
                PottsCompileError(
                    "component `$(comp.name)`: cannot solve `$eq`; each equation must give \
                        a rate, `D(x) ~ f`, or a variable `y` that no other equation gives \
                        and that has a constant factor, `y ~ f` or `0 ~ f - y`"
                )
            )
            x = local_sub[arguments(lhs)[1]]
            rhs = _unwrap(
                Symbolics.substitute(expand(eq.rhs), local_sub; fold = Val(false))
            )
            f, gs = _split_noise_checked(rhs, () -> "component `$(comp.name)`: `$eq`")
            rhs = gate(f)
            for (w, g) in gs
                rhs = _unwrap(Symbolics.wrap(rhs) + Symbolics.wrap(gate(g)) * w)
            end
            push!(odes, D(Symbolics.wrap(x)) ~ Symbolics.wrap(rhs))
        end
    end
    for k in keys(couplings)
        k in coupleable || throw(
            PottsCompileError(
                "@equations $k ~ …: `$k` is not a parameter of a component " *
                    "(component unknowns evolve by their own equations)"
            )
        )
    end
    # couplings may read other components' state (`dec.k ~ clock.m`)
    # a bound name no component equation reads is ignored, unless the model reads it
    # (`comp.k2`)
    function subst(x)
        isempty(unread) || _walk_all(x) do y
            n = _mtkname(y)
            n !== nothing && haskey(unread, n) && throw(PottsCompileError(unread[n]))
        end
        return _substitute_names(x, names, slotnames_all)
    end
    odes = [eq.lhs ~ Symbolics.wrap(subst(eq.rhs)) for eq in odes]
    blocks = [
        DiscreteBlock(
            b.name, b.scope, b.kinds, b.slots, Any[subst(x) for x in b.next],
            b.every, b.offset
        )
            for b in blocks
    ]
    # the model's own statements: `clock.m` (an MTK variable) → the cell variable `clock₊m`
    sub(x) = subst(x)
    mapped = _map_statements(
        sub,
        _replace(sys; parameters = params, variables = vars, equations = rest)
    )
    bound = _replace(
        sys; parameters = params, variables = vars, brownians,
        energies = mapped.energies, drives = mapped.drives,
        constraints = mapped.constraints, updates = mapped.updates, equations = [
            mapped.equations;
            odes
        ],
        divisions = mapped.divisions, transitions = mapped.transitions,
        removals = mapped.removals, creates = mapped.creates,
        terminations = mapped.terminations, converts = mapped.converts,
        membranes = mapped.membranes,
        link_rules = mapped.link_rules, observed = mapped.observed,
        discrete = blocks, sweep = mapped.sweep,
        sources = merge(_p(sys, :sources), mapped.sources), components = Any[]
    )
    return _check_primed_names(_check_name_categories(_check_reserved_names(bound)))
end

# a component quantity's MTK unit and guess, kept on the Potts quantity that stands for it
function _unit_of(x)
    return SymbolicUtils.getmetadata(_unwrap(x), ModelingToolkitBase.VariableUnit, nothing)
end
_guess_of(x) = ModelingToolkitBase.hasguess(x) ? ModelingToolkitBase.getguess(x) : nothing
# … and a component parameter's MTK `tunable`, `bounds` and `description`
function _meta_of(x)
    u = _unwrap(x)
    d = ModelingToolkitBase.getdescription(u)
    return (;
        tunable = ModelingToolkitBase.istunable(u, true),
        bounds = if ModelingToolkitBase.hasbounds(u)
            ModelingToolkitBase.getbounds(u)
        else
            nothing
        end,
        description = d isa AbstractString && !isempty(d) ? d : nothing,
    )
end

# What an MTK System can carry that PottsDynamics would otherwise drop silently. MTK
# `guesses` only seed MTK's initialisation, which PottsDynamics does not run (G8): they are
# ignored.
function _reject_ignored_features(comp)
    sys = comp.system
    discrete = _is_discrete(sys)
    what(x) = first(join(string.(x), ", "), 200)
    for (field, items, why) in (
            (
                "initialization_eqs", ModelingToolkitBase.initialization_equations(sys),
                "PottsDynamics does not run MTK initialization; give the values as \
                    variable defaults or in the operating point",
            ),
            (
                "discrete_events", ModelingToolkitBase.discrete_events(sys),
                "write the event as a Potts update (`@after_mcs`) or a discrete component",
            ),
            (
                "continuous_events", ModelingToolkitBase.continuous_events(sys),
                "PottsDynamics does not root-find inside a cell ODE step; write the event \
                    as a Potts update (`@after_mcs`)",
            ),
            (
                # (a component without a clock simulates them, jumps.jl)
                "jumps", discrete ? ModelingToolkitBase.jumps(sys) : (),
                "a discrete (clocked, `Shift`) component has no jumps; put them in a \
                    component of their own",
            ),
            (
                # (a continuous component's are its noise, noise.jl)
                "brownians", discrete ? ModelingToolkitBase.brownians(sys) : (),
                "a discrete (clocked, `Shift`) component has no noise term; couple a \
                    parameter to a draw (`@equations comp.p ~ randn()`)",
            ),
            (
                "poissonians", discrete ? _all_poissonians(sys) : (),
                "a discrete (clocked, `Shift`) component has no jumps; put them in a \
                    component of their own",
            ),
            (
                # (those of one flat continuous system are its noise)
                "noise equations",
                if discrete || !isempty(ModelingToolkitBase.get_systems(sys))
                    _all_noise_eqs(sys)
                else
                    ()
                end,
                "an `SDESystem` is supported when it is continuous and has no subsystems; \
                    in a hierarchy write the noise with `@brownians`",
            ),
            (
                "constraints", ModelingToolkitBase.constraints(sys),
                "PottsDynamics does not solve MTK constraints; write the condition as a \
                    PottsDynamics constraint or update",
            ),
            (
                "costs", _nonzero_costs(sys),
                "PottsDynamics does not optimize MTK costs",
            ),
            (
                "tstops", _all_tstops(sys),
                "PottsDynamics advances cell ODEs once per MCS and never stops inside a \
                    step; write the stop as a Potts update (`@after_mcs`)",
            ),
            (
                "assertions", collect(keys(ModelingToolkitBase.assertions(sys))),
                "PottsDynamics does not check MTK assertions; write the check as a Potts \
                    update or a callback",
            ),
        )
        isempty(items) || throw(
            PottsCompileError(
                "component `$(comp.name)`: MTK $field are not supported " *
                    "(they would be ignored): $(what(items)); $why"
            )
        )
    end
    return nothing
end

# MTK's costs, without its zero placeholder (a system with no cost reports `0`)
function _nonzero_costs(sys)
    return filter(
        c -> !(
            SymbolicUtils.unwrap_const(_unwrap(c)) isa Number &&
                iszero(SymbolicUtils.unwrap_const(_unwrap(c)))
        ),
        collect(ModelingToolkitBase.costs(sys))
    )
end

# the poissonians and noise equations of a system and its subsystems (MTKBase has no
# recursive accessor for either; `get_*` read the system's own)
function _all_poissonians(sys)
    return Any[
        ModelingToolkitBase.get_poissonians(sys);
        (x for s in ModelingToolkitBase.get_systems(sys) for x in _all_poissonians(s))...
    ]
end
function _all_noise_eqs(sys)
    n = ModelingToolkitBase.get_noise_eqs(sys)
    return Any[
        (n === nothing ? () : n)...;
        (
            x for s in ModelingToolkitBase.get_systems(sys)
                for x in _all_noise_eqs(s)
        )...
    ]
end

# the tstops of a system and its subsystems (`get_tstops` is the system's own)
function _all_tstops(sys)
    return Any[
        ModelingToolkitBase.get_tstops(sys);
        (x for s in ModelingToolkitBase.get_systems(sys) for x in _all_tstops(s))...
    ]
end

# An MTK binding (a variable's or parameter's value given as an expression, `y(t) = 2k`,
# `k2 = 2k`) is evaluated by MTK against the parameter's own value; a coupled parameter has
# no value of its own (it is a per-cell or model expression), so such a binding would be
# wrong or dropped. Bindings of parameters alone are evaluated (`_reject_bindings`).
function _reject_coupled_bindings(comp, cs, couplings)
    namespaced(y) = Symbol(comp.name, :₊, SymbolicIndexingInterface.getname(y))
    function leafname(y)
        return if SymbolicUtils.issym(y) ||
                (iscall(y) && SymbolicUtils.issym(operation(y)))
            namespaced(y)
        else
            nothing
        end
    end
    for (lhs, rhs) in ModelingToolkitBase.bindings(cs)
        touched = Symbol[]
        n = leafname(_unwrap(lhs))
        n !== nothing && haskey(couplings, n) && push!(touched, n)
        _walk_all(rhs) do y
            m = leafname(y)
            m !== nothing && haskey(couplings, m) && !(m in touched) && push!(touched, m)
        end
        isempty(touched) && continue
        throw(
            PottsCompileError(
                "component `$(comp.name)`: the MTK binding `$lhs = $rhs` touches the " *
                    "coupled " *
                    "parameter$(length(touched) > 1 ? "s" : "") " *
                    "$(join(("`$c`" for c in touched), ", ")) (`@equations " *
                    "$(first(touched)) ~ …`); a coupled parameter has no " *
                    "value of its own for MTK to bind with. Write the expression inline " *
                    "in the component's equations instead, or give a plain value"
            )
        )
    end
    return nothing
end

# Any other binding PottsDynamics reads (D-133): PottsDynamics does not run MTK
# initialization, so it evaluates a value given as an expression of the component's
# parameters itself (`k2 = 2k`, a computed parameter; `y(t) = 2k` or
# `initial_conditions = [y => 2k]`, a continuous unknown's default), and rejects any other
# expression (one that reads an unknown, a discrete `X(t) = !Y`) here, naming the component,
# instead of failing later as a missing value or an unknown symbol. Only bindings of what
# PottsDynamics reads count: unknowns, parameters, symbols the equations or observed
# expressions read, and (discrete) the nodes, which are observed. A binding of a continuous
# observed variable (its equation gives its value) or of an unused parameter stays ignored,
# unless the model reads it (`comp.k2`): `unread` collects namespaced name → error for that.
function _reject_bindings(comp, cs, discrete::Bool, unread = Dict{Symbol, String}())
    used = Set{Any}()
    function use(y)
        y = _unwrap(y)
        push!(used, y)
        # `z[1]` reads `z`
        iscall(y) && operation(y) === getindex && push!(used, _unwrap(arguments(y)[1]))
        return nothing
    end
    foreach(use, ModelingToolkitBase.unknowns(cs))
    foreach(use, ModelingToolkitBase.parameters(cs))
    for eq in ModelingToolkitBase.equations(cs)
        _walk_all(use, eq.lhs)
        _walk_all(use, eq.rhs)
    end
    observed = Set{Any}()
    for o in ModelingToolkitBase.observed(cs)
        discrete ? _walk_all(use, o.lhs) : push!(observed, _unwrap(o.lhs))
        _walk_all(use, o.rhs)
    end
    reads(x) = (u = _unwrap(x); u in used && !(u in observed))
    for (x, v) in ModelingToolkitBase.bindings(cs)
        u = _unwrap(x)
        if ismissing(SymbolicUtils.unwrap_const(_unwrap(v)))
            msg = "component `$(comp.name)`: `$x` is bound to `missing`, so MTK's \
                initialization would solve for its value, which PottsDynamics does not \
                run; give `$x` a value (for a Catalyst reaction network, convert it \
                without `remove_conserved = true`)"
            reads(x) && throw(PottsCompileError(msg))
            u in observed || (unread[Symbol(comp.name, :₊, _slot_name(u))] = msg)
            continue
        end
        # an expression of the component's parameters: a computed parameter (`k2 = 2k`) or
        # the initial value of a continuous unknown (`y(t) = 2k`), evaluated at build
        _reads_params_only(v) &&
            (ModelingToolkitBase.isparameter(u) || !discrete && !(u in observed)) &&
            continue
        msg = "component `$(comp.name)`: `$x` is bound to the expression `$v` (an MTK " *
            "binding), which reads more than the component's parameters; PottsDynamics " *
            "evaluates a binding of parameters (`k2 = 2k`, `y(t) = 2k`) when a problem " *
            "is built: give `$x` a value or an expression of parameters, or write the \
                expression inline in the component's equations"
        reads(x) && throw(PottsCompileError(msg))
        u in observed || (unread[Symbol(comp.name, :₊, _slot_name(u))] = msg)
    end
    for (x, v) in ModelingToolkitBase.initial_conditions(cs)
        w = _unwrap(v)
        w isa SymbolicUtils.BasicSymbolic && !SymbolicUtils.isconst(w) &&
            !(_reads_params_only(w) && !discrete) && reads(x) && throw(
            PottsCompileError(
                "component `$(comp.name)`: the initial value `$x => $v` is an expression " *
                    "that reads more than the component's parameters; PottsDynamics " *
                    "evaluates an initial value of parameters (`y => 2k`) when a problem \
                        is built (it does not run MTK initialization)"
            )
        )
    end
    return nothing
end
# whether an MTK expression reads parameters only (no unknown, no time)
function _reads_params_only(v)
    (
        vs = Symbolics.get_variables(_unwrap(v));
        all(u -> ModelingToolkitBase.isparameter(_unwrap(u)), vs)
    )
end

_kind_in(kinds) = foldl(|, [B.kind == k for k in kinds])

function _fixpoint(f, x; n = 32)
    for _ in 1:n
        y = f(x)
        isequal(y, x) && return y
        x = y
    end
    throw(PottsCompileError("component observed equations are cyclic"))
end

# Substitute leaves that are MTK variables of components (no PottsDynamics metadata) by
# name. `Pre(x)` of such a leaf is substituted whole (`substitute` does not enter
# operators): `Pre(names[x])`, or, for a discrete slot (`slots`), `names[x]` itself — a slot
# changes only at its tick, and a tick reads every slot's pre-tick value (Jacobi, D-077), so
# `Pre(x)` is `x` wherever it is read, and lowers to the same code.
function _substitute_names(x, names, slots = ())
    u = _unwrap(x)
    u isa SymbolicUtils.BasicSymbolic || return x
    sub = Dict{Any, Any}()
    _walk_all(u) do y
        if iscall(y) && operation(y) isa ModelingToolkitBase.Pre
            a = arguments(y)[1]
            n = _mtkname(a)
            if n !== nothing && haskey(names, n)
                sub[y] = if n in slots
                    names[n]
                else
                    _unwrap(ModelingToolkitBase.Pre(Symbolics.wrap(names[n])))
                end
            else                                        # `Pre` of an expression: inside it
                b = _substitute_names(a, names, slots)
                b === a || (sub[y] = _unwrap(ModelingToolkitBase.Pre(Symbolics.wrap(b))))
            end
            return
        end
        n = _mtkname(y)
        n !== nothing && haskey(names, n) && (sub[y] = names[n])
    end
    isempty(sub) && return x
    return _unwrap(Symbolics.substitute(u, sub; fold = Val(false)))
end

# Like `_walk`, but also inside scoped variables' calls (`clock₊m(t)` is a call of `t`).
function _walk_all(f, x)
    x = _unwrap(x)
    x isa SymbolicUtils.BasicSymbolic || return
    f(x)
    iscall(x) && foreach(a -> _walk_all(f, a), arguments(x))
    return
end

# ---------------------------------------------------------------------------------------
# Discrete-time components (D-065 Q9)

"""
Whether an MTK system is discrete-time: it uses `Shift`, `Sample` or `Hold`, or a clocked
variable.
"""
function _is_discrete(sys)
    found = Ref(false)
    for eq in ModelingToolkitBase.equations(sys), side in (eq.lhs, eq.rhs)
        _walk_all(side) do y
            iscall(y) &&
                operation(y) isa
                Union{
                ModelingToolkitBase.Shift, ModelingToolkitBase.Sample,
                ModelingToolkitBase.Hold,
            } &&
                (found[] = true)
            SymbolicUtils.getmetadata(
                y, ModelingToolkitBase.VariableTimeDomain,
                nothing
            ) ===
                nothing || (found[] = true)
        end
    end
    return found[]
end

function _has_operator(x, ::Type{O}) where {O}
    (
        found = Ref(false);
        _walk_all(y -> (iscall(y) && operation(y) isa O && (found[] = true)), x); found[]
    )
end

"""
`mtkcompile` of a discrete component, rejecting what the lowering cannot honor first. MTK
failures become `ArgumentError`s naming the component.
"""
function _compile_discrete(comp)
    eqs = ModelingToolkitBase.equations(comp.system)
    # Sample/Hold first: they come with D(x)
    for eq in eqs, side in (eq.lhs, eq.rhs)
        _has_operator(side, Union{ModelingToolkitBase.Sample, ModelingToolkitBase.Hold}) &&
            throw(
            PottsCompileError(
                "component `$(comp.name)`: `Sample`/`Hold` are not supported " *
                    "(ModelingToolkitBase has no clock partitioning); couple a " *
                    "continuous and a discrete component with `@equations` instead (the \
                        discrete one samples at its tick, the continuous one holds the \
                        latest tick); got $eq"
            )
        )
    end
    for eq in eqs, side in (eq.lhs, eq.rhs)
        _has_operator(side, Differential) && throw(
            PottsCompileError(
                "component `$(comp.name)`: a discrete (clocked, `Shift`) component " *
                    "cannot also have `D(x)` equations (hybrid systems are not " *
                    "supported); make two components, one continuous and one discrete, \
                        coupled with `@equations`; got $eq"
            )
        )
    end
    return _mtk_compile_call(ModelingToolkitBase.mtkcompile, comp)
end

# ModelingToolkit's compile of a discrete component. Only errors ModelingToolkit raises
# become `PottsCompileError`s naming the component: an error raised in PottsDynamics' own
# code (a unit-check hook of an extension runs inside MTK's compile) is a PottsDynamics bug
# and propagates unchanged.
function _mtk_compile_call(compile::F, comp) where {F}
    try
        return compile(comp.system)
    catch e
        (isfatal(e) || e isa Union{ArgumentError, PottsCompileError}) && rethrow()
        _raised_in_potts(catch_backtrace()) && rethrow()
        hint = if nameof(typeof(e)) === :ExtraVariablesSystemException
            "every discrete variable needs an update `x(k) ~ …`; "
        else
            ""
        end
        throw(
            PottsCompileError(
                "component `$(comp.name)`: $(hint)ModelingToolkit cannot compile this \
                    discrete system: " *
                    first(sprint(showerror, e), 600)
            )
        )
    end
end

# Whether the innermost frame of `bt` outside Julia's Base and standard library is
# PottsDynamics code (its `src/` or `ext/`): where the error was raised, as opposed to
# inside ModelingToolkit. This is who raised it, not whose bug it is: a PottsDynamics misuse
# that SymbolicUtils or MTK rejects is relabelled. Julia records stdlib frames under the
# build machine's path.
function _raised_in_potts(bt)
    own = (joinpath(pkgdir(@__MODULE__), "src"), joinpath(pkgdir(@__MODULE__), "ext"))
    for fr in stacktrace(bt)
        m = parentmodule(fr)
        (m === Base || m === Core) && continue
        file = String(fr.file)
        (
            isabspath(file) && !startswith(file, Sys.STDLIB) &&
                !occursin(joinpath("share", "julia", "stdlib", ""), file)
        ) || continue    # Base (inlined), stdlib
        return any(d -> startswith(file, joinpath(d, "")), own)
    end
    return false
end

"""
The tick of a compiled discrete component `cs`: its slots (every discrete variable, then
each lag that is itself the source of an older lag), the new value of each slot as an MTK
expression of lag unknowns and parameters, which slot each lag unknown reads (`lags`), and
its clock as a cadence in MCS (`every`, `offset`).
"""
function _discrete_plan(comp, cs, mcs_duration)
    name = comp.name
    unk = Set{Any}(_unwrap(u) for u in ModelingToolkitBase.unknowns(cs))
    src = Dict{Any, Any}()                               # lag unknown → what it will hold
    for eq in ModelingToolkitBase.equations(cs)
        l = _unwrap(eq.lhs)
        (
            iscall(l) && operation(l) isa ModelingToolkitBase.Shift &&
                operation(l).steps == 1 && arguments(l)[1] in unk
        ) || throw(
            PottsCompileError(
                "component `$name`: `$eq` is not an explicit discrete update " *
                    "(`x(k) ~ f(x(k - 1), …)`): an implicit rule or an algebraic loop of \
                        same-step reads"
            )
        )
        src[arguments(l)[1]] = _unwrap(eq.rhs)
    end
    for u in unk
        haskey(src, u) ||
            throw(PottsCompileError("component `$name`: unknown `$u` has no update"))
    end
    obs = [
        o
            for o in ModelingToolkitBase.observed(cs)
            if !SymbolicUtils.is_array_shape(SymbolicUtils.shape(_unwrap(o.lhs)))
    ]
    obsd = Dict{Any, Any}(_unwrap(o.lhs) => _unwrap(o.rhs) for o in obs)
    function expand(x)
        return _fixpoint(
            y -> _unwrap(Symbolics.substitute(y, obsd; fold = Val(false))),
            _unwrap(x)
        )
    end
    slots = Any[]
    rules = Any[]
    # slots in name order: the generated code does not depend on MTK's observed order (a
    # tick computes every new value before writing any, so the order has no other effect)
    for o in sort(obs; by = o -> string(_slot_name(o.lhs)))
        x = _unwrap(o.lhs)
        r = expand(o.rhs)
        SymbolicUtils.symtype(x) <: Bool && !(SymbolicUtils.symtype(r) <: Bool) && throw(
            PottsCompileError(
                "component `$name`: the Bool node `$x` has the non-Bool rule `$r`; write " *
                    "a Bool expression (`&`, `|`, `!`, `xor`, comparisons, `ifelse` of \
                        Bools) or declare the node Real"
            )
        )
        push!(slots, x)
        push!(rules, r)
    end
    slot_of = Dict{Any, Int}(x => j for (j, x) in enumerate(slots))
    # a lag of a lag keeps its own slot
    for (ℓ, v) in sort!(collect(src); by = p -> string(_slot_name(p.first)))
        if v in unk && !haskey(slot_of, v)
            push!(slots, v)
            slot_of[v] = length(slots)
            # the older lag takes its source's pre-tick value
            push!(rules, v)
        end
    end
    lags = Pair{Any, Int}[]
    for (ℓ, v) in src
        haskey(slot_of, v) ||
            throw(PottsCompileError("component `$name`: the lag `$ℓ` holds `$v`, which is \
                not a discrete variable"))
        push!(lags, ℓ => slot_of[v])
    end
    standins = [
        if SymbolicUtils.symtype(x) <: Bool
            v -> _unwrap(_nonzero(Symbolics.wrap(v)))
        else
            identity
        end for x in slots
    ]
    every, offset = _clock_cadence(comp, cs, slots, mcs_duration)
    return (; slots, rules, lags, standins, every, offset)
end

# the default of a slot: its own, or its entry in the default of its array variable (G11)
function _element_default(ics, x)
    function const_of(y)
        v = get(ics, _unwrap(y), nothing)
        return if v === nothing
            nothing
        else
            (
                w = _unwrap(v);
                SymbolicUtils.isconst(w) ? SymbolicUtils.unwrap_const(w) : nothing
            )
        end
    end
    v = const_of(x)
    v isa Real && return Float64(v)
    u = _unwrap(x)
    (iscall(u) && operation(u) === getindex) || return nothing
    a = const_of(arguments(u)[1])
    idx = [SymbolicUtils.unwrap_const(_unwrap(i)) for i in arguments(u)[2:end]]
    return if a isa AbstractArray && all(i -> i isa Integer, idx)
        Float64(a[idx...])
    else
        nothing
    end
end

# the Potts variable behind a slot's stand-in (`_nonzero(grn₊A)` → `grn₊A`)
function _standin_var(x)
    (u = _unwrap(x); iscall(u) && operation(u) === _nonzero ? _unwrap(arguments(u)[1]) : u)
end

# `x` with the symtype of the MTK quantity it replaces (G7: a Real leaf cannot stand in for
# a Bool one)
function _as_symtype(x, ::Type{S}) where {S}
    s = x isa SymbolicUtils.BasicSymbolic ? SymbolicUtils.symtype(x) : typeof(x)
    S <: Bool && !(s <: Bool) && return _unwrap(_nonzero(Symbolics.wrap(x)))
    !(S <: Bool) && s <: Bool && return _unwrap(ifelse(Symbolics.wrap(x), 1.0, 0.0))
    return x
end

"""
The tick cadence of a discrete component: `ShiftIndex(t, 0)` (an `IntegerSequence`) ticks
after every MCS; `Clock(dt; phase)` at MTK clock times `t = phase + k·dt` (`t = 0` is the
initial state), i.e. after MCS `m` when `(m + 1 - offset) % every == 0`,
`every = dt / mcs_duration` and `offset = phase / mcs_duration` whole numbers of MCS.
"""
function _clock_cadence(comp, cs, slots, mcs_duration)
    clocks = Any[]
    for x in Iterators.flatten((ModelingToolkitBase.unknowns(cs), slots))
        d = SymbolicUtils.getmetadata(
            _unwrap(x), ModelingToolkitBase.VariableTimeDomain,
            nothing
        )
        d === nothing || any(c -> isequal(c, d), clocks) || push!(clocks, d)
    end
    length(clocks) <= 1 || throw(
        PottsCompileError(
            "component `$(comp.name)`: several clocks ($(join(clocks, ", "))); " *
                "a discrete component has one clock (put each clock in its own component)"
        )
    )
    isempty(clocks) && return 1, 0
    c = only(clocks)
    c isa ModelingToolkitBase.IntegerSequence && return 1, 0
    c isa SciMLBase.Clocks.PeriodicClock || throw(
        PottsCompileError(
            "component `$(comp.name)`: clock $c is not supported; use `ShiftIndex(t, 0)` " *
                "(one tick per MCS) or `ShiftIndex(Clock(n * mcs_duration))`"
        )
    )
    function whole(x)
        r = round(x)
        return isapprox(x, r; rtol = 1.0e-9, atol = 1.0e-12) ? Int(r) : nothing
    end
    n = whole(Float64(c.dt) / Float64(mcs_duration))
    (n === nothing || n < 1) && throw(
        PottsCompileError(
            "component `$(comp.name)`: the clock period $(c.dt) is not a whole number of \
                MCS (mcs_duration = $mcs_duration)"
        )
    )
    o = whole(Float64(c.phase) / Float64(mcs_duration))
    (o === nothing || !(0 <= o < n)) && throw(
        PottsCompileError(
            "component `$(comp.name)`: the clock phase $(c.phase) must be a whole number \
                of MCS in [0, period)"
        )
    )
    return n, o
end
