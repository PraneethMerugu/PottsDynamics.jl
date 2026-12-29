# `Rosenbrock23` for cell and model ODEs: the method of Shampine and Reichelt (The MATLAB
# ODE Suite, SIAM J. Sci. Comput. 18, 1997, `ode23s`) with step-size control, written out as
# scalar code of the phase. The Jacobian is the symbolic derivative of the rates, and the
# LU factorization skips the entries that are zero by structure. No matrix, no array and no
# type of a kernel holds model content (D-046).

# The derivatives of the rates (already on the locals `vs`): `J[i, j]` of rate `i` by
# `vs[j]`, and the time derivative `dt[i]`. A call that Symbolics cannot see into (a gather,
# a fold, a read of another cell, a draw) is a constant of the step when it reads no unknown
# and no time. `shown`: the text of each of `vs` in the messages of a site ODE.
function _rate_derivatives(names, rates, vs; shown = nothing)
    time = _unwrap(B.time)
    held = Dict{Any, Any}()                            # opaque call → its placeholder
    back = Dict{Any, Any}()
    function hold(x, i)
        x = _unwrap(x)
        (x isa SymbolicUtils.BasicSymbolic && iscall(x) && info(x) === nothing) ||
            return nothing
        if _template_op(operation(x))
            foreach(a -> hold(a, i), arguments(x))
        elseif !haskey(held, x)
            _walk(x) do y
                (any(v -> isequal(v, y), vs) || isequal(y, time)) &&
                    _no_derivative(names[i], x, vs, shown)
            end
            s = _sym(Symbol(:held_, length(held) + 1))
            held[x] = _unwrap(s)
            back[_unwrap(s)] = x
        end
        return nothing
    end
    foreach(((i, r),) -> hold(r, i), enumerate(rates))
    plain = Any[
        isempty(held) ? _unwrap(r) :
            _unwrap(Symbolics.substitute(r, held; fold = Val(false))) for r in rates
    ]
    function derivative(i, v)
        d = try
            _unwrap(Symbolics.derivative(Symbolics.wrap(plain[i]), Symbolics.wrap(v)))
        catch e
            e isa Union{ArgumentError, ErrorException, MethodError} || rethrow()
            _no_derivative(names[i], rates[i], vs, shown)
        end
        _walk_all(d) do y
            iscall(y) && operation(y) isa Differential &&
                _no_derivative(names[i], rates[i], vs, shown)
        end
        return isempty(back) ? d :
            _unwrap(Symbolics.substitute(d, back; fold = Val(false)))
    end
    return Any[derivative(i, v) for i in eachindex(rates), v in vs],
        Any[derivative(i, time) for i in eachindex(rates)]
end
# (`name`: an unknown, or the text of another expression)
function _no_derivative(name, x, vs, shown)
    what = name isa Symbol ? "the rate of `$name`" : name
    shown === nothing || _no_site_derivative(what, x, vs, shown)
    throw(
        ArgumentError(
            "`Rosenbrock23` needs the derivative of $what, and \
                `$(_key_string(x))` has none in the unknowns or the time: use \
                `Adaptive(alg)`, `PottsDynamics.RK4(; substeps)`, or register the \
                derivative of the function with `Symbolics.@register_derivative`"
        )
    )
end

"""
Which unknowns `vs` each rate reads (`[i, j]`: rate `i` reads `vs[j]`), by occurrence. The
Jacobian does not tell: the derivative of `floor(u)`, `sign(u)` or `u < 0.5` is 0.
"""
function _rate_reads(rates, vs)
    reads = falses(length(rates), length(vs))
    for (i, r) in enumerate(rates)
        _walk_all(r) do y
            j = findfirst(v -> isequal(v, y), vs)
            j === nothing || (reads[i, j] = true)
        end
    end
    return reads
end

"""The sets of unknowns whose rates do not read each other (`reads`: `_rate_reads`)."""
function _independent_blocks(reads)
    n = size(reads, 1)
    label = collect(1:n)
    for i in 1:n, j in 1:n
        reads[i, j] && label[i] != label[j] || continue
        a, b = minmax(label[i], label[j])
        replace!(label, b => a)
    end
    return [findall(==(l), label) for l in unique(label)]
end

# `W = I - γ h J` factored in place without pivoting, as code: `w_i_j` hold L below the
# diagonal and U above it, `d_i` the inverse pivots. `nz` is the structure, and takes the
# fill-in. (A zero or tiny pivot gives a step that is not finite or not accurate: the error
# control refuses it and `W` tends to `I` with the step size. A pivot that overflows has the
# inverse 0, which would hide the rate from the error estimate: such a step is refused.)
_w(i, j) = Symbol(:w_, i, :_, j)
_d(i) = Symbol(:d_, i)
# (`w` and `d` name the entries and the inverse pivots of another matrix)
function _lu_code!(code, nz; w::W = _w, d::D = _d) where {W, D}
    n = size(nz, 1)
    for k in 1:n
        push!(code, :($(d(k)) = inv($(w(k, k)))))
        for i in (k + 1):n
            nz[i, k] || continue
            push!(code, :($(w(i, k)) = $(w(i, k)) * $(d(k))))
            for j in (k + 1):n
                nz[k, j] || continue
                product = :($(w(i, k)) * $(w(k, j)))
                push!(
                    code, nz[i, j] ? :($(w(i, j)) = $(w(i, j)) - $product) :
                        :($(w(i, j)) = -$product)
                )
                nz[i, j] = true
            end
        end
    end
    return code
end
# the solution of `W x = r` in place of the locals `r`
function _lu_solve!(code, nz, r; w::W = _w, d::D = _d) where {W, D}
    n = length(r)
    for i in 1:n, j in 1:(i - 1)
        nz[i, j] && push!(code, :($(r[i]) = $(r[i]) - $(w(i, j)) * $(r[j])))
    end
    for i in n:-1:1
        for j in (i + 1):n
            nz[i, j] && push!(code, :($(r[i]) = $(r[i]) - $(w(i, j)) * $(r[j])))
        end
        push!(code, :($(r[i]) = $(r[i]) * $(d(i))))
    end
    return code
end

# The tolerances of `solver` against the rounding and the range of `T`
function _check_tolerances(solver::Rosenbrock23, T)
    solver.reltol >= 10 * eps(float(T)) || throw(
        ArgumentError(
            "`Rosenbrock23(; reltol = $(solver.reltol))` is below the rounding of `$T`: \
                use a larger `reltol` or `T = Float64`"
        )
    )
    # (a subnormal number is 0 on a GPU that flushes them)
    floatmin(float(T)) <= T(solver.abstol) < T(Inf) || throw(
        ArgumentError(
            "`Rosenbrock23(; abstol = $(solver.abstol))` is outside the range of `$T`: \
                use an `abstol` of at least `$(floatmin(float(T)))` or `T = Float64`"
        )
    )
    return nothing
end

# One MCS (`dt`) of error-controlled steps on locals `ys`, one loop per independent block of
# equations. `rates` are symbolic, on the locals `vs`; `low` lowers an expression.
function _rosenbrock_steps(
        solver::Rosenbrock23, T, dt, ys, names, rates, vs, low::F, status
    ) where {F}
    _check_tolerances(solver, T)
    J, Jt = _rate_derivatives(names, rates, vs)
    nonzero = [!SymbolicUtils._iszero(x) for x in J]
    lowered = Any[low(r) for r in rates]
    return Expr(
        :block, (
            _rosenbrock_block(
                solver, T, dt, ys[I], lowered[I], map(low, J[I, I]), nonzero[I, I],
                [SymbolicUtils._iszero(x) ? nothing : low(x) for x in Jt[I]], status
            ) for I in _independent_blocks(_rate_reads(rates, vs))
        )...
    )
end

# The derivative `x` as code of `T`, 0 where it is not finite or about to be
function _usable(T, x)
    x isa Number && return T(x)
    largest = inv(eps(float(T)))^2
    return :(
        let d = $T($x)
            abs(d) <= $largest ? d : $(zero(T))
        end
    )
end

function _rosenbrock_block(solver, T, dt, ys, rates, J, nonzero, Jt, status)
    n = length(ys)
    γ = T(1 / (2 + sqrt(2)))
    e₃₂ = T(6 + sqrt(2))
    rtol, atol = T(solver.reltol), T(solver.abstol)
    v(name) = [Symbol(name, :_, i) for i in 1:n]
    k1, k2, k3, f0, f1, f2, z, e = map(v, (:k1, :k2, :k3, :f0, :f1, :f2, :z, :e))
    at(time, args, values) = Expr(
        :let, Expr(:block, :(tt = $time), [:($(ys[i]) = $(args[i])) for i in 1:n]...),
        :(($((:($T($x)) for x in values)...),))
    )
    set(xs, value) = :(($(xs...),) = $value)
    # The entries of `W` and the time derivatives, at the start of the step. One that is
    # not finite (`√x` or `x^0.5` at 0), or so large that it is about to be (at
    # `x = 1e-300`), is taken as 0: it would hide the rate from the step and from its error
    # estimate. The method has order 2 with any matrix in the place of the Jacobian, so the
    # error control holds, and a system that is that stiff fails instead of standing still.
    usable(x) = _usable(T, x)
    entries = [(i, j) for i in 1:n for j in 1:n if i == j || nonzero[i, j]]
    function scaled(i, j)
        w = _w(i, j)
        return i == j ? :($w = $(one(T)) - $γ * h * $w) : :($w = -$γ * h * $w)
    end
    ts = [i for i in 1:n if Jt[i] !== nothing]
    step = Any[
        set(
            [_w(i, j) for (i, j) in entries],
            Expr(:tuple, (usable(J[i, j]) for (i, j) in entries)...)
        ),
        (scaled(i, j) for (i, j) in entries)...,
        (:($(Symbol(:ft_, i)) = $γ * h * $(usable(Jt[i]))) for i in ts)...,
    ]
    nz = [i == j || nonzero[i, j] for i in 1:n, j in 1:n]
    _lu_code!(step, nz)
    drift(i) = i in ts ? Symbol(:ft_, i) : nothing
    plus(x, i) = drift(i) === nothing ? x : :($x + $(drift(i)))
    # stage 1
    push!(step, set(f0, at(:tt, ys, rates)))
    append!(step, [:($(k1[i]) = $(plus(f0[i], i))) for i in 1:n])
    _lu_solve!(step, nz, k1)
    # stage 2
    middle = [:($(ys[i]) + h / 2 * $(k1[i])) for i in 1:n]
    push!(step, set(f1, at(:(tt + h / 2), middle, rates)))
    append!(step, [:($(k2[i]) = $(f1[i]) - $(k1[i])) for i in 1:n])
    _lu_solve!(step, nz, k2)
    append!(step, [:($(k2[i]) = $(k2[i]) + $(k1[i])) for i in 1:n])
    append!(step, [:($(z[i]) = $(ys[i]) + h * $(k2[i])) for i in 1:n])
    # the error estimate
    push!(step, set(f2, at(:(tt + h), z, rates)))
    append!(
        step, [
            :(
                $(k3[i]) = $(
                    plus(
                        :(
                            $(f2[i]) - $e₃₂ * ($(k2[i]) - $(f1[i])) -
                                2 * ($(k1[i]) - $(f0[i]))
                        ), i
                    )
                )
            ) for i in 1:n
        ]
    )
    _lu_solve!(step, nz, k3)
    append!(
        step, [
            :(
                $(e[i]) = abs(h / 6 * ($(k1[i]) - 2 * $(k2[i]) + $(k3[i]))) /
                    ($atol + $rtol * max(abs($(ys[i])), abs($(z[i]))))
            ) for i in 1:n
        ]
    )
    fold(f, xs) = foldl((a, b) -> Expr(:call, f, a, b), xs)
    # The first step size: the relative change of the fastest variable is about
    # `reltol^(1/3)`, and the whole MCS at a steady state
    first_step = [
        :(abs($(f0[i])) / max(abs($(ys[i])), $(T(solver.abstol / solver.reltol))))
            for i in 1:n
    ]
    # The shortest step, a few roundings of the time. At a jump of a rate the estimate asks
    # for less, which the time cannot resolve: such a step is taken when it is finite and
    # the solution is slow on it (`W` is close to `I`, so a stage is close to its rate).
    # Next to a pole of the solution it is not, and the run fails.
    shortest = T(dt * 8 * eps(float(T)))
    slow = [
        :(
            isfinite($(z[i])) & ($(_d(i)) != 0) &
                (abs($(k1[i]) - $(f0[i])) <= $(T(0.1)) * max(abs($(f0[i])), abs($(f2[i]))))
        ) for i in 1:n
    ]
    return quote
        t0 = $T(mcs) * $T($dt)
        tt = t0
        left = $T($dt)
        $(set(f0, at(:tt, ys, rates)))
        fastest = $(fold(:max, first_step))
        h = fastest > 0 ? min(left, $(T(0.8 * cbrt(solver.reltol))) / fastest) : left
        arrived = false
        for _ in 1:($(solver.maxiters))
            last = $(T(1.01)) * h >= left             # no sliver of a step at the end
            h = last ? left : h
            $(step...)
            # (false for a NaN, as `max` need not be)
            accepted = $(fold(:&, [:(($(e[i]) <= 1) & ($(_d(i)) != 0)) for i in 1:n]))
            if !accepted & (h <= $shortest)
                $(fold(:&, slow)) || break
                accepted = true
            end
            if accepted
                $(set(ys, Expr(:tuple, z...)))
                if last
                    arrived = true
                    break
                end
                left -= h
                tt = t0 + ($T($dt) - left)
            end
            grow = $(T(0.9)) * cbrt(inv($(fold(:max, e))))
            grow = isfinite(grow) ? clamp(grow, $(T(0.2)), $(T(5))) :
                accepted ? $(T(5)) : $(T(0.2))
            h = max(h * (accepted ? grow : min(grow, $(T(0.5)))), $shortest)
        end
        arrived || CorePotts.raise_status!($status, $(CorePotts.STATUS_ODE_STEPS))
    end
end
