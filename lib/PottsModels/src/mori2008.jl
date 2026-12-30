# Mori, Jilkine & Edelstein-Keshet (2008), Biophys. J. 94, 3684: wave pinning, here in one
# cell of a cellular Potts model. The PDE of the active form, the model, its start, and the
# predictions of the front position that the runs are compared with.

# Eq. 5a with the kinetics of Eq. 3 as a plain MTK `PDESystem`. `b` is one number for the
# cell (the paper's average of Eq. 5b), and `Da` is 0 outside the cell: the harmonic mean on
# a face then closes the cell edge (Eq. 6).
module MoriFields
    using PottsDynamics.ModelingToolkitBase: PDESystem, Differential, @variables,
        @parameters, t_nounits as t
    using PottsDynamics.LatticePDE: DivKGrad, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables active(..) pool(..) [input = true] Da(..) [input = true]

    function active_form(lattice, spacing)
        @parameters k₀ = 0.067 γ = 1.0 K = 1.0 δ = 1.0
        A, B, D = active(t, x, y), pool(t, x, y), Da(t, x, y)
        eq = Dt(A) ~ DivKGrad(:harmonic)(D, A) + B * (k₀ + γ * A^2 / (K^2 + A^2)) - δ * A
        dom = lattice_domain(t, (x, y), lattice; spacing)
        return PDESystem(
            [eq], [active(0, x, y) ~ 0.0], dom, [t, x, y], [A, B, D], [k₀, γ, K, δ];
            name = :active_form
        )
    end
end

"""
    MoriWavePinning(; name, lattice = (56, 56), spacing = 0.25, duration = 5.0,
        conserved = true, D_a = 0.1, b_fixed = 2.0, V₀ = 1257.0, λ = 1.0, J = 4.0, T = 8.0,
        k₀ = 0.067, γ = 1.0, K = 1.0, δ = 1.0)

Build the wave-pinning model of cell polarity of Mori, Jilkine and Edelstein-Keshet (2008)
inside one cell: a slow active form spreads as a front and stops when the shared pool of the
fast inactive form is used up.

Lengths are in μm and times in s. The concentrations have the unit in which `K = 1`.

- **Active form**, the field `active`, the paper's `a` (Eqs 3 and 5a).
  `∂a/∂t = ∇·(D_a ∇a) + b (k₀ + γ a² / (K² + a²)) − δ a` inside the cell, with no flux
  through its edge.
- **Inactive form**, the cell variable `inactive`, the paper's `b`. One value per cell,
  `b = (amount − ∑a) / volume`, computed again before every substep. This is the paper's
  limit of a large `D_b`, "replacing Eq. 5b by the average value of b". `amount` is the
  total of both forms over the sites of the cell (Eq 7).
- **Control.** `conserved = false` holds `b` at `b_fixed` instead.
- **Cell.** The kind `disc` is frozen: its shape never changes. The kind `cell` moves by
  copies, with `λ (volume − V₀)²`, a contact energy `J` with the medium, and one piece. A
  site that it gains takes `active` from the source site of the copy.

Choices of this model, not of the paper:
- the paper's domain is a segment of 10 μm. Here it is a disc of that diameter;
- the paper has no copies, so `λ`, `J`, `T` and `duration` are not from it;
- `D_a = 0.1` is the printed value. Curves digitized from Fig 2 fit `D_a = 0.01` instead.

Solve with `field_solver = ExplicitEuler(; substeps = 100)`, which is 0.05 s per substep. The
front should have at least 5 sites across its 10–90 % width, so `spacing ≤ 1.1 √D_a`. The
lattice itself holds a front of 1.6 sites.

# Keywords
- `name::Symbol`: the system name (`@named` passes it).
- `lattice = (56, 56)`: the lattice size (structural), see [`mori_dims`](@ref).
- `spacing = 0.25`: the lattice spacing, in μm (structural).
- `duration = 5.0`: the time of one MCS, in s (structural).
- `conserved = true`: `false` holds the inactive form at `b_fixed` (structural).
- `D_a = 0.1`: the diffusivity of the active form, in μm²/s.
- `b_fixed = 2.0`: the inactive form of the control.
- `V₀ = 1257.0`, `λ = 1.0`: the target volume in sites and its strength (`cell` only).
- `J = 4.0`: the contact energy between `cell` and the medium.
- `T = 8.0`: the Metropolis temperature.
- `k₀ = 0.067`, `γ = 1.0`, `δ = 1.0`: the rates of Eq 3, in 1/s, and `K = 1.0`.

# Returns
- `PottsSystem`: the model.

# Examples
```julia
using PottsModels, PottsDynamics
@named polarity = MoriWavePinning()
prob = PottsProblem(
    polarity, mori_state(polarity), (0, 60);
    field_solver = ExplicitEuler(; substeps = 100)
)
sol = solve(prob, SequentialCPM(); saveat = 12)
```

# References
- Mori, Jilkine & Edelstein-Keshet, Biophys. J. 94, 3684 (2008).

See also [`mori_state`](@ref), [`mori_front`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
@potts_model MoriWavePinning begin
    @structural_parameters begin
        lattice = (56, 56)
        spacing = 0.25                             # μm
        duration = 5.0                             # s per MCS
        conserved = true
    end
    @kinds medium disc[frozen] cell
    @parameters begin
        D_a = 0.1                                  # μm²/s
        b_fixed = 2.0
        V₀ = 1257.0
        λ = 1.0
        J = 4.0
        T = 8.0
    end
    @variables begin
        amount(cell) = 0.0                         # both forms, over the sites (Eq 7)
        inactive(cell)                             # b
    end
    @lattice Lattice(lattice; spacing = (spacing, spacing), neighborhood = Moore(1))
    @neighborhoods proposal = VonNeumann(1)
    @fields active = MoriFields.active_form(lattice, spacing) ( # Eqs 3 and 5a
        pool => inactive[owner], Da => ifelse(owner != 0, D_a, 0.0),
    )
    @equations inactive ~ conserved ? (amount - integral(active)) / volume : b_fixed
    @energy begin
        cells(cell) => λ * (volume - V₀)^2
        contacts => J * (kind != neighbor_kind)
    end
    @constraint connectivity(cell)
    @on_copy active[target] ~ ifelse(new != 0, active[source], 0.0)
    @sweep Metropolis(; temperature = T, mcs_duration = duration)
end

"""
    mori_dims(; radius = 5.0, spacing = 0.25) -> (n, n)

Return a lattice size for a [`MoriWavePinning`](@ref) cell of `radius` μm, with 8 free sites
on each side.

# Examples
```jldoctest
julia> using PottsModels

julia> mori_dims()
(56, 56)
```

See also [`mori_state`](@ref).
"""
function mori_dims(; radius::Real = 5.0, spacing::Real = 0.25)
    n = 2 * (ceil(Int, radius / spacing) + 8)
    return (n, n)
end

"""
    mori_state(sys; total = 2.2683312, front = 1.0, radius = 5.0, moving = false)
        -> [ownership => σ, kind => kinds, :active => a, :amount => [M], :V₀ => n]

Return a round cell with a straight front as the start of [`MoriWavePinning`](@ref).

The active form has its two resting values at the critical `b` (Eq 11): the high one where
`x > front`, and the low one elsewhere. This start is a choice of the model. The paper starts
from the low value and applies a stimulus.

# Keywords
- `total = 2.2683312`: the mean of `a + b` over the cell, the paper's `C / L`.
- `front = 1.0`: the position of the front, in μm from the center. Two values that end in the
  same state show that a run is equilibrated.
- `radius = 5.0`: the radius of the cell, in μm.
- `moving = false`: `true` gives the kind `cell`, which moves by copies, and `false` the
  frozen kind `disc`.

Throws an `ArgumentError` when the cell does not fit on the lattice.

# Examples
```julia
sys = MoriWavePinning(; name = :polarity)
op = mori_state(sys; total = 2.45, front = -1.0)
```

See also [`mori_front`](@ref).
"""
function mori_state(
        sys; total::Real = 2.2683312, front::Real = 1.0, radius::Real = 5.0,
        moving::Bool = false
    )
    lat = PottsDynamics.lattice(sys)
    (n1, n2), h = lat.dims, lat.spacing[1]
    2 * radius / h <= min(n1, n2) - 4 || throw(
        ArgumentError(
            "mori_state: a cell of radius $radius μm does not fit on a $(n1)×$(n2) \
                lattice of spacing $h μm; use a larger lattice (`mori_dims`)"
        )
    )
    c1, c2 = n1 ÷ 2, n2 ÷ 2
    σ = Int32[
        h * hypot(i - c1, j - c2) <= radius + 1.0e-9 ? 1 : 0 for i in 1:n1, j in 1:n2
    ]
    low, _, high = _mori_rest(_mori_critical())
    a = [
        σ[i, j] == 0 ? 0.0 : h * (i - c1) > front ? high : low for i in 1:n1, j in 1:n2
    ]
    n = count(==(1), σ)
    return [
        ownership => σ, kind => [moving ? :cell : :disc], :active => a,
        :amount => [float(total) * n], :V₀ => float(n),
    ]
end

# ---------------------------------------------------------------------------------------
# Predictions, with the paper's rates (K = γ = δ = 1)

const _MORI_K0 = 0.067

# the resting values a₋ < a_T < a₊ at `b`: the roots of a³ − (1 + k₀) b a² + a − k₀ b, or
# `nothing` when only one is real
function _mori_rest(b)
    c = (1 + _MORI_K0) * b / 3
    p, q = 1 - 3 * c^2, c - 2 * c^3 - _MORI_K0 * b
    (p < 0 && 4 * p^3 + 27 * q^2 < 0) || return nothing
    r, θ = 2 * sqrt(-p / 3), acos(clamp(3 * q / (2 * p) * sqrt(-3 / p), -1, 1)) / 3
    return (
        c + r * cos(θ - 4 * pi / 3), c + r * cos(θ - 2 * pi / 3), c + r * cos(θ),
    )
end
# ∫ f da
_mori_potential(a, b) = b * (_MORI_K0 * a + a - atan(a)) - a^2 / 2
# the zero of an increasing function
function _bisect(f::F, lo, hi) where {F}
    for _ in 1:80
        mid = (lo + hi) / 2
        f(mid) > 0 ? (hi = mid) : (lo = mid)
    end
    return (lo + hi) / 2
end
# Eq 11: ∫ f da = 0 between the two stable values. Both ends of the bracket are bistable.
function _mori_critical()
    return _bisect(1.75, 2.0) do b
        low, _, high = _mori_rest(b)
        _mori_potential(high, b) - _mori_potential(low, b)
    end
end

# A circular arc that meets the edge of a disc of radius 1 at right angles and cuts off the
# fraction φ: its curvature, positive when the part φ is convex, and its length
function _mori_arc(φ)
    φ > 0.5 && return (x = _mori_arc(1 - φ); (; curvature = -x.curvature, x.length))
    segment(α) = α - sin(α) * cos(α)
    α = _bisect(1.0e-6, pi / 2 - 1.0e-9) do α
        (segment(α) + segment(pi / 2 - α) * tan(α)^2) / pi - φ
    end
    return (; curvature = cot(α), length = 2 * tan(α) * (pi / 2 - α))
end

"""
    mori_front(total; D_a = 0.1, radius = 5.0)
        -> (; sharp, arc, wide, b_c, b_arc, a_low, threshold, a_high, width)

Return the predicted position of the pinned front of [`MoriWavePinning`](@ref) in a disc, as
the active fraction of its area. No value is fitted.

# Arguments
- `total::Real`: the mean of `a + b` over the cell, the paper's `C / L`.

# Keywords
- `D_a = 0.1`: the diffusivity of the active form, in μm²/s.
- `radius = 5.0`: the radius of the disc, in μm.

# Returns
- `sharp`: Eq 12 of the paper, for a straight and sharp front at `b = b_c`. Outside `[0, 1]`
  no front is pinned.
- `arc`: a sharp front that is a circular arc and meets the edge at a right angle. An arc of
  curvature `κ` rests at `b_arc = b_c + D_a κ / c′(b_c)`, with `c` the front speed of Eq 10.
  It is solved together with the total, with the resting values at `b_arc`.
- `wide`: `arc` with the finite width of the front: the profile holds less of the active form
  than a step at the threshold does.
- `b_c`, `b_arc`: the inactive form of a straight front (Eq 11) and of `arc`.
- `a_low`, `threshold`, `a_high`: the resting values `a₋`, `a_T` and `a₊` at `b_c`.
- `width`: the 10–90 % width of a straight front, in μm.

`arc`, `b_arc` and `wide` are `NaN` where the equations have no stable solution. The rates
are those of the paper.

# Examples
```jldoctest
julia> using PottsModels

julia> p = mori_front(2.2683312);

julia> round.((p.sharp, p.arc, p.wide, p.b_c); digits = 3)
(0.305, 0.287, 0.307, 1.802)
```

See also [`mori_state`](@ref).
"""
function mori_front(total::Real; D_a::Real = 0.1, radius::Real = 5.0)
    b_c = _mori_critical()
    low, mid, high = _mori_rest(b_c)
    # da/dn of the resting front, from its first integral
    slope(a) = sqrt(
        max(0.0, 2 / D_a * (_mori_potential(low, b_c) - _mori_potential(a, b_c)))
    )
    function over(f::F, from, to; n = 20_000) where {F}
        h = (to - from) / n
        return h * sum(f(from + (i - 0.5) * h) for i in 1:n)
    end
    # c′(b_c), from Eq 10
    source(a) = _MORI_K0 * a + a - atan(a)
    speed = (source(high) - source(low)) / over(slope, low, high)
    # the active form of the profile less that of a step at the threshold, per length
    excess = over(a -> (a - low) / slope(a), low, mid) +
        over(a -> (a - high) / slope(a), mid, high)
    tenth = (high - low) / 10
    width = over(a -> 1 / slope(a), low + tenth, high - tenth)

    function balance(φ, share)          # the total of a front at φ, and its b
        front = _mori_arc(φ)
        b = b_c + D_a * front.curvature / (radius * speed)
        rest = _mori_rest(b)
        rest === nothing && return (NaN, b)
        mean = rest[1] + φ * (rest[3] - rest[1])
        return (b + mean + share * excess * front.length / (pi * radius), b)
    end
    # stable fronts: the total grows with φ
    function solve_front(share)
        φs = 0.01:0.01:0.99
        totals = [balance(φ, share)[1] for φ in φs]
        k = findfirst(i -> totals[i] <= total < totals[i + 1], 1:(length(φs) - 1))
        k === nothing && return NaN
        return _bisect(φ -> balance(φ, share)[1] - total, φs[k], φs[k + 1])
    end
    arc = solve_front(0)
    return (;
        sharp = (total - b_c - low) / (high - low), arc, wide = solve_front(1),
        b_c, b_arc = isnan(arc) ? NaN : balance(arc, 0)[2],
        a_low = low, threshold = mid, a_high = high, width,
    )
end
