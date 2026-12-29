# Directed migration of a polarized cell (Dal-Castel et al. 2025, Physica A 666:130524):
# the velocity components along and across the polarization and the drift speed (Eqs. 6, 7,
# 10), the polarization angle (Fig. 5), the MSD with a terminal ballistic regime and its
# fit (Eqs. 12-15), the autocorrelations (Eqs. 8, 9) and the displacement histograms in the
# laboratory and the cell frame (Fig. 11). Plain Julia on vectors of 2D points.

# The polarization series and tracks as vectors of 2-tuples, one per replicate.
function _polarized_series(Π, tracks, what)
    (isempty(Π) || isempty(tracks)) && throw(ArgumentError("$what: no series"))
    Ps = [_points2(p, what) for p in _series(Π)]
    Ts = [_points2(t, what) for t in _series(tracks)]
    length(Ps) == length(Ts) || throw(
        ArgumentError("$what: $(length(Ps)) polarization series for $(length(Ts)) tracks")
    )
    for (P, x) in zip(Ps, Ts)
        length(P) == length(x) ||
            throw(ArgumentError("$what: a polarization series has $(length(P)) samples, \
                its track $(length(x))"))
    end
    return Ps, Ts
end
_check_lag(lag, n, what) = 1 <= lag < n ||
    throw(ArgumentError("$what: lag $lag is outside 1:$(n - 1)"))
_along(a, d) = a[1] * d[1] + a[2] * d[2]
_across(a, d) = a[1] * d[2] - a[2] * d[1]       # along `a` turned by +90°

"""
    velocity_components(Π, tracks, lag; dt = 1.0)
        -> (; parallel, perpendicular, abs_parallel, abs_perpendicular, n)

Return the means of the velocity components along and across the polarization (Dal-Castel
et al. 2025, Eqs. 6 and 7), pooled over every start and every replicate.

With `V = (r(t + δ) − r(t))/δ`, `δ = lag·dt`, and `Π(t)` the polarization at the start of
the interval, the components are `V_∥ = V · Π/|Π|` and `V_⊥ = V · Π'/|Π|`, `Π'` the
polarization turned by +90°. The result holds `⟨V_∥⟩`, `⟨V_⊥⟩`, `⟨|V_∥|⟩` and `⟨|V_⊥|⟩`,
the four curves of Fig. 3. As `δ → 0`, `⟨V_∥⟩` tends to the drift speed `V_d` (Eq. 10),
while the two means of absolute values diverge for a track that is diffusive at short times.

A window whose `Π` is zero or not finite has no direction and is left out; `n` counts the
others.

# Arguments
- `Π`: the polarization series (2D vectors), one per track: a series or a vector of them.
- `tracks`: the tracks (2D points, unwrapped), as many samples as their `Π` series.
- `lag::Integer`: the interval in samples.

# Keywords
- `dt = 1.0`: the time between samples.

Throws an `ArgumentError` when the numbers of series or of samples differ, for a lag
outside `1:(n − 1)`, and for points that are not 2D.

# Returns
- `NamedTuple`: `(; parallel, perpendicular, abs_parallel, abs_perpendicular, n)`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> track = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)];

julia> v = velocity_components(fill((2.0, 0.0), 3), track, 1);

julia> (v.parallel, v.perpendicular, v.abs_perpendicular)
(1.0, 0.0, 1.0)
```

See also [`polarization_statistics`](@ref), [`chemotactic_efficiency`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function velocity_components(Π, tracks, lag::Integer; dt::Real = 1.0)
    what = "velocity_components"
    Ps, Ts = _polarized_series(Π, tracks, what)
    δ = lag * Float64(dt)
    n = 0
    s = (0.0, 0.0, 0.0, 0.0)
    for (P, x) in zip(Ps, Ts)
        _check_lag(lag, length(x), what)
        for k in 1:(length(x) - lag)
            m = hypot(P[k]...)
            (isfinite(m) && m > 0) || continue
            d = x[k + lag] .- x[k]
            a, b = _along(P[k], d) / (m * δ), _across(P[k], d) / (m * δ)
            s = s .+ (a, b, abs(a), abs(b))
            n += 1
        end
    end
    v = s ./ n
    return (;
        parallel = v[1], perpendicular = v[2], abs_parallel = v[3],
        abs_perpendicular = v[4], n,
    )
end

"""
    heading_histogram(Π; bins = 10, direction = (1.0, 0.0)) -> (; θ, density, bias, n)

Return the distribution of the polarization angle `θ` with respect to `direction`
(Dal-Castel et al. 2025, Sec. 3.0.4 and Fig. 5), pooled over every sample and replicate.

`θ ∈ [−π, π]` is the signed angle from `direction` to `Π`. `density` is normalized to 1
over the circle, so a flat distribution is `1/2π` in every bin; `θ` holds the bin centers.
`bias = ⟨cos θ⟩` is 0 for a flat distribution, 1 when `Π` always points along `direction`,
and −1 when it always points away from it. Samples with a zero or non-finite `Π` are left
out; `n` counts the others.

# Arguments
- `Π`: one polarization series (2D vectors) or a vector of them.

# Keywords
- `bins::Integer = 10`: the number of equal bins on `[−π, π]` (10 in Fig. 5).
- `direction = (1.0, 0.0)`: the direction of the gradient.

Throws an `ArgumentError` for no series, `bins < 1`, a zero `direction`, or points that are
not 2D.

# Returns
- `NamedTuple`: `(; θ, density, bias, n)`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> heading_histogram([(1.0, 0.0), (0.0, 2.0)]; bins = 4).bias
0.5
```

See also [`velocity_components`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function heading_histogram(Π; bins::Integer = 10, direction = (1.0, 0.0))
    what = "heading_histogram"
    isempty(Π) && throw(ArgumentError("$what: no series"))
    bins >= 1 || throw(ArgumentError("$what: bins must be at least 1, got $bins"))
    e = (Float64(direction[1]), Float64(direction[2]))
    hypot(e...) > 0 || throw(ArgumentError("$what: direction must not be zero"))
    counts = zeros(Int, bins)
    c, n = 0.0, 0
    for p in _series(Π), a in _points2(p, what)
        m = hypot(a...)
        (isfinite(m) && m > 0) || continue
        θ = atan(_across(e, a), _along(e, a))
        counts[clamp(floor(Int, (θ + π) / 2π * bins) + 1, 1, bins)] += 1
        c += cos(θ)
        n += 1
    end
    width = 2π / bins
    return (;
        θ = [-π + (k - 0.5) * width for k in 1:bins], density = counts ./ (n * width),
        bias = c / n, n,
    )
end

"""
    directed_furth_mean_squared_displacement(Δt, S, D, P, B) -> Vector{Float64}

Return the MSD of a persistent cell in a gradient (Dal-Castel et al. 2025, Eq. 14) at the
times `Δt`: the modified Fürth MSD plus a ballistic term,

    MSD(Δt) = 2D (Δt − P (1 − e^{−Δt/P})) + (2DS/(1 − S)) Δt + B Δt²

`√B` is the terminal speed `V_T`. At `B = 0` this is
[`furth_mean_squared_displacement`](@ref).

# Arguments
- `Δt`: the times.
- `S`, `D`, `P`: the parameters of the modified Fürth MSD, `0 ≤ S < 1`, `D ≥ 0`, `P > 0`.
- `B`: the ballistic coefficient, `B ≥ 0`.

Throws an `ArgumentError` for a parameter outside its range.

# Returns
- `Vector{Float64}`: the MSD at each time.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> directed_furth_mean_squared_displacement([2.0], 0.0, 0.0, 1.0, 0.25)
1-element Vector{Float64}:
 1.0
```

See also [`directed_furth_fit`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function directed_furth_mean_squared_displacement(Δt, S, D, P, B)
    B >= 0 || throw(
        ArgumentError(
            "directed_furth_mean_squared_displacement: B must be non-negative, got $B"
        )
    )
    return furth_mean_squared_displacement(Δt, S, D, P) .+ [B * t^2 for t in Δt]
end

"""
    directed_furth_fit(Δt, m) -> (; S, D, P, B, V_T, t_taxis, D_fast)

Fit the four-regime MSD ([`directed_furth_mean_squared_displacement`](@ref)) to an MSD `m`
at the times `Δt` (Dal-Castel et al. 2025, Eq. 14).

The fit minimizes the relative squared error `Σ((model − m)/m)²` over `D`, `D_fast`,
`B ≥ 0` and `P`. For a fixed `P` the model is linear in the other three, solved exactly
under the bounds; `P` runs over a 200-point logarithmic grid on `[Δt₁/10, Δt_end]`, refined
by golden section. The paper instead fits the regimes one after another by hand
(supplement, Sec. IV); it gives no fit ranges, so its values carry that choice.

The derived fields are the terminal speed `V_T = √B`, the taxis time
`t_taxis = 2D/(B(1 − S))` (Eq. 15; `Inf` at `B = 0`) and `D_fast = DS/(1 − S)`. Without a
gradient the fitted `B` is near 0. A `P` at either end of the grid means that the
persistence is not resolved. Use times that are spread evenly on a logarithmic scale, so
that every regime has weight.

# Arguments
- `Δt`: the times, positive, strictly increasing, at least 5 of them.
- `m`: the MSD, positive, as many values as `Δt`.

Throws an `ArgumentError` for fewer than 5 points, lengths that differ, and values that are
not finite and positive or times that are not increasing.

# Returns
- `NamedTuple`: `(; S, D, P, B, V_T, t_taxis, D_fast)`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> Δt = exp10.(0:0.1:5);

julia> m = directed_furth_mean_squared_displacement(Δt, 0.01, 1.7e-3, 2.8e3, 4.6e-8);

julia> isapprox(directed_furth_fit(Δt, m).V_T, sqrt(4.6e-8); rtol = 1.0e-4)
true
```

See also [`furth_fit`](@ref), [`chemotactic_efficiency`](@ref), [`optimal_interval`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function directed_furth_fit(Δt, m)
    what = "directed_furth_fit"
    t, y = collect(Float64, Δt), collect(Float64, m)
    length(t) == length(y) ||
        throw(ArgumentError("$what: Δt has $(length(t)) values, m $(length(y))"))
    length(t) >= 5 ||
        throw(ArgumentError("$what: at least 5 points are needed, got $(length(t))"))
    (all(isfinite, t) && t[1] > 0 && all(>(0), diff(t))) ||
        throw(ArgumentError("$what: Δt must be finite, positive and strictly increasing"))
    all(x -> isfinite(x) && x > 0, y) ||
        throw(ArgumentError("$what: m must be finite and positive"))
    lo, hi = log(t[1] / 10), log(t[end])
    K = 200
    grid = [lo + (hi - lo) * (k - 1) / (K - 1) for k in 1:K]
    f(x) = first(_directed_furth_linear(t, y, exp(x)))
    costs = map(f, grid)
    kb = argmin(costs)
    a, b = grid[max(kb - 1, 1)], grid[min(kb + 1, K)]
    φ = (sqrt(5) - 1) / 2
    while b - a > 1.0e-9
        x1, x2 = b - φ * (b - a), a + φ * (b - a)
        f(x1) <= f(x2) ? (b = x2) : (a = x1)
    end
    x = f((a + b) / 2) <= costs[kb] ? (a + b) / 2 : grid[kb]
    P = exp(x)
    _, (A, F, B) = _directed_furth_linear(t, y, P)
    D, D_fast = A / 2, F / 2
    S = A + F == 0 ? NaN : F / (A + F)
    return (; S, D, P, B, V_T = sqrt(B), t_taxis = (A + F) / B, D_fast)
end
# For fixed P: the relative least squares of m ≈ a·g + f·Δt + b·Δt² under a, f, b ≥ 0, by
# enumerating the active sets. Returns (cost, (a, f, b)).
function _directed_furth_linear(t, y, P)
    scale = (P, P, P^2)                          # columns of similar size
    cols = (
        [_furth_g(x, P) / P for x in t] ./ y, (t ./ P) ./ y, (t ./ P) .^ 2 ./ y,
    )
    best = (Float64(length(t)), (0.0, 0.0, 0.0))
    for mask in 1:7
        use = [k for k in 1:3 if isodd(mask >> (k - 1))]
        X = hcat((cols[k] for k in use)...)
        c = qr(X) \ ones(length(t))
        all(>=(0), c) || continue
        cost = sum(abs2, X * c .- 1)
        cost < best[1] || continue
        best = (
            cost, ntuple(3) do k
                j = findfirst(==(k), use)
                j === nothing ? 0.0 : c[j] / scale[k]
            end,
        )
    end
    return best
end

"""
    chemotactic_efficiency(V_T, V_d) -> Float64

Return the chemotactic efficiency `ε = V_T/V_d`, the terminal speed over the drift speed
(Dal-Castel et al. 2025, Eq. 13).

`V_T` is the speed of the net displacement at long times: the `V_T` of
[`directed_furth_fit`](@ref). `V_d` is the speed along the polarization at short times: the
`parallel` of [`velocity_components`](@ref) at the smallest lag. `ε` is 1 for a cell whose
polarization always points along the gradient, and 0 for one that ignores it.

Throws an `ArgumentError` unless `V_T ≥ 0` and `V_d > 0`.

# Returns
- `Float64`: the efficiency.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> round(chemotactic_efficiency(2.15e-4, 7.83e-4); digits = 2)
0.27
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function chemotactic_efficiency(V_T::Real, V_d::Real)
    (V_T >= 0 && V_d > 0) || throw(
        ArgumentError("chemotactic_efficiency: needs V_T ≥ 0 and V_d > 0, got $V_T, $V_d")
    )
    return Float64(V_T / V_d)
end

"""
    velocity_autocorrelation(tracks, lags, window; dt = 1.0) -> Vector{Float64}

Return the mean velocity autocorrelation function (Dal-Castel et al. 2025, Eq. 8) at each
lag of `lags`: `⟨V(t, δ) · V(t + Δt, δ)⟩` with `V(t, δ) = (r(t + δ) − r(t))/δ`,
`δ = window·dt` and `Δt = lag·dt`.

The mean runs over every start of a track, then over the tracks with equal weights. The
paper uses `Δt > δ`, so that the two windows do not overlap; a lag below `window` is
refused. At long times the function tends to `V_T²`.

# Arguments
- `tracks`: one track (2D points, unwrapped) or a vector of tracks.
- `lags`: the lags `Δt`, in samples.
- `window::Integer`: the interval `δ` of the mean velocity, in samples.

# Keywords
- `dt = 1.0`: the time between samples.

Throws an `ArgumentError` for no track, `window < 1`, a lag below `window`, a lag that
leaves no pair of windows, or points that are not 2D.

# Returns
- `Vector{Float64}`: one value per lag.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> velocity_autocorrelation([(2.0k, 0.0) for k in 1:6], [1, 3], 1)
2-element Vector{Float64}:
 4.0
 4.0
```

See also [`displacement_autocorrelation`](@ref), [`mean_velocity`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function velocity_autocorrelation(tracks, lags, window::Integer; dt::Real = 1.0)
    what = "velocity_autocorrelation"
    isempty(tracks) && throw(ArgumentError("$what: no track"))
    window >= 1 || throw(ArgumentError("$what: window must be at least 1, got $window"))
    Ts = [_points2(t, what) for t in _series(tracks)]
    δ = window * Float64(dt)
    return map(lags) do l
        l >= window || throw(ArgumentError("$what: lag $l is below the window $window"))
        total = 0.0
        for x in Ts
            n = length(x) - l - window
            n >= 1 || throw(ArgumentError("$what: lag $l leaves no pair of windows"))
            s = 0.0
            for k in 1:n
                s += _along(x[k + window] .- x[k], x[k + l + window] .- x[k + l])
            end
            total += s / (n * δ^2)
        end
        total / length(Ts)
    end
end

"""
    displacement_autocorrelation(Π, tracks, lags; unit = false)
        -> (; parallel, perpendicular)

Return the autocorrelation of the one-sample displacements along and across the
polarization (Dal-Castel et al. 2025, Eq. 9 and Fig. 10) at each lag of `lags`:
`C_rr(Δt) = ⟨(Δr_t · Π_t)(Δr_{t+Δt} · Π_{t+Δt})⟩`, and the same with `Π` turned by +90°.

`Δr_t` is the displacement from sample `t` to the next. `Π` enters as printed, not divided
by its norm; `unit = true` divides it, and `parallel` then tends to the square of the drift
per sample at long lags. The mean runs over every start and every replicate. A pair with a
non-finite `Π` (or a zero one, with `unit = true`) is left out.

# Arguments
- `Π`: the polarization series (2D vectors), one per track: a series or a vector of them.
- `tracks`: the tracks (2D points, unwrapped), as many samples as their `Π` series.
- `lags`: the lags, in samples, each at least 1.

# Keywords
- `unit::Bool = false`: divide each `Π` by its norm.

Throws an `ArgumentError` when the numbers of series or of samples differ, for a lag that
leaves no pair, and for points that are not 2D.

# Returns
- `NamedTuple`: `(; parallel, perpendicular)`, one value per lag in each.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> track = [(1.0k, 0.0) for k in 1:5];

julia> displacement_autocorrelation(fill((2.0, 0.0), 5), track, [1, 2]).parallel
2-element Vector{Float64}:
 4.0
 4.0
```

See also [`velocity_autocorrelation`](@ref).

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function displacement_autocorrelation(Π, tracks, lags; unit::Bool = false)
    what = "displacement_autocorrelation"
    Ps, Ts = _polarized_series(Π, tracks, what)
    comps = map(Ps, Ts) do P, x
        map(1:(length(x) - 1)) do k
            d = x[k + 1] .- x[k]
            m = unit ? hypot(P[k]...) : 1.0
            m == 0 ? (NaN, NaN) : (_along(P[k], d) / m, _across(P[k], d) / m)
        end
    end
    par, perp = Float64[], Float64[]
    for l in lags
        a, b, n = 0.0, 0.0, 0
        for c in comps
            _check_lag(l, length(c), what)
            for k in 1:(length(c) - l)
                u, v = c[k], c[k + l]
                (isfinite(u[1]) && isfinite(v[1])) || continue
                a += u[1] * v[1]
                b += u[2] * v[2]
                n += 1
            end
        end
        push!(par, a / n)
        push!(perp, b / n)
    end
    return (; parallel = par, perpendicular = perp)
end

"""
    displacement_histogram(Π, tracks, lag, edges; frame = :cell) -> (; density, mean, n)

Return the 2D histogram of the displacements over `lag` samples (Dal-Castel et al. 2025,
Sec. 2.2.7 and Fig. 11), in one of two frames:

- `frame = :cell`: the first axis is the displacement along the polarization at the start
  of the interval, the second the displacement across it (`Π` turned by +90°);
- `frame = :laboratory`: the displacements in x and y.

`density[i, j]` belongs to the bin `edges[i] ≤ first < edges[i + 1]`,
`edges[j] ≤ second < edges[j + 1]`; its integral is the fraction of displacements inside
the edges. `mean` is the mean displacement over all `n` of them, inside or outside the
edges. A window whose `Π` is zero or not finite is left out in both frames, so the two
histograms hold the same windows.

# Arguments
- `Π`: the polarization series (2D vectors), one per track: a series or a vector of them.
- `tracks`: the tracks (2D points, unwrapped), as many samples as their `Π` series.
- `lag::Integer`: the interval in samples.
- `edges`: the bin edges of both axes, strictly increasing, at least 2.

# Keywords
- `frame::Symbol = :cell`: `:cell` or `:laboratory`.

Throws an `ArgumentError` when the numbers of series or of samples differ, for a lag
outside `1:(n − 1)`, an unknown `frame`, edges that do not increase, or points that are not
2D.

# Returns
- `NamedTuple`: `(; density, mean, n)`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> Π, track = fill((0.0, 1.0), 3), [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0)];

julia> displacement_histogram(Π, track, 1, -2:2).mean
(1.0, 0.0)

julia> displacement_histogram(Π, track, 1, -2:2; frame = :laboratory).mean
(0.0, 1.0)
```

!!! warning "Experimental"
    This name is experimental: it can change or be removed in any 0.x release, without
    deprecation. The Experimental API page of the PottsDynamics docs lists every
    experimental name.
"""
function displacement_histogram(Π, tracks, lag::Integer, edges; frame::Symbol = :cell)
    what = "displacement_histogram"
    frame in (:cell, :laboratory) || throw(
        ArgumentError("$what: frame must be :cell or :laboratory, got $(repr(frame))")
    )
    e = collect(Float64, edges)
    (length(e) >= 2 && all(>(0), diff(e))) ||
        throw(ArgumentError("$what: edges must be strictly increasing, at least 2"))
    Ps, Ts = _polarized_series(Π, tracks, what)
    counts = zeros(Int, length(e) - 1, length(e) - 1)
    s, n = (0.0, 0.0), 0
    for (P, x) in zip(Ps, Ts)
        _check_lag(lag, length(x), what)
        for k in 1:(length(x) - lag)
            m = hypot(P[k]...)
            (isfinite(m) && m > 0) || continue
            d = x[k + lag] .- x[k]
            frame === :cell && (d = (_along(P[k], d) / m, _across(P[k], d) / m))
            s = s .+ d
            n += 1
            i, j = searchsortedlast(e, d[1]), searchsortedlast(e, d[2])
            (1 <= i < length(e) && 1 <= j < length(e)) && (counts[i, j] += 1)
        end
    end
    w = diff(e)
    return (; density = counts ./ (n .* w .* w'), mean = s ./ n, n)
end
