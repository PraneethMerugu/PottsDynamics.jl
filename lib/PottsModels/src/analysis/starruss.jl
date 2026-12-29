# Self-propelled rods made of a chain of segments (Starruß et al. 2007): rod geometry from
# the ownership, the directions of Eq 9, the aligned clusters of Eqs 11 and 12 with their
# order parameter, orientational order, and the speed and efficiency of a track. Positions
# are lattice coordinates unless a docstring says Cartesian.

"""
    rod_segments(cluster, index) -> Vector{Vector{Int}}

Return the cells of each rod from its head to its tail.

A rod is the set of cells with one value in `cluster`; `index` orders them. The rods are
sorted by their cluster value. Cells whose `index` is 0 belong to no rod.

# Arguments
- `cluster`: the cluster of each cell.
- `index`: the position of each cell in its rod (1 is the head). Throws an `ArgumentError`
  when its length differs from that of `cluster`, or when a rod's values are not `1:n`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> rod_segments([1, 1, 1, 4, 4], [2, 1, 3, 1, 2])
2-element Vector{Vector{Int64}}:
 [2, 1, 3]
 [4, 5]
```

See also [`rod_centroids`](@ref).
"""
function rod_segments(cluster, index)
    length(cluster) == length(index) ||
        throw(ArgumentError("rod_segments: `cluster` and `index` have different lengths \
            ($(length(cluster)) and $(length(index)))"))
    rods = Dict{Int, Vector{Int}}()
    for c in eachindex(cluster, index)
        index[c] == 0 && continue
        push!(get!(() -> Int[], rods, Int(cluster[c])), c)
    end
    return map(sort!(collect(keys(rods)))) do k
        cells = sort!(rods[k]; by = c -> index[c])
        all(i -> index[cells[i]] == i, eachindex(cells)) ||
            throw(ArgumentError("rod_segments: the segments of rod $k are not numbered \
                1:$(length(cells))"))
        cells
    end
end

"""
    rod_centroids(σ, lattice, rods) -> Vector{Vector{NTuple{2, Float64}}}

Return the centroids of the segments of each rod, unwrapped along the rod, in lattice
coordinates.

Each segment takes the periodic image nearest to the segment before it, so differences
within a rod need no minimum image. The head is where [`centroids`](@ref) puts it.

# Arguments
- `σ::AbstractMatrix{<:Integer}`: the ownership.
- `lattice::Lattice`: the lattice.
- `rods`: the cells of each rod, as from [`rod_segments`](@ref). Throws an `ArgumentError`
  when a segment owns no site.

See also [`rod_shape`](@ref), [`rod_directions`](@ref).
"""
function rod_centroids(σ::AbstractMatrix{<:Integer}, lat::Lattice, rods)
    c = centroids(σ; periodic = lat.periodic)
    return map(rods) do cells
        all(k -> k <= length(c) && !isnan(c[k][1]), cells) ||
            throw(ArgumentError("rod_centroids: a segment of the rod $cells owns no site"))
        p = [c[k] for k in cells]
        for i in 2:length(p)
            p[i] = p[i - 1] .+ _nearest_image(lat, p[i] .- p[i - 1])
        end
        p
    end
end

# The minimum image per axis of a difference in lattice coordinates. On a hexagonal lattice
# this is the nearest Cartesian image only for points closer than about half the lattice.
function _nearest_image(lat::Lattice, δ)
    return ntuple(length(δ)) do d
        lat.periodic[d] ? δ[d] - lat.dims[d] * round(δ[d] / lat.dims[d]) : float(δ[d])
    end
end
# Cartesian length and components of a difference in lattice coordinates
_plane(lat::Lattice, δ) = Float64.(embed(lat, δ))
_length(lat::Lattice, δ) = hypot(_plane(lat, δ)...)

"""
    rod_shape(points, lattice) -> (; length, end_to_end, curvature², max_curvature)

Return the shape of one rod from its segment centroids `points` (see
[`rod_centroids`](@ref)).

- `length`: the sum of the distances of consecutive centroids.
- `end_to_end`: the distance from the head to the tail.
- `curvature²`: `Σ 1/R²` over the consecutive triples, with `R` the radius of the circle
  through the three centroids. Times `ξ` it is the bending energy (Eq 3).
- `max_curvature`: the largest `1/R`.

Lengths are Cartesian, in lattice spacings.

# Examples
```jldoctest
julia> using PottsModels.Analysis, PottsDynamics

julia> s = rod_shape([(1.0, 1.0), (2.0, 2.0), (3.0, 1.0)], Lattice((9, 9)));

julia> s.end_to_end, s.curvature², s.max_curvature
(2.0, 1.0, 1.0)
```

See also [`relaxation_fit`](@ref).
"""
function rod_shape(points, lat::Lattice)
    n = length(points)
    n >= 1 || throw(ArgumentError("rod_shape: the rod has no segment"))
    contour = sum(
        i -> _length(lat, points[i + 1] .- points[i]), 1:(n - 1); init = 0.0
    )
    κ = [
        menger_curvature(Float64, lat, points[i - 1], points[i], points[i + 1])
            for i in 2:(n - 1)
    ]
    return (;
        length = contour, end_to_end = _length(lat, points[n] .- points[1]),
        curvature² = sum(abs2, κ; init = 0.0), max_curvature = maximum(κ; init = 0.0),
    )
end

"""
    rod_directions(points, lattice; unit = true) -> Vector{NTuple{2, Float64}}

Return the moving direction `θ` of every segment of a rod (Eq 9 of Starruß et al. 2007), as
Cartesian vectors.

An inner segment points along the chord from its successor to its predecessor, to the
head. The head takes the direction of its successor and the tail that of its predecessor.
With `unit = false` the chord keeps its length. A chord of length 0 gives `(0, 0)`.

# Arguments
- `points`: the segment centroids of the rod, head first (see [`rod_centroids`](@ref)).
  Throws an `ArgumentError` for fewer than 3.
- `lattice::Lattice`: the lattice.

# Examples
```jldoctest
julia> using PottsModels.Analysis, PottsDynamics

julia> rod_directions([(4.0, 1.0), (3.0, 1.0), (2.0, 1.0)], Lattice((9, 9)))
3-element Vector{Tuple{Float64, Float64}}:
 (1.0, 0.0)
 (1.0, 0.0)
 (1.0, 0.0)
```

See also [`aligned_clusters`](@ref), [`orientational_order`](@ref).
"""
function rod_directions(points, lat::Lattice; unit::Bool = true)
    n = length(points)
    n >= 3 || throw(ArgumentError("rod_directions: a rod needs 3 segments, got $n"))
    return map(1:n) do i
        j = clamp(i, 2, n - 1)
        v = _plane(lat, points[j - 1] .- points[j + 1])
        r = hypot(v...)
        unit && r > 0 ? v ./ r : v
    end
end

"""
    aligned_clusters(points, lattice; distance = 8.0, angle = π / 4)
        -> Vector{Vector{Int}}

Return the clusters of aligned neighboring rods of Starruß et al. (2007), Eqs 11 and 12.

Two rods are in one cluster when their closest segment centroids are nearer than
`distance` and the directions of their heads differ by less than `angle`. The clusters are
the connected components of this relation. A rod with no such neighbor is a cluster of 1.

# Arguments
- `points`: the segment centroids of each rod (see [`rod_centroids`](@ref)).
- `lattice::Lattice`: the lattice, more than `4 distance` wide on its periodic axes.
  Throws an `ArgumentError` otherwise.

See also [`largest_cluster_fraction`](@ref), [`pair_graph`](@ref).
"""
function aligned_clusters(points, lat::Lattice; distance = 8.0, angle = π / 4)
    all(d -> !lat.periodic[d] || lat.dims[d] > 4distance, 1:2) ||
        throw(ArgumentError("aligned_clusters: the lattice $(lat.dims) is too small for \
            the distance $distance"))
    θ = [first(rod_directions(p, lat)) for p in points]
    function together(i, j)
        a, b = θ[i], θ[j]
        turn = abs(atan(a[1] * b[2] - a[2] * b[1], a[1] * b[1] + a[2] * b[2]))
        turn < angle || return false
        return any(
            _length(lat, _nearest_image(lat, x .- y)) < distance
                for x in points[i], y in points[j]
        )
    end
    n = length(points)
    return contact_components(pair_graph(together, n), 1:n)
end

"""
    largest_cluster_fraction(clusters) -> Float64

Return the size of the largest cluster divided by the number of rods in all clusters.

Its mean over a steady state is the order parameter Ψ̄ of Starruß et al. (2007): 1 when all
rods move in one cluster, and near 0 without collective motion.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> largest_cluster_fraction([[1, 2, 5], [3], [4]])
0.6
```

See also [`aligned_clusters`](@ref), [`cluster_size_distribution`](@ref).
"""
function largest_cluster_fraction(clusters)
    isempty(clusters) &&
        throw(ArgumentError("largest_cluster_fraction: there is no cluster"))
    return maximum(length, clusters) / sum(length, clusters)
end

"""
    cluster_size_distribution(clusters) -> Vector{Float64}

Return the fraction of rods that are in a cluster of each size: entry `m` is
`m ⋅ (clusters of size m) / rods`, for `m` in `1:rods`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> cluster_size_distribution([[1, 2], [3], [4]])
4-element Vector{Float64}:
 0.5
 0.5
 0.0
 0.0
```

See also [`largest_cluster_fraction`](@ref).
"""
function cluster_size_distribution(clusters)
    n = sum(length, clusters; init = 0)
    p = zeros(n)
    for c in clusters
        p[length(c)] += length(c) / n
    end
    return p
end

"""
    orientational_order(directions) -> (; polar, nematic)

Return the polar and the nematic order of a set of 2D vectors, from their angles `φ`:
`|⟨exp(iφ)⟩|` and `|⟨exp(2iφ)⟩|`.

Both are 1 for parallel vectors. For vectors along one axis with random signs only the
nematic order is 1. For `n` random directions both are about `√(π / 4n)`. Zero vectors are
left out, and no vector at all gives `NaN`.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> orientational_order([(1.0, 0.0), (-1.0, 0.0)])
(polar = 0.0, nematic = 1.0)
```

See also [`rod_directions`](@ref).
"""
function orientational_order(directions)
    z = [complex(v...) / hypot(v...) for v in directions if hypot(v...) > 0]
    isempty(z) && return (; polar = NaN, nematic = NaN)
    return (; polar = abs(sum(z)) / length(z), nematic = abs(sum(w -> w^2, z)) / length(z))
end

"""
    rod_motion(before, after, lattice, interval)
        -> (; speed, collective_speed, propulsion_alignment)

Return how the rods moved between two states `interval` MCS apart.

The displacement of a rod is that of the mean of its segment centroids, by its nearest
periodic image, so it must stay below half the lattice.

- `speed`: the mean of the displacement lengths divided by `interval`.
- `collective_speed`: the length of the mean displacement divided by `interval`.
- `propulsion_alignment`: the mean cosine between the displacement of a rod and the
  direction from its tail to its head in `before`. Rods that did not move are left out, and
  the value is `NaN` when none moved.

# Arguments
- `before`, `after`: the segment centroids of each rod in the two states (see
  [`rod_centroids`](@ref)).
- `lattice::Lattice`: the lattice.
- `interval`: the time between the states.

See also [`track_speed`](@ref), [`orientational_order`](@ref).
"""
function rod_motion(before, after, lat::Lattice, interval)
    length(before) == length(after) && !isempty(before) ||
        throw(ArgumentError("rod_motion: the states need the same rods, at least one"))
    d = map(before, after) do p, q
        _plane(lat, _nearest_image(lat, _mean_point(q) .- _mean_point(p)))
    end
    cosines = Float64[]
    for (v, p) in zip(d, before)
        a = _plane(lat, first(p) .- last(p))
        r = hypot(v...) * hypot(a...)
        r > 0 && push!(cosines, sum(v .* a) / r)
    end
    n = length(d)
    return (;
        speed = sum(v -> hypot(v...), d) / n / interval,
        collective_speed = hypot(reduce((a, b) -> a .+ b, d)...) / n / interval,
        propulsion_alignment = isempty(cosines) ? NaN : sum(cosines) / length(cosines),
    )
end
_mean_point(p) = reduce((a, b) -> a .+ b, p) ./ length(p)

"""
    track_speed(track, stride, interval) -> Float64

Return the mean speed of a Cartesian track: the mean distance between samples `stride`
apart, divided by `stride ⋅ interval`, with `interval` the time between samples.

The value depends on `stride`: a short one counts the random motion of the center too.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> track_speed([(0.0, 0.0), (3.0, 4.0), (6.0, 8.0)], 1, 10)
0.5
```

See also [`motion_efficiency`](@ref), [`unwrap_track`](@ref).
"""
function track_speed(track, stride::Integer, interval)
    1 <= stride < length(track) ||
        throw(ArgumentError("track_speed: `stride` must be in 1:$(length(track) - 1), got \
            $stride"))
    idx = 1:stride:(length(track) - stride)
    return sum(i -> hypot((track[i + stride] .- track[i])...), idx) /
        (length(idx) * stride * interval)
end

"""
    motion_efficiency(track, path_length; stride = 1) -> Float64

Return the ratio of the net distance to the path length of a Cartesian track, the motion
efficiency of Starruß et al. (2007).

The track is taken at every `stride`-th sample and cut into consecutive pieces whose path
reaches `path_length`. The result is the mean of net distance over path length of the
pieces, and `NaN` when the track is shorter than one piece.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> motion_efficiency([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)], 7)
0.7142857142857143
```

See also [`track_speed`](@ref).
"""
function motion_efficiency(track, path_length; stride::Integer = 1)
    (path_length > 0 && stride >= 1) ||
        throw(ArgumentError("motion_efficiency: `path_length` and `stride` must be \
            positive, got $path_length and $stride"))
    total, pieces, path = 0.0, 0, 0.0
    start = firstindex(track)
    for i in (start + stride):stride:lastindex(track)
        path += hypot((track[i] .- track[i - stride])...)
        path >= path_length || continue
        total += hypot((track[i] .- track[start])...) / path
        pieces += 1
        start, path = i, 0.0
    end
    return pieces == 0 ? NaN : total / pieces
end

"""
    relaxation_fit(t, E) -> (; rate, amplitude, r²)

Fit `amplitude ⋅ exp(−rate ⋅ t)` to the curve `E(t)` by least squares, and return the fit
with its coefficient of determination.

The fit is in linear space, so the noise of small late values does not dominate it. For
each rate the best amplitude is explicit, and the rate is found by a golden-section search
in `log(rate)` between `0.01 / T` and `100 / T`, with `T` the length of the curve.

# Arguments
- `t`, `E`: the times and values, at least 3. Throws an `ArgumentError` otherwise, or when
  all times or all values are equal.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> f = relaxation_fit(0:10:500, 130 .* exp.(-(0:10:500) ./ 100));

julia> round(f.rate; digits = 5), round(f.amplitude; digits = 2)
(0.01, 130.0)
```

See also [`rod_shape`](@ref).
"""
function relaxation_fit(t, E)
    length(t) == length(E) && length(t) >= 3 ||
        throw(ArgumentError("relaxation_fit: `t` and `E` need the same length, at least 3"))
    t0, T = minimum(t), maximum(t) - minimum(t)
    m = sum(E) / length(E)
    spread = sum(e -> (e - m)^2, E)
    (T > 0 && spread > 0) ||
        throw(ArgumentError("relaxation_fit: the times or the values are all equal"))
    amplitude(k) = sum(exp(-k * (x - t0)) * e for (x, e) in zip(t, E)) /
        sum(x -> exp(-2k * (x - t0)), t)
    function misfit(q)
        k = exp(q)
        c = amplitude(k)
        return sum((e - c * exp(-k * (x - t0)))^2 for (x, e) in zip(t, E))
    end
    q = _golden_minimum(misfit, log(0.01 / T), log(100 / T))
    k = exp(q)
    return (; rate = k, amplitude = amplitude(k) * exp(k * t0), r² = 1 - misfit(q) / spread)
end

# The minimum of a unimodal function on [lo, hi]
function _golden_minimum(f::F, lo, hi) where {F}
    g = (sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    while hi - lo > 1.0e-9
        if fa < fb
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = f(a)
        else
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = f(b)
        end
    end
    return (lo + hi) / 2
end

"""
    split_segments(σ, lattice; neighborhood = VonNeumann(1)) -> Int

Return the number of cells of `σ` whose sites are not connected.

Two sites of a cell are connected when they are neighbors under `neighborhood`; use
`Hex(1)` on a hexagonal lattice.

# Examples
```jldoctest
julia> using PottsModels.Analysis, PottsDynamics

julia> split_segments([1 0 1; 2 2 0], Lattice((2, 3); boundary = Closed()))
1
```

See also [`spanning_cluster`](@ref).
"""
function split_segments(
        σ::AbstractArray{<:Integer}, lat::Lattice; neighborhood = VonNeumann(1)
    )
    size(σ) == lat.dims ||
        throw(ArgumentError("split_segments: σ has size $(size(σ)), the lattice \
            $(lat.dims)"))
    offsets = relation(neighborhood, lat).offsets
    pieces = zeros(Int, Int(maximum(σ; init = 0)))
    seen = falses(size(σ))
    stack = CartesianIndex{ndims(σ)}[]
    for i in CartesianIndices(σ)
        c = σ[i]
        (c > 0 && !seen[i]) || continue
        pieces[c] += 1
        seen[i] = true
        push!(stack, i)
        while !isempty(stack)
            x = Tuple(pop!(stack))
            for o in offsets
                y = ntuple(length(x)) do d
                    lat.periodic[d] ? mod1(x[d] + o[d], lat.dims[d]) : x[d] + o[d]
                end
                checkbounds(Bool, σ, y...) || continue
                (σ[y...] == c && !seen[y...]) || continue
                seen[y...] = true
                push!(stack, CartesianIndex(y))
            end
        end
    end
    return count(>(1), pieces)
end

"""
    steepest_rise(x, y) -> Float64

Return the midpoint of the interval of `x` in which `y` rises most steeply.

Starruß et al. (2007) put the critical aspect ratio of collective motion at the sharp rise
of the order parameter.

# Arguments
- `x`, `y`: the curve, `x` ascending, at least two points. Throws an `ArgumentError`
  otherwise.

# Examples
```jldoctest
julia> using PottsModels.Analysis

julia> steepest_rise([2.0, 3.0, 4.0, 5.0], [0.1, 0.2, 0.7, 0.8])
3.5
```

See also [`largest_cluster_fraction`](@ref).
"""
function steepest_rise(x, y)
    (length(x) == length(y) >= 2 && issorted(x; lt = <=)) ||
        throw(ArgumentError("steepest_rise: `x` must ascend and match `y`, at least 2 \
            points"))
    i = argmax([(y[k + 1] - y[k]) / (x[k + 1] - x[k]) for k in 1:(length(x) - 1)])
    return (x[i] + x[i + 1]) / 2
end
