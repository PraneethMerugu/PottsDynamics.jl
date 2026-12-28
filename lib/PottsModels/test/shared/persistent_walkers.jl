# Models that extend `PersistentMotion`, and an oracle for its polarity that reads only σ.
# Shared by persistent_motion_tests.jl (CPU) and test/gpu_persistent_motion_tests.jl.

# The surface term keeps a cell in one piece: with the volume term alone, cells break up
@potts_model PersistentWalker begin
    @structural_parameters L = 40
    @kinds medium cell
    @extend persistence_strength, persistence_memory, polarity = persistence =
        PersistentMotion()
    @lattice Lattice((L, L); boundary = Periodic(), neighborhood = Moore(1))
    @energy cells(cell) => (volume - 40.0)^2 + (surface - 40.0)^2
    @observed speed(cell) ~ norm(polarity)
    @sweep Metropolis(; temperature = 10.0)
end

"""A `PersistentWalker` problem: `n` 6 × 6 cells on the diagonal, the first at the corner.
Every cell starts with the polarity `p₀` along both axes: the default points to the corner,
so the first cell crosses the periodic boundary."""
function walkers(tspan = (0, 40); n = 3, L = 40, p₀ = -0.5, kw...)
    σ = zeros(Int32, L, L)
    for c in 1:n
        i = 12 * (c - 1)
        σ[(i + 1):(i + 6), (i + 1):(i + 6)] .= c
    end
    sys = PersistentWalker(; name = :walker, L)
    op = [
        ownership => σ, kind => fill(:cell, n), :polarity_1 => fill(p₀, n),
        :polarity_2 => fill(p₀, n),
    ]
    return PottsProblem(sys, op, tspan; kw...)
end

wrap(d, L) = d - L * round(d / L)

"""The sites of cell `c` on a periodic square lattice of side `L`, unwrapped around one of
them. An error when they do not fit a box narrower than `L/2`: the minimum image, and with
it the centroid, is unique only then."""
function unwrapped(σ, c, L)
    I = findall(==(c), σ)
    X = map(k -> [I[1][k] + wrap(i[k] - I[1][k], L) for i in I], (1, 2))
    extent = maximum(x -> maximum(x) - minimum(x) + 1, X)
    extent < L / 2 || error("cell $c is $extent sites wide on a lattice of $L")
    return X
end
centroid_of(σ, c, L) = map(x -> sum(x) / length(x), unwrapped(σ, c, L))

"""The number of pieces of cell `c` (8 neighbors, periodic)."""
function pieces(σ, c, L)
    S = Set(Tuple.(findall(==(c), σ)))
    n = 0
    while !isempty(S)
        n += 1
        stack = [pop!(S)]
        while !isempty(stack)
            i, j = pop!(stack)
            for a in -1:1, b in -1:1
                q = (mod1(i + a, L), mod1(j + b, L))
                q in S && (delete!(S, q); push!(stack, q))
            end
        end
    end
    return n
end

"""The largest error of the stored polarity over a run saved every MCS, against
`p ← m p + (1 - m) Δx` from the centroids of σ."""
function polarity_error(sol, m; L = 40)
    pol(u, c) = (Array(u.cell.polarity_1)[c], Array(u.cell.polarity_2)[c])
    worst = 0.0
    for c in 1:count(>(0), Array(sol.u[1].cell.volume))
        # the first MCS records the centroid and leaves the polarity as it is
        p, x = pol(sol.u[1], c), nothing
        for u in sol.u[2:end]
            y = centroid_of(Array(u.ownership), c, L)
            x === nothing || (p = @. m * p + (1 - m) * wrap(y - x, L))
            x = y
            worst = max(worst, maximum(abs, pol(u, c) .- p))
        end
    end
    return worst
end

"""How often a stored centroid jumps by more than `L/2` in one MCS, per axis: the cell
crossed the periodic boundary, and only the minimum image gives its motion."""
function seam_jumps(sol; L = 40)
    n = count(>(0), Array(sol.u[1].cell.volume))
    return map((:centroid_before_1, :centroid_before_2)) do k
        x = [Array(getproperty(u.cell, k))[1:n] for u in sol.u[2:end]]
        sum(i -> count(>(L / 2), abs.(x[i + 1] .- x[i])), 1:(length(x) - 1))
    end
end
