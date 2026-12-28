# Models that extend `PersistentMotion`, and an oracle for its polarity that reads only σ.
# Shared by persistent_motion_tests.jl (CPU) and test/gpu_persistent_motion_tests.jl.

@potts_model PersistentWalker begin
    @structural_parameters L = 40
    @kinds medium cell
    @extend persistence_strength, persistence_memory, polarity = persistence =
        PersistentMotion()
    @lattice Lattice((L, L); boundary = Periodic(), neighborhood = Moore(1))
    @energy cells(cell) => (volume - 40.0)^2
    @observed speed(cell) ~ norm(polarity)
    @sweep Metropolis(; temperature = 10.0)
end

"""A `PersistentWalker` problem: `n` 6 × 6 cells on the diagonal, the first at the corner,
so it reaches the periodic boundary."""
function walkers(tspan = (0, 40); n = 3, L = 40, kw...)
    σ = zeros(Int32, L, L)
    for c in 1:n
        i = 12 * (c - 1)
        σ[(i + 1):(i + 6), (i + 1):(i + 6)] .= c
    end
    sys = PersistentWalker(; name = :walker, L)
    return PottsProblem(sys, [ownership => σ, kind => fill(:cell, n)], tspan; kw...)
end

# the centroid of cell `c` on a periodic square lattice of side `L`, unwrapped around one of
# its sites (the cells are far smaller than L/2), and the difference of two centroids
wrap(d, L) = d - L * round(d / L)
function centroid_of(σ, c, L)
    I = findall(==(c), σ)
    return map(k -> I[1][k] + sum(i -> wrap(i[k] - I[1][k], L), I) / length(I), (1, 2))
end

"""The largest error of the stored polarity over a run saved every MCS, against
`p ← m p + (1 - m) Δx` from the centroids of σ, and whether a cell crossed the boundary."""
function polarity_error(sol, m; L = 40)
    worst, crossed = 0.0, false
    ncell = count(>(0), sol.u[1].cell.volume)
    for c in 1:ncell
        p, x = (0.0, 0.0), nothing
        for (i, u) in enumerate(sol.u)
            i == 1 && continue                      # the state before the first MCS
            σ = Array(u.ownership)
            y = centroid_of(σ, c, L)
            x === nothing || (p = @. m * p + (1 - m) * wrap(y - x, L))
            x = y
            s = (Array(u.cell.polarity_1)[c], Array(u.cell.polarity_2)[c])
            worst = max(worst, maximum(abs, s .- p))
            crossed |= any(
                k -> any(==(c), selectdim(σ, k, 1)) &&
                    any(==(c), selectdim(σ, k, L)), (1, 2)
            )
        end
    end
    return worst, crossed
end
