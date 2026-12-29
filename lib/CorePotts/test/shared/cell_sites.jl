# Cell functions of a `CellSitePhase` and their oracles (cell_sites_tests.jl,
# gpu_cell_sites_tests.jl)
using CorePotts: CellSitePhase, CellWork, cell_positions, cell_site, cell_sum, cell_max,
    lead_lane, AtSite, AtPosition, raise_status!, reduce_scratch, STATUS_ODE_STEPS

const CSITE_STATUS = CorePotts.MODEL_STATUS

# ---------------------------------------------------------------------------------------
# Explicit steps of dN/dt = a (P - ΣN) - d N, with d a site value: the fused phase, and the
# unfused oracle (a `CellReduce` and a site launch per step)
@inline function cs_euler_next(N, S, d, p)
    return N + p.h * (p.a * (p.P - S) - d * N)
end
function cs_euler!(w, st, p, ctx, key, mcs, c)
    N, d = st.site.N, st.site.d
    T = eltype(N)
    for _ in 1:p.steps
        S = cell_sum(AtSite(N), w, T)
        for j in cell_positions(w)
            i = cell_site(w, j)
            @inbounds N[i] = cs_euler_next(N[i], S, d[i], p)
        end
    end
    S = cell_sum(AtSite(N), w, T)
    lead_lane(w) && @inbounds(st.cell.S[c] = S)
    return nothing
end
function cs_euler_site!(st, p, ctx, key, mcs, i)
    c = @inbounds st.ownership[i]
    c == 0 && return nothing
    N = st.site.N
    @inbounds N[i] = cs_euler_next(N[i], st.cell.S[c], st.site.d[i], p)
    return nothing
end
const CS_POOL = CorePotts.CellReduce((:cell, :S), (st, p, ctx, key, mcs, i) -> st.site.N[i])
const CS_EULER_ORACLE = CorePotts.SitePhase(cs_euler_site!)
function cs_unfused!(st, p, ctx, backend)
    for _ in 1:p.steps
        CS_POOL(st, p, ctx, RNGKey(0), 0, backend)
        CS_EULER_ORACLE(st, p, ctx, RNGKey(0), 0, backend)
    end
    CS_POOL(st, p, ctx, RNGKey(0), 0, backend)
    return st
end

# ---------------------------------------------------------------------------------------
# RK4 with the pool at every stage
@inline cs_rate(N, S, d, p) = p.a * (p.P - S) - d * N
function cs_rk4!(w, st, p, ctx, key, mcs, c)
    N, d = st.site.N, st.site.d
    (; x, k) = w.scratch
    T = eltype(N)
    h = p.h
    for _ in 1:p.steps
        S = cell_sum(AtSite(N), w, T)
        for j in cell_positions(w)
            i = cell_site(w, j)
            r = cs_rate(@inbounds(N[i]), S, @inbounds(d[i]), p)
            @inbounds k[j] = r
            @inbounds x[j] = N[i] + h / 2 * r
        end
        for s in 2:4
            S = cell_sum(AtPosition(x), w, T)
            for j in cell_positions(w)
                i = cell_site(w, j)
                r = cs_rate(@inbounds(x[j]), S, @inbounds(d[i]), p)
                @inbounds k[j] += (s == 4 ? 1 : 2) * r
                @inbounds x[j] = N[i] + (s == 3 ? h : h / 2) * r
            end
        end
        for j in cell_positions(w)
            i = cell_site(w, j)
            @inbounds N[i] += h / 6 * k[j]
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Adaptive Rosenbrock23 (Shampine and Reichelt) with one step size per cell and the pool at
# every stage, for dN/dt = a (P - ΣN) - d N; the diagonal of the Jacobian only. `st.cell.n`
# counts the attempts, which differ between cells.
function cs_ros!(w, st, p, ctx, key, mcs, c)
    N, d = st.site.N, st.site.d
    (; f0, k1, f1, k2, x) = w.scratch
    T = eltype(N)
    γ, e32 = T(0.29289321881345254), T(7.414213562373095)
    left, h = one(T), p.h
    tries, done = 0, false
    while tries < p.maxiters
        tries += 1
        last = T(1.01) * h >= left
        h = last ? left : h
        S = cell_sum(AtSite(N), w, T)
        for j in cell_positions(w)
            i = cell_site(w, j)
            u, di = @inbounds(N[i]), @inbounds(d[i])
            r = cs_rate(u, S, di, p)
            k = r / (1 + γ * h * di)
            @inbounds f0[j] = r
            @inbounds k1[j] = k
            @inbounds x[j] = u + h / 2 * k
        end
        S = cell_sum(AtPosition(x), w, T)
        for j in cell_positions(w)
            i = cell_site(w, j)
            u, di = @inbounds(N[i]), @inbounds(d[i])
            r = cs_rate(@inbounds(x[j]), S, di, p)
            k = (r - @inbounds(k1[j])) / (1 + γ * h * di) + @inbounds(k1[j])
            @inbounds f1[j] = r
            @inbounds k2[j] = k
            @inbounds x[j] = u + h * k
        end
        S = cell_sum(AtPosition(x), w, T)
        for j in cell_positions(w)
            i = cell_site(w, j)
            u, di = @inbounds(N[i]), @inbounds(d[i])
            @inbounds begin
                r = cs_rate(x[j], S, di, p)
                k3 = (r - e32 * (k2[j] - f1[j]) - 2 * (k1[j] - f0[j])) / (1 + γ * h * di)
                e = h / 6 * (k1[j] - 2 * k2[j] + k3)
                f0[j] = abs(e) / (p.abstol + p.reltol * max(abs(u), abs(x[j])))
            end
        end
        err = cell_max(AtPosition(f0), w, T)
        if err <= 1
            for j in cell_positions(w)
                @inbounds N[cell_site(w, j)] = x[j]
            end
            left -= h
            if last
                done = true
                break
            end
        end
        # the fourth root, not the cube root: a square root has the same bits everywhere
        grow = T(0.9) * sqrt(sqrt(1 / max(err, T(1.0e-6))))
        h *= isfinite(err) ? clamp(grow, T(0.2), T(5)) : T(0.2)
    end
    done || raise_status!(w, getfield(st.model, CSITE_STATUS), STATUS_ODE_STEPS)
    lead_lane(w) && @inbounds(st.cell.n[c] = tries % Int32)
    return nothing
end
const CS_N = (:site, :N)
cs_ros_phase() = CellSitePhase(
    :ros, cs_ros!; scratch = (; f0 = CS_N, k1 = CS_N, f1 = CS_N, k2 = CS_N, x = CS_N)
)
cs_rk4_phase() = CellSitePhase(:rk4, cs_rk4!; scratch = (; x = CS_N, k = CS_N))
cs_euler_phase() = CellSitePhase(:euler, cs_euler!)

# ---------------------------------------------------------------------------------------
# The sites that a phase sees: each site's cell and visits, each cell's site count and sums
function cs_census!(w, st, p, ctx, key, mcs, c)
    for j in cell_positions(w)
        i = cell_site(w, j)
        @inbounds st.site.seen[i] = c
        @inbounds st.site.visits[i] += Int32(1)
    end
    n = cell_sum((i, j) -> Int32(1), w, Int32)
    hi = cell_max((i, j) -> i, w, Int32)
    if lead_lane(w)
        @inbounds st.cell.len[c] = length(w) % Int32
        @inbounds st.cell.cnt[c] = n
        @inbounds st.cell.hi[c] = hi
    end
    return nothing
end
cs_census_phase() = CellSitePhase(:census, cs_census!)
cs_census_state(dims, nc) = (;
    site = (; seen = fill(Int32(-1), dims), visits = zeros(Int32, dims)),
    cell = (; len = zeros(Int32, nc), cnt = zeros(Int32, nc), hi = zeros(Int32, nc)),
)
"""Whether the census of one phase run in the host state `u` is the one of its ownership."""
function cs_census_ok(u; runs = 1)
    σ = u.ownership
    return all(eachindex(u.cell.len)) do c
        is = findall(==(c), vec(σ))
        isempty(is) || (
            u.cell.len[c] == u.cell.cnt[c] == length(is) && u.cell.hi[c] == maximum(is)
        )
    end && all(i -> σ[i] == 0 || u.site.seen[i] == σ[i], eachindex(σ)) &&
        (runs != 1 || u.site.visits == (σ .!= 0))
end

# ---------------------------------------------------------------------------------------
# States and problems

"""`cells` discs of different radii on a lattice of `dims`, with dormant slots `extra`, and
one more slot in the middle without sites."""
function cs_cells(dims; extra = 5, seed = 1)
    rng = Random.Xoshiro(seed)
    σ = zeros(Int32, dims)
    c = 0
    for x in CartesianIndices(map(n -> 8:14:(n - 7), dims))
        c += 1
        c == 3 && continue                       # an empty slot between two cells
        r = 1 + 5.5 * rand(rng)
        for I in CartesianIndices(dims)
            sum(abs2, Tuple(I - x)) <= r^2 && (σ[I] = c)
        end
    end
    return σ, c + extra
end
cs_params(::Type{T}; kw...) where {T} = merge(
    (;
        a = T(0.05), P = T(400), h = T(0.01), steps = 40, maxiters = 2000,
        reltol = T(1.0e-3), abstol = T(1.0e-3),
    ), NamedTuple(kw)
)
"""A state for the ODE phases above: values over several decades, rates from 0.1 to `stiff`,
stiffer in cells of a higher number."""
function cs_ode_state(::Type{T}, σ, nc; seed = 2, stiff = 1.0) where {T}
    rng = Random.Xoshiro(seed)
    sc = reduce_scratch(nc)
    N = T[10.0^(2 * rand(rng) - 1) for _ in σ]
    d = T[0.1 * (10stiff)^(rand(rng) * c / nc) for c in σ]
    return initial_state(
        σ, ones(Int32, nc); site = (; N, d),
        cell = (; S = zeros(T, nc), n = zeros(Int32, nc), sc.cell...),
        model = merge(sc.model, NamedTuple{(CSITE_STATUS,)}((zeros(UInt32, 1),)))
    )
end
"""Run `ph` once on the state `st` (on `backend`), and return its run context."""
function cs_run_phase!(ph, st, p, backend)
    ctx = CorePotts.phase_context(ph, st, p, backend)
    ph(st, p, ctx, RNGKey(0), 0, backend)
    return ctx
end

# A model of the sweep whose copies read no volume, so that a run repeats on a device in any
# order of the work items, with an ODE phase after the sweep
cs_commit!(st, p, prop, ctx) = CorePotts.commit_volume!(st, p, prop, ctx)
function cs_ode_problem(
        ::Type{T}, dims, ph; p = cs_params(T), stiff = 1.0, tspan = (0, 6), kw...
    ) where {T}
    σ, nc = cs_cells(dims)
    f = CPMFunction(
        gg_delta_H; temperature = gg_temperature, phases = Phases(; after_mcs = (ph,))
    )
    q = merge(gg_params(), (; λ = 0.0))
    p = merge(p, (; J = SMatrix{3, 3, T}(q.J), λ = T(0), V0 = T(40), T = T(10)))
    return PottsProblem(f, cs_ode_state(T, σ, nc; stiff), Lattice(dims), tspan, p; kw...)
end

"""Run the cell function of `ph` on the state `st` with the device kernel in workgroups of
`N` lanes on `backend`; `order!(sites, range)` may reorder the list of each cell first."""
function cs_run_lanes!(ph, st, p, backend, N; order! = nothing, ctx = (;))
    cache = only(values(CorePotts.phase_context(ph, st, p, backend)))
    (; offsets, sites) = cache.lists
    CorePotts._build_cell_sites!(backend, cache.lists, st.ownership)
    nc = length(offsets) - 1
    if order! !== nothing
        o, s = Array(offsets), Array(sites)
        foreach(c -> order!(s, o[c]:(o[c + 1] - 1)), 1:nc)
        copyto!(sites, s)
    end
    bits = CorePotts._reduce_bits(length(st.ownership))
    args = (ph.f!, offsets, sites, cache.scratch, bits, st, p, ctx, RNGKey(0), 0)
    if N == 0                                    # the host's form
        CorePotts._launch_cells!(backend, nc, args)
    else
        CorePotts.cell_sites_kernel!(backend)(
            args, Val(N); ndrange = N * nc, workgroupsize = N
        )
    end
    CorePotts.KernelAbstractions.synchronize(backend)
    return st
end
cs_shuffle(seed) = (rng = Random.Xoshiro(seed); (s, r) -> Random.shuffle!(rng, view(s, r)))
cs_reverse(s, r) = reverse!(view(s, r))

# the sum and the largest value of the site array `v`, in the column's type
function cs_reduce!(w, st, p, ctx, key, mcs, c)
    T = eltype(st.cell.y)
    hi = cell_max(AtSite(st.site.v), w, eltype(st.cell.hi))
    y = cell_sum(AtSite(st.site.v), w, T)
    # again, after another reduction: the workgroup memory is used twice
    n = cell_sum((i, j) -> 1, w, Int32)
    hi2 = cell_max(AtSite(st.site.v), w, eltype(st.cell.hi))
    y2 = cell_sum(AtSite(st.site.v), w, T)
    if lead_lane(w)
        @inbounds st.cell.y[c] = y
        @inbounds st.cell.hi[c] = hi
        @inbounds st.cell.same[c] =
            Int32((y === y2) & (hi === hi2) & (n == length(w)))
    end
    return nothing
end
function cs_reduce_state(σ, v, nc, ::Type{T}) where {T}
    sc = reduce_scratch(nc)
    H = T <: AbstractFloat ? T : eltype(v)
    return initial_state(
        σ, ones(Int32, nc); site = (; v),
        cell = (;
            x = zeros(T, nc), y = zeros(T, nc), hi = zeros(H, nc),
            same = ones(Int32, nc), sc.cell...,
        ), model = sc.model
    )
end
cs_reduce_phase() = CellSitePhase(:reduce, cs_reduce!)

"""Whether the census is right at the end of each of 6 MCS with removals (MCS 2), divisions
(MCS 3 and 5) and a creation (MCS 4), and each event changed the number of cells."""
function cs_lifecycle_ok(::Type{T}, alg, backend) where {T}
    d = (40, 40)
    lat = Lattice(d)
    σ, kinds = blocks(d, 6)
    nc = length(kinds)
    trigger(st, p, ctx, key, mcs, c) = mcs == 1 && c in (2, 5) ? EVENT_REMOVE :
        mcs in (2, 4) && c % 3 == 0 ? EVENT_DIVIDE : EVENT_NONE
    ball(st, p, ctx, key, mcs, j) = (mcs == 3, (T(20), T(20)), T(3.5))
    create = CorePotts.CreateCells(ball; kinds = (2,), commit! = gg_commit!)
    clear!(st, p, ctx, key, mcs, c) = (@inbounds st.cell.len[c] = Int32(0); nothing)
    cen = cs_census_state(d, nc)
    cell = merge(init_moments(σ, lat, nc), cen.cell)
    st = with_capacity(initial_state(σ, kinds; cen.site, cell), nc + 15)
    f = CPMFunction(
        gg_delta_H; commit! = gg_commit!, temperature = gg_temperature,
        lifecycle = Lifecycle(trigger; normal = AlongMinorAxis{T}(), create),
        phases = Phases(; end_mcs = (CellPhase(clear!), cs_census_phase()))
    )
    prob = PottsProblem(f, st, lat, (0, 6), gg_params(T); seed = 3)
    ig = init(prob, alg; backend, save_start = false, save_everystep = false)
    live = Int[]
    for _ in 1:6
        step!(ig)
        u = CorePotts.Adapt.adapt(Array, ig.state)
        cs_census_ok(u; runs = ig.t) && u.cell.len == u.cell.volume || return false
        push!(live, count(>(0), u.cell.len))
    end
    return live[2] == live[1] - 2 && live[3] > live[2] && live[4] == live[3] + 1 &&
        live[5] > live[4]
end
