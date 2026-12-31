# Cell creation at site sets (`CreateCells`, `@create`, D-345): its own round of each
# checked MCS, after the removals, transitions and divisions (D-332 P1). Two launches of
# one work item each, and one over the sites for a model with weighted rules:
#
#   trigger   after round 1's count (the state before the round, after `before`): each
#             rule's decision and ball, into `fire` and `geo`
#   race      (only with a weighted rule, `CreateCells(…; weight)`) after the last round,
#             over the lattice: each lane keeps the smallest key of its sites, by rule
#   apply     after the last round: each rule that fires, in rule order, takes the
#             lowest free slot that no event of the MCS used, moves the sites of its
#             ball to it one at a time through the model's commit (the trackers stay
#             exact), skips the sites of the cells in an event of the MCS (and, by
#             default, the frozen sites), and folds the frozen mask's counts
#
# A cell is in an event of the MCS when the site walk folded it (a cell that transitions,
# divides or is removed, or a daughter, in either round), or when a rule created it. The
# fold stamps it in `busy` with `mcs + 1`. On the CPU the apply launch runs only when a
# rule fires (`fire` is host memory there), and so does the race.
#
# The trigger and the apply are serial: a creation is rare, and one work item orders the
# sites of every ball and the rules without atomics. A model without `CreateCells` has no
# stage and no buffer.
#
# A weighted rule draws its center, site `i` with probability `w_i / Σ w`, as the winner of
# an exponential race: `argmin_i E_i / w_i` with `E_i` standard exponential. It needs no
# sum of the weights. The key of a site is a function of its own address (the MCS, the site
# and the rule's stream), and equal keys go to the lowest site, so the winner does not
# depend on the lanes, the threads or the solver. The race runs after the events, so the
# weights read the state that the creations find; the lanes' winners are folded in the
# apply. A quotient above the largest finite number counts as that number, so a site of
# positive weight always enters the race.
#
# Index bounds of the `@inbounds` below: a rule index `j` is ≤ the rules, the length of
# `fire` and the columns of `geo` (`N + 1` rows); a cell id `d` is ≤ the capacity, the
# length of every cell column and of `busy`; an owner read from `σ` is 0 or a cell id ≤
# the capacity; a site `i` is a `linear_index` of coordinates within the lattice, or in the
# range of a race lane, ≤ the sites; a lane `l` is ≤ the rows of `race.key` and
# `race.site`, whose columns, as the length of `race.reach`, are the rules; `acc` has
# `_NACC` entries.

"""The buffers of a `CreateCells` (else `nothing`): by cell, `busy`, the stamp
(`mcs + 1`) of the last MCS whose events used the cell; by rule, `fire` (1: the rule
fires) and `geo` (the ball: the center in rows `1:N`, the radius in row `N + 1`); and the
buffers of the race (`_lcc_race_bufs`)."""
_lcc_bufs(backend, z, ::Nothing, T, N, cap, nsite) = nothing
function _lcc_bufs(backend, z, cr::CreateCells, T, N, cap, nsite)
    n = length(cr.kinds)
    race = _lcc_race_bufs(backend, z, cr.race, T, n, nsite)
    return (; busy = z(Int64, cap), fire = z(Int32, n), geo = z(T, N + 1, n), race)
end

"""The buffers of the race of a `CreateCells` with weighted rules (else `nothing`): by
lane and rule, `key` and `site`, the smallest key of the lane's sites and its site (0: no
site of positive weight); by rule, `reach`, the radius of the region of the draw."""
_lcc_race_bufs(backend, z, ::Nothing, T, n, nsite) = nothing
function _lcc_race_bufs(backend, z, race, T, n, nsite)
    L = _lcc_lanes(backend, nsite)
    return (; key = z(T, L, n), site = z(site_index_type(nsite), L, n), reach = z(T, n))
end

# The lanes (work items) of a race over `nsite` sites, each a range of consecutive sites.
# The result does not depend on them. The apply folds the lanes in one work item, so a
# device has at most `_LCC_DEVICE_LANES`.
const _LCC_DEVICE_LANES = 1024
# tests: the number of lanes instead (0: none)
const _LCC_LANES = Base.ScopedValues.ScopedValue(0)
function _lcc_lanes(backend, nsite)
    L = _LCC_LANES[] > 0 ? _LCC_LANES[] : _lcc_default_lanes(backend)
    return clamp(L, 1, nsite)
end
_lcc_default_lanes(backend) = _LCC_DEVICE_LANES
_lcc_default_lanes(b::CPU) = 4 * Int(KernelInterface.multiprocessor_count(b))

"""The `CreateCells` arguments of the stages on `nsite` sites: the buffers and the hooks,
and for the race `per`, the sites of a lane."""
_lcc_args(::Nothing, ::Nothing, nsite) = nothing
function _lcc_args(b, cr::CreateCells, nsite)
    race = _lcc_race_args(b.race, cr.race, nsite)
    return (; b, cr.kinds, cr.skip_frozen, cr.trigger, cr.init!, cr.set!, cr.commit!, race)
end
_lcc_race_args(::Nothing, ::Nothing, nsite) = nothing
function _lcc_race_args(b, race, nsite)
    return (; race..., per = cld(Int(nsite), size(b.key, 1)))
end

"""The kernels of the stages, or `nothing` without a `CreateCells`: `stage!`, the trigger
and the apply (one work item), and `race!`, the race over its lanes, or `nothing`."""
_lcc_kernel(backend, ::Nothing) = nothing
function _lcc_kernel(backend, cr::CreateCells)
    return (; stage! = _lcc_stage!(backend, 1), race! = _lcc_race_kernel(backend, cr.race))
end
_lcc_race_kernel(backend, ::Nothing) = nothing
_lcc_race_kernel(backend, race) = _lcc_race!(backend, _lcc_race_group(backend))
_lcc_race_group(backend) = 256
# one lane per workgroup, which KernelAbstractions spreads over the threads
_lcc_race_group(::CPU) = 1

"""The refusals of a `CreateCells` on the state `st`: compartment clusters, the `pieces`
trackers, and a weighted rule without a model status word (`ArgumentError`)."""
_lcc_check(::Nothing, st) = nothing
function _lcc_check(cr::CreateCells, st)
    cr.race === nothing || _model_status_word(st.model) !== nothing || throw(
        ArgumentError(
            "lifecycle: a `CreateCells` with `weight` needs the model status word \
            (`CorePotts.MODEL_STATUS`, a 1-element `UInt32` array of `st.model`), which \
            reports a weight that is negative or not finite"
        )
    )
    _has_clusters(st) && throw(
        ArgumentError(
            "lifecycle: a `CreateCells` (`@create`) cannot run with compartment clusters"
        )
    )
    isempty(_lc_pieces(st.cell)) || throw(
        ArgumentError(
            "lifecycle: a `CreateCells` (`@create`) cannot keep the `pieces` trackers: \
            its commit has no connectivity check"
        )
    )
    return nothing
end

struct _LccTrigger end
struct _LccApply end

# one work item (per replica of a batched launch: `reps`)
@kernel function _lcc_stage!(a0, op, reps)
    a, _ = _replica_at(reps, a0, @index(Global, Linear))
    _lcc_item!(op, a)
end

# one lane of the race (per replica, as above)
@kernel function _lcc_race!(a0, reps)
    a, l = _replica_at(reps, a0, @index(Global, Linear))
    _lcc_race_lane!(a.cr.race, a, l)
end

# Host orchestration: the trigger after round 1's count, the race and the apply after the
# last round (on the CPU only when a rule fires, `_lcc_quiet`). Each returns its number of
# launches.
_lcc_trigger!(::Nothing, a, reps) = 0
_lcc_trigger!(k, a, reps) = _lcc_launch!(k.stage!, a, _LccTrigger(), reps)
_lcc_apply!(::Nothing, a, lanes, reps) = 0
function _lcc_apply!(k, a, lanes, reps)
    n = _lcc_race_launch!(k.race!, a, lanes, reps)
    return n + _lcc_launch!(k.stage!, a, _LccApply(), reps)
end
function _lcc_launch!(k!, a, op::O, reps) where {O}
    k!(a, op, _per_replica(reps, 1); ndrange = _launch_size(reps, 1))
    return 1
end
_lcc_race_launch!(::Nothing, a, lanes, reps) = 0
function _lcc_race_launch!(k!, a, lanes, reps)
    k!(a, _per_replica(reps, lanes); ndrange = _launch_size(reps, lanes))
    return 1
end
# the lanes of the race of the buffers `b` (0 without one)
_lcc_race_lanes(::Nothing) = 0
_lcc_race_lanes(b) = _lcc_race_rows(b.race)
_lcc_race_rows(::Nothing) = 0
_lcc_race_rows(race) = size(race.key, 1)
# on the CPU `fire` is host memory, and the trigger launch has returned: no rule fires
_lcc_quiet(backend, b) = false
_lcc_quiet(::CPU, b) = !_lcc_fired(b)

"""Whether a rule of the last checked MCS fired (`fire`, host memory on the CPU)."""
_lcc_fired(::Nothing) = false
_lcc_fired(b) = any(!=(Int32(0)), b.fire)

"""The fold's stamp: cell `c` is in an event of MCS `mcs`."""
@inline _lcc_busy!(::Nothing, c, mcs) = nothing
@inline function _lcc_busy!(cr, c, mcs)
    # bounds: c is a cell id ≤ the capacity, the length of busy
    @inbounds cr.b.busy[c] = Int64(mcs) + Int64(1)
    return nothing
end

"""The trigger stage: each rule's decision and ball."""
@inline function _lcc_item!(::_LccTrigger, a)
    cr = a.cr
    b = cr.b
    N = ndims(a.lat)
    T = eltype(b.geo)
    for j in 1:length(cr.kinds)
        f, c, r = cr.trigger(a.st, a.p, a.ctx, a.key, a.mcs, j)
        # bounds: j ≤ the rules, the length of fire and the columns of geo
        @inbounds b.fire[j] = Int32(f)
        for q in 1:N
            # bounds: q ≤ N, the rows of geo, and j as above
            @inbounds b.geo[q, j] = convert(T, c[q])
        end
        @inbounds b.geo[N + 1, j] = convert(T, r)  # bounds: N + 1 rows, j as above
        _lcc_reach!(cr.race, a, j)
    end
    return nothing
end
# the radius of the region of weighted rule `j`'s draw
@inline _lcc_reach!(::Nothing, a, j) = nothing
@inline function _lcc_reach!(race, a, j)
    reach = a.cr.b.race.reach
    # bounds: j ≤ the rules, the length of reach
    @inbounds reach[j] = convert(
        eltype(reach), race.reach(a.st, a.p, a.ctx, a.key, a.mcs, j)
    )
    return nothing
end

"""
Lane `l` of the race: for each weighted rule that fires, the smallest key `E_i / w_i` of the
lane's sites with a positive weight in the region, and its site. A weight that is negative
or not finite counts as 0 and sets `STATUS_CREATE_WEIGHT` in the model's status word.
"""
@inline function _lcc_race_lane!(race, a, l)
    b = a.cr.b
    lat = a.lat
    N = ndims(lat)
    T = eltype(b.geo)
    h = _lcc_spacing(a.ctx, T, Val(N))
    lo = (l - 1) * race.per + 1
    hi = min(l * race.per, nsites(lat))
    bad = false
    for j in 1:length(a.cr.kinds)
        # bounds: j ≤ the rules, the length of fire and of weighted
        (@inbounds(b.fire[j]) != Int32(0)) & @inbounds(race.weighted[j]) || continue
        # bounds: j ≤ the rules, the length of streams and reach
        stream = @inbounds race.streams[j]
        r = @inbounds b.race.reach[j]
        everywhere = r == T(Inf)
        tol = _lcc_tol(r)
        # bounds: q ≤ N, the rows of geo; j ≤ the rules, its columns
        c = ntuple(q -> @inbounds(b.geo[q, j]), Val(N))
        xc = _lcc_center(lat, c, h)
        best = T(Inf)
        site = 0
        for i in lo:hi
            in_domain(lat, i) || continue
            everywhere ||
                ((r >= zero(T)) & (_lcc_near2(lat, coordinates(lat, i), xc, h) <= tol)) ||
                continue
            w = convert(T, race.weight(a.st, a.p, a.ctx, a.key, a.mcs, i, j))
            # false for a NaN
            if !((w > zero(T)) & (w < T(Inf)))
                bad |= !(w == zero(T))
                continue
            end
            κ = min(exponential(T, draw(a.key, a.mcs, i, stream)[1]) / w, floatmax(T))
            if κ < best             # strict: equal keys go to the lowest site
                best = κ
                site = i
            end
        end
        # bounds: l ≤ the lanes, the rows of key and site; j ≤ the rules, their columns
        @inbounds b.race.key[l, j] = best
        @inbounds b.race.site[l, j] = site % eltype(b.race.site)
    end
    bad && raise_status!(_model_status_word(a.st.model), STATUS_CREATE_WEIGHT)
    return nothing
end

"""
Fold the lanes of the race of rule `j`: the lattice coordinates of the winner become the
center of the rule's ball (`geo`). Without a winner the radius becomes negative, a ball
without a site. Returns whether the center of `geo` is in lattice coordinates: `true` for a
weighted rule.
"""
@inline _lcc_pick!(::Nothing, a, j) = false
@inline function _lcc_pick!(race, a, j)
    @inbounds(race.weighted[j]) || return false     # bounds: j ≤ the rules
    b = a.cr.b
    T = eltype(b.geo)
    best = T(Inf)
    site = 0
    for l in 1:size(b.race.key, 1)
        # bounds: l ≤ the rows of key and site; j ≤ the rules, their columns
        κ = @inbounds b.race.key[l, j]
        # the lanes hold increasing sites, so equal keys go to the lowest site
        if κ < best
            best = κ
            site = Int(@inbounds b.race.site[l, j])
        end
    end
    N = ndims(a.lat)
    if site == 0
        @inbounds b.geo[N + 1, j] = -one(T)         # bounds: N + 1 rows, j as above
        return true
    end
    x = coordinates(a.lat, site)
    for q in 1:N
        # bounds: q ≤ N, the entries of x and the rows of geo; j as above
        @inbounds b.geo[q, j] = T(x[q])
    end
    return true
end

"""The apply stage: each rule that fires creates its cell (`CreateCells`)."""
@inline function _lcc_item!(::_LccApply, a)
    cr = a.cr
    b = cr.b
    st = a.st
    cell = st.cell
    stamp = Int64(a.mcs) + Int64(1)
    acc = a.dv.acc
    painted = false
    for j in 1:length(cr.kinds)
        # bounds: j ≤ the rules, the length of fire
        @inbounds(b.fire[j]) == Int32(0) && continue
        d = _lcc_slot(cell.volume, b.busy, stamp)
        if d == Int32(0)
            @inbounds acc[_ACC_CREATE_DEFERRED] += Int32(1)  # bounds: _NACC entries
            continue
        end
        k = @inbounds cr.kinds[j]  # bounds: j ≤ the rules, the length of kinds
        # bounds: j ≤ the rules, the length of skip_frozen
        skip_frozen = @inbounds cr.skip_frozen[j]
        drawn = _lcc_pick!(cr.race, a, j)
        # bounds: d is a cell id ≤ the capacity (`_lcc_slot`)
        k0 = @inbounds cell.kind[d]
        # bounds: as above
        @inbounds cell.kind[d] = convert(eltype(cell.kind), k)
        @inbounds cell.generation[d] += one(eltype(cell.generation))  # bounds: as above
        _map_entries(_Unlink(d), a.links)
        cr.init!(st, a.p, a.ctx, a.key, a.mcs, d, k)
        @inbounds b.busy[d] = stamp  # bounds: d ≤ the capacity, the length of busy
        moved, skipped = _lcc_paint!(a, b, d, k, j, stamp, skip_frozen, drawn)
        @inbounds acc[_ACC_CREATE_SKIPPED] += skipped  # bounds: _NACC entries
        painted |= moved > Int32(0)
        if moved == Int32(0)
            # not born (D-066): the slot stays free with its kind and generation
            @inbounds cell.kind[d] = k0  # bounds: d ≤ the capacity, as above
            @inbounds cell.generation[d] -= one(eltype(cell.generation))  # bounds: as above
            @inbounds acc[_ACC_CREATE_EMPTY] += Int32(1)  # bounds: _NACC entries
            continue
        end
        _birth!(a.births, d, Int32(0))
        _lc_advance!(a.births, Int32(1))
        cr.set!(st, a.p, a.ctx, a.key, a.mcs, d, j)
        @inbounds acc[_ACC_CREATED] += Int32(1)  # bounds: _NACC entries
    end
    painted && _lc_mask_fold!(a.refresh, a.dv, a.mcs)
    return nothing
end

"""The lowest free slot (volume 0) that no event of the MCS used, or 0."""
@inline function _lcc_slot(volume, busy, stamp)
    for d in 1:length(volume)
        # bounds: d ≤ the capacity, the length of volume and busy
        (@inbounds(volume[d]) == 0) & (@inbounds(busy[d]) != stamp) && return d % Int32
    end
    return Int32(0)
end

"""
Move the sites of rule `j`'s ball to new cell `d` of kind `k`, one site at a time through
the commit, in lattice order of the ball's box. Returns `(moved, skipped)`: the sites
moved, and those skipped because their owner is in an event of the MCS (`stamp`) or,
with `skip_frozen`, because the site is frozen (`ctx.mobility`). `drawn`: the center is a
site, in lattice coordinates (`_lcc_pick!`), so the ball is exact about it.
"""
@inline function _lcc_paint!(a, b, d, k, j, stamp, skip_frozen, drawn)
    lat = a.lat
    N = ndims(lat)
    T = eltype(b.geo)
    # bounds: q ≤ N + 1, the rows of geo; j ≤ the rules, its columns
    c = ntuple(q -> @inbounds(b.geo[q, j]), Val(N))
    # bounds: N + 1 rows, j ≤ the rules, as above
    r = @inbounds b.geo[N + 1, j]
    moved = Int32(0)
    skipped = Int32(0)
    (all(isfinite, c) & isfinite(r) & (r >= zero(T))) || return (moved, skipped)
    h = _lcc_spacing(a.ctx, T, Val(N))
    xc = drawn ? c : _lcc_center(lat, c, h)
    w = _lcc_halfwidth(lat, r, h)
    box = ntuple(q -> _lcc_range(xc[q], w[q], lat.dims[q], lat.periodic[q]), Val(N))
    tol = _lcc_tol(r)
    σ = a.st.ownership
    for I in CartesianIndices(box)
        x = Tuple(I)
        _lcc_dist2(lat, x, xc, h) <= tol || continue
        y = ntuple(q -> mod1(x[q], lat.dims[q]), Val(N))
        i = linear_index(lat, y)
        in_domain(lat, i) || continue
        o = @inbounds σ[i]  # bounds: i ≤ the sites (y within the lattice)
        o == d && continue
        # bounds: an owner o ≠ 0 is a cell id ≤ the capacity, the length of busy
        if ((o != 0) && (@inbounds(b.busy[o]) == stamp)) ||
                (skip_frozen && _lcc_frozen(a.ctx, i))
            skipped += Int32(1)
            continue
        end
        @inbounds σ[i] = d  # bounds: i ≤ the sites (above)
        a.cr.commit!(a.st, a.p, Proposal(i, i, y, 0, o % Int32, d), a.ctx)
        _owner_changed!(a.owner_changed, a.st, i)
        _lc_frozen!(a.refresh, a.dv.mcnt, lat, i, d, k)
        moved += Int32(1)
    end
    return (moved, skipped)
end

"""The lattice coordinates of a ball's center `c` (model coordinates, spacing `h`); on a
periodic axis, its image in the lattice's period, in `[1, L + 1)`."""
@inline function _lcc_center(lat, c, h)
    N = ndims(lat)
    T = eltype(c)
    x0 = _lcc_unembed(lat, ntuple(q -> c[q] / h[q], Val(N)))
    return ntuple(
        q -> lat.periodic[q] ? mod(x0[q] - one(T), T(lat.dims[q])) + one(T) : x0[q], Val(N)
    )
end

"""The largest squared distance of a closed ball of radius `r`, with its rounding."""
@inline function _lcc_tol(r::T) where {T}
    r2 = r * r
    return r2 + r2 * T(16) * eps(T)
end

"""The squared distance of lattice coordinates `x` from the center `xc` (spacing `h`)."""
@inline function _lcc_dist2(lat, x, xc, h)
    N = ndims(lat)
    T = eltype(xc)
    δ = embed(lat, ntuple(q -> T(x[q]) - xc[q], Val(N)))
    s = zero(T)
    for q in 1:N
        e = δ[q] * h[q]
        s += e * e
    end
    return s
end

"""`_lcc_dist2` of the site at `x`, on a periodic axis of `L` sites from its image whose
offset from `xc` is in `(-L/2, L/2]`: the image that the box of a ball holds
(`_lcc_range`)."""
@inline function _lcc_near2(lat, x, xc, h)
    T = eltype(xc)
    y = ntuple(Val(ndims(lat))) do q
        L = lat.dims[q]
        e = T(x[q]) - xc[q]
        lat.periodic[q] || return x[q]
        return x[q] + ifelse(e > T(L) / 2, -L, ifelse(e <= -T(L) / 2, L, 0))
    end
    return _lcc_dist2(lat, y, xc, h)
end

"""Whether site `i` is frozen: `!is_mobile` under the context's mobility (a static mask
or frozen kinds, `MaskMobility`); no site is frozen without one."""
@inline function _lcc_frozen(ctx, i)
    haskey(ctx, :mobility) || return false
    return !is_mobile(ctx.mobility, i)
end

"""The lattice spacing per axis (`ctx.spacing`, else 1) in type `T`."""
@inline function _lcc_spacing(ctx, ::Type{T}, ::Val{N}) where {T, N}
    haskey(ctx, :spacing) && return ntuple(q -> T(ctx.spacing[q]), Val(N))
    return ntuple(_ -> one(T), Val(N))
end

"""The lattice coordinates of embedded position `v` (the inverse of `embed`)."""
@inline _lcc_unembed(::Lattice{N, M, Square}, v) where {N, M} = v
@inline function _lcc_unembed(::Lattice{2, M, Hexagonal}, v) where {M}
    T = typeof(v[1])
    x2 = v[2] * 2 / sqrt(T(3))
    return (v[1] - x2 / 2, x2)
end

"""Per axis, a half-width in lattice coordinates of the box that holds a ball of radius
`r` (spacing `h`)."""
@inline _lcc_halfwidth(::Lattice{N, M, Square}, r, h) where {N, M} =
    ntuple(q -> r / h[q], Val(N))
@inline function _lcc_halfwidth(::Lattice{2, M, Hexagonal}, r, h) where {M}
    T = typeof(r)
    s = sqrt(T(3))
    return (r / h[1] + r / (s * h[2]), 2 * r / (s * h[2]))
end

"""The box of a ball along one axis: center `x`, half-width `w`, `L` sites. A closed axis
clips it to `1:L`; a periodic axis keeps at most one period, around the center."""
@inline function _lcc_range(x::T, w::T, L::Int, periodic::Bool) where {T}
    if periodic
        # x lies in [1, L + 1): every offset from x in lo:(lo + L - 1) lies in (-L/2, L/2]
        if 2 * w + 1 >= L
            lo = unsafe_trunc(Int, floor(x - T(L) / 2)) + 1
            return lo:(lo + L - 1)
        end
        return unsafe_trunc(Int, floor(x - w)):unsafe_trunc(Int, ceil(x + w))
    end
    lo = max(x - w, one(T))
    hi = min(x + w, T(L))
    lo > hi && return 1:0
    return unsafe_trunc(Int, ceil(lo)):unsafe_trunc(Int, floor(hi))
end
