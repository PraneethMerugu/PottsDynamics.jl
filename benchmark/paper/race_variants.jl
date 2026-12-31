# Two research prototypes of the checkerboard's phase, for the race study of module 07.
#
# In the shipped sweep ("live"), the copies of one phase read each cell's totals while
# others of the phase change them. These two kernels take that race away in different ways.
# They are not in CorePotts and no user can choose them; they only show what the race costs
# and what its removal would.
#
# - `split`: every item of the phase decides, a barrier, then every accepted copy commits.
#   All decisions read the totals from the start of the phase.
# - `claims`: an item claims both cells of its copy with a priority. The item that holds
#   both claims decides and commits alone; the others wait for the next round, until none
#   waits. So every decision reads current totals and no copy runs beside another of its
#   cells.
#
# Both run a whole MCS in one workgroup (as `fused_mcs_kernel!`), so they need a lattice of
# at most `FUSED_GROUP_MAX` blocks and a model with these limits, which `check_race_model`
# tests: no phase but the sweep, no whole-cell connectivity, no link or per-pair energy (a
# claim covers the two cells of a copy only), and one attempt per sub-region (`region = 1`
# on a lattice that `parts` divides).
#
# The CPU backend runs them through KernelAbstractions too, which is how the smoke run
# checks their code. The claims need atomics of 64 bits, so they do not run on Metal.
module RaceVariants

using PottsDynamics.CorePotts: CorePotts
using PottsDynamics.CorePotts.KernelAbstractions: KernelAbstractions, @kernel, @index,
    @synchronize
const CP = CorePotts
const Atomix = CP.Atomix

const MODES = (:split, :claims)

"""Throws an `ArgumentError` when the prototypes do not cover the run `integ`."""
function check_race_model(integ)
    c = integ.cache
    f = integ.f
    l = c.layout
    why = if !(c isa CP.CheckerboardCache)
        "not a CheckerboardCPM run"
    elseif CP.nblocks(l) > CP.FUSED_GROUP_MAX
        "$(CP.nblocks(l)) blocks do not fit in one workgroup"
    elseif f.connectivity !== nothing || f.track !== nothing || c.serial !== nothing
        "whole-cell connectivity or a tracked energy"
    elseif CP._contact_pairs(integ.ctx) !== nothing
        "a per-pair contact store"
    elseif CP._recenters(integ.state.cell, integ.ctx)
        "cell moments, which a sweep centers again"
    elseif integ.lcache !== nothing || any(e -> e isa CP.Repeat, f.phases.mcs) ||
            !isempty(CP._order_phases(f.phases.mcs))
        "a phase beside the sweep"
    elseif prod(l.box) != 1 || any(!iszero, l.rem) || c.switches != 1
        "more than one attempt per sub-region"
    else
        return nothing
    end
    throw(ArgumentError("the race prototypes do not cover this run: $why"))
end

# The attempt of block `blk` in phase `q` up to the acceptance, as `CP.block_attempt!`,
# with no write: the accepted copy, or a proposal with `dir = 0`
@inline function decide(blk, a, q, off)
    st, f, p, ctx, law, key, mcs, layout, _, _, _, _, _, status, _ =
        CP._stay_args(a, q, off)
    lo, side = CP.block_region(layout, CP.block_coords(layout, blk), off)
    lat = ctx.lattice
    rd, ra, rs, _ = CP.draw(key, mcs, blk, CP.STREAM_BLOCK, CP._block_lid(q, 1))
    x = CP.block_site(lo, side, rs)
    t = CP.linear_index(lat, x)
    none = CP.Proposal(t, t, x, 0, Int32(0), Int32(0))
    dir = CP._source_dir(rd, st.ownership, ctx, t, x)
    dir == 0 && return none
    inside, y = CP.shift(lat, x, ctx.proposal.offsets[dir])
    (inside && CP.is_mobile(ctx.mobility, t)) || return none
    s = CP.linear_index(lat, y)
    CP.is_mobile(ctx.mobility, s) || return none
    # bounds: t and s are sites of the lattice
    o, n = @inbounds(st.ownership[t]), @inbounds(st.ownership[s])
    o == n && return none
    prop = CP.Proposal(t, s, x, dir, o, n)
    f.constraint(st, p, prop, ctx) || return none
    dH0 = f.delta_H(st, p, prop, ctx)
    temperature = f.temperature(st, p, prop, ctx)
    T = typeof(temperature)
    dH = CP._effective_dH(f, dH0, temperature, st, p, prop, ctx)
    if !isfinite(dH)
        # bounds: status has one entry
        @inbounds Atomix.@atomic status[1] |= CP.STATUS_NONFINITE
        return none
    end
    pr = CP._probability(law, p, T(dH), temperature)
    if !CP._valid_probability(pr)
        # bounds: status has one entry
        @inbounds Atomix.@atomic status[1] |= CP.STATUS_NONFINITE
        return none
    end
    CP._accept(
        law, pr, st.ownership, ctx, prop, T(dH), temperature, CP.uniform(T, ra)
    ) || return none
    return prop
end

@inline function commit!(blk, prop, a)
    # bounds: the target is a site of the lattice, and blk ≤ nblocks = length(cnt)
    @inbounds a.st.ownership[prop.target] = prop.new
    a.f.commit!(a.st, a.p, prop, CP.sweep_ctx(a.ctx, a.mcs))
    CP._count!(a.cnt, blk)
    return nothing
end

@kernel function split_mcs!(a)
    for q in (a.q0):(a.q1)
        i = @index(Local, Linear)
        on = i <= CP.nblocks(a.layout)
        off = CP._drawn_offset(a.layout, a.key, a.mcs, q, a.kN)
        prop = decide(on ? i : 1, a, q, off)
        @synchronize
        on && prop.dir != 0 && commit!(i, prop, a)
        @synchronize
    end
end

# The cells of the copy that block `blk` proposes in phase `q` (`old`, `new`), and whether
# it proposes one
@inline function cells_of(blk, a, q, off)
    lo, side = CP.block_region(a.layout, CP.block_coords(a.layout, blk), off)
    rd, _, rs, _ = CP.draw(a.key, a.mcs, blk, CP.STREAM_BLOCK, CP._block_lid(q, 1))
    x = CP.block_site(lo, side, rs)
    lat = a.ctx.lattice
    t = CP.linear_index(lat, x)
    dir = CP._source_dir(rd, a.st.ownership, a.ctx, t, x)
    dir == 0 && return Int32(0), Int32(0), false
    inside, y = CP.shift(lat, x, a.ctx.proposal.offsets[dir])
    inside || return Int32(0), Int32(0), false
    # bounds: both are sites of the lattice
    o = @inbounds a.st.ownership[t]
    n = @inbounds a.st.ownership[CP.linear_index(lat, y)]
    return o, n, o != n
end

# A claim's priority rises with the MCS, the phase and the round, so no claim is ever
# reset; within a round, the block number breaks the tie
@inline priority(mcs, q, round) = ((Int64(mcs) << 16 | q) << 10 | round) << 10
@inline holds(claim, c, pri) = c == 0 || @inbounds(claim[c]) == pri    # c ≤ capacity

@kernel function claims_mcs!(a)
    for q in (a.q0):(a.q1)
        i = @index(Local, Linear)
        on = i <= CP.nblocks(a.layout)
        blk = on ? i : 1
        off = CP._drawn_offset(a.layout, a.key, a.mcs, q, a.kN)
        old, new, waits = cells_of(blk, a, q, off)
        waits &= on
        round = 0
        more = true
        while more
            pri = priority(a.mcs, q, round)
            if waits
                # bounds: cell numbers are at most the capacity = length(claim)
                old != 0 && @inbounds Atomix.@atomic a.claim[old] max (pri | blk)
                new != 0 && @inbounds Atomix.@atomic a.claim[new] max (pri | blk)
            end
            @synchronize
            if waits
                if holds(a.claim, old, pri | blk) && holds(a.claim, new, pri | blk)
                    prop = decide(blk, a, q, off)
                    prop.dir != 0 && commit!(blk, prop, a)
                    waits = false
                else
                    # bounds: `left` has one entry
                    @inbounds Atomix.@atomic a.left[1] max pri + 1
                end
            end
            @synchronize
            # `left` holds this round's number only when an item still waits
            more = @inbounds(a.left[1]) == pri + 1
            round += 1
            @synchronize
        end
    end
end

"""
    RaceStepper(integ, mode)

Steps the run `integ` with the prototype `mode` (`:split` or `:claims`) by `race_step!`. The
integrator's clock, statistics and stop rules advance as in its own `step!`.
"""
struct RaceStepper{I, K, S}
    integ::I
    kernel::K
    scratch::S
    group::Int
end
function RaceStepper(integ, mode::Symbol)
    mode in MODES || throw(ArgumentError("unknown race prototype $(repr(mode))"))
    check_race_model(integ)
    b = integ.backend
    kernel = mode === :split ? split_mcs!(b) : claims_mcs!(b)
    scratch = mode === :split ? (;) : (;
            claim = KernelAbstractions.zeros(b, Int64, length(integ.state.cell.volume)),
            left = KernelAbstractions.zeros(b, Int64, 1),
        )
    G = integ.cache.group
    return RaceStepper(integ, kernel, scratch, G > 0 ? G : CP.nblocks(integ.cache.layout))
end

function race_step!(r::RaceStepper)
    ig = r.integ
    c = ig.cache
    CP.sync_launch!(c, CP._sweep_objects(ig))
    round = CP._fused_round(c, ig.p, ig.t, 1, length(c.order))
    a = CP._with_round(c.args, merge(round, r.scratch))
    r.kernel(a; ndrange = r.group, workgroupsize = r.group)
    ig.stats.launches += 1
    CP._after_mcs!(ig, ig.nmobile * ig.f.attempts, false)
    return nothing
end

end # module RaceVariants
