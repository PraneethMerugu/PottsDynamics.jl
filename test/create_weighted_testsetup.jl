# The models and the oracle of `@create … at = Weighted(w; within, radius)`, for
# test/create_weighted_tests.jl and the device item in test/gpu_acceptance_tests.jl. The
# cells hold still (at this temperature every copy raises the energy), so the creations
# alone change the ownership.

@testsetup module CreateWeightedSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts

# one cell of one site per MCS: the cell of the MCS before is removed first
@potts_model CWPoint begin
    @structural_parameters dims = (8, 8)
    @kinds medium A
    @variables begin
        w(site) = 1.0
        vt(cell) = 1.0
    end
    @lattice Lattice(dims)
    @energy cells => 20.0 * (volume - vt)^2
    @remove cells(A) when = true
    @create A when = true, at = Weighted(w), vt => volume
    @sweep Metropolis(; temperature = 1.0e-9)
end

# one more cell of one site in each of the first `n` MCS, on a free site: cell `d` keeps the
# site of MCS `d - 1`, so the last state holds the sequence. The weight reads a site
# variable, the owner, the position, a parameter and the MCS.
@potts_model CWLog begin
    @structural_parameters begin
        dims = (12, 10)
        n = 40
    end
    @kinds medium A
    @parameters begin
        rate = 1.0
        rad = 4.0
    end
    @variables begin
        w(site) = 1.0
        vt(cell) = 1.0
        born(cell) = -1.0
    end
    @lattice Lattice(dims)
    @energy cells => 20.0 * (volume - vt)^2
    @create A when = mcs < n, at = Weighted(
            rate * w * (owner == 0) * (1 + position[1] / 4 + mcs % 3);
            within = Sphere((1.0 + mcs % 5, 5.0), rad)
        ), vt => volume, born => mcs
    @sweep Metropolis(; temperature = 1.0e-9)
end

# a disc of radius `rcell` about a site of the disc (`center`, `reach`); two rules
@potts_model CWDisc begin
    @structural_parameters begin
        dims = (20, 16)
        geometry = Square()
        boundary = Periodic()
        spacing = nothing
        center = (3.0, 8.0)
    end
    @kinds medium A B
    @parameters begin
        reach = 4.0
        rcell = 2.0
    end
    @variables begin
        w(site) = 1.0
        vt(cell) = 1.0
    end
    @lattice Lattice(dims; geometry, boundary, spacing)
    @energy cells => 20.0 * (volume - vt)^2
    @remove cells(A, B) when = true
    @create A when = true, at = Weighted(w; within = Sphere(center, reach), radius = rcell),
        vt => volume
    @create B when = mcs % 2 == 1, at = Weighted(w), vt => volume
    @sweep Metropolis(; temperature = 1.0e-9)
end

# the lattices of the `CWDisc` tests
const CW_DISCS = (
    ("periodic", (;)),
    ("closed", (; boundary = Closed())),
    ("hexagonal", (; geometry = Hexagonal(), center = (10.0, 4.0))),
    ("hexagonal, closed", (; geometry = Hexagonal(), boundary = Closed())),
    ("spacing", (; spacing = (0.7, 1.3), center = (2.1, 10.4))),
)

"""Weights over three orders of magnitude, with a zero at every third site."""
cw_weights(dims) = [
    i % 3 == 0 ? 0.0 : 10.0^(3.5 * ((7i) % prod(dims)) / prod(dims) - 1)
        for i in LinearIndices(dims)
]

"""The problem of `sys` on an empty lattice with the weights `w` (site variable)."""
function cw_problem(
        sys, w; T = Float64, tspan = (0, 100), capacity = 4, seed = 1, p = nothing
    )
    op = Any[ownership => zeros(Int32, size(w)), kind => Symbol[], :w => w]
    p === nothing || append!(op, p)
    return PottsProblem(sys, op, tspan; T, capacity, seed)
end

"""The draw by definition: the site with the smallest `E_i / w_i`, one site at a time in
`Float64`, with the documented address of each site's word; 0 without a positive weight."""
function cw_oracle(w, key, mcs, j)
    stream = CorePotts.stream_id("Potts.create.$j")
    keys = map(eachindex(w)) do i
        u = (Float64(CorePotts.draw(key, mcs, i, stream)[1]) + 0.5) / 2.0^32
        return w[i] > 0 ? -log(1 - u) / Float64(w[i]) : Inf
    end
    return all(isinf, keys) ? 0 : argmin(vec(keys))
end

"""The site of the only cell of `st` (0 without one)."""
cw_site(st) = something(findfirst(!=(0), vec(Array(st.ownership))), 0)
"""The sites of cells `1:n` of one site each."""
function cw_sites(st, n)
    σ = vec(Array(st.ownership))
    return [something(findfirst(==(d), σ), 0) for d in 1:n]
end

"""The lifecycle counts of a solution or an integrator, as a tuple."""
function cw_stats(x)
    s = x.stats.lifecycle
    return ntuple(k -> getfield(s, k), fieldcount(typeof(s)))
end

const CW_KW = (; save_start = false, save_end = false, save_everystep = false)

"""The sites that `prob` (`CWPoint`) draws in `n` MCS by `alg`, and the integrator."""
function cw_run(prob, alg, n)
    integ = init(prob, alg; CW_KW...)
    sites = zeros(Int, n)
    for k in 1:n
        step!(integ)
        sites[k] = cw_site(integ.state)
    end
    return sites, integ
end

"""The sites of lattice `lat` (spacing `h`) within `r` of `c` (model coordinates), at the
nearest periodic image, by brute force."""
function cw_ball(lat, h, c, r)
    N = length(lat.dims)
    shifts = Iterators.product(ntuple(q -> lat.periodic[q] ? (-1:1) : (0:0), N)...)
    return map(CartesianIndices(lat.dims)) do I
        minimum(shifts) do s
            x = ntuple(q -> Float64(I[q] + s[q] * lat.dims[q]), N)
            return sum(abs2, CorePotts.embed(lat, x) .* h .- c)
        end <= r^2 * (1 + 1.0e-9)
    end
end

"""Six replicas of `prob` (`CWLog`) with their own weights and regions: number 3 has no
positive weight, and number 6 has negative weights, so its run fails."""
cw_replicas(prob) = map(1:6) do r
    rate = r == 3 ? 0.0 : r == 6 ? -1.0 : 1.0r
    return remake(prob; replica = r, p = [:rate => rate, :rad => 4.0 + r])
end

"""
The site that weighted rule `j` of the integrator `integ` draws in MCS `mcs` (0: none), by
the stages' own code on the host, with the buffers of the race in the float type `T` and `L`
lanes. A device has `T = Float32`; a run on the CPU has `Float64`, also when the problem is
in `Float32`.
"""
function cw_race(integ, mcs; j = 1, T = Float32, L = 1)
    d = integ.lcache.device.args
    lat = integ.ctx.lattice
    M, N = length(lat.dims), CorePotts.nsites(lat)
    n = length(d.cr.kinds)
    race = (; key = zeros(T, L, n), site = zeros(Int32, L, n), reach = zeros(T, n))
    b = (; fire = zeros(Int32, n), geo = zeros(T, M + 1, n), race)
    cr = (;
        b, d.cr.kinds, d.cr.trigger, race = merge(d.cr.race, (; per = cld(N, L))),
    )
    a = (; st = integ.state, integ.p, integ.ctx, integ.key, mcs, lat, cr)
    CorePotts._lcc_item!(CorePotts._LccTrigger(), a)
    foreach(l -> CorePotts._lcc_race_lane!(cr.race, a, l), 1:L)
    b.fire[j] == 1 && CorePotts._lcc_pick!(cr.race, a, j) || return 0
    b.geo[M + 1, j] < 0 && return 0
    return CorePotts.linear_index(lat, ntuple(q -> Int(b.geo[q, j]), M))
end

# `solve` runs by `CheckerboardCPM` for the device and the CPU
const CW_CB = CheckerboardCPM(; proposal = Moore(1))

include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end
