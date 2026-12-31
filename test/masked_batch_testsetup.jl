# A multiscale model on a lattice with a domain, for test/masked_batch_tests.jl and its
# device item in test/gpu_acceptance_tests.jl: four diffusing fields that stop at the domain
# edge, a stiff component in each cell, a frozen kind that cells turn into, a weighted
# creation, division and removal, on a clock of several sweeps. No copy reads a cell volume,
# so a run is the same in any order of the work items, and a trajectory of a batch must
# equal its solo run bit for bit, also on a device.

@testsetup module MaskedBatchSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, ExplicitEuler, Rosenbrock23
using PottsDynamics.CorePotts: BatchObservable
using SciMLBase: SciMLBase, ReturnCode

module MaskedSignals
    using PottsDynamics.ModelingToolkitBase: PDESystem, System, Differential, @variables,
        @parameters, t_nounits as t, D_nounits as D
    using PottsDynamics.LatticePDE: laplacian, lattice_domain
    const Dt = Differential(t)
    @parameters x y
    @variables u(..) v(..) w(..) z(..) s_u(..) [input = true] s_v(..) [input = true]
    function fields(lattice)
        @parameters D_u = 0.6 D_v = 0.3 D_w = 0.2 D_z = 0.1 k = 0.05
        a, b, c, d = u(t, x, y), v(t, x, y), w(t, x, y), z(t, x, y)
        su, sv = s_u(t, x, y), s_v(t, x, y)
        eqs = [
            Dt(a) ~ D_u * laplacian(a) + su - k * a,
            Dt(b) ~ D_v * laplacian(b) + sv - k * b,
            Dt(c) ~ D_w * laplacian(c) + k * a - k * c,
            Dt(d) ~ D_z * laplacian(d) + k * b * c - k * d,
        ]
        return PDESystem(
            eqs, [], lattice_domain(t, (x, y), lattice), [t, x, y],
            [a, b, c, d, su, sv], [D_u, D_v, D_w, D_z, k]; name = :signals
        )
    end
    # rates over four orders of magnitude, with a product: stiff and not linear
    function cell()
        @variables p(t) = 0.0 q(t) = 1.0 r(t) = 0.0
        @parameters local_u = 0.0 fast = 200.0 slow = 0.02
        eqs = [
            D(p) ~ fast * (local_u - p) - p * q,
            D(q) ~ fast * (p - q * r) + slow * (1 - q),
            D(r) ~ slow * (1 + q - r),
        ]
        return System(eqs, t, [p, q, r], [local_u, fast, slow]; name = :net)
    end
end

@potts_model MaskedLobule begin
    @structural_parameters begin
        dims = (32, 28)
        domain = nothing
        geometry = Square()
        sweeps = 3
    end
    tick = Every(sweeps)
    @kinds begin
        medium
        A
        B
        wall[frozen]
    end
    @parameters begin
        J = 0.5
        χ = 10.0
        p_dead = 0.06
        p_new = 0.25
        p_split = 0.2
        p_out = 0.12
        V_split = 6.0
        T = 4.0
    end
    @variables begin
        local_u(cell) = 0.0
        age(cell) = 0.0
        spot(site) = 1.0
    end
    @lattice Lattice(dims; boundary = Closed(), neighborhood = Moore(1), geometry, domain)
    @components cells(A, B) net = MaskedSignals.cell()
    @fields u, v, w, z = MaskedSignals.fields(dims) (
        MaskedSignals.s_u => ifelse(kind == A, 0.4, 0.0),
        MaskedSignals.s_v => ifelse(kind == B, net.r[owner], 0.0),
    )
    @energy contacts => J
    @drive Chemotaxis(u; strength = χ)
    @equations net.local_u ~ local_u
    @before_mcs tick local_u ~ integral(u) / max(volume, 1)
    @after_mcs tick age ~ Pre(age) + 1
    @transition cells(A) => wall when = (net.r > 0.05) & (rand() < p_dead)
    @divide cells(A, B) when = (volume >= V_split) & (rand() < p_split),
        along = RandomPlane()
    @remove cells(B) when = (age > 5) & (rand() < p_out)
    @create B when = rand() < p_new, at = Weighted(spot * (owner == 0); radius = 1.5),
        age => 0.0
    @sweep Metropolis(; temperature = T, mcs_duration = 1 // sweeps)
end

"""A six-sided domain in a lattice of `dims` sites, `r` sites from its center to a flat."""
function mb_domain(dims, r)
    c = (dims .+ 1) ./ 2
    return [
        abs(i[2] - c[2]) <= r &&
            abs(i[1] - c[1]) * sqrt(3) / 2 + abs(i[2] - c[2]) / 2 <= r
            for i in CartesianIndices(dims)
    ]
end

"""
The problem of `MaskedLobule` with the domain `domain`: squares of 4 × 4 sites, the last of
them a wall, and creation weights that also lie outside the domain.
"""
function mb_problem(;
        dims = (32, 28), domain = mb_domain(dims, 12), T = Float64, tspan = (0, 30),
        capacity = 96, seed = 5, kw...
    )
    sys = MaskedLobule(; name = :lobule, dims, domain, kw...)
    σ = zeros(Int32, dims)
    n = 0
    for i in 2:7:(dims[1] - 4), j in 2:7:(dims[2] - 4)
        box = CartesianIndices((i:(i + 3), j:(j + 3)))
        (domain === nothing || all(domain[box])) || continue
        n += 1
        σ[box] .= n
    end
    kinds = [c == n ? :wall : isodd(c) ? :A : :B for c in 1:n]
    spot = [1.0 + (7i) % 11 for i in LinearIndices(dims)]
    return PottsProblem(
        sys, [ownership => σ, kind => kinds, :spot => spot], tspan; T, seed, capacity,
        ode_solver = Rosenbrock23(), field_solver = ExplicitEuler(; substeps = 6)
    )
end
"""`R` replicas of `prob`, each with parameters of its own."""
function mb_replicas(prob, R)
    return [remake(prob; replica = r, p = [:χ => 5.0r, :T => 3.0 + r / 2]) for r in 1:R]
end

const MB_CB = CheckerboardCPM(; proposal = Moore(1))
const MB_NOSAVE = (; save_start = false, save_everystep = false, save_end = false)

# sites of the medium: a fold over the sites of the domain only; and the live cells
const MB_OBSERVE = (;
    medium = BatchObservable{Int32}(
        (st, p, ctx, key, mcs, i) -> Int32(@inbounds(st.ownership[i]) == 0); over = :sites
    ),
    alive = BatchObservable{Int32}(
        (st, p, ctx, key, mcs, c) -> Int32(@inbounds(st.cell.volume[c]) > 0)
    ),
)
mb_folds(σ, volume, domain) = (;
    medium = count(i -> domain[i] && σ[i] == 0, eachindex(σ)), alive = count(>(0), volume),
)

"""The phases and the other entries of a batch's MCS order."""
mb_entries(order) = reduce(vcat, [e isa Tuple ? Any[e...] : Any[e] for e in order])

"""The arrays of a state on the host, by name."""
function mb_arrays(u)
    part(s) = [string(s, ".", k) => Array(v) for (k, v) in pairs(getfield(u, s))]
    return Dict(["ownership" => Array(u.ownership); part(:cell); part(:site); part(:model)])
end
"""The names of the arrays in which two states differ (`isequal`: bit for bit but for the
sign of a `NaN`)."""
function mb_differ(a, b)
    x, y = mb_arrays(a), mb_arrays(b)
    keys(x) == keys(y) || return ["the names"]
    return sort!([k for k in keys(x) if !isequal(x[k], y[k])])
end
function mb_counts(x)
    s = x.stats.lifecycle
    return NamedTuple(f => getfield(s, f) for f in fieldnames(typeof(s)))
end

include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end
