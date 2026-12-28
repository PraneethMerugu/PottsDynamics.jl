# The models and the run of the per-cell conservation recipe (docs/src/manual/updates.md):
# used by conservation_tests.jl on the host and on a device.
module ConservationPDE
    using ..FieldPDE
    const DIMS = (40, 40)
    @parameters D_c = 0.1 k_c = 0.0 P_c = 0.0
    @variables c(..) = 0.0 own(..)::Int32 [input = true]
    const C, O = c(t, x, y), own(t, x, y)
    # a dye that decays and diffuses inside each cell (`P_c`: across the membranes)
    function confined()
        K = ifelse(O == across(O), D_c, P_c)
        return pdesys(
            [Dt(C) ~ DivKGrad(:face)(K, C) - k_c * C], [], DIMS, [C, O], [D_c, P_c, k_c];
            name = :confined
        )
    end
    # a membrane between kinds 1 and 2, biased, closed to the medium
    @parameters P_12 = 0.05 b_12 = 2.0 b_21 = 0.5
    @variables k(..)::Int32 [input = true]
    const κ = k(t, x, y)
    function membrane()
        closed = (κ == 0) | (across(κ) == 0)
        K = ifelse(O == across(O), D_c, ifelse(closed, 0.0, P_12))
        b = ifelse(
            (κ == 1) & (across(κ) == 2), b_12,
            ifelse((κ == 2) & (across(κ) == 1), b_21, 1.0)
        )
        return pdesys(
            [Dt(C) ~ DivKGrad(:face)(K, b, C)], [], DIMS, [C, O, κ],
            [D_c, P_12, b_12, b_21]; name = :membrane
        )
    end
end

# diffusion on the boundary sites of each cell: a site variable marks them
module RimPDE
    using ..FieldPDE
    @parameters D_m = 0.1
    @variables c(..) = 0.0 own(..)::Int32 [input = true]
    @variables rim(..)::Bool [input = true, bounds = (0, 1)]
    const C, O, R = c(t, x, y), own(t, x, y), rim(t, x, y)
    function dye()
        K = D_m * R * across(R) * (O == across(O))
        return pdesys(
            [Dt(C) ~ DivKGrad(:face)(K, C)], [], (40, 40), [C, O, R], [D_m]; name = :rimdye
        )
    end
end

# two cells that do not move, with a biased membrane between them
@potts_model BiasedPair begin
    @kinds medium A B
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @energy Volume(A, B; target = 64.0, strength = 1.0)
    @fields c = ConservationPDE.membrane() (
        ConservationPDE.own => owner, ConservationPDE.k => kind,
    )
    @sweep Metropolis(; temperature = 1.0e-6)
end

@potts_model MovingCells begin
    @kinds medium cell
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @energy begin
        cells(cell) => (volume - 64.0)^2
        contacts => 4.0 * (kind != neighbor_kind)
    end
    @sweep Metropolis(; temperature = 10.0)
end

# the recipe on a site variable
@potts_model ConservedSite begin
    @extend base = MovingCells()
    @variables begin
        c(site) = 0.0
        ref(cell) = 0.0
        cur(cell) = 0.0
    end
    @before_mcs ref ~ integral(c)
    @on_copy c[target] ~ ifelse(new != 0, c[source], 0.0)
    @after_mcs begin
        cur ~ integral(Pre(c))
        c ~ ifelse(
            (owner != 0) & (cur[owner] > 0), Pre(c) * ref[owner] / cur[owner], Pre(c)
        )
    end
end

# the control: the copy rule alone
@potts_model CopiedSite begin
    @extend base = MovingCells()
    @variables c(site) = 0.0
    @on_copy c[target] ~ ifelse(new != 0, c[source], 0.0)
end

# the recipe on a field that decays and diffuses inside each cell only
@potts_model ConservedField begin
    @extend base = MovingCells()
    @fields c = ConservationPDE.confined() (ConservationPDE.own => owner)
    @variables begin
        ref(cell) = 0.0
        cur(cell) = 0.0
    end
    @before_mcs ref ~ integral(c)
    @on_copy c[target] ~ ifelse(new != 0, c[source], 0.0)
    @after_mcs begin
        cur ~ integral(Pre(c))
        c ~ ifelse(
            (owner != 0) & (cur[owner] > 0), Pre(c) * ref[owner] / cur[owner], Pre(c)
        )
    end
end

# the recipe with a division of every cell in MCS 1: in the default order, and with the
# lifecycle between the reference and the rescale
@potts_model ConservedDivision begin
    @extend base = ConservedSite()
    @divide cells when = mcs == 1
end
@potts_model ConservedDivisionInside begin
    @extend base = ConservedDivision()
    @schedule sweep, lifecycle, after_mcs
end

# nine cells that keep their sites, with the boundary sites from a site variable and from
# the owners of the neighbor sites
@potts_model RimSite begin
    @kinds medium cell
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @energy Volume(cell; target = 64.0, strength = 1000.0)
    @variables onrim(site) = 0.0
    @fields c = RimPDE.dye() (RimPDE.own => owner, RimPDE.rim => onrim > 0)
    @sweep Metropolis(; temperature = 1.0e-6)
end
@potts_model RimCount begin
    @extend base = RimSite()
    @fields c = RimPDE.dye() (
        RimPDE.own => owner,
        RimPDE.rim => count(owner[n] != owner for n in VonNeumann(1)(site)) > 0,
    )
end

# the recipe in the two schedules it must not be combined with
@potts_model ConservedRepeat begin
    @extend base = ConservedField()
    @schedule repeat(4, sweep(fraction = 1 // 4), fields)
end
@potts_model ConservedFieldFirst begin
    @extend base = ConservedField()
    @schedule fields, sweep
end

const CONSERVE_CELLS = 9
conserve_start() = [1.0 + sin(0.7i) * cos(0.9j) for i in 1:40, j in 1:40]

"""
Nine touching cells of 8 × 8 sites over `n` MCS: the relative change of each cell's total of
`c`, the number of sites that changed owner, and whether the state stepped on the device.
The problem lives on the host; `backend` of `init` puts the state on the device.
"""
function conserve_run(
        M, alg; T = Float64, n = 100, p = [],
        backend = PottsDynamics.KernelAbstractions.CPU(), kw...
    )
    @named m = M()
    op = layout(
        Tiling((8, 8); region = (9:32, 9:32), spacing = 0, kinds = [:cell]), m
    )
    prob = PottsProblem(m, [op; :c => conserve_start(); p], (0, n); seed = 3, T, kw...)
    integ = init(prob, alg; backend, saveat = n)
    solve!(integ)
    sol, st = integ.sol, integ.state
    ondevice = !(st.ownership isa Array)
    ondevice == !(backend isa PottsDynamics.KernelAbstractions.CPU) ||
        error("the state of a run on $backend is a $(typeof(st.ownership))")
    σ = map(u -> Array(u.ownership), (sol.u[1], sol.u[end]))
    u = map(v -> Float64.(Array(v)), (sol[:c][1], sol[:c][end]))
    tot(k) = [sum(u[k][σ[k] .== a]) for a in 1:CONSERVE_CELLS]
    a, b = tot(1), tot(2)
    return (;
        sol.retcode, change = (b .- a) ./ a, moved = count(σ[1] .!= σ[2]),
        finite = all(isfinite, u[2]), ondevice,
    )
end
