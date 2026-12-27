# Definitions of ensemble_fields_tests.jl (included after shared/gg_model.jl): a
# chemotaxis model whose cells secrete a field, for batches of trajectories. The copies
# read contacts, the field and a connectivity-free ΔH, and no cell volume (`λ = 0` drops the
# term from the code), so a run is the same in any order of the work items and a batch
# equals its solo runs bit for bit.
using CorePotts: LatticeFields, chemotaxis_delta, Part, FieldPhase, BatchedFieldCache,
    batched_field_cache, batched_field_step!
using CorePotts.LatticeFields: IR, Problems as LFP
using CorePotts.LatticeFields.Compile: CompileOptions
using CorePotts.LatticeFields.Problems: ExplicitEuler

# D(c) ~ D Δc + α cell − γ c (1 − cell), zero flux; with `masked`, c = g on `frame` sites
function chemo_group(dims; masked = false)
    pb = IR.ProgramBuilder(IR.Grid(dims); periodic = (false, false), nparams = 4)
    c = IR.field!(pb, "c"; role = :state)
    cell = IR.field!(pb, "cell"; role = :input, storage = IR.U8)
    for d in 1:2, s in (-1, 1)
        IR.rule!(pb, IR.FaceRule(c, d, s, IR.Coef(0), IR.Coef(1), IR.Coef(0)))
    end
    init = String[]
    if masked
        frame = IR.field!(pb, "frame"; role = :input, storage = IR.U8)
        mf = IR.field!(pb, "mask:c"; role = :aux, storage = IR.U8)
        push!(pb.masks, IR.MaskDecl("mask:c", mf, IR.PERSIGMA))
        IR.rule!(pb, IR.NodeValueRule(c, Int32(1), IR.Coef(1.0, 4), :harmonic))
        kb = IR.kernel(pb)
        IR.store(kb, mf, IR.load(kb, frame))
        IR.add!(pb, kb, "mask:c")
        push!(init, "mask:c")
    end
    dc = IR.field!(pb, "∂c"; role = :scratch)
    kb = IR.kernel(pb)
    u, s = IR.load(kb, c), IR.load(kb, cell)
    nb = sum(IR.load(kb, c; offset = o) for o in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    IR.store(
        kb, dc, IR.param(kb, 1) * (nb - 4u) + IR.param(kb, 3) * s -
            IR.param(kb, 2) * u * (1 - s)
    )
    IR.add!(pb, kb, "rate:c")
    spec = LFP.GroupSpec(
        IR.program(pb); state = ["c"], kind = :rate, init, params = ["D", "γ", "α", "g"],
        inputs = ["cell"]
    )
    return LFP.FieldGroup(spec)
end

function chemo_delta_H(st, p, prop, ctx)
    J(a, b) = @inbounds p.J[kindidx(st, a), kindidx(st, b)]
    return contact_delta(st.ownership, ctx, prop, J) + chemotaxis_delta(st.site.c, prop, p.χ)
end
# the CPM's input of the field: 1 on cell sites
function chemo_fill!(st, p, ctx, key, mcs, i)
    # bounds: a site phase runs over 1:nsites
    @inbounds st.site.cell[i] = UInt8(st.ownership[i] != 0)
    return nothing
end

# the substeps follow D: the count of a run differs with its parameters
chemo_substeps(pr) = max(ceil(Int, 5 * pr[1]), 1)

function chemo_problem(
        dims, r; T = Float32, masked = false, float64_ok = true, passes = 1, vary = true
    )
    q = vary ? r : 1
    p = (;
        J = SMatrix{3, 3, T}(0, 16, 16, 16, 2, 11, 16, 11, 14), χ = T(200 + 20q), T = T(10),
        D = T(0.2 + 0.1q), γ = T(0.01q), α = T(0.05 + 0.02q), g = T(0.1q),
    )
    σ, kinds = blocks(dims, 6; gap = 3)
    zc() = zeros(T, dims)
    frame = [UInt8(i[1] in (1, dims[1]) || i[2] in (1, dims[2])) for i in CartesianIndices(dims)]
    site = (;
        c = zc(), c__next = zc(), cell = zeros(UInt8, dims),
        (masked ? (; frame, c__mask = zeros(UInt8, dims)) : (;))...,
    )
    prt(k) = Part{:site, k}()
    group = chemo_group(dims; masked)
    # the program's fields by key: the state arrays of each
    bind = Dict(
        "c" => (prt(:c), prt(:c__next)), "cell" => (prt(:cell), nothing),
        "frame" => (prt(:frame), nothing), "mask:c" => (prt(:c__mask), nothing)
    )
    alg = ExplicitEuler(; lower_bound = 0.0)
    prog = LFP.group_program(group, alg)
    field = FieldPhase{:__fields1}(
        group, alg, Tuple(bind[f.key] for f in prog.fields);
        params = [:D, :γ, :α, :g], substeps = chemo_substeps, dt = 1 / passes, period = 1.0,
        options = CompileOptions(; T, float64_ok), T
    )
    entry = (SitePhase(chemo_fill!), field)
    lc = CorePotts.LifecyclePhase()
    mcs = if passes == 1
        (SweepPhase(), entry, lc)
    else
        (CorePotts.Repeat(passes, (SweepPhase(), entry)), lc)
    end
    f = CPMFunction(
        chemo_delta_H; temperature = gg_temperature,
        phases = CorePotts.Phases(; mcs, at_init = ())
    )
    prob = PottsProblem(
        f, initial_state(σ, kinds; site), Lattice(dims; boundary = Closed()), (0, 100), p;
        seed = 11
    )
    return remake(prob; replica = prob.replica + UInt32(r)), field
end
chemo_ns(R) = [chemo_substeps((0.2 + 0.1r,)) for r in 1:R]
bits(a) = reinterpret(UInt8, vec(Array(a)))
