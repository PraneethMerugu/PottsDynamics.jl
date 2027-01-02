# Batches of replicas of a discretized `PDESystem` (`LatticeFields.Problems.group_batch`):
# the field groups that `discretize` makes, with their stability bounds, masked values,
# tables and clock, stepped R at a time. Each replica equals its solo run bit for bit, with
# the substep count that its own parameters give.

@testsetup module LP_batched
using Test, LatticePDE
using ModelingToolkitBase: ModelingToolkitBase as MTKB, @parameters, @variables,
    Differential, PDESystem, t_nounits as t, D_nounits as D
using DomainSets: Interval
using LatticeFields: LatticeFields, Problems as LFP, Exec
using KernelAbstractions: KernelAbstractions as KA
include("shared/preamble.jl")

const CLArray = KA.POCL.CLDeviceArray
@inline function Exec.replica_array(a::CLArray{T, N, A}, off::Int) where {T, N, A}
    return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end

@parameters x y Db = 0.02 kb = 0.5 ab = 1.0 gb = 0.3 fb = 0.04 qb = 0.06
@variables ownb(..)::Int32 [input = true, bounds = (0, 4)]
@variables ub(..) vb(..) cellb(..)::Bool [input = true] frameb(..)::Bool [input = true]
const ube, vbe = ub(t, x, y), vb(t, x, y)
const celle, framee, owne = cellb(t, x, y), frameb(t, x, y), ownb(t, x, y)
box() = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
per(w) = [w(t, 0, y) ~ w(t, 1, y), w(t, x, 0) ~ w(t, x, 1)]

# secretion, decay and diffusion, held at `gb` on the frame
function secretion()
    return PDESystem(
        [D(ube) ~ Db * laplacian(ube) + ab * celle - kb * ube],
        [ub(0, x, y) ~ x * y, ube ~ masked(framee, gb)], box(), [t, x, y],
        [ube, celle, framee], [Db, kb, ab, gb]; name = :secretion
    )
end
# the masked value and a source follow the time
function driven()
    return PDESystem(
        [D(ube) ~ Db * laplacian(ube) + ab * celle * exp(-kb * t)],
        [ub(0, x, y) ~ x * y, ube ~ masked(framee, gb * (1 + t))], box(), [t, x, y],
        [ube, celle, framee], [Db, kb, ab, gb]; name = :driven
    )
end
# Gray–Scott: two coupled fields
function grayscott()
    return PDESystem(
        [
            D(ube) ~ Db * laplacian(ube) - ube * vbe^2 + fb * (1 - ube),
            D(vbe) ~ 0.5 * Db * laplacian(vbe) + ube * vbe^2 - (fb + qb) * vbe,
        ],
        [ub(0, x, y) ~ 1 - x * y / 2, vb(0, x, y) ~ x * y / 2, per(ub)..., per(vb)...],
        box(), [t, x, y], [ube, vbe], [Db, fb, qb]; name = :grayscott
    )
end
# diffusion inside each cell and a biased membrane between cells (`DivKGrad(:face)`)
function membrane()
    same = owne == across(owne)
    return PDESystem(
        [
            D(ube) ~ DivKGrad(:face)(
                ifelse(same, Db, gb * Db), ifelse(same, 1.0, 1 + ab * (owne == 1)), ube
            ) - kb * ube,
        ],
        [ub(0, x, y) ~ x * y, per(ub)...], box(), [t, x, y], [ube, owne],
        [Db, kb, ab, gb]; name = :membrane
    )
end

# two coupled fields on an irregular domain: a site outside keeps its value
@variables insideb(..)::Bool [input = true]
const insidee = insideb(t, x, y)
function lobule()
    return PDESystem(
        [
            D(ube) ~ Db * laplacian(ube) + ab * celle - kb * ube,
            D(vbe) ~ 0.5 * Db * laplacian(vbe) + gb * celle * exp(-t) - kb * vbe,
        ],
        [ub(0, x, y) ~ x * y, vb(0, x, y) ~ 1 - x], box(), [t, x, y],
        [ube, vbe, celle, insidee], [Db, kb, ab, gb]; name = :lobule
    )
end

const NB = 20
# (whole rows and single sites outside)
lobules() = [
    (i - 10.5)^2 + (j - 10.5)^2 < 70 && (i, j) != (9, 9) && j != 14 for i in 1:NB, j in 1:NB
]
cells(r) = [isodd((i ÷ 3 + j ÷ (r + 1))) for i in 1:NB, j in 1:NB]
owners(r) = [Int32(1 + (i > 8 + r % 4) + 2 * (j > 10)) for i in 1:NB, j in 1:NB]
frames() = [i in (1, NB) || j in (1, NB) for i in 1:NB, j in 1:NB]
function inputs(sys)
    sys === :grayscott && return []
    sys === :membrane && return [owne => owners(1)]
    sys === :lobule && return [celle => cells(1), insidee => lobules()]
    return [celle => cells(1), framee => frames()]
end
disc(sys, backend) = LFP.field_problem(
    discretize(
        sys(), LatticeDiscretization(
            Grid((NB, NB)); T = Float32, backend, domain = sys === lobule ? insidee : nothing
        );
        inputs = inputs(nameof(sys))
    )
)
# replica r's parameters by name
vary(r) = Dict(
    "Db" => 0.004 * r, "kb" => 0.4 + 0.1r, "ab" => 1.0 + 0.2r, "gb" => 0.1r,
    "fb" => 0.03 + 0.002r, "qb" => 0.06
)

"""
Steps `R` replicas of `sys` as one batch (`device`: the batched kernels) for `nw` windows
and each one alone; returns whether each replica's state is bitwise equal, and the counts.
"""
function batch_against_solo(sys, backend; R = 6, nw = 5, dt = 0.05, device = nothing)
    prob = disc(sys, backend)
    g = prob.group
    # (the bound does not see the cubic term of Gray–Scott: the count is given)
    alg = sys === grayscott ? ExplicitEuler(; substeps = 3) : ExplicitEuler()
    prog = LFP.group_program(g, alg)
    ps = [[get(vary(r), string(q), 0.0) for q in g.spec.params] for r in 1:R]
    ns = [LFP.substeps(g.spec, alg, dt, p) for p in ps]
    arrays, stores = if device === true && Exec.ishost(backend)
        host_stores(prog, R)
    else
        LFP.batch_stores(backend, prog, R; E = Float32)
    end
    function setup!(st, r)
        n = NB^2
        for (j, k) in enumerate(g.spec.state)
            u = Float32[(1 + sinpi(j * r * i / n)) / 3 for i in 1:n]
            copyto!(st.bufs[LFP.fieldid(prog, k)][1], u)
        end
        for f in g.spec.inputs
            a = st.bufs[LFP.fieldid(prog, f.key)][1]
            v = if startswith(f.key, "own")
                owners(r)
            elseif startswith(f.key, "inside")
                lobules()
            else
                startswith(f.key, "cell") ? cells(r) : frames()
            end
            copyto!(a, eltype(a).(vec(v)))
        end
        return st
    end
    kw = (;
        dt, c = 0.0f0, ends_in = :slot1, backend, options = prob.options, V = Float32,
    )
    rts = [
        LFP.bind_group(g, alg, setup!(stores[r], r), ps[r]; n = ns[r], kw...) for r in 1:R
    ]
    # the values that vary over the masked sites: written and read within a window
    scratch = findall(f -> startswith(f.key, "maskvalue:"), prog.fields)
    b = LFP.group_batch(rts; scratch, device)
    clock(w) = (w * dt, w)
    GC.@preserve arrays begin
        foreach(w -> LFP.advance_batch!(b, clock(w)), 0:(nw - 1))
        KA.synchronize(backend)
        same = map(1:R) do r
            st = setup!(LFP.FieldStore(backend, prog; E = Float32), r)
            rt = LFP.bind_group(g, alg, st, ps[r]; n = ns[r], kw...)
            foreach(w -> LFP.advance!(rt, clock(w)), 0:(nw - 1))
            KA.synchronize(backend)
            all(g.spec.state) do k
                a = Array(st.bufs[LFP.fieldid(prog, k)][1])
                z = Array(stores[r].bufs[LFP.fieldid(prog, k)][1])
                all(isfinite, a) && any(!iszero, a) &&
                    reinterpret(UInt32, a) == reinterpret(UInt32, z)
            end
        end
    end
    return same, ns
end
"""
The runtime of `lobule` with `n` substeps, its parameters and a function that reads the
fields of a slot. The start values are not constant across the domain's edge.
"""
function lobule_steps(backend, n; dt = 0.05)
    prob = disc(lobule, backend)
    g, alg = prob.group, ExplicitEuler(; substeps = n)
    prog = LFP.group_program(g, alg)
    st = LFP.FieldStore(backend, prog; E = Float32)
    put!(k, v) = copyto!(st.bufs[LFP.fieldid(prog, k)][1], vec(v))
    for (j, k) in enumerate(g.spec.state)
        put!(k, Float32[(1 + sinpi(j * i / 77)) / 3 for i in 1:(NB^2)])
    end
    for f in g.spec.inputs
        a = st.bufs[LFP.fieldid(prog, f.key)][1]
        copyto!(a, eltype(a).(vec(startswith(f.key, "cell") ? cells(2) : lobules())))
    end
    p = [get(vary(2), string(q), 0.0) for q in g.spec.params]
    rt = LFP.bind_group(
        g, alg, st, p; n, dt, c = 0.0f0, ends_in = :slot1, backend,
        options = prob.options, V = Float32
    )
    fields(slot) = [Array(st.bufs[LFP.fieldid(prog, k)][slot]) for k in g.spec.state]
    return rt, p, fields
end
# dense arrays as one `Array` per replica, for PoCL's device arrays
function host_stores(prog, R)
    arrays, _ = LFP.batch_stores(KA.CPU(), prog, R; E = Float32)
    stores = map(1:R) do r
        bufs = map(arrays) do bs
            n = length(bs[1]) ÷ R
            Any[unsafe_wrap(Array, pointer(a, (r - 1) * n + 1), n) for a in bs]
        end
        LFP.FieldStore(KA.CPU(), bufs, ones(Int, length(bufs)), Any[])
    end
    return arrays, stores
end
include("shared/export_all.jl")
end

@testitem "batched PDESystem replicas equal the solo runs (host)" setup = [
    LP_batched,
] tags = [:latticepde] begin
    @testset "$sys, batched kernels = $(device === true)" for
        sys in (secretion, driven, grayscott, membrane, lobule), device in (nothing, true)
        same, ns = batch_against_solo(sys, KA.CPU(); device)
        @test all(same)
        # the counts follow the diffusion constants
        @test sys === grayscott || (length(unique(ns)) > 1 && issorted(ns))
    end
end

@testitem "batched PDESystem replicas equal the solo runs (gpu)" setup = [
    LP_batched,
] tags = [:latticepde, :device, :gpu_only] begin
    pgpu = lowercase(get(ENV, "POTTS_GPU", ""))
    dev = if pgpu == "metal"
        using Metal: Metal
        Metal.MetalBackend()
    elseif pgpu == "cuda"
        using CUDA: CUDA
        isdefined(Main, :CUDANoFMA) || Base.include(
            Main,
            joinpath(@__DIR__, "..", "..", "..", "test", "shared", "cuda_no_fma.jl")
        )
        CUDA.CUDABackend()
    else
        using AMDGPU: AMDGPU
        AMDGPU.ROCBackend()
    end
    @testset "$sys" for sys in (secretion, driven, grayscott, membrane, lobule)
        same, ns = batch_against_solo(sys, dev; R = 12)
        @test all(same)
        @test sys === grayscott || length(unique(ns)) > 1
    end
    # a later substep skips the sites outside the domain; a hook before each substep turns
    # that off, and the plain bodies run
    @testset "sites outside the domain, $n substeps" for n in (1, 2, 3, 4)
        skip, _, fields = lobule_steps(dev, n)
        full, _, reference = lobule_steps(dev, n)
        host, _, onhost = lobule_steps(KA.CPU(), n)
        bodies = [l.launch.params[1] for s in skip.steps for l in s.launches]
        @test !isempty(bodies) && all(b -> b isa LFP._OutsideSkip, bodies)
        for w in 0:2
            LFP.advance!(skip, (0.05 * w, w))
            LFP.advance!(full, (0.05 * w, w), n, 0.05, (slot, t) -> nothing)
            LFP.advance!(host, (0.05 * w, w))
        end
        KA.synchronize(dev)
        @test fields(1) == reference(1) == onhost(1)
    end
end

@testitem "a settled substep skips the sites outside the domain" setup = [LP_batched] tags = [
    :latticepde,
] begin
    backend = KA.CPU()
    # the launches that skip: every store keeps the value outside the domain
    wrapped(rt) = [
        LFP._OutsideFuse(rt.program, rt.store)(l, [1 for _ in rt.store.cur]) !== nothing
            for l in rt.step.launches
    ]
    @testset "$sys" for sys in (secretion, driven, grayscott, membrane)
        prob = disc(sys, backend)
        alg = ExplicitEuler(; substeps = 2)
        prog = LFP.group_program(prob.group, alg)
        rt = LFP.bind_group(
            prob.group, alg, LFP.FieldStore(backend, prog; E = Float32),
            [0.1 for _ in prob.group.spec.params]; n = 2, dt = 0.05, c = 0.0f0, backend,
            options = prob.options, V = Float32
        )
        @test !any(wrapped(rt))
    end
    outside = .!vec(lobules())
    @testset "$n substeps" for n in (2, 3, 4)
        plain, _, reference = lobule_steps(backend, n)
        @test !any(l -> l.launch.params[1] isa LFP._OutsideSkip, plain.steps[1].launches)
        rt, p, fields = lobule_steps(backend, n)
        @test all(wrapped(rt))
        steps = map((1, 2)) do slot
            LFP.BoundStep(
                backend, rt.program, rt.step, rt.store, p;
                cur = LFP._cur(rt.store, rt.swaps, slot, true), c = 0.0f0,
                fuse = LFP._OutsideFuse(rt.program, rt.store)
            )
        end
        start, h = fields(1), 0.05 / n
        for j in 0:(n - 1)
            steps[1 + j % 2]((j * h, h, 0, j > 0))
            plain.steps[1 + j % 2]((j * h, h, 0))
            @test fields(1 + (j + 1) % 2) == reference(1 + (j + 1) % 2)
        end
        @test all(map((a, b) -> a[outside] == b[outside] && a != b, fields(1), start))
        # the control: the first substep has to write the sites outside
        late, q, unwritten = lobule_steps(backend, n)
        LFP.BoundStep(
            backend, late.program, late.step, late.store, q;
            cur = LFP._cur(late.store, late.swaps, 1, true), c = 0.0f0,
            fuse = LFP._OutsideFuse(late.program, late.store)
        )((0.0, h, 0, true))
        @test all(a -> all(iszero, a[outside]) && any(!iszero, a), unwritten(2))
    end
end
