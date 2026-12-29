# Definitions of batched_tests.jl: field groups for batches of replicas, and the comparison
# of a batch with the solo runs of its replicas, bit for bit. `KIND` is where a batch runs:
# `:host` (the solo runtimes on the host threads), `:kernel` (the batched device kernels on
# the CPU, through PoCL) or `:device` (a GPU).
using LatticeFields.IR: Ex, table, table!, runtime
using LatticeFields.Problems: Problems as LFP, GroupSpec, FieldGroup, FieldStore,
    ExplicitEuler, ExplicitMap, BatchRefusal, group_batch, bind_batch, batch_stores,
    advance_batch!, set_active!, bind_group, advance!, group_program

# PoCL's device array moves by a byte offset, as the package extensions move theirs
const CLArray = KA.POCL.CLDeviceArray
@inline function Exec.replica_array(a::CLArray{T, N, A}, off::Int) where {T, N, A}
    return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end

"""
A field group for batches: `ps(r)` are replica `r`'s parameters, `ns(r)` its substep count,
`data` its input fields (`key => r -> values`), `tables(r)` its table values, `state` its
state keys and `read` the fields to compare.
"""
Base.@kwdef struct BatchCase
    name::String
    group::Any
    alg::Any = ExplicitEuler()
    ps::Any
    ns::Any = r -> 3
    data::Any = Pair{String, Any}[]
    tables::Any = r -> Vector{Float32}[]
    state::Vector{String} = ["u"]
    read::Vector{String} = state
    dt::Float64 = 0.1
end

draws(seed, n) = r -> rand(Xoshiro(100 * seed + r), Float32, n)

# D(u) ~ D Δu + α cell − γ u. The options add a value held on masked sites (`frame`), a
# rate read from a table by kind, the time, a hoisted value of the time, the clock's step
# index, a diagonal stencil (a Cartesian body) and an aux field `K ~ γ u + D`
function rd_group(
        dims; masked = false, tabled = false, timed = false, hoisted = false,
        clock = false, box = false, aux = false, only_aux = false
    )
    N = length(dims)
    params = ["D", "γ", "α", "g"]
    clock && push!(params, LFP.CLOCK_KEY)
    pb = ProgramBuilder(Grid(dims); periodic = ntuple(d -> d > 1, N), nparams = length(params))
    init = String[]
    u = field!(pb, "u"; role = only_aux ? :input : :state)
    cell = field!(pb, "cell"; role = :input, storage = U8)
    kind = tabled ? field!(pb, "kind"; role = :input, storage = I32) : nothing
    for s in (-1, 1)
        rule!(pb, FaceRule(u, 1, s, Coef(0), Coef(1), Coef(0)))
    end
    if masked
        frame = field!(pb, "frame"; role = :input, storage = U8)
        mf = field!(pb, "mask:u"; role = :aux, storage = U8)
        push!(pb.masks, IR.MaskDecl("mask:u", mf, IR.PERSIGMA))
        m = Int32(length(pb.masks))
        rule!(pb, NodeValueRule(u, m, Coef(1.0, 4), :harmonic))
        kb = kernel(pb)
        store(kb, mf, load(kb, frame))
        add!(pb, kb, "mask:u")
        push!(init, "mask:u")
    end
    if !only_aux
        du = field!(pb, "∂u"; role = :scratch)
        rates = tabled ? table!(pb, "rates"; storage = F32) : nothing
        kb = kernel(pb)
        c = load(kb, u)
        offs = [ntuple(d -> d == e ? s : 0, N) for e in 1:N for s in (-1, 1)]
        box && append!(offs, [ntuple(d -> d <= 2 ? (d == 1 ? a : b) : 0, N) for a in (-1, 1) for b in (-1, 1)])
        r = param(kb, 1) * (sum(load(kb, u; offset = o) for o in offs) - length(offs) * c) +
            param(kb, 3) * load(kb, cell) - param(kb, 2) * c
        tabled && (r = r + table(kb, rates, F32, load(kb, kind)) * c)
        timed && (r = r + param(kb, 4) * runtime(kb, 1) * coord(kb, 1))
        hoisted && (r = r + param(kb, 3) * exp(-param(kb, 2) * runtime(kb, 1)))
        clock && (r = r + param(kb, 1) * param(kb, 5))
        store(kb, du, r)
        add!(pb, kb, "rate:u")
    end
    if aux || only_aux
        K = field!(pb, "K"; role = :aux)
        kb = kernel(pb)
        store(kb, K, param(kb, 2) * load(kb, u) + param(kb, 1))
        add!(pb, kb, "aux:K")
    end
    spec = GroupSpec(
        program(pb); state = only_aux ? String[] : ["u"], kind = :rate, init, params,
        tables = tabled ? ["rates"] : String[], inputs = ["cell"]
    )
    return FieldGroup(spec)
end
# u ← a u(x − 1) + b w,  w ← u: a map of two fields
function map_group(dims)
    pb = ProgramBuilder(Grid(dims); periodic = (true, true), nparams = 2)
    u, w = field!(pb, "u"; buffers = 2), field!(pb, "w"; buffers = 2)
    kb = kernel(pb)
    store(kb, u, param(kb, 1) * load(kb, u; offset = (-1, 0)) + param(kb, 2) * load(kb, w))
    add!(pb, kb, "map:u")
    kb = kernel(pb)
    store(kb, w, load(kb, u))
    add!(pb, kb, "map:w")
    spec = GroupSpec(program(pb); state = ["u", "w"], kind = :map, params = ["a", "b"])
    return FieldGroup(spec; alg = ExplicitMap())
end

same_ps(r) = [0.4, 0.05, 0.3, 0.7]
vary_ps(r) = [0.1 + 0.02r, 0.01r, 0.3 + 0.1r, 0.5 + 0.1r]
vary_ns(r) = 1 + (3r) % 5                                   # 4, 2, 5, 3, 1, 4, …

function batch_cases()
    dims = (20, 15)
    n = prod(dims)
    cells(n) = "cell" => r -> rand(Xoshiro(7000 + r), UInt8[0, 1], n)
    frame = "frame" => r -> UInt8[(i % dims[1] in (0, 1)) for i in 1:n]
    kinds = "kind" => r -> rand(Xoshiro(8000 + r), Int32[1, 2, 3], n)
    ck(f) = r -> [f(r); 0.0]
    d3 = (9, 8, 6)
    return [
        BatchCase(; name = "one parameter set", group = rd_group(dims), ps = same_ps, data = [cells(n)]),
        BatchCase(; name = "an even count", group = rd_group(dims), ps = same_ps, ns = r -> 4, data = [cells(n)]),
        BatchCase(; name = "D, γ, α per replica", group = rd_group(dims), ps = vary_ps, data = [cells(n)]),
        BatchCase(;
            name = "D, γ, α and the count per replica", group = rd_group(dims),
            ps = vary_ps, ns = vary_ns, data = [cells(n)]
        ),
        BatchCase(;
            name = "a masked value per replica", group = rd_group(dims; masked = true),
            ps = vary_ps, ns = vary_ns, data = [cells(n), frame]
        ),
        BatchCase(;
            name = "a masked value for all", group = rd_group(dims; masked = true),
            ps = same_ps, data = [cells(n), frame]
        ),
        BatchCase(;
            name = "clipped at 0, the bound of `lower_bound`", group = rd_group(dims),
            alg = ExplicitEuler(; lower_bound = 0.0), ps = r -> [0.4, 9.0 + r, 0.0, 0.0],
            data = [cells(n)]
        ),
        BatchCase(;
            name = "tables with the same values", group = rd_group(dims; tabled = true),
            ps = vary_ps, data = [cells(n), kinds], tables = r -> [Float32[0.1, -0.2, 0.3]]
        ),
        BatchCase(;
            name = "tables per replica", group = rd_group(dims; tabled = true),
            ps = same_ps, data = [cells(n), kinds],
            tables = r -> [Float32[0.1r, -0.2, 0.3]]
        ),
        BatchCase(;
            name = "the time, one count", group = rd_group(dims; timed = true),
            ps = vary_ps, data = [cells(n)]
        ),
        BatchCase(;
            name = "the time, a count per replica", group = rd_group(dims; timed = true),
            ps = vary_ps, ns = vary_ns, data = [cells(n)]
        ),
        BatchCase(;
            name = "a hoisted time, one parameter set", group = rd_group(dims; hoisted = true),
            ps = same_ps, data = [cells(n)]
        ),
        BatchCase(;
            name = "a hoisted time, all per replica", group = rd_group(dims; hoisted = true),
            ps = vary_ps, ns = vary_ns, data = [cells(n)]
        ),
        BatchCase(;
            name = "a hoisted time, one parameter set, a count per replica",
            group = rd_group(dims; hoisted = true), ps = same_ps, ns = vary_ns,
            data = [cells(n)]
        ),
        BatchCase(;
            name = "the clock, all per replica", group = rd_group(dims; clock = true),
            ps = ck(vary_ps), ns = vary_ns, data = [cells(n)]
        ),
        BatchCase(;
            name = "a Cartesian body in 2D", group = rd_group(dims; box = true),
            ps = vary_ps, data = [cells(n)]
        ),
        BatchCase(;
            name = "a Cartesian body in 3D", group = rd_group(d3; box = true),
            ps = vary_ps, ns = vary_ns, data = [cells(prod(d3))]
        ),
        BatchCase(;
            name = "3D", group = rd_group(d3), ps = vary_ps, data = [cells(prod(d3))]
        ),
        BatchCase(;
            name = "state and aux fields", group = rd_group(dims; aux = true),
            ps = vary_ps, ns = vary_ns, data = [cells(n)], read = ["u", "K"]
        ),
        BatchCase(;
            name = "aux fields only", group = rd_group(dims; only_aux = true),
            ps = vary_ps, ns = r -> 0, data = [cells(n), "u" => draws(1, n)],
            state = String[], read = ["K"]
        ),
        BatchCase(;
            name = "a map of two fields", group = map_group(dims), alg = ExplicitMap(),
            ps = r -> [0.5 + 0.01r, 0.4], ns = r -> 1, state = ["u", "w"]
        ),
    ]
end

bk(kind, dev) = kind === :device ? dev : KA.CPU()

# the stores of `R` replicas: in dense `(sites..., R)` arrays, or in an arena of records
function case_stores(kind, backend, prog, R; layout = :dense)
    kind === :kernel || layout === :arena || return last(batch_stores(backend, prog, R)), 0, nothing
    len(f) = LFP.nsites(prog, f.levels[1]) * LFP.ncomp(f)
    jt(f) = LFP.juliatype(f.storage)
    off, offs = 0, Dict{Tuple{Int, Int}, Int}()
    for (i, f) in enumerate(prog.fields), s in 1:(f.buffers)
        offs[(i, s)] = off
        off += cld(len(f) * sizeof(jt(f)), 256) * 256
    end
    S = off + 256                                       # a gap between two records
    bytes = fill!(KA.allocate(backend, UInt8, S * R), 0x00)
    part(T, n, o) = if kind === :kernel
        unsafe_wrap(Array, Ptr{T}(pointer(bytes) + o), n)
    else
        reinterpret(T, view(bytes, (o + 1):(o + n * sizeof(T))))
    end
    stores = map(1:R) do r
        bufs = [
            Any[part(jt(f), len(f), (r - 1) * S + offs[(i, s)]) for s in 1:(f.buffers)]
                for (i, f) in enumerate(prog.fields)
        ]
        FieldStore(
            backend, bufs, ones(Int, length(prog.fields)), Any[
                fill!(KA.allocate(backend, LFP.juliatype(t.storage), 1), 0) for t in prog.tables
            ]
        )
    end
    return stores, S, bytes
end

function case_fill!(c::BatchCase, prog, st, r)
    slot1(k) = st.bufs[LFP.fieldid(prog, k)][1]
    for (j, k) in enumerate(c.state)
        a = slot1(k)
        copyto!(a, draws(j, length(a))(r))
    end
    for (k, f) in c.data
        a = slot1(k)
        copyto!(a, eltype(a).(f(r)))
    end
    for (i, v) in enumerate(c.tables(r))
        a = KA.allocate(st.backend, Float32, length(v))
        st.tables[i] = copyto!(a, v)
    end
    return st
end
function case_bind(c::BatchCase, st, r)
    # (Float32 on every backend, so the host and a device compare alike)
    options = CompileOptions(; T = Float32, float64_ok = Exec.supports(st.backend, Float64))
    return bind_group(
        c.group, c.alg, st, c.ps(r); n = c.ns(r), dt = c.dt, c = 0.0f0, ends_in = :slot1,
        backend = st.backend, options, V = Float32, end_aux = true
    )
end
function case_batch(c::BatchCase, kind, dev, R; layout = :dense)
    backend = bk(kind, dev)
    prog = group_program(c.group, c.alg)
    stores, record, hold = case_stores(kind, backend, prog, R; layout)
    foreach(r -> case_fill!(c, prog, stores[r], r), 1:R)
    rts = [case_bind(c, stores[r], r) for r in 1:R]
    return group_batch(rts; record, device = kind !== :host), stores, hold
end
function case_solo(c::BatchCase, kind, dev, r)
    prog = group_program(c.group, c.alg)
    st = case_fill!(c, prog, FieldStore(bk(kind, dev), prog), r)
    return case_bind(c, st, r)
end
bits(a) = reinterpret(UInt8, vec(Array(a)))
case_read(c::BatchCase, st) =
    [bits(st.bufs[LFP.fieldid(group_program(c.group, c.alg), k)][1]) for k in c.read]
clock_at(w, dt) = (w * dt, w)

"""
Steps a batch of `R` replicas of `c` for the windows `masks` (one set of active replicas for
each window; `nothing`: all) and each replica alone for the windows in which it was active.
Returns the replicas whose fields equal the solo run's bit for bit, and the batch.
"""
function compare_case(c::BatchCase, kind, dev, R; masks = fill(nothing, 4), layout = :dense)
    b, stores, hold = case_batch(c, kind, dev, R; layout)
    same = GC.@preserve hold begin
        for (w, m) in enumerate(masks)
            m === nothing || set_active!(b, m)
            advance_batch!(b, clock_at(w - 1, c.dt))
        end
        KA.synchronize(b.backend)
        map(1:R) do r
            rt = case_solo(c, kind, dev, r)
            for (w, m) in enumerate(masks)
                (m === nothing || m[r]) && advance!(rt, clock_at(w - 1, c.dt))
            end
            KA.synchronize(b.backend)
            x, y = case_read(c, rt.store), case_read(c, stores[r])
            # the fields moved (a comparison of two zero fields shows nothing)
            x == y && any(v -> any(!iszero, v), x)
        end
    end
    return same, b
end
