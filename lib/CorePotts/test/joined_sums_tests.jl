# Joined cell sums: one `CellReduce` for up to four sums, in the launches of one. Each sum
# must equal the single phase's bit for bit.

@testsetup module CP_joined_sums
using Test, CorePotts, Random
using CorePotts: CorePotts, RNGKey, CPU, KernelAbstractions
using SciMLBase: SciMLBase, init, remake, step!
using ForwardDiff: ForwardDiff, Dual
include("shared/gg_model.jl")
include("shared/cell_sums.jl")
include("shared/host_batch.jl")

const JS_NAMES = (:a, :b, :c, :d)
# the site functions: three scales, both signs, and one that is zero in most cells
js_f1(st, p, ctx, key, mcs, i) = st.site.v[i]
js_f2(st, p, ctx, key, mcs, i) = st.site.v[i]^2 * 1.0e-9
js_f3(st, p, ctx, key, mcs, i) = st.site.v[i] / 3 - 1
function js_f4(st, p, ctx, key, mcs, i)
    x = st.site.v[i]
    return ifelse(st.ownership[i] == 3, x, zero(x))
end
const JS_FS = (js_f1, js_f2, js_f3, js_f4)

js_singles(n) = ntuple(k -> CellReduce((:cell, JS_NAMES[k]), JS_FS[k]), n)
function js_state(σ, v, n, types; outputs = 4)
    sc = reduce_scratch(n; outputs)
    cols = NamedTuple{JS_NAMES}(map(T -> fill(one(T), n), types))
    return initial_state(
        σ, ones(Int32, n); site = (; v), cell = (; cols..., sc.cell...), model = sc.model
    )
end
"""The launches of `phs` and the columns they leave, as bits."""
function js_run(st, phs)
    n = sum(ph -> ph(st, nothing, (;), RNGKey(0), 0, CPU()), phs)
    return n, map(k -> js_bits(getfield(st.cell, k)), JS_NAMES)
end
js_bits(x::AbstractArray) = collect(reinterpret(UInt8, x))
include("shared/export_all.jl")
end

@testitem "joined sums equal the single sums bit for bit" setup = [CP_joined_sums] tags = [
    :corepotts, :cell_sums,
] begin
    σ = cs_owners((40, 33))
    n = Int(maximum(σ)) + 2                                   # two slots without sites
    D2 = Dual{:js, Float64, 2}
    dual(x) = D2(x, ForwardDiff.Partials((2x, -x / 3)))
    try
        for (paired, m) in ((false, 2), (false, 4), (true, 3)),
                T in (Float16, Float32, Float64, D2),
                special in (false, true)
            CorePotts._FORCE_PAIRED[] = paired
            S = T === D2 ? Float64 : T
            v = T === Float16 ? T.(rand(Xoshiro(3), size(σ)...) .- 0.3) :
                T === D2 ? dual.(cs_values(size(σ))) : T.(cs_values(size(σ)))
            special && (v[3, 2] = S(NaN); v[7, 5] = S(Inf); v[22, 20] = -S(Inf))
            phs = js_singles(m)
            types = (T, T, T, T)
            one_, a = js_run(js_state(σ, v, n, types), phs)
            joined, b = js_run(js_state(σ, v, n, types), (CellReduce(phs...),))
            parts = T === D2 ? 3 : 1
            @test one_ == 4 * m * parts && joined == 4 * parts
            @test a == b
        end
    finally
        CorePotts._FORCE_PAIRED[] = false
    end
    # columns of several types, or integers, are reduced one after another
    v = Float64.(rand(Xoshiro(1), 0:9, size(σ)...))
    ints = CellReduce((:cell, :c), (st, p, ctx, key, mcs, i) -> Int32(1))
    phs = (js_singles(2)..., ints)
    types = (Float64, Float32, Int32, Float64)
    one_, a = js_run(js_state(σ, v, n, types), phs)
    joined, b = js_run(js_state(σ, v, n, types), (CellReduce(phs...),))
    @test one_ == joined == 4 + 4 + 2 && a == b
end

@testitem "joined sums: refusals, range warning and allocations" setup = [
    CP_joined_sums,
] tags = [:corepotts, :cell_sums] begin
    σ = cs_owners((40, 33))
    n = Int(maximum(σ))
    v = cs_values(size(σ))
    types = ntuple(Returns(Float64), 4)
    phs = js_singles(4)
    joined = CellReduce(phs...)
    @test_throws "at most 4" CellReduce(phs..., CellReduce((:cell, :e), js_f1))
    @test_throws "same column" CellReduce(phs[1], phs[1])
    @test_throws "only single `+`" CellReduce(joined, phs[1])
    @test_throws "only single `+`" CellReduce(
        phs[1], CellReduce((:cell, :b), js_f2; op = max)
    )
    @test_throws "`outputs` is in 1:4" reduce_scratch(n; outputs = 5)
    # scratch of too few rows
    @test_throws "outputs = 4" js_run(js_state(σ, v, n, types; outputs = 2), (joined,))
    # a single sum runs in the wider scratch, and a pair in that of four
    for phs in ((phs[2],), (CellReduce(phs[1], phs[2]),))
        a = js_run(js_state(σ, v, n, types), phs)[2]
        one_ = js_state(σ, v, n, types; outputs = 1)
        @test a[2] == js_run(one_, (js_singles(2)[2],))[2][2]
    end
    # a sum out of range names its own column
    st = js_state(σ, fill(1.0e38, size(σ)), n, ntuple(Returns(Float32), 4))
    small = CellReduce((:cell, :c), (st, p, ctx, key, mcs, i) -> 1.0f0)
    js_run(st, (CellReduce(small, phs[1]),))
    w = st.model[REDUCE_STATUS][1]
    @test w & STATUS_SUM_RANGE != 0 && keys(st.cell)[w >> 8] === :a
    # the launch size check at the start of a device run counts the longest launch
    st = js_state(σ, v, n, types)
    @test CorePotts._JoinedReduce <: CellReduce && joined isa CorePotts._JoinedReduce
    @test CorePotts._site_items(joined, st, CPU()) ==
        CorePotts._site_items(phs[1], st, CPU()) > 0
    # a setup check of each column
    bad = js_state(σ, v, n, (Float64, Rational{Int}, Float64, Float64))
    @test_throws "Rational" CorePotts.phase_context(joined, bad, (;), CPU())
    @test CorePotts.phase_context(joined, js_state(σ, v, n, types), (;), CPU()) == (;)
    # a warm call allocates nothing
    st = js_state(σ, v, n, types)
    run!(ph, st) = ph(st, nothing, (;), RNGKey(0), 0, CPU())
    run!(joined, st), run!(joined, st)
    @test minimum(_ -> (@allocated run!(joined, st)), 1:5) == 0
end

@testitem "joined sums in a batch equal the solo runs" setup = [CP_joined_sums] tags = [
    :corepotts, :cell_sums, :sciml,
] begin
    d = (60, 60)
    σ, kinds = blocks(d, 5)
    n = length(kinds)
    values = reshape(Random.randn(Random.Xoshiro(2), prod(d)), d)
    alg = CheckerboardCPM()
    function problem(phs)
        f = CPMFunction(
            gg_delta_H; temperature = gg_temperature, phases = Phases(; end_mcs = phs)
        )
        sc = reduce_scratch(n; outputs = 4)
        cols = NamedTuple{JS_NAMES}(ntuple(_ -> zeros(n), 4))
        st = initial_state(
            σ, kinds; site = (; v = values), cell = (; cols..., sc.cell...),
            model = sc.model
        )
        free = merge(gg_params(), (; λ = 0.0))
        return PottsProblem(f, st, Lattice(d), (0, 5), free; seed = 9)
    end
    singles = js_singles(4)
    runs = map((singles, (CellReduce(singles...),))) do phs
        prob = problem(phs)
        probs = [remake(prob; replica = UInt32(r)) for r in 1:3]
        B = host_batch(probs, alg; group = 0)
        @test B.phases
        # (the states are views of memory that only the batch holds)
        GC.@preserve B begin
            foreach(_ -> CorePotts._bstep!(B), 1:5)
            map(zip(B.integs, probs)) do (b, q)
                s = init(q, alg; save_start = false, save_everystep = false)
                foreach(_ -> step!(s), 1:5)
                @test b.state.ownership == s.state.ownership
                @test all(k -> b.state.cell[k] == s.state.cell[k], JS_NAMES)
                @test b.stats.launches == s.stats.launches
                (; cols = map(k -> copy(s.state.cell[k]), JS_NAMES), s.stats.launches)
            end
        end
    end
    for (a, b) in zip(runs...)
        @test a.cols == b.cols && all(c -> any(!iszero, c), a.cols)
        @test a.launches - b.launches == 5 * 12
    end
end
