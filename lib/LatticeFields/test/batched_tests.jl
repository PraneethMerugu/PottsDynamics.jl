# Batches of replicas of one explicit field group (problems/batch.jl): each replica's fields
# equal its solo run's bit for bit, with shared or per-replica parameters, substep counts,
# tables and masked values, and with replicas that stop early. The batched device kernels
# run here on the CPU through PoCL (`:kernel`), and on a GPU in the `:gpu_only` items.

@testsetup module LF_batched
using Test, LatticeFields
include("shared/preamble.jl")
include("exec_helpers.jl")
include("host_runner.jl")
include("fixtures.jl")
include("shared/batched.jl")
using AllocCheck: check_allocs
using LatticeFields.Problems: BackwardEuler
include("shared/export_all.jl")
end

@testsetup module LF_batched_device
using Test, LatticeFields
include("shared/preamble.jl")
include("exec_helpers.jl")
include("host_runner.jl")
include("fixtures.jl")
include("device_backend.jl")
include("shared/batched.jl")
include("shared/export_all.jl")
end

@testitem "batched groups equal the solo runs bit for bit (host)" setup = [LF_batched] tags = [
    :latticefields, :problems,
] begin
    @testset "$(c.name), $kind, $layout" for c in batch_cases(),
            (kind, layout) in ((:host, :dense), (:kernel, :arena))
        same, b = compare_case(c, kind, nothing, 7; layout)
        @test all(same)
        @test (b.dev === nothing) == (kind === :host)
    end
end

@testitem "batched groups: replicas that stop early (host)" setup = [LF_batched] tags = [
    :latticefields, :problems,
] begin
    R = 7
    masks = [
        trues(R), trues(R), [r != 3 for r in 1:R], [r in (1, 5) for r in 1:R], falses(R),
        [r in (3, 5) for r in 1:R],
    ]
    names = (
        "D, γ, α and the count per replica", "a masked value per replica",
        "the clock, all per replica", "a hoisted time, all per replica",
    )
    @testset "$(c.name), $kind" for c in filter(c -> c.name in names, batch_cases()),
            kind in (:host, :kernel)
        same, b = compare_case(c, kind, nothing, R; masks, layout = :arena)
        @test all(same)
        @test b.nactive == 2 && b.active == masks[end]
        # the windows that each replica stepped, for its status texts
        @test [rt.totals.windows for rt in b.rts] == [count(m -> m[r], masks) for r in 1:R]
    end
end

@testitem "batched groups: launches, refusals and rebinding (host)" setup = [
    LF_batched,
] tags = [
    :latticefields, :problems,
] begin
    cases = Dict(c.name => c for c in batch_cases())
    @testset "one launch per kernel, whatever R" begin
        for (name, count) in (
                "one parameter set" => 3 + 1, "an even count" => 4,
                "a map of two fields" => 1 + 2, "aux fields only" => 1,
            )
            c = cases[name]
            n = map((1, 6)) do R
                b, _, hold = case_batch(c, :kernel, nothing, R; layout = :arena)
                GC.@preserve hold (k = advance_batch!(b, (0.0, 0)); KA.synchronize(b.backend); k)
            end
            @test n == (count, count)
        end
        # the replicas with fewer substeps leave: as many launches as the largest count
        c = cases["D, γ, α and the count per replica"]
        b, _, hold = case_batch(c, :kernel, nothing, 5; layout = :arena)
        GC.@preserve hold begin
            @test advance_batch!(b, (0.0, 0)) == 5 + 1
            KA.synchronize(b.backend)
            @test advance_batch!(set_active!(b, falses(5)), (0.0, 0)) == 0
            @test_throws DimensionMismatch set_active!(b, trues(4))
            # a replica that ended on the device stops before the host drops it
            before = [case_read(c, rt.store) for rt in b.rts]
            advance_batch!(set_active!(b, trues(5)), (0.1, 1), Int32[-1, 3, -1, 0, -1])
            KA.synchronize(b.backend)
            @test [case_read(c, rt.store) == x for (rt, x) in zip(b.rts, before)] ==
                [false, true, false, true, false]
        end
    end
    @testset "shared values stay in the kernel arguments" begin
        ls(name) = first(case_batch(cases[name], :kernel, nothing, 4; layout = :arena)).dev.odd.launches
        l = only(ls("one parameter set"))
        @test l.P isa Tuple && l.rt === nothing
        l = only(ls("D, γ, α per replica"))
        @test l.P isa AbstractVector && l.rt === nothing
        l = only(ls("D, γ, α and the count per replica"))
        @test l.P isa AbstractVector && l.rt isa AbstractVector
        l = only(ls("tables with the same values"))
        @test any(s -> 0 in s, l.strides)
        l = only(ls("tables per replica"))
        @test !any(s -> 0 in s, l.strides)
    end
    @testset "refusals name the reason" begin
        why(f) = try
            f()
            ""
        catch e
            e isa BatchRefusal || rethrow()
            sprint(showerror, e)
        end
        c = cases["one parameter set"]
        solo(r) = case_solo(c, :host, nothing, r)
        # solo stores lie anywhere: a device batch needs one distance
        @test occursin("fixed distance", why(() -> group_batch([solo(1), solo(2), solo(3)]; device = true)))
        # the host steps the solo runtimes, wherever their arrays are
        @test group_batch([solo(1), solo(2)]).dev === nothing
        other = case_solo(cases["a map of two fields"], :host, nothing, 1)
        @test occursin("types differ", why(() -> group_batch([solo(1), other])))
        moved = solo(2)
        moved.store.cur[moved.swaps[1]] = 2
        @test occursin("not in slot 1", why(() -> group_batch([solo(1), moved])))
        prog = group_program(c.group, c.alg)
        st = case_fill!(c, prog, FieldStore(KA.CPU(), prog), 1)
        rt = bind_group(
            c.group, c.alg, st, c.ps(1); n = 3, dt = c.dt, c = 0.0f0, ends_in = :parity,
            backend = KA.CPU(), options = CompileOptions(; T = Float32), V = Float32
        )
        @test occursin("slot 1", why(() -> group_batch([rt])))
        @test_throws ArgumentError group_batch(typeof(rt)[])
    end
    @testset "bind_batch over dense arrays" begin
        c = cases["D, γ, α and the count per replica"]
        prog = group_program(c.group, c.alg)
        R = 5
        arrays, stores = batch_stores(KA.CPU(), prog, R)
        u = arrays[LFP.fieldid(prog, "u")]
        @test all(a -> size(a) == (20, 15, R), u) && length(u) == 2
        foreach(r -> case_fill!(c, prog, stores[r], r), 1:R)
        @test vec(u[1][:, :, 2]) == stores[2].bufs[LFP.fieldid(prog, "u")][1]
        b = bind_batch(
            c.group, c.alg, stores, c.ps.(1:R); n = c.ns.(1:R), dt = c.dt, c = 0.0f0,
            backend = KA.CPU(), options = CompileOptions(; T = Float32), V = Float32
        )
        advance_batch!(b, (0.0, 0))
        solo = case_solo(c, :host, nothing, 4)
        advance!(solo, (0.0, 0))
        @test vec(u[1][:, :, 4]) == solo.store.bufs[LFP.fieldid(prog, "u")][1]
        @test_throws DimensionMismatch bind_batch(
            c.group, c.alg, stores, c.ps.(1:2); n = 1, dt = c.dt, c = 0.0f0,
            backend = KA.CPU(), options = CompileOptions(; T = Float32), V = Float32
        )
    end
end

@testitem "a hook before each substep: solo runs and batches (host)" setup = [
    LF_batched,
] tags = [
    :latticefields, :problems,
] begin
    cases = Dict(c.name => c for c in batch_cases())
    buf(rt, k, slot) = rt.store.bufs[LFP.fieldid(rt.program, k)][slot]
    # the input `cell` from the field in its current slot
    fill_cell!(rt, slot) = (buf(rt, "cell", 1) .= buf(rt, "u", slot) .> 0.5f0)
    @testset "$name" for (name, n) in ("D, γ, α per replica" => 3, "an even count" => 4)
        c = cases[name]
        solos = map(1:3) do r
            rt = case_solo(c, :host, nothing, r)
            calls = Tuple{Int, Float64}[]
            hook = (slot, t) -> (push!(calls, (slot, t)); fill_cell!(rt, slot); nothing)
            advance!(rt, (0.2, 2), rt.n, rt.dt, hook)
            @test first.(calls) == [isodd(j) ? 1 : 2 for j in 1:n]
            @test last.(calls) ≈ 0.2 .+ (0:(n - 1)) .* (c.dt / n)
            # the same window with a hook that does nothing, and with none
            a, b = case_solo(c, :host, nothing, r), case_solo(c, :host, nothing, r)
            advance!(a, (0.2, 2), a.n, a.dt, (slot, t) -> nothing)
            advance!(b, (0.2, 2))
            @test case_read(c, a.store) == case_read(c, b.store) != case_read(c, rt.store)
            rt
        end
        b, _, hold = case_batch(c, :kernel, nothing, 3; layout = :arena)
        @test LFP.takes_hook(b)
        GC.@preserve hold begin
            # (queued kernels end before the host writes)
            function hook(slot, t)
                KA.synchronize(b.backend)
                return foreach(rt -> fill_cell!(rt, slot), b.rts)
            end
            advance_batch!(b, (0.2, 2), nothing, hook)
            KA.synchronize(b.backend)
        end
        for (rt, s) in zip(b.rts, solos)
            @test case_read(c, rt.store) == case_read(c, s.store)
        end
    end
    # the aux field `K ~ γ u + D` again, from what the window left in `u`
    c = cases["state and aux fields"]
    b, _, hold = case_batch(c, :kernel, nothing, 3; layout = :arena)
    solos = [case_solo(c, :host, nothing, r) for r in 1:3]
    GC.@preserve hold begin
        advance_batch!(b, (0.2, 2))
        KA.synchronize(b.backend)
        foreach(rt -> buf(rt, "u", 1) .+= 0.25f0, b.rts)
        @test LFP.eval_aux!(b, (0.2 + c.dt, 2)) == 1
        KA.synchronize(b.backend)
    end
    for (r, (rt, s)) in enumerate(zip(b.rts, solos))
        advance!(s, (0.2, 2))
        buf(s, "u", 1) .+= 0.25f0
        old = copy(buf(s, "K", 1))
        @test LFP.eval_aux!(s, (0.2 + c.dt, 2)) == 1
        D, γ = Float32.(c.ps(r)[1:2])
        @test buf(s, "K", 1) ≈ γ .* buf(s, "u", 1) .+ D && buf(s, "K", 1) != old
        @test buf(rt, "K", 1) == buf(s, "K", 1)
    end
    # a group with no aux field has nothing to evaluate
    @test LFP.eval_aux!(case_solo(cases["an even count"], :host, nothing, 1), (0.0, 0)) == 0
    # no hook on the host's solo runtimes, nor with counts that differ
    @test !LFP.takes_hook(first(case_batch(cases["an even count"], :host, nothing, 3)))
    b, _, _ = case_batch(
        cases["D, γ, α and the count per replica"], :kernel, nothing, 3; layout = :arena
    )
    @test !LFP.takes_hook(b)
end

@testitem "batched groups: a warm window allocates nothing (host)" setup = [
    LF_batched,
] tags = [
    :latticefields, :problems,
] begin
    stepped(b, w) = @allocated advance_batch!(b, w)
    for name in ("D, γ, α and the count per replica", "a masked value per replica")
        c = only(filter(c -> c.name == name, batch_cases()))
        b, _, _ = case_batch(c, :host, nothing, 5)
        foreach(w -> stepped(b, (0.1w, w)), 1:3)
        @test stepped(b, (0.4, 4)) == 0
    end
    # The body of the batched kernels, per site and replica: no allocation. (PoCL's device
    # array throws when host code reads it, so throws are ignored: the device compiler
    # refuses a kernel with one.)
    c = only(filter(c -> c.name == "D, γ, α and the count per replica", batch_cases()))
    b, stores, hold = case_batch(c, :kernel, nothing, 5; layout = :arena)
    l = only(b.dev.odd.launches)
    conv(x) = KA.argconvert(l.kernel, x)
    args = map(conv, (l.body, l.S, l.strides, l.P, l.G, l.rt, l.vals, b.dev.order, b.dev.ended, 0, l.dims))
    @test isbits(args)
    # the time and the parameters stay in Float32 on their way to a device
    holds64(T) = T === Float64 || (T isa DataType && any(holds64, T.parameters))
    @test !holds64(typeof(args))
    ms = check_allocs(LFP._replica_item!, (Int, Int, map(typeof, args)...); ignore_throw = true)
    @test isempty(ms)
end

@testitem "batched groups equal the solo runs bit for bit (gpu)" setup = [
    LF_batched_device,
] tags = [
    :latticefields, :problems, :gpu_only,
] begin
    @testset "$(c.name), $layout" for c in batch_cases(), layout in (:dense, :arena)
        same, b = compare_case(c, :device, DEV, 7; layout)
        @test all(same)
        @test b.dev !== nothing
    end
    R = 7
    masks = [
        trues(R), [r != 3 for r in 1:R], [r in (1, 5) for r in 1:R], falses(R),
        [r in (3, 5) for r in 1:R],
    ]
    @testset "replicas that stop early: $(c.name)" for c in batch_cases()
        same, _ = compare_case(c, :device, DEV, R; masks)
        @test all(same)
    end
    @testset "a warm window allocates nothing on the host" begin
        stepped(b, w) = @allocated advance_batch!(b, w)
        c = only(filter(c -> c.name == "D, γ, α and the count per replica", batch_cases()))
        b, _, hold = case_batch(c, :device, DEV, R)
        LFP.compile!(DEV, b)
        foreach(w -> stepped(b, (0.1w, w)), 1:5)
        # CUDA.jl allocates 80 bytes and more in each launch with a `CuArray` argument
        @test stepped(b, (0.6, 6)) <= (gpu == "cuda" ? 4096 : 0)
        KA.synchronize(DEV)
    end
end

@testitem "batched groups: Cartesian sites above 2³¹ − 1" setup = [LF_batched] tags = [
    :latticefields, :problems,
] begin
    # the site of a work item is computed in the type of the dims
    site(i, dims, I) = LFP._replica_site(i, map(I, dims))
    at(i, dims) = Tuple(CartesianIndices(dims)[i])
    @testset "$dims" for dims in ((2^33,), (2^16, 2^17), (2048, 2048, 2048))
        for i in (1, 2^31 - 1, 2^31, 2^31 + 1, 2^32, 2^32 + 10, 2^33)
            @test @inferred(site(i, dims, Int64)) === at(i, dims)
        end
    end
    # negative control: the division in Int32 wraps
    @test site(2^32 + 10, (2048, 2048, 2048), Int32) != at(2^32 + 10, (2048, 2048, 2048))
    # both types agree where the sites fit
    @test all(i -> site(i, (7, 5, 3), Int32) === at(i, (7, 5, 3)), 1:105)
    @test all(i -> site(i, (7, 5, 3), Int64) === at(i, (7, 5, 3)), 1:105)
    # a batch divides in its kernel's site index type
    cartesian = 0
    for c in batch_cases()
        b, _, hold = case_batch(c, :kernel, nothing, 2; layout = :arena)
        for l in (b.dev.odd.launches..., b.dev.even.launches...)
            l.dims === nothing && continue
            cartesian += 1
            @test eltype(l.dims) === typeof(l.G.n) === Int32
        end
    end
    @test cartesian > 0
    # a backend that counts the work items of an axis in 32 bits, as ROCm
    struct Batch32 <: KA.Backend end
    Exec.launch_limit(::Batch32) = Int(typemax(UInt32)) - 1023
    @test_throws BatchRefusal LFP._check_batch_launch(Batch32(), 1626^3)
    @test LFP._check_batch_launch(Batch32(), 1625^3) === nothing
    @test LFP._check_batch_launch(KA.CPU(), 1626^3) === nothing
end
