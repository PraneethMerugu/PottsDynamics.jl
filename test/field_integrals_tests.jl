# `integral(c)`, `maximum(c)` and `minimum(c)` of a field are fresh in every phase after the
# field step (src/codegen.jl, `after_fields`), also in a model whose fields follow no cell
# sum. In every model here no site moves and `D(c) ~ Δc + 1` from 0, so `c` is the time at
# every site, and the aux field is `K = 2c`: a stale sum is the value of the step before.

@testsetup module FieldIntegralSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, D
using PottsDynamics.SciMLBase: ReturnCode
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
include(joinpath(@__DIR__, "shared", "field_pde.jl"))
module FiPDE
    using ..FieldPDE
    @variables c(..) K(..)
    function ramp()
        C, k = c(t, x, y), K(t, x, y)
        return pdesys(
            [Dt(C) ~ laplacian(C) + 1.0, k ~ 2 * C], [c(0, x, y) ~ 0.0], (16, 16), [C, k]
        )
    end
end

# the default order: the components and the lifecycle read after the fields
@potts_model FiDefault begin
    @structural_parameters begin
        rule = :transition
        read = :integral
    end
    @kinds medium A B
    @parameters θ = 0.5
    @variables begin
        y(cell) = 0.0
        g(cell) = 0.0
        m(model) = 0.0
        w(site) = 1.0
    end
    @lattice Lattice((16, 16); boundary = Closed())
    @energy cells => 100.0 * (volume - 16.0)^2
    @fields c, K = FiPDE.ramp()
    @equations begin
        D(y) ~ integral(c) / volume
        D(g) ~ integral(K) / volume
        D(m) ~ sum(integral(c) for j in cells)
    end
    # (`:fold`: the operand reads the field only in a fold that is hoisted out of it)
    value = read === :integral ? integral(c) / volume :
        read === :maximum ? maximum(c) :
        read === :minimum ? minimum(c) :
        read === :aux ? integral(K) / (2 * volume) :
        integral(w * sum(c[s] for s in sites)) / (256 * volume)
    if rule === :transition
        @transition cells(A) => B when = value > θ
    elseif rule === :remove
        @remove cells(A) when = value > θ
    elseif rule === :divide
        @divide cells(A) when = value > θ && volume > 12
    end
    @sweep Metropolis(; temperature = 1.0e-6)
end

# the after-MCS updates after the fields; `d` holds the values of the passes as digits
@potts_model FiAfter begin
    @structural_parameters order = :plain
    @kinds medium A
    @variables begin
        y(cell) = 0.0
        pre(cell) = 0.0
        g(cell) = 0.0
        d(cell) = 0.0
        dK(cell) = 0.0
    end
    @lattice Lattice((16, 16); boundary = Closed())
    @energy cells => 100.0 * (volume - 16.0)^2
    @fields c, K = FiPDE.ramp()
    @after_mcs begin
        y ~ integral(c) / volume
        pre ~ integral(Pre(c)) / volume
        g ~ integral(K) / volume
        d ~ 10 * Pre(d) + 4 * integral(c) / volume
        dK ~ 10 * Pre(dK) + 2 * integral(K) / volume
    end
    if order === :plain
        @schedule sweep, fields, after_mcs
    elseif order === :repeat
        @schedule repeat(4, sweep(fraction = 1 // 4), fields, after_mcs)
    elseif order === :outside
        @schedule repeat(4, sweep(fraction = 1 // 4), fields), after_mcs
    end
    @sweep Metropolis(; temperature = 1.0e-6)
end

# a block that writes the field: `two` reads `integral(Pre(c))` in a stage after the write
# (`zz = 0` only orders it after `d`), and `three` through a fold hoisted out of the operand
@potts_model FiWrite begin
    @structural_parameters begin
        order = :plain
        every = 1
    end
    @kinds medium A
    @parameters zz = 0.0
    @variables begin
        w(site) = 1.0
        d(cell) = 0.0
        two(cell) = 0.0
        three(cell) = 0.0
    end
    @lattice Lattice((16, 16); boundary = Closed())
    @energy cells => 100.0 * (volume - 16.0)^2
    @fields c, K = FiPDE.ramp()
    @after_mcs begin
        c ~ Pre(c) + 100.0
        d ~ integral(c) / volume
    end
    @after_mcs Every(every) begin
        two ~ integral(Pre(c)) / volume + zz * d
        three ~ integral(w * sum(Pre(c)[s] for s in sites)) / (256 * volume) + zz * d
    end
    if order === :plain
        @schedule sweep, fields, after_mcs
    else
        @schedule repeat(2, sweep(fraction = 1 // 2), fields, after_mcs)
    end
    @sweep Metropolis(; temperature = 1.0e-6)
end

# a pass of a `repeat` reads what the pass before left: the temperature of pass `k` sees
# `c = (k - 1)/4`, and `w = k`, so the cell moves in the passes with a value above `θ`
@potts_model FiCarry begin
    @structural_parameters read = :field
    @kinds medium A
    @parameters θ = 0.2
    @variables w(site) = 1.0
    @lattice Lattice((16, 16); boundary = Closed())
    @energy cells => 100.0 * (volume - 16.0)^2
    @fields c, K = FiPDE.ramp()
    if read === :site
        @after_mcs w ~ Pre(w) + 1
        @schedule repeat(4, sweep(fraction = 1 // 4), after_mcs), fields
    else
        @schedule repeat(4, sweep(fraction = 1 // 4), fields)
    end
    value = read === :site ? integral(w) / volume : integral(c) / volume
    @sweep Metropolis(; temperature = ifelse(value > θ, 1.0e6, 1.0e-6))
end

# one cell of 16 sites: a square, or (`apart`) single sites, where most copies are possible
function fi_state(apart = false)
    σ = zeros(Int32, 16, 16)
    apart ? (σ[2:4:16, 2:4:16] .= 1) : (σ[5:8, 5:8] .= 1)
    return [ownership => σ, kind => [:A]]
end
function fi_problem(M; T = Float64, tspan = (0, 1), p = [], kw...)
    return PottsProblem(
        M(; name = :m, kw...), [fi_state(M === FiCarry); p], tspan; T, capacity = 8,
        seed = 2, field_solver = ExplicitEuler(; substeps = 1)
    )
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "field integrals: the components and the lifecycle, default order" setup = [
    FieldIntegralSetup,
] tags = [:potts, :fields] begin
    fired(u, rule) = rule === :transition ? u.cell.kind[1] == 2 :
        rule === :remove ? !any(>(0), u.cell.volume) : count(>(0), u.cell.volume) == 2
    for alg in (SequentialCPM(), CheckerboardCPM())
        @testset "$(nameof(typeof(alg))), $rule" for rule in (:transition, :remove, :divide)
            # the rule fires in the MCS in which `c` passes the threshold, not one later
            s = solve(fi_problem(FiDefault; rule, tspan = (0, 2), p = [:θ => 1.5]), alg)
            @test [fired(u, rule) for u in s.u] == [false, false, true]
        end
        reads = alg isa SequentialCPM ? (:maximum, :minimum, :aux, :fold) : ()
        @testset "$(nameof(typeof(alg))), $read" for read in reads
            s = solve(fi_problem(FiDefault; read, tspan = (0, 2), p = [:θ => 1.5]), alg)
            @test [fired(u, :transition) for u in s.u] == [false, false, true]
        end
        # the ODEs take one Euler step per MCS with the new field: 1, then 1 + 2
        s = solve(fi_problem(FiDefault; rule = :none, tspan = (0, 2)), alg)
        @test [u.cell.y[1] for u in s.u] == [0, 1, 3]
        @test [u.cell.g[1] for u in s.u] == [0, 2, 6]
        @test [u.model.m[1] for u in s.u] == [0, 16, 48]
    end
end

@testitem "field integrals: a schedule with the fields before the updates" setup = [
    FieldIntegralSetup,
] tags = [:potts, :fields] begin
    for alg in (SequentialCPM(), CheckerboardCPM()), T in (Float64, Float32)
        for (order, digits) in ((:plain, 4), (:outside, 4), (:repeat, 1234))
            u = solve(fi_problem(FiAfter; order, T), alg).u[end]
            @test all(==(1), u.site.c)
            @test (u.cell.y[1], u.cell.pre[1], u.cell.g[1]) == (1, 1, 2)
            # pass k of the `repeat` reads k/4: stale sums give 0123
            @test u.cell.d[1] == u.cell.dK[1] == digits
        end
        # the default order reads before the fields: the value of the MCS before
        s = solve(fi_problem(FiAfter; order = :default, T, tspan = (0, 2)), alg)
        @test [u.cell.y[1] for u in s.u] == [0, 0, 1]
    end
end

@testitem "field integrals: `integral(Pre(c))` in a block that writes the field" setup = [
    FieldIntegralSetup,
] tags = [:potts, :fields] begin
    # each MCS adds 1 (the field step) and each run of the block 100: `d` has the write of
    # its own block, `two` and `three` do not (`≈`: the Laplacian of 100 rounds)
    for alg in (SequentialCPM(), CheckerboardCPM())
        s = solve(fi_problem(FiWrite; tspan = (0, 2)), alg)
        @test [u.cell.d[1] for u in s.u] ≈ [0, 101, 202]
        @test [u.cell.two[1] for u in s.u] ≈ [0, 1, 102]
        @test [u.cell.three[1] for u in s.u] ≈ [0, 1, 102]
        # two blocks per MCS, half a unit of time each: the value before the second one
        s = solve(fi_problem(FiWrite; order = :repeat, tspan = (0, 2)), alg)
        @test [u.cell.d[1] for u in s.u] ≈ [0, 201, 402]
        @test [u.cell.two[1] for u in s.u] ≈ [0, 101, 302]
        @test [u.cell.three[1] for u in s.u] ≈ [0, 101, 302]
        # with a cadence the stage reads the block's start in the MCS in which it runs
        s = solve(fi_problem(FiWrite; every = 2, tspan = (0, 4)), alg)
        two = [round(u.cell.two[1]) for u in s.u]
        @test issubset(two, [0, 1, 102, 203, 304]) && length(unique(two)) == 3
    end
end

@testitem "field integrals: from one pass of a repeat to the next" setup = [
    FieldIntegralSetup,
] tags = [:potts, :fields] begin
    σ = fi_state(true)[1].second
    for alg in (SequentialCPM(), CheckerboardCPM())
        # the first MCS: no pass sees more than c = 3/4, w = 4
        for (read, lo, hi) in ((:field, 0.2, 0.8), (:site, 1.5, 4.5))
            moved(θ) = solve(fi_problem(FiCarry; read, p = [:θ => θ]), alg).u[end].ownership
            @test moved(lo) != σ
            @test moved(hi) == σ
        end
    end
end

@testitem "field integrals: a batch on the host" setup = [FieldIntegralSetup] tags = [
    :potts, :fields,
] begin
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    for prob in (fi_problem(FiAfter; order = :repeat), fi_problem(FiDefault))
        B = host_batch([remake(prob; replica = r) for r in 1:3], CheckerboardCPM())
        CorePotts._batch_solve!(B)
        solo = solve(prob, CheckerboardCPM()).u[end]
        for b in B.integs, k in (:y, :g, :d, :dK, :kind)
            haskey(solo.cell, k) || continue
            @test getfield(b.state.cell, k)[1] == getfield(solo.cell, k)[1]
        end
    end
end

# at one thread in the fields group, and at four in the Multithreaded group
@testitem "field integrals: a warm step allocates nothing" setup = [
    FieldIntegralSetup,
] tags = [:potts, :fields, :multithreaded] begin
    for (T, alg) in ((Float64, SequentialCPM()), (Float32, CheckerboardCPM()))
        for prob in (
                fi_problem(FiDefault; T, tspan = (0, 100)),
                fi_problem(FiAfter; order = :plain, T, tspan = (0, 100)),
                fi_problem(FiAfter; order = :repeat, T, tspan = (0, 100)),
                fi_problem(FiWrite; order = :repeat, T, tspan = (0, 100)),
                fi_problem(FiCarry; T, tspan = (0, 100), p = [:θ => 1000.0]),
            )
            ig = init(prob, alg; save_start = false, save_everystep = false)
            foreach(_ -> step!(ig), 1:12)
            @test call_allocated(step!, ig) == 0
        end
    end
end

@testitem "field integrals on the device (Float32)" setup = [FieldIntegralSetup] tags = [
    :potts, :device,
] begin
    @testset "field integrals on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            backend, alg, T = PottsDevices.device_backend(), CheckerboardCPM(), Float32
            host(st) = CorePotts.Adapt.adapt(Array, st)
            quiet = (; backend, verbose = false, save_everystep = false)
            last_u(prob) = host(solve(prob, alg; quiet...).u[end])
            for read in (:integral, :maximum, :aux, :fold)
                u = last_u(fi_problem(FiDefault; read, T))
                @test u.cell.kind[1] == 2
                @test (u.cell.y[1], u.cell.g[1], u.model.m[1]) == (1, 2, 16)
            end
            @test !any(>(0), last_u(fi_problem(FiDefault; rule = :remove, T)).cell.volume)
            @test count(
                >(0), last_u(fi_problem(FiDefault; rule = :divide, T)).cell.volume
            ) == 2
            for (order, digits) in ((:plain, 4), (:outside, 4), (:repeat, 1234))
                prob = fi_problem(FiAfter; order, T)
                batch = solve(
                    EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 4,
                    quiet...
                )
                for u in [last_u(prob); [host(s.u[end]) for s in batch.u]]
                    @test (u.cell.y[1], u.cell.g[1]) == (1, 2)
                    @test u.cell.d[1] == u.cell.dK[1] == digits
                end
            end
            for (order, two) in ((:plain, 102), (:repeat, 302))
                u = last_u(fi_problem(FiWrite; order, T, tspan = (0, 2)))
                @test u.cell.two[1] ≈ two
                @test u.cell.three[1] ≈ two
            end
            σ = fi_state(true)[1].second
            @test last_u(fi_problem(FiCarry; T, p = [:θ => 0.2])).ownership != σ
            @test last_u(fi_problem(FiCarry; T, p = [:θ => 0.8])).ownership == σ
            # a warm MCS moves nothing to or from the device, and allocates nothing of ours
            bytes(ig) = @allocated step!(ig)
            for order in (:plain, :repeat)
                ig = init(
                    fi_problem(FiAfter; order, T, tspan = (0, 100)), alg; backend,
                    save_start = false, save_everystep = false
                )
                foreach(_ -> step!(ig), 1:5)
                counts() = (ig.stats.syncs, ig.stats.transfers, ig.stats.transfer_bytes)
                before = counts()
                foreach(_ -> step!(ig), 1:20)
                @test counts() == before
                bytes(ig)
                @test PottsDevices.launches_only(minimum(_ -> bytes(ig), 1:8))
            end
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
