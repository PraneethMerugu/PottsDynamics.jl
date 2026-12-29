# `maximum(x)` and `minimum(x)` over a cell's sites (#219): the reductions of `integral(x)`
# with another operation. Every value is compared with a fold over the saved sites.

@testsetup module ExtremaSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts

@potts_model Extrema begin
    @kinds medium A
    @variables begin
        w(site) = 0.0
        hi(cell) = 0.0
        lo(cell) = 0.0
        before(cell) = 0.0
        range(cell) = 0.0
        y(cell) = 0.0
    end
    @lattice Lattice((24, 24); boundary = Periodic(), neighborhood = Moore(1))
    @energy begin
        cells => (volume - 16)^2
        contacts => 2.0 * (kind != neighbor_kind)
    end
    @before_mcs lo ~ minimum(w)
    @after_mcs begin
        w ~ Pre(w) + position[1] / 64
        hi ~ maximum(w)                              # w's new values
        before ~ maximum(Pre(w))                     # and those before the block
        range ~ maximum(w) - minimum(w) + integral(w) / volume
    end
    @equations D(y) ~ maximum(w) - y
    @observed begin
        top(cell) ~ maximum(w)
        spread(cell) ~ maximum(2 * w) - minimum(2 * w)     # no stored column
    end
    @sweep Metropolis(; temperature = 4.0)
end

# the bounding box of each cell, from its centroid and the minimum image, so a cell that
# crosses a periodic edge has its own width; `raw` is the wrong form
@potts_model BoundingBox begin
    @kinds medium A
    dx = minimum_image(position[1] - centroid(owner, 1), 1)
    dy = minimum_image(position[2] - centroid(owner, 2), 2)
    @variables begin
        width(cell) = 0.0
        height(cell) = 0.0
    end
    @lattice Lattice((24, 24); boundary = Periodic(), neighborhood = Moore(1))
    @energy cells => (volume - 15)^2
    @after_mcs begin
        width ~ maximum(dx) - minimum(dx) + 1
        height ~ maximum(dy) - minimum(dy) + 1
    end
    @observed begin
        w0(cell) ~ maximum(dx) - minimum(dx) + 1
        h0(cell) ~ maximum(dy) - minimum(dy) + 1
        raw(cell) ~ maximum(position[1]) - minimum(position[1]) + 1
    end
    @sweep Metropolis(; temperature = 2.0)
end

function extrema_problem(; T = Float64, tspan = (0, 6), kw...)
    σ = zeros(Int32, 24, 24)
    for (k, (i, j)) in enumerate(Iterators.product(0:3, 0:3))
        σ[6i .+ (1:4), 6j .+ (1:4)] .= k
    end
    w = [T(sin(3i) + cos(5j)) for i in 1:24, j in 1:24]
    return PottsProblem(
        Extrema(; name = :e), [ownership => σ, kind => fill(1, 16), :w => w], tspan;
        T, seed = 3, capacity = 20, kw...
    )
end
# cell 1 is 5 × 3 and crosses the edge of axis 1
function box_problem(; T = Float64, tspan = (0, 4))
    σ = zeros(Int32, 24, 24)
    σ[mod1.(22:26, 24), 5:7] .= 1
    σ[8:10, 10:14] .= 2
    return PottsProblem(
        BoundingBox(; name = :b), [ownership => σ, kind => [1, 1]], tspan; T, seed = 2
    )
end

# `f` over the values of `x` in each of `n` cells; `empty` for a slot without sites
by_cell(f, x, σ, n, empty) =
    [any(==(k), σ) ? f(x[σ .== k]) : empty for k in 1:n]
# the shortest arc of the sites' coordinates on an axis of length L that holds them all
function box_widths(σ, k, axis)
    L = size(σ, axis)
    hit = [any(==(k), selectdim(σ, axis, i)) for i in 1:L]
    gap = best = 0
    for i in 1:2L
        gap = hit[mod1(i, L)] ? 0 : gap + 1
        best = max(best, min(gap, L))
    end
    return L - best
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "maximum(x), minimum(x) over a cell's sites equal a fold of the sites" setup = [
    ExtremaSetup,
] tags = [:potts, :symbolic] begin
    for T in (Float64, Float32), alg in (SequentialCPM(), CheckerboardCPM())
        sol = solve(extrema_problem(; T), alg; saveat = 1)
        for m in 1:6
            u, v = sol.u[m + 1], sol.u[m]
            σ = Array(u.ownership)
            fold(f, x, e) = by_cell(f, x, σ, 20, T(e))
            @test eltype(u.cell.hi) === T
            # exact: a maximum rounds nothing
            alive = u.cell.volume .> 0
            @test u.cell.hi[alive] == fold(maximum, u.site.w, -Inf)[alive]
            @test u.cell.before[alive] == fold(maximum, v.site.w, -Inf)[alive]
            @test u.cell.lo[alive] ==
                by_cell(minimum, v.site.w, Array(v.ownership), 20, T(Inf))[alive]
            mean(x) = sum(x) / length(x)
            @test u.cell.range[alive] ≈
                fold(x -> maximum(x) - minimum(x) + mean(x), u.site.w, 0)[alive]
            # slots without a cell read the identity of the reduction
            top = sol[:top][m + 1]
            @test top == fold(maximum, u.site.w, -Inf)
            @test count(==(T(-Inf)), top) >= 4
            @test sol[:spread][m + 1][alive] ≈
                fold(x -> maximum(2x) - minimum(2x), u.site.w, 0)[alive]
        end
        # the equation reads the stored maximum of each step
        y = zeros(T, 16)
        for m in 1:6
            y += sol.u[m + 1].cell.hi[1:16] .- y
        end
        @test sol.u[end].cell.y[1:16] ≈ y
    end
end

@testitem "a bounding box from maximum and minimum crosses a periodic edge" setup = [
    ExtremaSetup,
] tags = [:potts, :symbolic] begin
    for T in (Float64, Float32), alg in (SequentialCPM(), CheckerboardCPM())
        prob = box_problem(; T)
        @test observe(prob, :w0) ≈ [5, 3]
        @test observe(prob, :h0) ≈ [3, 5]
        # control: the raw position spans the lattice for the cell on the edge
        @test observe(prob, :raw) == [24, 3]
        sol = solve(prob, alg; saveat = 1)
        for u in sol.u[2:end]
            σ = Array(u.ownership)
            @test u.cell.width ≈ [box_widths(σ, k, 1) for k in 1:2]
            @test u.cell.height ≈ [box_widths(σ, k, 2) for k in 1:2]
        end
    end
end

@testitem "maximum(x), minimum(x): contexts, refusals and integral's names" setup = [
    ExtremaSetup,
] tags = [:potts, :symbolic] begin
    PD = PottsDynamics
    using PottsDynamics.CorePotts: CellReduce, phase_context, CPMState, initial_state
    using ForwardDiff: Dual
    @potts_model Ctx begin
        @structural_parameters case = :none
        @kinds medium A
        @variables begin
            w(site) = 1.0
            s(cell) = 0.0
            v(cell)[1:2] = [1.0, 2.0]
        end
        @lattice Lattice((12, 12))
        @energy cells => (volume - 9)^2
        if case === :divide
            @divide cells(A) when = maximum(w) > 2.0, s => minimum(w)
        elseif case === :drive
            @drive copy => maximum(w)
        elseif case === :constraint
            @constraint maximum(w) < 3
        elseif case === :on_copy
            @on_copy s[new] ~ minimum(w)
        elseif case === :energy
            @energy cells => maximum(w)
        elseif case === :site
            @after_mcs w ~ maximum(w)
        elseif case === :pre
            @observed q(cell) ~ maximum(Pre(w))
        elseif case === :both
            @after_mcs begin
                w ~ Pre(w) + 1
                s ~ maximum(w - Pre(w))
            end
        elseif case === :lag
            @after_mcs s ~ lag(maximum(w), 1)
        elseif case === :keyword
            @after_mcs s ~ maximum(w; init = 0.0)
        elseif case === :host
            # ordinary Julia: the largest component, of numbers and of a vector variable
            @after_mcs s ~ maximum([1.0, 4.0]) + maximum(k -> 2k, 1:3) + minimum((7, 5))
        elseif case === :fold
            @after_mcs s ~ maximum(volume for c in cells)
        end
        @sweep Metropolis(; temperature = 1.0)
    end
    message(case) = try
        mtkcompile(Ctx(; name = :c, case))
        ""
    catch e
        sprint(showerror, e)
    end
    @test message(:divide) == ""
    for (case, says) in (
            :drive => "`maximum` is not available in drives",
            :constraint => "`maximum` is not available in constraints",
            :on_copy => "`minimum` is not available in on-copy updates",
            :energy => "`maximum`", :site => "`maximum(x)` is per cell",
            :pre => "`maximum(Pre(x))` is only available in update blocks",
            :both => "`maximum(…Pre…)`", :lag => "`maximum(…)`",
            :keyword => "takes no keywords; got `init`",
        )
        @test occursin(says, message(case))
    end
    σ = zeros(Int32, 12, 12)
    σ[3:5, 3:5] .= 1
    run(case) = solve(
        PottsProblem(Ctx(; name = :c, case), [ownership => σ, kind => [1]], (0, 1)),
        SequentialCPM()
    ).u[end]
    @test run(:host).cell.s == [4 + 6 + 5]
    @test run(:fold).cell.s == run(:fold).cell.volume
    # the column of an integral keeps its name and its place; a model without an integral
    # needs no sum scratch
    c = mtkcompile(Extrema(; name = :e))
    cols = map(PD._reduction_column, PD._integrals(getfield(c, :sys)))
    @test count(startswith("integral_"), string.(cols)) == 1
    @test allunique(cols)
    @test !haskey(run(:divide).model, CorePotts.REDUCE_STATUS)
    @test !haskey(run(:divide).cell, Symbol("#cr_acc"))
    # a Dual column is refused when the integrator is made
    st(col) = initial_state(σ, Int32[1]; cell = (; x = col))
    f(st, p, ctx, key, mcs, i) = 1.0
    B = CorePotts.CPU()
    for op in (max, min)
        ph = CellReduce((:cell, :x), f; op)
        @test phase_context(ph, st(zeros(Float32, 1)), (;), B) == (;)
        @test phase_context(ph, st(zeros(Int32, 1)), (;), B) == (;)
        err = try
            phase_context(ph, st([Dual(0.0, 1.0)]), (;), B)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("ForwardDiff.Dual", err.msg)
    end
end

@testitem "maximum(x), minimum(x): a warm step! allocates nothing" setup = [
    ExtremaSetup,
] tags = [:potts, :symbolic] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    for T in (Float64, Float32), alg in (SequentialCPM(), CheckerboardCPM())
        integ = init(extrema_problem(; T, tspan = (0, 1000)), alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:3)
        call() = (step!(integ); nothing)
        call()
        @test minimum(call_allocated(call) for _ in 1:5) == 0
    end

end

@testitem "maximum(x), minimum(x) on the device, solo and batched" setup = [
    GpuSetup, ExtremaSetup,
] tags = [:potts, :gpu, :device] begin
    backend = PottsDevices.device_backend()
    prob = extrema_problem(; T = Float32)
    check(u) = begin
        σ, w = Array(u.ownership), Array(u.site.w)
        alive = Array(u.cell.volume) .> 0
        hi = by_cell(maximum, w, σ, 20, -Inf32)
        lo = by_cell(minimum, w, σ, 20, Inf32)
        mean(x) = sum(x) / length(x)
        @test Array(u.cell.hi)[alive] == hi[alive]
        @test Array(u.cell.range)[alive] ≈
            (hi .- lo .+ by_cell(mean, w, σ, 20, 0.0f0))[alive]
    end
    check(solve(prob, CheckerboardCPM(); backend).u[end])
    ens = EnsembleProblem(prob; safetycopy = false)
    sols = solve(ens, CheckerboardCPM(), EnsembleBatched(); backend, trajectories = 6)
    foreach(s -> check(s.u[end]), sols.u)
    # the box of the cell on the periodic edge
    u = solve(box_problem(; T = Float32), CheckerboardCPM(); backend).u[end]
    σ = Array(u.ownership)
    @test Array(u.cell.width) ≈ [box_widths(σ, k, 1) for k in 1:2]
end
