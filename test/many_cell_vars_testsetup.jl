# A model with 52 cell variables, for test/many_cell_vars_tests.jl and the device item in
# test/gpu_acceptance_tests.jl. Base's `map` over a tuple of 32 or more entries builds a
# `Vector{Any}`, which is not device code, so a walk over the cell columns must not use it.

@testsetup module ManyCellVarsSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts
using PottsDynamics.ModelingToolkitBase: System

const _t = PottsDynamics.t
PottsDynamics.ModelingToolkitBase.@variables mv_x(_t) = 1.0 mv_y(_t) = 0.0
PottsDynamics.ModelingToolkitBase.@parameters mv_r = 0.25
@named mv_decay = System(
    [PottsDynamics.D(mv_x) ~ -mv_r * mv_x, PottsDynamics.D(mv_y) ~ mv_r * mv_x], _t
)

# 38 numbers, 4 cell references, the three event flags, the 5 entries of two vectors and
# the component's two states: 52 cell variables, one column each
const MV_FLOATS = [Symbol(:a, j) for j in 1:38]
const MV_REFS = [Symbol(:c, j) for j in 1:4]
const MV_FLAGS = [:dv, :tr, :rt]
const MV_VECTORS = [:v2_1, :v2_2, :v3_1, :v3_2, :v3_3]
const MV_ODES = [Symbol("ode₊mv_x"), Symbol("ode₊mv_y")]
const MV_NAMES = [MV_FLOATS; MV_REFS; MV_FLAGS; MV_VECTORS; MV_ODES]

mv_block(name, lines) = Expr(
    :macrocall, name, LineNumberNode(@__LINE__, @__FILE__), Expr(:block, lines...)
)
const MV_VARIABLES = mv_block(
    Symbol("@variables"),
    [
        [:($n(cell) = 0.0) for n in [MV_FLOATS; MV_FLAGS]]
        [:($n(cell)::CellRef) for n in MV_REFS]
        [:(v2(cell)[1:2] = 0.0), :(v3(cell)[1:3] = 0.0)]
    ]
)

# At this temperature every copy raises the energy, so the cells hold still and the
# lifecycle alone changes the ownership. The flags choose the event of a cell in MCS 2.
@eval @potts_model ManyCellVars begin
    @kinds medium A B
    @parameters T = 1.0e-9
    $MV_VARIABLES
    @components cells(A, B) ode = mv_decay
    @lattice Lattice((24, 24))
    @energy begin
        cells => 20.0 * (volume - a38)^2
        contacts => 4.0 * (kind != neighbor_kind)
    end
    @after_mcs a37 ~ Pre(a37) + 1.0
    @remove cells(A, B) when = (mcs == 2) && (rt > 0.5)
    @transition cells(A) => B when = (mcs == 2) && (tr > 0.5), a3 => a4 + 1.0
    @divide cells(A) when = (mcs == 2) && (dv > 0.5), normal = (1.0, 0.0),
        a1 => Halve(), a38 => volume
    @create B when = mcs == 2, at = Sphere((20.0, 20.0), 2.0), a38 => volume, a10 => 9.0
    @sweep Metropolis(; temperature = T)
end

const MV_CELLS = 4
const MV_CAPACITY = 9

"""The ownership of `ManyCellVars`: four cells of 6 × 5 sites."""
function mv_blocks()
    σ = zeros(Int32, 24, 24)
    for c in 1:MV_CELLS
        i0, j0 = 2 + 8 * ((c - 1) % 2), 2 + 7 * ((c - 1) ÷ 2)
        σ[i0:(i0 + 5), j0:(j0 + 4)] .= c
    end
    return σ
end

"""A value for each plain column and cell: no two number columns share one, so a column
copied from the wrong column or the wrong cell shows."""
function mv_values()
    n = MV_CELLS
    vals = Pair{Symbol, Any}[]
    for (j, k) in enumerate(MV_FLOATS)
        push!(vals, k => [j + c / 8 for c in 1:n])
    end
    # no reference to cell 3, which is removed: the lifecycle clears a dead cell's
    for (j, k) in enumerate(MV_REFS)
        push!(vals, k => Int32[(1, 2, 4)[mod1(j + c, 3)] for c in 1:n])
    end
    push!(vals, :v2 => [50q + c for c in 1:n, q in 1:2] .+ 0.5)
    push!(vals, :v3 => [200q + c for c in 1:n, q in 1:3] .+ 0.5)
    return vals
end

"""The problem: in MCS 2, cell 1 divides, 2 transitions, 3 is removed, 4 rests and a cell is
created."""
function mv_problem(; T = Float64, tspan = (0, 6), kw...)
    flag(c) = [Float64(x == c) for x in 1:MV_CELLS]
    vals = Dict(mv_values())
    vals[:a38] = fill(30.0, MV_CELLS)
    return PottsProblem(
        ManyCellVars(; name = :mv),
        [
            ownership => mv_blocks(), kind => fill(:A, MV_CELLS), collect(vals)...,
            :dv => flag(1), :tr => flag(2), :rt => flag(3),
        ], tspan; T, capacity = MV_CAPACITY, kw...
    )
end

"""The value that variable `k` of cell `c`, which had `vals` at the start and no event,
holds after the first three MCSs."""
function mv_expected(vals, k, c)
    k === :a37 && return vals[k][c] + 3
    k === :a38 && return 30.0
    k === Symbol("ode₊mv_x") && return 0.75^3
    k === Symbol("ode₊mv_y") && return 1 - 0.75^3
    k in MV_FLAGS && return Float64(k === (:dv, :tr, :rt, :none)[c])
    m = match(r"^(v[23])_(\d)$", String(k))
    m === nothing || return vals[Symbol(m[1])][c, parse(Int, m[2])]
    return vals[k][c]
end

"""The checks of a run of `mv_problem` that saved every MCS: every variable of every cell
after the events of MCS 2, against values computed here."""
function mv_check(sol)
    @test length(sol.u) == length(sol.prob.tspan[1]:sol.prob.tspan[2])
    u = sol.u[4]
    cell = map(Array, u.cell)
    s = sol.stats.lifecycle
    @test (s.divisions, s.removals, s.transitions, s.creations) == (1, 1, 1, 1)
    # cell 5 is the daughter, cell 6 the created cell
    @test cell.volume[1:5] == [15, 30, 0, 30, 15] && cell.volume[6] > 0
    @test cell.kind[[1, 2, 4, 5, 6]] == [1, 2, 1, 1, 2]
    vals = Dict(mv_values())
    same(k, c, x) = isapprox(getfield(cell, k)[c], x; rtol = 1.0e-6)
    want(k, c) = mv_expected(vals, k, c)
    # the cells with an event keep every variable that no rule sets; a daughter has its
    # parent's
    wrong(c, from, set) = [k for k in MV_NAMES if !same(k, c, get(set, k, want(k, from)))]
    halves = Dict(:a1 => want(:a1, 1) / 2, :a38 => 15.0)
    @test isempty(wrong(1, 1, halves))
    @test isempty(wrong(5, 1, halves))
    @test isempty(wrong(2, 2, Dict(:a3 => want(:a4, 2) + 1)))
    @test isempty(wrong(4, 4, Dict{Symbol, Float64}()))
    # a created cell starts from the defaults and its rule's values
    start = Dict{Symbol, Float64}(
        :a10 => 9.0, :a38 => cell.volume[6], Symbol("ode₊mv_x") => 1.0
    )
    @test [k for k in MV_NAMES if !same(k, 6, get(start, k, 0.0))] == Symbol[]
    return nothing
end

"""The names of the arrays in which the states `u` and `v` differ."""
function mv_diff(u, v)
    d = [k for k in keys(u.cell) if !isequal(u.cell[k], v.cell[k])]
    return u.ownership == v.ownership ? d : [:ownership; d]
end

include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end
