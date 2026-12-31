# A model with 52 cell variables under every lifecycle rule. Models with 31 or more cell
# variables and a lifecycle rule failed at `init`: the daughter's copy of the cell columns
# (`kind` and the variables) used Base's `map`, which is not device code past 31 entries.
# The device item is in gpu_acceptance_tests.jl.

@testitem "many cell variables: every rule acts on every column" setup = [
    ManyCellVarsSetup,
] tags = [:potts, :lifecycle] begin
    @test length(MV_NAMES) == 52 && MV_NAMES ⊆ keys(mv_problem().u0.cell)
    @testset "$(nameof(typeof(alg))), $T" for alg in (SequentialCPM(), CheckerboardCPM()),
            T in (Float64, Float32)
        sol = solve(mv_problem(; T), alg; save_everystep = true)
        @test eltype(sol.u[end].cell.a1) === T
        mv_check(sol)
    end
end

@testitem "many cell variables: checkpoint and reinit!" setup = [
    ManyCellVarsSetup,
] tags = [:potts, :lifecycle, :checkpoint] begin
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        whole = solve(mv_problem(), alg; save_everystep = false)
        # a checkpoint just before the MCS of the events
        integ = init(mv_problem(), alg)
        step!(integ)
        step!(integ)
        path = tempname()
        save_checkpoint(path, checkpoint(integ))
        ck = load_checkpoint(path)
        rest = solve!(init(mv_problem(), alg; checkpoint = ck, save_everystep = false))
        @test mv_diff(whole.u[end], rest.u[end]) == Symbol[]
        @test rest.stats.lifecycle.divisions == 1
        reinit!(integ)
        @test mv_diff(whole.u[end], solve!(integ).u[end]) == Symbol[]
    end
end

@testitem "many cell variables: a warm step allocates nothing" setup = [
    ManyCellVarsSetup,
] tags = [:potts, :lifecycle] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        integ = init(mv_problem(; tspan = (0, 1000)), alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:4)
        @test call_allocated(step!, integ) == 0
        # the MCS with the events
        reinit!(integ)
        step!(integ)
        step!(integ)
        @test integ.stats.lifecycle.divisions == 0
        @test call_allocated(step!, integ) == 0
        @test integ.stats.lifecycle.divisions == 1
    end
end
