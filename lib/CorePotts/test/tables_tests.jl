# The tables of an ensemble written to disk in parts (`table_reduction`): the parts equal
# the in-memory result for a columnar and a row table, with the right `trajectory` for an
# uneven last batch and for trajectories without rows; the host holds one batch; and the
# refusals. The tables of `EnsembleBatched` and of `division_log` are in
# gpu_ensemble_tests.jl and test/division_log_tests.jl.

@testsetup module CP_tables
using Test, CorePotts, StaticArrays
using JLD2: load_object, save_object
include("shared/gg_model.jl")

function tables_problem(; tf = 4)
    σ, kinds = blocks((24, 24), 5)
    return PottsProblem(
        GG, initial_state(σ, kinds), Lattice((24, 24)), (0, tf), gg_params(); seed = 3
    )
end

const Row = @NamedTuple{mcs::Int64, cell::Int64}
# a columnar table, and a row table with no rows in every third trajectory
function volume_tables(sol, ctx)
    i = ctx.sim_id
    v = volumes(sol.u[end])
    cols = (; t = sol.t, total = [Float32(sum(volumes(u))) for u in sol.u])
    rows = Row[(; mcs = i, cell = c) for c in 1:(i % 3) if v[c] > 0]
    return (; cols, rows), false
end

parts(dir) = sort(readdir(dir))
load_parts(dir) = [load_object(joinpath(dir, f)) for f in parts(dir)]
include("shared/export_all.jl")
end

@testitem "table_reduction: the parts equal the in-memory tables" setup = [
    CP_tables,
] tags = [:corepotts, :sciml] begin
    @testset "$(nameof(typeof(ens)))" for (ens, alg) in (
            (EnsembleSerial(), SequentialCPM()), (EnsembleThreads(), SequentialCPM()),
            # a batch needs a device: on the CPU, its fallback
            (EnsembleBatched(; fallback = true), CheckerboardCPM()),
        )
        prob = tables_problem()
        kw = (; trajectories = 25, saveat = 2)
        # one thread's checkerboard run and every sequential run repeat bit for bit
        ref = solve(
            EnsembleProblem(prob; output_func = volume_tables), alg, ens; kw...
        ).u
        mktempdir() do dir
            out = joinpath(dir, "campaign")
            e = EnsembleProblem(
                prob; output_func = volume_tables,
                reduction = table_reduction(save_object, out; ext = "jld2")
            )
            sol = solve(e, alg, ens; kw..., batch_size = 10)
            @test isempty(sol.u)
            @test parts(out) == ["cols", "rows"]
            files = ["part-000000001.jld2", "part-000000011.jld2", "part-000000021.jld2"]
            @test parts(joinpath(out, "cols")) == parts(joinpath(out, "rows")) == files
            cols = load_parts(joinpath(out, "cols"))
            rows = load_parts(joinpath(out, "rows"))
            batches = (1:10, 11:20, 21:25)
            for (I, c, r) in zip(batches, cols, rows)
                @test keys(c) == (:trajectory, :t, :total)
                @test c.trajectory == repeat(I; inner = 3)
                @test c.t == reduce(vcat, [ref[i].cols.t for i in I])
                @test c.total == reduce(vcat, [ref[i].cols.total for i in I])
                @test c.total isa Vector{Float32}
                # trajectories 3, 6, … have no rows
                @test r.trajectory == [i for i in I for _ in 1:(i % 3)]
                joined = reduce(vcat, [ref[i].rows for i in I])
                @test r.mcs == [x.mcs for x in joined] == r.trajectory
                @test r.cell == [x.cell for x in joined]
            end
        end
    end
end

@testitem "table_reduction: empty and mixed tables" setup = [
    CP_tables,
] tags = [:corepotts, :sciml] begin
    # one batch of outputs through the reducer: the table `x` as written
    function written(data, I = 1:length(data))
        return mktempdir() do dir
            red = table_reduction(save_object, dir; ext = "jld2")
            @test red(Int[], [(; x) for x in data], I) == (Int[], false)
            only(load_parts(joinpath(dir, "x")))
        end
    end
    # no rows in the whole batch: a file with typed columns
    e = written([Row[], Row[]])
    @test e == (; trajectory = Int[], mcs = Int[], cell = Int[])
    @test e.cell isa Vector{Int64}
    e = written([(; a = Float32[]), (; a = Float32[])])
    @test e.a isa Vector{Float32} && e.trajectory isa Vector{Int}
    # an empty table whose type names no columns
    @test written([Any[], Any[]]) == (; trajectory = Int[])
    @test written(Any[Any[], Row[]]) == (; trajectory = Int[], mcs = Int[], cell = Int[])
    w = written(Any[Any[], [(; a = 1.5)], NamedTuple[]], 7:9)
    @test w == (; trajectory = [8], a = [1.5]) && w.a isa Vector{Float64}
    # rows and columns of several types: a common type
    m = written([[(; a = 1), (; a = missing)], [(; a = 2)]])
    @test m.trajectory == [1, 1, 2] && isequal(m.a, [1, missing, 2])
    # mixed rows within one trajectory
    m = written([[(; a = 1), (; a = 2.5)]])
    @test m.a == [1.0, 2.5] && m.a isa Vector{Float64}
    m = written([(; a = [1]), (; a = [2.5])])
    @test m.a == [1.0, 2.5] && m.a isa Vector{Float64}
    # ranges and views are columns too
    @test written([(; a = 1:2, b = view([1, 2, 3], 2:3))]) ==
        (; trajectory = [1, 1], a = [1, 2], b = [2, 3])

    # what is not a table, or not the same table for every trajectory
    bad(msg, data) = mktempdir() do dir
        red = table_reduction(save_object, dir; ext = "jld2")
        @test_throws msg red(Int[], data, 1:length(data))
        @test_throws ArgumentError red(Int[], data, 1:length(data))
        @test isempty(readdir(dir))
    end
    bad("must return the same `NamedTuple`", [1, 2])
    bad("must return the same `NamedTuple`", [(;)])
    bad("must return the same `NamedTuple`", [(; x = Row[]), (; y = Row[])])
    bad("the table `x` is a Nothing", [(; x = nothing)])
    bad("have the lengths", [(; x = (; a = [1], b = [1, 2]))])
    bad("must be `NamedTuple`s", [(; x = [1, 2])])
    bad("must be `NamedTuple`s", [(; x = [(; a = 1), (; a = 1, b = 2)])])
    bad("differ between trajectories", [(; x = (; a = [1])), (; x = (; b = [1]))])
    bad("has a column `trajectory`", [(; x = (; trajectory = [1]))])
end

@testitem "table_reduction: refused directories, a failing writer, the warning" setup = [
    CP_tables,
] tags = [:corepotts, :sciml] begin
    prob = tables_problem()
    run(red; kw...) = solve(
        EnsembleProblem(prob; output_func = volume_tables, reduction = red),
        SequentialCPM(); trajectories = 4, batch_size = 2, save_everystep = false, kw...
    )
    mktempdir() do dir
        # other files do not matter
        write(joinpath(dir, "notes.txt"), "a note")
        red = table_reduction(save_object, dir; ext = "jld2")
        run(red)
        before = load_parts(joinpath(dir, "cols"))
        # a directory with parts, for a new reducer and for a second solve with this one
        @test_throws "already holds part files" table_reduction(
            save_object, dir; ext = "arrow"
        )
        @test_throws "already holds part files" run(red)
        @test load_parts(joinpath(dir, "cols")) == before
    end
    mktempdir() do dir
        # the writer fails in the second batch, after it wrote a part of its file
        function failing(path, table)
            save_object(path, table)
            first(table.trajectory) > 2 && error("disk full")
            return nothing
        end
        @test_throws "disk full" run(table_reduction(failing, dir; ext = "jld2"))
        @test parts(joinpath(dir, "cols")) == ["part-000000001.jld2"]
        @test parts(joinpath(dir, "rows")) == ["part-000000001.jld2"]
    end
    mktempdir() do dir
        # a writer that makes a directory and fails: its own error, and nothing left
        function failing_dir(path, table)
            write(joinpath(mkpath(path), "chunk"), "x")
            return error("disk full")
        end
        @test_throws "disk full" run(table_reduction(failing_dir, dir; ext = "zarr"))
        @test isempty(readdir(joinpath(dir, "cols")))
    end
    mktempdir() do dir
        # a relative directory is the one at the construction
        red = cd(() -> table_reduction(save_object, "out"; ext = "jld2"), dir)
        run(red)
        @test parts(joinpath(dir, "out")) == ["cols", "rows"]
    end
    mktempdir() do dir
        # the writer sees a hidden file with the final extension
        paths = String[]
        red = table_reduction(dir; ext = "bin") do path, table
            push!(paths, basename(path))
            write(path, "x")
        end
        out(i) = (; x = (; a = [i]))
        @test_logs red(Int[], [out(1)], 1:1)
        @test paths == [".part-000000001.bin"]
        # the warning: above 4096 trajectories in one batch, once per reducer
        big = 2:4098
        @test_logs (:warn, r"4097 .*batch_size"s) red(Int[], map(out, big), big)
        @test_logs red(Int[], map(out, big .+ 4097), big .+ 4097)
        @test_logs red(Int[], map(out, 8196:12291), 8196:12291)    # 4096: no warning
    end
end

@testitem "table_reduction: the host holds one batch" setup = [
    CP_tables,
] tags = [:corepotts, :sciml] begin
    prob = tables_problem(; tf = 1)
    n = 2^17                                    # 1 MiB of Float64 per trajectory
    big(sol, ctx) = ((; x = (; a = fill(Float64(ctx.sim_id), n))), false)
    # the most live memory at the end of a batch, above that before the run
    function peak(R, reduction)
        GC.gc()
        base, most = Base.gc_live_bytes(), 0
        function measured(u, data, I)
            r = reduction(u, data, I)
            GC.gc()
            most = max(most, Base.gc_live_bytes() - base)
            return r
        end
        e = EnsembleProblem(prob; output_func = big, reduction = measured)
        solve(e, SequentialCPM(); trajectories = R, batch_size = 20, save_everystep = false)
        return most / 2^20
    end
    function streamed(R)
        return mktempdir() do dir
            peak(R, table_reduction((path, t) -> write(path, "x"), dir; ext = "bin"))
        end
    end
    streamed(40)                                # compile
    small, large = streamed(40), streamed(200)
    kept = peak(200, (u, data, I) -> (append!(u, data), false))
    @info "table_reduction: live MiB after a batch of 20: $small (40 trajectories), \
        $large (200); without it $kept (200)"
    # 160 trajectories more hold 160 MiB more in memory, and nothing with the reducer
    @test large - small < 20
    @test large < 60
    @test kept > 180
end
