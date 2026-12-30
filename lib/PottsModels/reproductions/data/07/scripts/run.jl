# The runner of the Model 07 record. Independent jobs run side by side, one per thread:
#
#   julia -t 8 --project=lib/PottsModels/test <this file> --stage screens --out <dir>
#   julia -t 8 --project=lib/PottsModels/test <this file> --stage sweep --out <dir>
#
# then `analyze.jl <dir>`. The sweep reads the winner of the screens from
# `<dir>/screens.tsv`, which `analyze.jl <dir> --screens` writes. A finished job is kept, so
# a rerun resumes. `--part k/n` runs every n-th job, to split a stage over processes.
#
# A job writes `<dir>/jobs/<key>.tsv`, one row per day, and `<key>.cells`, the endothelial
# cells of the last state. The runner refuses a dirty tree unless `--trial` is given; a
# trial runs 20 MCS and is not a record.
using PottsDynamics, PottsModels
using PottsDynamics.LatticePDE: LatticePCG
include(joinpath(@__DIR__, "protocol.jl"))

function option(name, default = nothing)
    i = findfirst(==("--" * name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
const TRIAL = "--trial" in ARGS

function structural(m)
    haskey(m, :adhesion) || return m
    return merge(m, (; adhesion = NeighborOrder(m.adhesion)))
end
const COLUMNS = (
    :cells, :sites, :length, :speed, :diameter, :reach, :pieces, :fused, :branches,
    :attached, :inactive,
)

function run_job(job, sys, out)
    path = joinpath(out, "jobs", key(job) * ".tsv")
    isfile(path) && return nothing
    mcs = TRIAL ? 20 : job.mcs
    op = bauer2007_state(; job.state...)
    p = Dict(job.p)
    # without VEGF there is no profile at the start either
    job.arm === :no_vegf && (op[end] = :V => zero(last(op[end])))
    # without diffusion Eq. 1 is a local update: one explicit step per MCS is exact for B
    solver = get(p, :D_V, 1.0) == 0 ? ExplicitEuler(substeps = 1) :
        BackwardEuler(; linsolve = LatticePCG(; maxiters = 200))
    prob = PottsProblem(
        sys, [op; job.p], (0, mcs); T = Float64, seed = job.seed, capacity = 512,
        field_solver = solver
    )
    integ = init(prob, SequentialCPM(); save_start = false, save_everystep = false)
    rows, first_cycle = [], NaN
    wall = @elapsed while integ.t < mcs
        step!(integ)
        if isnan(first_cycle) && any(==(6), integ.u.cell.kind)
            first_cycle = Float64(integ.t)
        end
        if integ.t % DAY == 0 || integ.t == mcs
            u = current_state(integ)
            o = bauer2007_observables(u; mcs = integ.t)
            V = Array(integ[:V])
            values = (o[c] for c in COLUMNS)
            push!(rows, (integ.t, values..., first_cycle, V[end, 1], minimum(V)))
        end
    end
    open(path * ".part", "w") do io
        println(io, join(("mcs", COLUMNS..., "first_cycle", "V_far", "V_min"), '\t'))
        foreach(r -> println(io, join((ismissing(x) ? NaN : x for x in r), '\t')), rows)
    end
    # the endothelial cells of the last state: per row of y, runs of `id*length` along x
    u = current_state(integ)
    σ, k = u.ownership, u.cell.kind
    open(joinpath(out, "jobs", key(job) * ".cells"), "w") do io
        for y in axes(σ, 2)
            ids = [k[c] >= 4 ? Int(c) : 0 for c in σ[:, y]]
            runs = Pair{Int, Int}[]
            for c in ids
                !isempty(runs) && first(runs[end]) == c ?
                    (runs[end] = c => last(runs[end]) + 1) : push!(runs, c => 1)
            end
            println(io, join(("$(first(r))*$(last(r))" for r in runs), ' '))
        end
    end
    mv(path * ".part", path)
    println(key(job), "\t", integ.t, " MCS\t", round(wall; digits = 1), " s")
    flush(stdout)
    return nothing
end

function main()
    out = option("out")
    out === nothing && error("give --out <dir>")
    stage = option("stage", "sweep")
    root = joinpath(@__DIR__, "..", "..", "..", "..", "..", "..")
    dirty = !isempty(readchomp(`git -C $root status --porcelain -- src lib`))
    dirty && !TRIAL && error("the tree has uncommitted changes under src/ or lib/")
    if stage == "screens"
        todo = screens()
    else
        line = first(filter(startswith("winner"), readlines(joinpath(out, "screens.tsv"))))
        todo = sweep(Dict(CANDIDATES)[Symbol(split(line, '\t')[2])])
    end
    k, n = parse.(Int, split(option("part", "1/1"), '/'))
    todo = sort(todo[k:n:end]; by = j -> -get(j.state, :buds, 1))      # the long jobs first
    mkpath(joinpath(out, "jobs"))
    models = Dict(
        m => Bauer2007(; name = :bauer, structural(m)...)
            for m in unique(j.model for j in todo)
    )
    # the first job compiles alone
    for j in todo[1:min(1, end)]
        run_job(j, models[j.model], out)
    end
    Threads.@threads :greedy for j in todo[2:end]
        run_job(j, models[j.model], out)
    end
    return println("done: ", length(todo), " jobs of stage ", stage)
end
main()
