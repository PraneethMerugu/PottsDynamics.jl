# The runner of the Model 05 record. The jobs of a tier are split into shards, one process
# each, from the checkout root:
#
#   julia -t 1 --project=lib/PottsModels/test <file> --tier full --list
#   julia -t 1 --project=lib/PottsModels/test <file> --tier full --shard 1/6 --out <dir>
#
# and `analyze.jl <dir> <record>` when every job is done. A job writes
# `<out>/<tier>/<key>.tsv`, one row per hour, and for replicate 1 the last state as two maps
# of characters. A finished job is kept, so a rerun resumes. The runner refuses a dirty tree
# unless `--trial` is given; a trial runs 60 MCS and is not a record.
using PottsDynamics, PottsModels, Random
include(joinpath(@__DIR__, "protocol.jl"))

function option(name, default = nothing)
    i = findfirst(==("--" * name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end

function matrix(job)
    kind = job.matrix[1]
    kind === :random && return bauer2009_fibers(job.matrix[2]; seed = job.seed)
    kind === :aligned &&
        return bauer2009_fibers(job.matrix[2]; seed = job.seed, angles = job.matrix[3])
    # the same number of matrix sites at random places
    kind === :scrambled &&
        return shuffle(Xoshiro(job.seed), bauer2009_fibers(job.matrix[2]; seed = job.seed))
    c = job.matrix[2]
    c == 'A' && return bauer2009_cords(:wide) .| bauer2009_fibers(0.4; seed = job.seed)
    return bauer2009_cords((B = :wide, C = :thin, D = :across, E = :crossed)[Symbol(c)])
end
# Fig. 5B and C start on a cord, the other panels in the middle
function start_row(job)
    job.matrix[1] === :cords || return 96
    return get(Dict('B' => 67, 'C' => 94), job.matrix[2], 96)
end

const SYSTEMS = Dict{Any, Any}()
function system(structure)
    return get!(SYSTEMS, structure) do
        s = haskey(structure, :adhesion) ?
            merge(structure, (; adhesion = NeighborOrder(structure.adhesion))) : structure
        mtkcompile(Bauer2009(; name = :bauer, s...))
    end
end
# One multigrid cycle per MCS. The uptake changes V by about 1e-7 pg per MCS, so a step
# starts almost solved. After 20 MCS the largest difference in V from a solve to a relative
# residual of 1e-9 is 5e-9 pg (`check_solver.jl`): below 0.02 in ΔH, against kT = 2.5.
const SOLVER = BackwardEuler(;
    linsolve = LatticeMultigrid(; cycle = (1, 1), cycles = 1),
    nlsolve = LatticeNewton(; max_iter = 1, check_div = false)
)

const LABELS = ['0':'9'; 'A':'Z'; 'a':'z']

function run_job(job, dir, trial)
    path = joinpath(dir, key(job) * ".tsv")
    isfile(path) && return println(key(job), ": already done")
    fibers = matrix(job)
    start = bauer2009_state(; fibers, row = start_row(job))
    p = [k === :V ? (k => fill(v, size(fibers))) : (k => v) for (k, v) in job.p]
    any(x -> first(x) === :V, p) && filter!(x -> first(x) !== :V, start)
    prob = PottsProblem(
        system(job.structure), [start; p], (0, trial ? HOUR : job.mcs); seed = job.seed,
        capacity = 256, field_solver = SOLVER
    )
    integ = init(
        prob, SequentialCPM(; skip_interior = true); save_start = false,
        save_everystep = false
    )
    rows = [(; mcs = 0, bauer2009_observables(integ.u)..., matrix = count(fibers))]
    # Fig. 1 is at 7.8 h (468 MCS) and Fig. 5 at 12.5 h (750 MCS)
    marks = (468, 750)
    arrival = 0
    wall = @elapsed while integ.t < prob.tspan[2]
        step!(integ)
        t = Int(integ.t)
        arrived = arrival == 0 && any(>(0), view(integ.u.ownership, size(fibers, 1), :))
        arrived && (arrival = t)
        (t % HOUR == 0 || t in marks || arrived) && push!(
            rows, (;
                mcs = t, bauer2009_observables(integ.u)...,
                matrix = Int(sum(integ[:fiber])),
            )
        )
        # the arrival ends a run only after 14 h, when every other target has been read
        arrival > 0 && t >= 840 && break
    end
    # `step!` throws after a failed MCS, but not for the last one
    string(integ.retcode) in ("Default", "Success") ||
        error("$(key(job)): $(integ.retcode)")
    if job.rep == 1
        u = integ.u
        # 0 fluid, 1 matrix, 2 to 4 the endothelial kinds; and the endothelial cells, each
        # with its own character
        kinds = [
            c > 0 ? Int(u.cell.kind[c]) : Int(f) for
                (c, f) in zip(u.ownership, integ[:fiber])
        ]
        open(joinpath(dir, key(job) * ".kinds"), "w") do io
            foreach(y -> println(io, join(kinds[:, y])), axes(kinds, 2))
        end
        open(joinpath(dir, key(job) * ".cells"), "w") do io
            mine = sort(unique(c for c in u.ownership if c > 0 && u.cell.kind[c] > 1))
            name = Dict(c => LABELS[mod1(i, length(LABELS))] for (i, c) in enumerate(mine))
            foreach(
                y -> println(io, join(get(name, c, '.') for c in u.ownership[:, y])),
                axes(kinds, 2)
            )
        end
    end
    open(path * ".part", "w") do io
        println(io, join(keys(rows[1]), '\t'), "\tarrival\tdivisions")
        for r in rows
            println(
                io, join(values(r), '\t'), '\t', arrival, '\t',
                integ.stats.lifecycle.divisions
            )
        end
    end
    mv(path * ".part", path)
    println(key(job), ": ", Int(integ.t), " MCS in ", round(wall; digits = 1), " s")
    flush(stdout)
    return nothing
end

let tier = Symbol(option("tier", "full")), out = option("out"), trial = "--trial" in ARGS
    all_jobs = jobs(tier)
    if "--list" in ARGS
        foreach(j -> println(key(j), '\t', j.seed, '\t', j.mcs), all_jobs)
        exit()
    end
    out === nothing && error("give --out <dir>")
    k, n = parse.(Int, split(option("shard", "1/1"), '/'))
    root = normpath(joinpath(@__DIR__, ntuple(_ -> "..", 6)...))
    dirty = !isempty(readchomp(`git -C $root status --porcelain -- src lib`))
    dirty && !trial && error("the tree has uncommitted changes under src/ or lib/")
    dir = mkpath(joinpath(out, string(tier)))
    # jobs of one structure stay together, so that a shard compiles few models
    mine = tier === :screen ?
        [j for (i, j) in enumerate(all_jobs) if mod1(cld(i, 4), n) == k] :
        all_jobs[k:n:end]
    foreach(j -> run_job(j, dir, trial), mine)
end
