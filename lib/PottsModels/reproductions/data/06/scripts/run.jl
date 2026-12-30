# The runner of the Model 06 record, on a ROCm device or the CPU:
#
#   julia -t 4 --project=lib/PottsModels/test <this file> --out <dir> [--part 1/2] [--cpu]
#
# `analyze.jl <dir>` makes the record when every job is done. A job writes
# `<out>/jobs/<key>.tsv`, one row per MCS, `<key>.toml` with its commit, threads and wall
# time (D-146), and for replica 1 the kinds in the middle plane on days 2, 10, 18 and the
# last. A finished job is kept, so a second call resumes. The runner refuses a dirty tree
# unless `--trial` is given; a trial makes 8 MCS and is not a record.
using PottsDynamics, PottsModels
using Dates, SHA, TOML
include(joinpath(@__DIR__, "protocol.jl"))

function option(name, default)
    i = findfirst(==("--" * name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
const TRIAL, ON_CPU = "--trial" in ARGS, "--cpu" in ARGS
ON_CPU || @eval using AMDGPU
const ROOT = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "..", ".."))
const PLANES = (2, 10, 18)
# more cells than the lattice of 28.1 million sites holds at 28 sites per cell
const CAPACITY = 1_000_000

const COLUMNS = (
    "mcs", "viable", "quiescent", "dead", "G1", "S", "tumor_sites", "core_sites", "radius",
    "oxygen_min", "glucose_min", "lactate_max", "divisions", "shed", "arrest_protein",
    "arrest_chemistry", "arrest_volume", "quiescent_G1", "wall_sites",
)
# The sites of the tumor on the six faces of the box: 0 until the tumor touches it.
function wall_sites(σ)
    return sum(1:3) do d
        sum(k -> count(!=(0), selectdim(σ, d, k)), (1, size(σ, d)))
    end
end
# One row, from one copy of the cell columns. The counts are the observables of the model:
# `run_job` compares them at the end of each job. (Eight reads of `integ[:name]` copy the
# state eight times, and took three times as long as the MCS.)
function measure(integ)
    c, f = integ.u.cell, integ.u.site
    volume, kinds, cause = Array(c.volume), Array(c.kind), Array(c.arrest)
    stage, deaths = Array(c.stage), Array(c.deaths)
    viable = quiescent = G1 = S = dead = sites = core = 0
    arrests, quiescent_G1 = zeros(Int, 3), 0
    for i in eachindex(kinds)
        volume[i] > 0 || continue
        sites += volume[i]
        if kinds[i] == 3
            core += volume[i]
            dead += Int(deaths[i])
            continue
        end
        viable += 1
        phase = stage[i] - (cause[i] > 0)
        G1 += phase < 6
        S += 6 <= phase < 12
        if kinds[i] == 2
            quiescent += 1
            arrests[Int(cause[i])] += 1
            quiescent_G1 += phase < 6
        end
    end
    divisions = integ.stats.lifecycle.divisions
    # the founder and its divisions, less the cells that live or have died in the tumor
    shed = 1 + divisions - viable - dead
    return (
        integ.t, viable, quiescent, dead, G1, S, sites, core,
        SPACING * cbrt(3 * sites / 4π), Float64(minimum(f.oxygen)),
        Float64(minimum(f.glucose)), Float64(maximum(f.lactate)), divisions, shed,
        arrests..., quiescent_G1, wall_sites(integ.u.ownership),
    )
end
const OBSERVABLES = (
    :n_viable, :n_quiescent, :n_dead, :n_G1, :n_S, :tumor_sites, :core_sites,
)
# the kinds in the middle plane, one digit per site
function write_plane(path, integ)
    σ, kinds = Array(integ.u.ownership), Array(integ.u.cell.kind)
    z = size(σ, 3) ÷ 2
    open(path, "w") do io
        for y in axes(σ, 2)
            println(io, join(c > 0 ? kinds[c] : 0 for c in σ[:, y, z]))
        end
    end
    return nothing
end

function run_job(prob, job, backend, out)
    base = joinpath(out, "jobs", key(job))
    isfile(base * ".tsv") && return println("$(key(job)): already done")
    mkpath(dirname(base))
    tmax = TRIAL ? 8 : job.days * MCS_PER_DAY
    q = remake(prob; tspan = (0, tmax), p = job.p, replica = job.rep)
    started = now(UTC)
    integ = init(
        q, CheckerboardCPM(); backend, save_start = false, save_everystep = false
    )
    rows = [measure(integ)]
    wall = @elapsed while integ.t < tmax
        step!(integ)
        push!(rows, measure(integ))
        day = integ.t ÷ MCS_PER_DAY
        if job.rep == 1 && integ.t % MCS_PER_DAY == 0 && (day in PLANES || integ.t == tmax)
            write_plane("$(base)_day$day.plane", integ)
        end
    end
    rows[end][2:8] == Tuple(Int(integ[s]) for s in OBSERVABLES) ||
        error("$(key(job)): a count differs from the model's observable")
    # nothing may be dropped: a full cell list, a skipped event or a removal without a target
    life = integ.stats.lifecycle
    lost = (life.deferred, life.remove_unresolved, life.empty_daughters, life.log_lost)
    all(iszero, lost) || error("$(key(job)): lifecycle events were dropped: $lost")
    rows[end][2] < CAPACITY || error("$(key(job)): the cell list is full")
    code = string(integ.retcode)
    meta = Dict(
        "commit" => readchomp(`git -C $ROOT rev-parse HEAD`), "trial" => TRIAL,
        "threads" => Threads.nthreads(), "wall_s" => round(wall; digits = 1),
        "started" => started, "finished" => now(UTC), "julia" => string(VERSION),
        "cpu" => Sys.cpu_info()[1].model, "backend" => ON_CPU ? "CPU" : "ROCm",
        "device" => ON_CPU ? "none" : string(@eval AMDGPU.HIP.name(AMDGPU.device())),
        "field_solves" => integ.stats.fields.solves,
        "linear_budget_hits" => integ.stats.fields.budget,
        "retcode" => code, "part" => option("part", "1/1"),
        "capacity" => CAPACITY,
        "manifest_sha256" => bytes2hex(open(sha256, joinpath(ROOT, "Manifest.toml")))
    )
    open(io -> TOML.print(io, meta; sorted = true), base * ".toml", "w")
    open(base * ".tsv", "w") do io
        println(io, join(COLUMNS, '\t'))
        foreach(r -> println(io, join(r, '\t')), rows)
    end
    println("$(key(job)): $tmax MCS in $(round(wall; digits = 1)) s, $(rows[end])")
    return flush(stdout)
end

let out = option("out", nothing), (i, n) = parse.(Int, split(option("part", "1/1"), '/'))
    out === nothing && error("give --out <dir>")
    dirty = !isempty(readchomp(`git -C $ROOT status --porcelain -- src lib`))
    dirty && !TRIAL && error("the tree has uncommitted changes under src/ or lib/")
    backend = ON_CPU ? nothing : @eval AMDGPU.ROCBackend()
    prob = PottsProblem(
        Jiang2005(; name = :jiang), jiang_state(), (0, 1); T = Float32, seed = RUN_KEY,
        capacity = CAPACITY, field_solver = BackwardEuler(; lower_bound = 0.0)
    )
    for job in jobs()[i:n:end]
        run_job(prob, job, backend, out)
    end
end
