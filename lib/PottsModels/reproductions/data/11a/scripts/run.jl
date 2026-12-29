# The runner of the Model 11a record. One job per process, so that jobs run side by side:
#
#   julia -t 2 --project=lib/PottsModels/test <this file> --tier pilot --list
#   julia -t 2 --project=lib/PottsModels/test <this file> --tier pilot --job 1 --out <dir>
#
# and `analyze.jl <dir> <tier>` when every job is done. A pilot has 5 jobs, a FULL run 56.
# `scripts/run_full.sh <dir> [parallel jobs]` runs the FULL tier. A finished job is kept.
#
# A job writes `<out>/jobs/<key>.tsv`, one row per hour, and `<key>.toml` with its commit,
# threads and wall time (D-146). The runner refuses a dirty tree
# unless `--trial` is given; a trial runs 60 MCS and is not a record.
using PottsDynamics, PottsModels
using SHA, TOML
include(joinpath(@__DIR__, "protocol.jl"))

function option(name, default = nothing)
    i = findfirst(==("--" * name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
const TIER = Symbol(option("tier", "pilot"))
const TRIAL = "--trial" in ARGS
const JOBS = jobs(TIER)

if "--list" in ARGS
    foreach(((i, j),) -> println(i, '\t', key(j), '\t', j.days, " d"), enumerate(JOBS))
    exit()
end

# the distance of each site from the vessel lines of the start, in μm, on the periodic
# lattice: the lines are the full rows and columns of endothelial sites
function vessel_distance(vessel)
    X, Y = size(vessel)
    cols, rows = findall(x -> all(vessel[x, :]), 1:X), findall(y -> all(vessel[:, y]), 1:Y)
    gap(i, set, L) = minimum(s -> min(abs(i - s), L - abs(i - s)), set)
    return [4.0 * min(gap(x, cols, X), gap(y, rows, Y)) for x in 1:X, y in 1:Y]
end

const COLUMNS = (
    "mcs", "tumor_sites", "migrating", "proliferating", "quiescent", "necrotic", "active",
    "n_min", "V_max", "tip_um", "endothelial_pieces",
)
function measure(integ, distance)
    u = current_state(integ)
    v, k, σ = u.cell.volume, u.cell.kind, u.ownership
    count_kind(q) = count(c -> v[c] > 0 && k[c] == q, eachindex(v))
    tip = 0.0
    for i in eachindex(σ)
        σ[i] > 0 && k[σ[i]] == 3 && (tip = max(tip, distance[i]))
    end
    endothelial = Int32[c > 0 && k[c] <= 3 for c in σ]
    pieces = length(
        PottsModels.Analysis.contact_components(
            PottsModels.Analysis.cell_graph(
                map(c -> c > 0 && k[c] <= 3 ? c : zero(c), σ); periodic = (true, true)
            ), unique(c for c in σ if c > 0 && k[c] <= 3)
        )
    )
    return (
        integ.t, sum(v[c] for c in eachindex(v) if v[c] > 0 && k[c] >= 4; init = 0),
        count_kind(4), count_kind(5), count_kind(6), count_kind(7), count_kind(3),
        minimum(integ[:n]), maximum(integ[:V]), tip, pieces,
    )
end

function run_job(job, out, root)
    path = joinpath(out, "jobs", key(job) * ".tsv")
    isfile(path) && return println("$(key(job)): already done")
    mkpath(dirname(path))
    op = jafari_state()
    σ, kinds = last.(op)
    distance = vessel_distance([c > 0 && kinds[c] !== :migrating for c in σ])
    tmax = TRIAL ? 60 : round(Int, job.days * DAY)
    solver = Dict(job.p)[:D_n] > 100 ? BackwardEuler() : ExplicitEuler()
    prob = PottsProblem(
        JafariTumorAngiogenesis(; name = :jafari), [op; job.p], (0, tmax);
        T = Float64, seed = job.seed, capacity = 4000, field_solver = solver
    )
    integ = init(
        prob, SequentialCPM(; skip_interior = true); save_start = false,
        save_everystep = false
    )
    rows = [measure(integ, distance)]
    snaps = Dict{Int, Any}()
    wall = @elapsed while integ.t < tmax
        step!(integ)
        integ.t % 60 == 0 && push!(rows, measure(integ, distance))
        if integ.t % DAY == 0
            u = current_state(integ)
            snaps[integ.t] = (u.ownership, u.cell.kind)
        end
    end
    open(path * ".part", "w") do io
        println(io, join(COLUMNS, '\t'))
        foreach(r -> println(io, join(r, '\t')), rows)
    end
    # the day states as kind maps (one digit per site), for the figure of the page
    for (t, (s, k)) in snaps
        open(joinpath(out, "jobs", "$(key(job))_day$(t ÷ DAY).kinds"), "w") do io
            foreach(y -> println(io, join(c > 0 ? k[c] : 0 for c in s[:, y])), axes(s, 2))
        end
    end
    meta = Dict(
        "commit" => readchomp(`git -C $root rev-parse HEAD`), "trial" => TRIAL,
        "threads" => Threads.nthreads(), "wall_s" => round(wall; digits = 1),
        "julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model,
        "manifest_sha256" => bytes2hex(open(sha256, joinpath(root, "Manifest.toml")))
    )
    open(joinpath(out, "jobs", key(job) * ".toml"), "w") do io
        TOML.print(io, meta; sorted = true)
    end
    mv(path * ".part", path)
    println("$(key(job)): $tmax MCS in $(round(wall; digits = 1)) s")
    println(integ.stats.lifecycle)
    return nothing
end

let out = option("out"), root = joinpath(@__DIR__, "..", "..", "..", "..", "..", "..")
    out === nothing && error("give --out <dir>")
    dirty = !isempty(readchomp(`git -C $root status --porcelain -- src lib`))
    dirty && !TRIAL && error("the tree has uncommitted changes under src/ or lib/")
    run_job(JOBS[parse(Int, option("job"))], out, root)
end
