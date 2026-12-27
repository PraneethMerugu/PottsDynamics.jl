# The rounds that `EnsembleBatched` plans against `EnsembleThreads()`-style runs, on the
# device of POTTS_GPU (else ROCm), from the repository root (a probe, not a gate):
#   julia -t 16 --project=benchmark <this file> <case:R.R.R,...> [seconds per window]
#       [q:e,...]
# With `q:e` pairs, only the batches are timed, once per pair, planned with
# `BATCH_QUEUES` = q and at most 2^e blocks at once in either launch form (`_batch_plan` is
# replaced here).
# Cases: gg<d> (Graner–Glazier d²), gg3d (128³), zajac384 (pre.jl); openvt<d> (OpenVT
# growing monolayer, dividing), akeeb (99 × 60), merks6_<d>, merks8_<d> (Merks 2006 and
# 2008).
# The columns are ms per trajectory and MCS, the minimum of 4 windows that alternate, in
# one process:
#   batch     the first round of R trajectories (`_batch_builds`): n trajectories in q
#             batches at once; every round has this size, up to one trajectory
#   solo      one trajectory alone, one task
#   threads   R solo integrators on the Julia threads, each queue its trajectories in turn
const SPECS = isempty(ARGS) ? String[] : split(ARGS[1], ',')
const WIN = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 0.4
const PLANS = length(ARGS) < 3 ? Tuple{Int, Int}[] :
    [Tuple(parse.(Int, split(s, ':'))) for s in split(ARGS[3], ',')]
# its models have the names of those that gate.jl loads from PottsModels
module Light
    include(joinpath(@__DIR__, "pre.jl"))
end
include(joinpath(pwd(), "benchmark", "gate.jl"))
load_device!(ENV["POTTS_GPU"])
import CorePotts as CP
const PHASE_ITEMS = Ref(CP.BATCH_PHASE_ITEMS_MAX)
isempty(PLANS) || @eval CP function _batch_plan(
        R::Int, blocks::Int; serial::Bool = false, cells::Int = 0, S::Int = 0,
        free = nothing, cap::Int = 0, queues::Int = 1, _...
    )
    items = $PHASE_ITEMS[]
    most = min(BATCH_REPLICA_MAX, fld(items, blocks))
    free === nothing || (most = min(most, fld(Int(free) ÷ 2, max(S, 1))))
    n = cld(R, cld(R, max(most, 1)))
    return n, blocks <= BATCH_GROUP_MAX ? 1 : min(queues, n)
end
using Printf
const kw0 = (; save_start = false, save_everystep = false, save_end = false)
size_of(case) = parse(Int, match(r"\d+$", case).match)
function heavy(case)
    case == "akeeb" && return Dict(cases(Float32))["akeeb_99x60"]()
    d = size_of(case)
    startswith(case, "openvt") && return PottsProblem(
        OpenVTGrowingMonolayer(; name = :o, lattice = (d, d), τ = 200.0),
        openvt_monolayer_state(; lattice = (d, d)), (0, 10^6); T = Float32,
        capacity = max(512, d^2 ÷ 32)
    )
    field_solver = ExplicitEuler(substeps = 15)
    startswith(case, "merks6_") && return PottsProblem(
        Merks2006(; name = :m6, lattice = (d, d)),
        PottsDynamics.layout(
            merks2006_layout(; lattice = (d, d), n = d^2 ÷ 400), (d, d)
        ), (0, 10^6); T = Float32, field_solver
    )
    return PottsProblem(
        Merks2008(; name = :m8, lattice = (d, d)),
        [PottsDynamics.layout(merks2008_sprout_layout(), (d, d)); :t_relax => 0.0],
        (0, 10^6); T = Float32, field_solver
    )
end
make(case) = occursin(r"^(gg|zajac)", case) ? Light.problem(case) : heavy(case)
sync() = CP.KernelAbstractions.synchronize(Light.device_backend())
par(f, xs) = foreach(fetch, [Threads.@spawn((f(x); sync())) for x in xs])
function steps(B::CP._EnsembleBatch, n)
    while n > 0
        k = min(B.fuse, n)
        CP._bstep!(B, k)
        n -= k
    end
    return nothing
end
steps(ig, n) = foreach(_ -> step!(ig), 1:n)
# the batches of each plan in PLANS, windows interleaved
function plans(case, R)
    alg, b = CheckerboardCPM(), Light.device_backend()
    P = Light.reps(make(case), R)
    ms, ts = Int[], [Float64[] for _ in PLANS]
    Bss = map(PLANS) do (q, e)
        PHASE_ITEMS[] = 2^e
        CP._batch_builds(k -> (P[k], (;)), R, alg; queues = q, backend = b, kw0...)
    end
    run(Bs, m) = par(B -> steps(B, m), Bs)
    for Bs in Bss
        run(Bs, 4)
        push!(ms, clamp(round(Int, WIN / ((@elapsed run(Bs, 6)) / 6)), 4, 4000))
    end
    for _ in 1:4, (i, Bs) in enumerate(Bss)
        n = sum(B -> length(B.integs), Bs)
        push!(ts[i], 1.0e3 * (@elapsed run(Bs, ms[i])) / (ms[i] * n))
    end
    nb = CP.nblocks(Bss[1][1].integs[1].cache.layout)
    for (i, (q, e)) in enumerate(PLANS)
        @printf(
            "%s\tblocks=%d\tR=%d\tqueues=%d\titems=2^%d\tround=%s\tbatch=%.4f\tmax=%.4f\tMB=%.1f\n",
            case, nb, R, q, e, join([length(B.integs) for B in Bss[i]], "+"),
            minimum(ts[i]), maximum(ts[i]),
            sum(B -> length(B.integs) * B.m.S, Bss[i]) / 1.0e6
        )
    end
    return flush(stdout)
end
function row(case, R)
    alg, b = CheckerboardCPM(), Light.device_backend()
    P = Light.reps(make(case), R)
    next(k) = (P[k], (;))
    Bs = CP._batch_builds(next, R, alg; queues = CP._batch_queues(), backend = b, kw0...)
    igs = [init(q, alg; backend = b, kw0...) for q in P]
    nt = min(R, Threads.nthreads())
    n = sum(B -> length(B.integs), Bs)
    turns = [igs[k:nt:end] for k in 1:nt]
    fs = (
        m -> par(B -> steps(B, m), Bs), m -> par(v -> foreach(ig -> steps(ig, m), v), turns),
        m -> par(ig -> steps(ig, m), igs[1:1]),
    )
    ms = map(fs) do f
        f(4)
        clamp(round(Int, WIN / ((@elapsed f(6)) / 6)), 4, 4000)
    end
    ts = ([Float64[] for _ in fs]...,)
    for _ in 1:4, i in eachindex(fs)
        push!(ts[i], 1.0e3 * (@elapsed fs[i](ms[i])) / (ms[i] * (n, R, 1)[i]))
    end
    tb, tt, t1 = minimum.(ts)
    nb = CP.nblocks(igs[1].cache.layout)
    @printf(
        "%s\tblocks=%d\tR=%d\tround=%s\tG=%d\tbatch=%.4f\tthreads=%.4f\tratio=%.2f\tsolo=%.4f\tload=%s\n",
        case, nb, R, join([length(B.integs) for B in Bs], "+"), Bs[1].G, tb, tt, tt / tb, t1,
        Light.load()
    )
    return flush(stdout)
end
for s in SPECS
    case, rs = split(s, ':')
    for R in parse.(Int, split(rs, '.'))
        Base.invokelatest(isempty(PLANS) ? row : plans, case, R)
        GC.gc()
    end
end
