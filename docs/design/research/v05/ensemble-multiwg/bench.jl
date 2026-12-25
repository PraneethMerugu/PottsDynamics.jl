# ms per run and MCS, warm, from the repository root (not a gate):
#   julia -t 16 --project=benchmark <this file> <cases> <modes> <N> <R,R,...>
# cases: gg<side>, zajac384, gg3d. Modes, each the minimum of its windows: solo, batch and
# streams (steps on ROCm); bsolve and threads (`solve` on ROCm, from two run lengths); cpu
# (`solve` with SequentialCPM and EnsembleThreads).
# <case> and <mode> are comma lists; `cpu` runs alone
const CASES, MODES = split(ARGS[1], ','), split(ARGS[2], ',')
const CPU_RUN = MODES == ["cpu"]
const N = parse(Int, ARGS[3])
const RS = parse.(Int, split(ARGS[4], ','))
CPU_RUN || push!(ARGS, "rocm")
include(joinpath(pwd(), "benchmark", "gate.jl"))
load_device!()
import CorePotts as CP
using Printf
@potts_model Zajac384 begin
    @kinds medium cell
    @parameters begin
        λ = 1.0
        V₀ = 400.0
        κ = 1.0e-7
        P₀ = 31800.0
        α = 0.3
        T = 10.0
        J[kind, kind] = [0 16; 16 8]
    end
    @lattice Lattice((384, 384); boundary = Closed(), neighborhood = Moore(1))
    @energy begin
        cells(cell) => λ * (volume - V₀)^2 + κ * (polar_moment - P₀)^2
        contacts => J[kind, neighbor_kind]
        interfaces(cell, cell) => -common_surface_area *
            (α * eccentricity[a] * axis_distance(a, interface_centroid)) *
            (α * eccentricity[b] * axis_distance(b, interface_centroid))
    end
    @sweep Metropolis(; temperature = T)
end
@potts_model GG3D begin
    @kinds medium dark light
    @parameters begin
        J[kind, kind] = [0 16 16; 16 2 11; 16 11 14]
        λ = 1.0
        V₀ = 216.0
        T = 10.0
    end
    @lattice Lattice((128, 128, 128); neighborhood = Moore(1))
    @energy begin
        cells => λ * (volume - V₀)^2
        contacts => J[kind, neighbor_kind]
    end
    @sweep Metropolis(; temperature = T)
end
# a tiling of side^D cells with a medium margin of an eighth of the lattice, two kinds
function tiled(dims, side)
    σ = zeros(Int32, dims)
    n = 0
    m = dims[1] ÷ 8
    for c in CartesianIndices(map(d -> (m + 1):side:(d - m - side + 1), dims))
        n += 1
        σ[map(i -> i:(i + side - 1), Tuple(c))...] .= n
    end
    return σ, [1 + (k * 7 % 13) % 2 for k in 1:n]
end
const TT = CPU_RUN ? Float64 : Float32
function problem(case)
    if startswith(case, "gg3d")
        σ, k = tiled((128, 128, 128), 6)
        return PottsProblem(GG3D(; name = :g3), [ownership => σ, kind => k], (0, 10^7); T = TT)
    elseif startswith(case, "gg")
        d = parse(Int, case[3:end])
        σ, k = tiled((d, d), 6)
        return PottsProblem(
            GranerGlazier(; name = :g, lattice = (d, d)), [ownership => σ, kind => k],
            (0, 10^7); T = TT
        )
    else
        σ, _ = tiled((384, 384), 20)
        return PottsProblem(
            Zajac384(; name = :z), [ownership => σ, kind => fill(:cell, maximum(σ))],
            (0, 10^7); T = TT
        )
    end
end
const kw0 = (; save_start = false, save_everystep = false, save_end = false)
reps(PROB, R) = [remake(PROB; replica = PROB.replica + UInt32(r)) for r in 1:R]
load() = first(split(read("/proc/loadavg", String)))
function window(step!, wait, n)
    ts = Float64[]
    foreach(_ -> step!(), 1:5)
    wait()
    for _ in 1:3
        t = @elapsed (foreach(_ -> step!(), 1:n); wait())
        push!(ts, t)
    end
    return ts
end
function main(CASE, MODE, PROB)
    for R in (MODE == "solo" ? [1] : RS)
        if MODE == "solo" || MODE == "batch"
            b = device_backend()
            local step, blocks, G, B
            if MODE == "solo"
                ig = init(PROB, CheckerboardCPM(); backend = b, kw0...)
                step = () -> step!(ig)
                blocks, G = CP.nblocks(ig.cache.layout), ig.cache.group
            else
                B = CP._batch_build(reps(PROB, R), CheckerboardCPM(); backend = b, kw0...)
                step = () -> CP._bstep!(B)
                blocks, G = CP.nblocks(B.integs[1].cache.layout), hasproperty(B, :G) ? B.G : -1
            end
            n = cld(N, MODE == "batch" ? min(R, 8) : 1)
            ts = window(step, () -> CP.KernelAbstractions.synchronize(b), n)
            # the replicas the batch holds: `_batch_replica_max` can cap them below R
            r = MODE == "solo" ? 1 : length(B.integs)
            @printf(
                "%s\t%s\tR=%d\tblocks=%d\tG=%d\tms_per_run_mcs=%.5f\tmax=%.5f\tload=%s\n",
                CASE, MODE, r, blocks, G, 1.0e3 * minimum(ts) / (n * r), 1.0e3 * maximum(ts) / (n * r), load()
            )
        elseif MODE == "streams"
            # R solo runs, one task each, stepped from the same start as `batch`
            b = device_backend()
            igs = [init(q, CheckerboardCPM(); backend = b, kw0...) for q in reps(PROB, R)]
            sync() = CP.KernelAbstractions.synchronize(b)
            run!(ig, n) = (foreach(_ -> step!(ig), 1:n); sync())
            go(n) = foreach(fetch, [Threads.@spawn(run!(ig, n)) for ig in igs])
            go(5)
            n = cld(N, min(R, 8))
            ts = [@elapsed(go(n)) for _ in 1:3]
            @printf(
                "%s\t%s\tR=%d\tms_per_run_mcs=%.5f\tmax=%.5f\tload=%s\n", CASE, MODE, R,
                1.0e3 * minimum(ts) / (n * R), 1.0e3 * maximum(ts) / (n * R), load()
            )
        else
            alg = MODE == "cpu" ? SequentialCPM() : CheckerboardCPM()
            ens = MODE == "bsolve" ? EnsembleBatched() : EnsembleThreads()
            nosave = (; save_start = false, save_everystep = false)
            bk = MODE == "cpu" ? (;) : (; backend = device_backend())
            f(n) = minimum(
                1:2
            ) do _
                e = EnsembleProblem(remake(PROB; tspan = (0, n)))
                GC.gc()
                @elapsed solve(e, alg, ens; bk..., trajectories = R, nosave...)
            end
            f(2)
            n1, n2 = max(N ÷ 5, 2), N
            t1, t2 = f(n1), f(n2)
            # every trajectory must have run to its end
            let e = EnsembleProblem(remake(PROB; tspan = (0, n2)))
                x = solve(e, alg, ens; bk..., trajectories = 2, nosave...)
                println(
                    "  check: t=", [u.t[end] for u in x.u], " accepted/MCS=",
                    [round(u.stats.accepted / n2) for u in x.u]
                )
            end
            @printf(
                "%s\t%s\tR=%d\tthreads=%d\tms_per_run_mcs=%.5f\tw=%.2f,%.2f\tload=%s\n", CASE, MODE, R,
                Threads.nthreads(), 1.0e3 * (t2 - t1) / ((n2 - n1) * R), t1, t2, load()
            )
        end
        flush(stdout)
    end
    return
end
for case in CASES
    prob = problem(case)
    foreach(m -> main(case, m, prob), MODES)
end
