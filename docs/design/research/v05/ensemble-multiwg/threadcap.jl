# ms per trajectory and MCS of R solo integrators run by k tasks at once, on an idle GPU:
# the work of `EnsembleThreads()` with a limit of k, without `init` and saves. The windows
# of the ks alternate. On the device of POTTS_GPU, from the repository root (a probe, not a
# gate):
#   julia -t 8 --project=benchmark <this file> <case,..> <R> <k,..> [seconds per window]
# The run of CUDA_T4_RESULTS.md: gg1024,gg3d 16 1,2,4,8. The cases are those of matrix.jl.
const TC, TR = split(ARGS[1], ','), parse(Int, ARGS[2])
const TK = parse.(Int, split(ARGS[3], ','))
const TW = length(ARGS) > 3 ? parse(Float64, ARGS[4]) : 0.4
empty!(ARGS)
include(joinpath(@__DIR__, "matrix.jl"))
function caps(case)
    b = Light.device_backend()
    P = Light.reps(make(case), TR)
    igs = [init(q, CheckerboardCPM(); backend = b, kw0...) for q in P]
    nb = CP.nblocks(igs[1].cache.layout)
    # k tasks, each its trajectories in turn, m MCS per trajectory
    f(k, m) = par(v -> foreach(ig -> steps(ig, m), v), [igs[j:k:end] for j in 1:k])
    ms = map(TK) do k
        f(k, 3)
        clamp(round(Int, TW / ((@elapsed f(k, 4)) / 4)), 3, 4000)
    end
    ts = [Float64[] for _ in TK]
    for _ in 1:4, (i, k) in enumerate(TK)
        push!(ts[i], 1.0e3 * (@elapsed f(k, ms[i])) / (ms[i] * TR))
    end
    for (i, k) in enumerate(TK)
        @printf(
            "%s\tblocks=%d\tR=%d\ttasks=%d\tat once=2^%.0f\tms=%.4f\tmax=%.4f\t\
            MCS=%d\tlimit=%d\tjulia threads=%d\n",
            case, nb, TR, k, log2(k * nb), minimum(ts[i]), maximum(ts[i]), ms[i],
            CP._device_tasks(nb), Threads.nthreads()
        )
    end
    return flush(stdout)
end
for c in TC
    Base.invokelatest(caps, c); GC.gc()
end
