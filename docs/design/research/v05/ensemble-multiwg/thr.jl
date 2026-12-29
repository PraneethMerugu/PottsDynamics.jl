# thr.jl <case,..> <MCS> <R,..> <G:K>: R solo runs in tasks on their own queues against the
# batch, same process, same MCS, windows interleaved; ms per run and MCS
const TC, TN, TR = split(ARGS[1], ','), parse(Int, ARGS[2]), parse.(Int, split(ARGS[3], ','))
const TG, TK = parse.(Int, split(ARGS[4], ':'))
include(joinpath(@__DIR__, "pre.jl"))
sync() = CP.KernelAbstractions.synchronize(device_backend())
for case in TC, R in TR
    b = device_backend()
    P = reps(problem(case), R)
    igs = [init(q, CheckerboardCPM(); backend = b, kw0...) for q in P]
    streams(n) = foreach(
        fetch, [
            Threads.@spawn(
                (
                    for ig in igs[k:Threads.nthreads():end]
                        foreach(_ -> step!(ig), 1:n)
                    end; sync()
                )
            ) for k in 1:Threads.nthreads()
        ]
    )
    B = CP._batch_build(P, CheckerboardCPM(); backend = b, kw0..., group = TG, fuse = TK, cap = R)
    function batch(n)
        while n > 0
            k = min(B.fuse, n); CP._bstep!(B, k); n -= k
        end
        return sync()
    end
    streams(5); batch(8)
    ts, tb = Float64[], Float64[]
    for _ in 1:4
        push!(ts, @elapsed streams(TN)); push!(tb, @elapsed batch(TN))
    end
    @printf(
        "%s\tR=%d\tthreads=%d\tstreams=%.5f\tbatch(%d of %d, G=%d K=%d)=%.5f\tratio=%.2f\tload=%s\n", case, R, Threads.nthreads(),
        1.0e3minimum(ts) / (TN * R), length(B.integs), R, B.G, B.fuse, 1.0e3minimum(tb) / (TN * R), minimum(ts) / minimum(tb), load()
    )
    flush(stdout)
end
