# forms.jl <case,..> <MCS per window> <R,..> <G:K,..> [solo]: ms per run and MCS of each
# launch form of the batched sweep, in one process, warm, minimum and maximum of 5 windows.
# G=0: one launch per phase; G=-1: what the batch chooses. Windows of the forms interleave.
const FORMS = [Tuple(parse.(Int, split(f, ':'))) for f in split(ARGS[4], ',')]
const FCASES, FN, FRS = split(ARGS[1], ','), parse(Int, ARGS[2]), parse.(Int, split(ARGS[3], ','))
const SOLO = length(ARGS) > 4 && ARGS[5] == "solo"
include(joinpath(@__DIR__, "pre.jl"))
sync() = CP.KernelAbstractions.synchronize(device_backend())
function run!(B, n)
    while n > 0
        k = min(CP._fuse_count(B), n)
        CP._bstep!(B, k)
        n -= k
    end
    return sync()
end
function run!(ig::CP.PottsIntegrator, n)
    foreach(_ -> step!(ig), 1:n)
    return sync()
end
function forms(case)
    prob = problem(case)
    for R in FRS
        xs = Any[]
        SOLO && R == first(FRS) && push!(xs, ("solo", 1, init(prob, CheckerboardCPM(); backend = device_backend(), kw0...)))
        for (G, K) in FORMS
            B = CP._batch_build(reps(prob, R), CheckerboardCPM(); backend = device_backend(), kw0..., group = G, fuse = K, cap = R)
            push!(xs, ("G=$(B.G) K=$(B.fuse)", length(B.integs), B))
        end
        ts = [Float64[] for _ in xs]
        ns = [x[1] == "solo" ? FN : max(cld(FN, 8), x[3].fuse) for x in xs]
        for (x, n) in zip(xs, ns)
            run!(x[3], n)
        end
        for _ in 1:5, (i, x) in enumerate(xs)
            push!(ts[i], @elapsed run!(x[3], ns[i]))
        end
        for (i, x) in enumerate(xs)
            d = 1.0e3 / (ns[i] * x[2])
            nb = CP.nblocks((x[3] isa CP.PottsIntegrator ? x[3] : x[3].integs[1]).cache.layout)
            @printf("%s\tR=%d\tblocks=%d\t%s\tms_per_run_mcs=%.5f\tmax=%.5f\tload=%s\n", case, x[2], nb, x[1], d * minimum(ts[i]), d * maximum(ts[i]), load())
        end
        flush(stdout)
        xs = nothing; GC.gc(); GC.gc()
    end
    return
end
foreach(forms, FCASES)
