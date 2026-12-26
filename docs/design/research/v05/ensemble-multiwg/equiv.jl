# Batched against solo runs of volume-coupled field models on ROCm, from the repository
# root:
#   julia -t 16 --project=benchmark <this file> <merks2006_100 | merks2008_202>
# 1. region = 3 keeps the copies of a phase apart, so the runs do not depend on the order of
#    the work items: the batch must equal its solo runs bit for bit, with other field
#    parameters in each replica.
# 2. The default region: three independent arms (solo, solo with other seeds, batch).
#    Equivalence by two one-sided tests: the 90 % interval of the difference of the means
#    lies inside the margin. The margins were set before the first run. A first run of 128
#    trajectories per arm was too small for the field mean, so R was raised.
const CASE = ARGS[1]
push!(empty!(ARGS), "rocm")
include(joinpath(pwd(), "benchmark", "gate.jl"))
load_device!()
import CorePotts as CP
using Printf, Statistics
const KA = CP.KernelAbstractions
const BE = device_backend()
const KW = (; save_start = false, save_everystep = false, save_end = false)
const R, N = CASE == "merks2006_100" ? 640 : 1664, 1000
const MARGIN = (; accepted = 0.01, area = 0.01, field = 0.01, energy = 0.01, lacunarity = 0.02)
reps(base, rs) = [remake(base; replica = UInt32(1000 + r)) for r in rs]
function solos(P, alg, n)
    igs = [init(q, alg; backend = BE, KW...) for q in P]
    T = Threads.nthreads()
    @sync for k in 1:T
        Threads.@spawn begin
            for ig in igs[k:T:end]
                foreach(_ -> step!(ig), 1:n)
            end
            KA.synchronize(BE)
        end
    end
    return igs
end
function batch(P, alg, n)
    out = Any[]
    while !isempty(P)
        B = CP._batch_build(P, alg; backend = BE, KW...)
        foreach(_ -> CP._bstep!(B), 1:n)
        KA.synchronize(BE)
        append!(out, B.integs)
        P = P[(length(B.integs) + 1):end]
    end
    return out
end
# the contact neighborhood: Moore(1), or NeighborOrder(4) (20 offsets)
const REACH2 = CASE == "merks2006_100" ? 2 : 5
const OFFSETS = [(i, j) for i in -2:2, j in -2:2 if 0 < i^2 + j^2 <= REACH2]
const ENDOTHELIAL = 1        # the kinds are numbered from 0, the medium
# the energy of the volume and contact terms, from the state (not Merks2006's length term)
function energy(u, p)
    σ, k, d = u.ownership, u.cell.kind, size(u.ownership)
    kd(c) = c == 0 ? 1 : Int(k[c]) + 1
    E = sum(c -> k[c] == ENDOTHELIAL ? Float64(p.λ) * (u.cell.volume[c] - Float64(p.A))^2 : 0.0, eachindex(k))
    for I in CartesianIndices(σ), o in OFFSETS
        x = Tuple(I) .+ o
        all(1 .<= x .<= d) || continue
        a, b = σ[I], σ[x...]
        a == b || (E += p.J[kd(a), kd(b)] / 2)
    end
    return E
end
# gliding-box lacunarity of the endothelial sites, box of 10 × 10
function lacunarity(m; b = 10)
    S = cumsum(cumsum([zeros(Int, 1, size(m, 2) + 1); zeros(Int, size(m, 1)) m]; dims = 1); dims = 2)
    M = [
        S[i + b, j + b] - S[i, j + b] - S[i + b, j] + S[i, j]
            for i in 1:(size(m, 1) - b + 1), j in 1:(size(m, 2) - b + 1)
    ]
    return mean(abs2, M) / mean(M)^2
end
function measure(ig)
    u, p = CP.Adapt.adapt(Array, CP.current_state(ig)), CP.Adapt.adapt(Array, ig.p)
    # exact: the volumes against a recount, and a cell region that is not the frozen border
    m = map(c -> c != 0 && u.cell.kind[c] == ENDOTHELIAL, u.ownership)
    count(m) == sum(u.cell.volume[u.cell.kind .== ENDOTHELIAL]) || error("wrong kind")
    m[1] && error("the border is not a cell")
    return (;
        accepted = ig.stats.committed / N, area = Float64(count(m)),
        field = mean(Float64, u.site.c), energy = energy(u, p), lacunarity = lacunarity(m),
    )
end
bits(a) = reinterpret(UInt8, vec(Array(a)))
for case in (CASE,)
    base = Dict(cases(Float32))[case]()
    P = map(enumerate(reps(base, 1:16))) do (r, q)
        remake(q; p = [:Dc => 0.4 + 0.02r, :α => 5.4e-3 * (1 + r / 16), :ε => 5.4e-3 * (2 - r / 16)])
    end
    a3 = CheckerboardCPM(; region = 3)
    s, b = solos(P, a3, 60), batch(P, a3, 60)
    same(f) = count(((x, y),) -> bits(f(x.state)) == bits(f(y.state)), zip(s, b))
    println(
        "EQ $case region=3, 60 MCS: cells equal $(same(x -> x.ownership))/16, field equal ",
        "$(same(x -> x.site.c))/16, runs that changed ", count(x -> Array(x.state.ownership) != base.u0.ownership, s)
    )
    flush(stdout)
    alg = CheckerboardCPM()
    arms = (
        solo = measure.(solos(reps(base, 1:R), alg, N)),
        null = measure.(solos(reps(base, R .+ (1:R)), alg, N)),
        batch = measure.(batch(reps(base, 2R .+ (1:R)), alg, N)),
    )
    for k in keys(MARGIN)
        v = map(a -> getfield.(a, k), arms)
        se(x) = std(x) / sqrt(R)
        ref = mean(v.solo)
        diff(x) = (mean(x) - ref) / ref, hypot(se(x), se(v.solo)) / abs(ref)
        (dn, sn), (db, sb) = diff(v.null), diff(v.batch)
        lo, hi = db - 1.647 * sb, db + 1.647 * sb        # t, more than 1000 degrees of freedom
        @printf(
            "EQ %s %s: solo %.5g ± %.2g, solo 2 %.5g ± %.2g, batch %.5g ± %.2g; solo 2 - solo %+.2f %% ± %.2f; batch - solo %+.2f %% ± %.2f, 90%% interval [%+.2f, %+.2f] %%, margin %.0f %%: %s\n",
            case, k, ref, se(v.solo), mean(v.null), se(v.null), mean(v.batch), se(v.batch),
            100dn, 100sn, 100db, 100sb, 100lo, 100hi, 100MARGIN[k],
            max(abs(lo), abs(hi)) < MARGIN[k] ? "equivalent" : "NOT SHOWN"
        )
    end
    flush(stdout)
end
