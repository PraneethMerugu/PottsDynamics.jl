# kin.jl <d> <R> <MCS,..> <solo|G:K,..>: volume-coupled Graner-Glazier from one start: mean
# and standard error over R replicas of the accepted copies per MCS and of the energy. Each
# form has its own seeds.
get!(ENV, "POTTS_GPU", "rocm")
include(joinpath(pwd(), "test/shared/devices.jl"))
include(joinpath(pwd(), "lib/CorePotts/test/shared/gg_model.jl"))
const CP = CorePotts
const backend = PottsDevices.device_backend()
d, R = parse(Int, ARGS[1]), parse(Int, ARGS[2]); Ns = parse.(Int, split(ARGS[3], ','))
par = (; J = SMatrix{3, 3, Float32}(gg_params().J), λ = 1.0f0, V0 = 36.0f0, T = 10.0f0)
nosave = (; backend, save_start = false, save_everystep = false, save_end = false)
alg = CheckerboardCPM(; proposal = Moore(1))
σ, k = blocks((d, d), 6); lat = Lattice((d, d))
prob = PottsProblem(CPMFunction(gg_delta_H; temperature = gg_temperature), initial_state(σ, k), lat, (0, 10^6), par; seed = 15)
r2(x) = round(x; digits = 2)
for (j, form) in enumerate(split(ARGS[4], ','))
    probs = [remake(prob; replica = UInt32(1000j + r)) for r in 1:R]
    if form == "solo"
        igs = [init(q, alg; nosave...) for q in probs]
        go = n -> foreach(s -> foreach(_ -> step!(s), 1:n), igs)
    else
        G, K = parse.(Int, split(form, ':'))
        B = CP._batch_build(probs, alg; nosave..., group = G, fuse = K, cap = R)
        igs = B.integs
        go = n -> while n > 0
            m = min(K, n); CP._bstep!(B, m); n -= m
        end
    end
    t = 0
    for N in Ns
        c0 = [i.stats.committed for i in igs]; c0 = max.(c0, 0)
        go(N - t)
        acc = ([i.stats.committed for i in igs] .- c0) ./ (N - t)
        E = [total_H(CP.Adapt.adapt(Array, CP.current_state(i)), lat, prob.contact, prob.p) for i in igs]
        println("KIN $form R=$(length(igs)) MCS $t-$N accepted/MCS $(r2(mean(acc))) ± $(r2(std(acc) / sqrt(R)))  energy at $N $(r2(mean(E))) ± $(r2(std(E) / sqrt(R)))")
        t = N
    end
end
