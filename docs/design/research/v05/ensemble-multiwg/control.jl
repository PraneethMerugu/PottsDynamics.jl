# Volume-coupled runs: solo-vs-solo and batch-vs-solo agreement, and the statistics.
ENV["POTTS_GPU"] = "rocm"
include(joinpath(pwd(), "test/shared/devices.jl"))
include(joinpath(pwd(), "lib/CorePotts/test/shared/gg_model.jl"))
const CP = CorePotts
const backend = PottsDevices.device_backend()
pf(λ) = (; J = SMatrix{3, 3, Float32}(gg_params().J), λ, V0 = 36.0f0, T = 10.0f0)
nosave = (; backend, save_start = false, save_everystep = false, save_end = false)
alg = CheckerboardCPM(; proposal = Moore(1))
function go(d, R, N)
    σ, k = blocks((d, d), 6)
    lat = Lattice((d, d))
    prob = PottsProblem(
        CPMFunction(gg_delta_H; temperature = gg_temperature),
        initial_state(σ, k), lat, (0, 10^6), pf(1.0f0); seed = 15
    )
    probs = [remake(prob; replica = prob.replica + UInt32(r)) for r in 1:R]
    solos() = [(s = init(q, alg; nosave...); foreach(_ -> step!(s), 1:N); s) for q in probs]
    a, b = solos(), solos()
    B = CP._batch_build(probs, alg; nosave...)
    B2 = CP._batch_build(probs, alg; nosave...)
    foreach(_ -> (CP._bstep!(B); CP._bstep!(B2)), 1:N)
    own(x) = Array(x.state.ownership)
    agree(x, y) = count(i -> own(x[i]) == own(y[i]), 1:R)
    stat(x) = begin
        acc = Float64[i.stats.committed for i in x] ./ N
        E = [total_H(CP.Adapt.adapt(Array, CP.current_state(i)), lat, prob.contact, prob.p) for i in x]
        (
            acc = round(mean(acc); digits = 2), sem_acc = round(std(acc) / sqrt(R); digits = 2),
            H = round(mean(E)), sem_H = round(std(E) / sqrt(R)),
        )
    end
    println("d=$d N=$N G=$(B.G) solo/solo=$(agree(a, b)) batch/solo=$(agree(B.integs, a)) batch/batch=$(agree(B.integs, B2.integs)) of $R")
    return println("   solo ", stat(a), "\n   solo ", stat(b), "\n   batch ", stat(B.integs), "\n   batch ", stat(B2.integs))
end
go(96, 16, 40); go(256, 32, 1); go(256, 32, 40); go(256, 32, 200)
