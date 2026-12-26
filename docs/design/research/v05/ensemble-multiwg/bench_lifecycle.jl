# Cost of the batched lifecycle and conversion rounds on ROCm, from the repository root (a
# probe, not a gate):
#   julia -t 16 --project=benchmark <this file> <case> <R> rocm
# Cases: openvt (OpenVT growing monolayer, 100², τ = 200), akeeb (Akeeb invasion, 99 × 60),
# convert (`cv_problem` of the CorePotts tests, 128²). Rows, in ms per trajectory and MCS, each the
# median of 5 windows (all printed) that alternate between the modes:
#   batch     `_bstep!` of a batch of R trajectories
#   replica   the same batch with the lifecycle (or the pass) of each trajectory run alone
#   loop      R solo integrators stepped one after another from one task
#   threads   R solo integrators, one task each on the Julia threads
const CASE, R = ARGS[1], parse(Int, ARGS[2])
const WARM, N = 400, R >= 64 ? 200 : 500       # MCS of the warm-up and of a window
include(joinpath(pwd(), "benchmark", "gate.jl"))
load_device!("rocm")
import CorePotts as CP
using Random, Statistics
const KA = CP.KernelAbstractions
onlysetup(ex) = ex isa Expr && ex.head === :macrocall ?
    (occursin("testsetup", string(ex.args[1])) ? ex.args[end] : nothing) : ex
function problem(case)
    # τ = 200: the cells double their volume, and divide, while they are timed
    case == "openvt" && return PottsProblem(
        OpenVTGrowingMonolayer(; name = :o, lattice = (100, 100), τ = 200.0),
        openvt_monolayer_state(; lattice = (100, 100)), (0, 10^6);
        T = Float32, capacity = 512
    )
    case == "akeeb" && return Dict(cases(Float32))["akeeb_99x60"]()
    Base.include(
        onlysetup, Main, joinpath(pwd(), "lib/CorePotts/test/convert_pipeline_tests.jl")
    )
    return Base.invokelatest(
        () -> Main.CP_convert_pipeline.cv_problem(
            Xoshiro(63), CP.Lattice((128, 128)); n = 200, spare = 200, T = Float32,
            live = true
        )
    )
end
const kw = (; save_start = false, save_everystep = false, save_end = false)
reps(prob) = [remake(prob; replica = prob.replica + UInt32(r)) for r in 1:R]
unbatch(e::CP.BatchedLifecycle) = CP.LifecyclePhase()
unbatch(e::Tuple) = map(ph -> ph isa CP.BatchedConvert ? ph.pass : ph, e)
unbatch(e) = e
short(x) = round(x; digits = 5)
load() = first(split(read("/proc/loadavg", String)))
function main(prob)
    b = device_backend()
    alg = CheckerboardCPM()
    sync() = KA.synchronize(b)
    batch() = CP._batch_build(reps(prob), alg; backend = b, kw...)
    B, C = batch(), batch()
    CP._batch_whole(B) || error("the batch does not run whole")
    order = map(unbatch, C.order)
    loop, thr = ntuple(_ -> [init(q, alg; backend = b, kw...) for q in reps(prob)], 2)
    # `_bstep!` with the MCS order `order`
    function replica_step!()
        for ig in C.integs
            C.attempts[1] = ig.nmobile * ig.f.attempts
        end
        CP._brun_mcs!(C, order)
        foreach(ig -> CP._after_mcs!(ig, C.attempts[1]), C.integs)
        return nothing
    end
    function threads!(n)
        return @sync for ig in thr
            Threads.@spawn begin
                foreach(_ -> step!(ig), 1:n)
                sync()
            end
        end
    end
    modes = (
        batch = n -> (foreach(_ -> CP._bstep!(B), 1:n); sync()),
        replica = n -> (foreach(_ -> replica_step!(), 1:n); sync()),
        loop = n -> (foreach(ig -> foreach(_ -> step!(ig), 1:n), loop); sync()),
        threads = threads!,
    )
    # Every mode steps the same trajectories over the same MCS. The warm-up passes the first
    # divisions, so that no window compiles the kernels of a round with events.
    foreach(f -> f(WARM), modes)
    divisions(igs) = sum(ig -> (CP._fold_all!(ig); ig.stats.lifecycle.divisions), igs)
    before = divisions(B.integs)
    ts = map(_ -> Float64[], modes)
    ks = keys(modes)
    for w in 1:5, i in eachindex(ks)
        k = ks[mod1(i + w, length(ks))]
        push!(ts[k], 1.0e3 * @elapsed(modes[k](N)) / (N * R))
    end
    div = divisions(B.integs) - before
    for k in ks
        t = ts[k]
        row = (
            CASE, "R=$R", "n=$N", k, "ms=$(short(median(t)))",
            "windows=$(join(short.(t), ','))",
            "speedup_of_batch=$(round(median(t) / median(ts.batch); digits = 2))",
            "divisions=$before+$div", "load=$(load())",
        )
        println(join(row, '\t'))
    end
    return nothing
end
Base.invokelatest(main, problem(CASE))
