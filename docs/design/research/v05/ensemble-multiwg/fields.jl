# Batched field phases (TRACK2_FIELDS_HOOKS.md): a check against solo runs and timings, on
# ROCm, from the repository root (not a gate):
#   julia -t 16 --project=benchmark <this file> check <cases>
#   julia -t 16 --project=benchmark <this file> time <cases> <R,R,...>
# cases: merks_100, merks2006_100, merks2008_202 (benchmark/gate.jl).
# `check`: R = 32 replicas with other Dc, secretion and decay, 40 MCS, then one field step
#   of the batch and of solo runtimes from the same evolved states, compared bit for bit.
# `time`: ms per run, the minimum of 3 windows: `batch` (field phases in batched launches),
#   `loop` (the same batch, field phases once per replica) and, for the field phase alone,
#   `field` and `field_loop`.
const MODE, CASES = ARGS[1], split(ARGS[2], ',')
const RS = length(ARGS) >= 3 ? parse.(Int, split(ARGS[3], ',')) : [16, 64]
push!(ARGS, "rocm")
include(joinpath(pwd(), "benchmark", "gate.jl"))
load_device!()
import CorePotts as CP
using Printf
const LFP = CP.LatticeFields.Problems
const KA = CP.KernelAbstractions
const kw0 = (; save_start = false, save_everystep = false, save_end = false)
const BE = device_backend()
gate_case(name) = Dict(cases(Float32))[name]()
# the field parameters of the three models
names_of(case) = case == "merks_100" ? (:Dc, :σc, :δc) : (:Dc, :α, :ε)
function replicas(case, R; vary = true)
    prob = gate_case(case)
    return map(1:R) do r
        q = remake(prob; replica = prob.replica + UInt32(r))
        vary || return q
        s = (r - 1) / R
        a, b, c = names_of(case)
        return remake(q; p = [a => 0.75 * (0.6 + 0.4s), b => 5.4e-3 * (1 + s), c => 5.4e-3 * (2 - s)])
    end
end
is_field(ph) = ph isa CP.BatchedFieldCache
# the batch's order with each field phase once per replica
unbatch(ph) = is_field(ph) ? CP._ReplicaFieldPhase(ph.phase) : ph
unbatch(e::Tuple) = map(unbatch, e)
unbatch(e::CP.Repeat) = CP.Repeat(e.n, map(unbatch, e.entries))
function loop_batch(B)
    fs = map(fieldnames(typeof(B))) do n
        n === :order ? map(unbatch, B.order) : getfield(B, n)
    end
    return CP._EnsembleBatch(fs...)
end
find_field(B) = only(ph for e in B.order if e isa Tuple for ph in e if is_field(ph))
bits(a) = reinterpret(UInt8, vec(Array(a)))

function check(case; R = 32, N = 40)
    probs = replicas(case, R)
    B = CP._batch_build(probs, CheckerboardCPM(); backend = BE, kw0...)
    foreach(_ -> CP._bstep!(B), 1:N)
    c = find_field(B)
    ph = c.phase
    ok = CP._batch_whole(B)
    # solo runs, the states of the batch copied into them, then one field step of each
    solos = [init(q, CheckerboardCPM(); backend = BE, kw0...) for q in probs]
    for (s, b) in zip(solos, B.integs)
        copyto!(s.state.ownership, b.state.ownership)
        for k in keys(b.state.site)
            copyto!(getfield(s.state.site, k), getfield(b.state.site, k))
        end
    end
    moved = map(ig -> bits(ig.state.site.c), B.integs)
    CP.batched_field_step!(c, N)
    KA.synchronize(BE)
    same = map(zip(solos, B.integs, moved)) do (s, b, m)
        ph(s.state, s.p, s.ctx, s.key, N, BE)
        KA.synchronize(BE)
        x = bits(b.state.site.c)
        x == bits(s.state.site.c) && x != m
    end
    # The whole run against solo runs. A model with a volume term is not repeatable on a
    # device (D-370), so the control is a second set of the same solo runs.
    function solo_runs()
        igs = [init(q, CheckerboardCPM(); backend = BE, kw0...) for q in probs]
        foreach(s -> foreach(_ -> step!(s), 1:N), igs)
        foreach(CP._finish!, igs)
        return igs
    end
    foreach(CP._finish!, B.integs)
    sets = (B.integs, solo_runs(), solo_runs())
    equal(xs, ys) = count(
        r -> bits(xs[r].state.ownership) == bits(ys[r].state.ownership), 1:R
    )
    # accepted copies per MCS, the difference of the pairs: mean and standard error
    acc(igs) = [ig.stats.committed / N for ig in igs]
    m(v) = sum(v) / length(v)
    function paired(xs, ys)
        d = acc(xs) .- acc(ys)
        return @sprintf("%.2f ± %.2f", m(d), sqrt(sum(abs2, d .- m(d)) / (R * (R - 1))))
    end
    @printf(
        "%s\tR=%d N=%d whole=%s\tfield steps equal %d/%d\truns equal: batch-solo %d, solo-solo %d\tcopies per MCS: %.1f %.1f %.1f; batch-solo %s, solo-solo %s\n",
        case, R, N, ok, count(same), R, equal(sets[1], sets[2]), equal(sets[2], sets[3]),
        m.(acc.(sets))..., paired(sets[1], sets[2]), paired(sets[3], sets[2])
    )
    return nothing
end

function window(f, n)
    foreach(_ -> f(), 1:5)
    KA.synchronize(BE)
    return map(1:3) do _
        t = @elapsed (foreach(_ -> f(), 1:n); KA.synchronize(BE))
        1.0e3 * t / n
    end
end
load() = first(split(read("/proc/loadavg", String)))
function field_loop(B, ph, mcs)
    for ig in B.integs
        ph(ig.state, ig.p, ig.ctx, ig.key, mcs, BE)
    end
    return nothing
end
function timing(case)
    solo = init(gate_case(case), CheckerboardCPM(); backend = BE, kw0...)
    t = window(() -> step!(solo), 200)
    @printf("%s\tsolo\tR=1\tms_per_run_mcs=%.5f\tmax=%.5f\tload=%s\n", case, minimum(t), maximum(t), load())
    for R in RS, vary in (false, true)
        B = CP._batch_build(replicas(case, R; vary), CheckerboardCPM(); backend = BE, kw0...)
        r = length(B.integs)
        L = loop_batch(B)
        c = find_field(B)
        mcs = Ref(200)
        runs = (
            ("batch", () -> CP._bstep!(B), 60), ("loop", () -> CP._bstep!(L), max(400 ÷ r, 6)),
            ("field", () -> CP.batched_field_step!(c, mcs[] += 1), 60),
            ("field_loop", () -> field_loop(B, c.phase, mcs[] += 1), max(400 ÷ r, 6)),
        )
        for (name, f, n) in runs
            t = window(f, n) ./ r
            @printf(
                "%s\t%s\tR=%d\tvary=%s\tms_per_run_mcs=%.5f\tmax=%.5f\tload=%s\n",
                case, name, r, vary, minimum(t), maximum(t), load()
            )
        end
        f() = CP._bstep!(B)
        g() = @allocated f()
        g(); g()
        println(case, "\tallocated bytes of a warm batched MCS: ", g())
    end
    return nothing
end
foreach(MODE == "check" ? check : timing, CASES)
