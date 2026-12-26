# Batched field phases (TRACK2_FIELDS_HOOKS.md): a check against solo runs and timings, on
# ROCm, from the repository root (not a gate):
#   julia -t 16 --project=benchmark <this file> check <cases>
#   julia -t 16 --project=benchmark <this file> time <cases> <R,R,...>
# cases: merks_100, merks2006_100, merks2008_202 (benchmark/gate.jl).
# `check`: R = 8 replicas with other Dc, secretion and decay, 20 MCS, then one field step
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

function check(case; R = 8, N = 20)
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
    # the whole run against solo runs, by their accepted copies
    refs = [init(q, CheckerboardCPM(); backend = BE, kw0...) for q in probs]
    for s in refs, _ in 1:N
        step!(s)
    end
    acc(igs) = (foreach(CP._finish!, igs); sum(ig.stats.committed for ig in igs) / (R * N))
    whole = count(
        r -> bits(refs[r].state.ownership) == bits(B.integs[r].state.ownership), 1:R
    )
    @printf(
        "%s\twhole=%s\tfield steps equal=%d/%d\truns equal=%d/%d\tcopies per MCS: batch %.1f solo %.1f\tretcodes=%s\n",
        case, ok, count(same), R, whole, R, acc(B.integs), acc(refs),
        unique(ig.retcode for ig in B.integs)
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
