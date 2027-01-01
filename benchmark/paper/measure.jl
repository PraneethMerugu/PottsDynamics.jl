# Timing of Potts runs, for every paper benchmark. Included after `using PottsDynamics,
# PottsModels` and `PaperBench.load_device!`.
#
# A device's `step!` only enqueues its kernels. So each timed block ends with
# `KernelAbstractions.synchronize(backend)`, and starts with an idle device. A block is
# several MCS and one wait: the throughput of a run, not the latency of one MCS
# (`../README.md`, "Device timings run to GPU completion", times the latter).
using PottsDynamics.CorePotts: CorePotts, CheckerboardCPM, SequentialCPM, EnsembleBatched,
    EnsembleProblem, EnsembleSerial, EnsembleThreads, init, remake, solve, step!
using .PaperBench: PaperBench, guarded, isgpu, panel_on, row!, run_panel, wanted
const CP = CorePotts
const KA = CP.KernelAbstractions

device_sync(run) = (KA.synchronize(run.backend); nothing)
float_type(run) = isgpu(run) ? Float32 : Float64
# keywords of a run that saves nothing
const NOSAVE = (; save_start = false, save_end = false, save_everystep = false)
backend_kw(run) = isgpu(run) ? (; backend = run.backend) : (;)
alg_name(alg) = string(nameof(typeof(alg)))
# the columns that say where a run on `backend` ran
place(run, backend) =
    isgpu(run) && backend isa KA.CPU ? PaperBench.host_columns() : (;)
# SequentialCPM runs on the CPU, also beside a GPU: its rows say so
on_host(run, alg) = alg isa SequentialCPM || !isgpu(run)
where_columns(run, alg) =
    (; algorithm = alg_name(alg), place(run, on_host(run, alg) ? KA.CPU() : run.backend)...)

"""
    steps!(integ, n, backend)

`n` MCS, to completion on `backend`: the timed expression of every single run.
"""
function steps!(integ, n::Int, backend)
    for _ in 1:n
        step!(integ)
    end
    KA.synchronize(backend)
    return nothing
end

"""
    time_blocks(go!, run; mcs = nothing, warmup = 2, max_mcs = 2000) -> (; blocks, mcs)

Times of `run.blocks` calls `go!(mcs)` in seconds. `go!(n)` runs `n` MCS to completion. The
warm-up is `warmup` MCS to compile, then a few more to choose `mcs`, so that a block takes
about `run.block_seconds`. A smoke run takes 2 MCS per block.
"""
function time_blocks(
        go!::F, run; mcs::Union{Nothing, Int} = nothing, warmup::Int = 2,
        max_mcs::Int = 2000
    ) where {F}
    go!(warmup)
    if mcs === nothing
        if run.smoke
            mcs = 2
        else
            go!(warmup)
            t1 = @elapsed go!(1)
            k = clamp(ceil(Int, 0.05 / max(t1, 1.0e-6)), 1, 50)
            t = (@elapsed go!(k)) / k
            mcs = clamp(ceil(Int, run.block_seconds / max(t, 1.0e-9)), 1, max_mcs)
        end
    end
    GC.gc()
    blocks = Float64[]
    for _ in 1:(run.blocks)
        t0 = time_ns()
        go!(mcs)
        push!(blocks, (time_ns() - t0) * 1.0e-9)
    end
    return (; blocks, mcs)
end

# ---------------------------------------------------------------------------------------
# Memory

"""
    array_bytes(x) -> Int

The bytes of the distinct arrays that `x` (an integrator) holds in its state, its sweep
cache, its phases and its context: what one run keeps on its device. Host-only bookkeeping
arrays are a small part of it.
"""
array_bytes(x) = (seen = Base.IdSet{Any}(); _array_bytes(x, seen, 0))
function _array_bytes(x, seen, depth)
    if x isa AbstractArray
        isbits(x) && return 0
        x in seen && return 0
        push!(seen, x)
        p = parent(x)
        p === x || return _array_bytes(p, seen, depth)
        isbitstype(eltype(x)) && return sizeof(eltype(x)) * length(x)
        return x isa Array && depth < 12 ? sum(
                i -> isassigned(x, i) ? _array_bytes(x[i], seen, depth + 1) : 0,
                eachindex(x); init = 0
            ) : 0
    end
    skipped = Union{Module, Type, Function, Symbol, String, Task}
    (isbits(x) || x isa skipped || depth > 12) && return 0
    own = x isa Union{NamedTuple, Tuple, Base.RefValue, Dict} ||
        nameof(parentmodule(typeof(x))) in OWN_MODULES ||
        nameof(Base.moduleroot(parentmodule(typeof(x)))) in OWN_MODULES
    own || return 0
    if ismutable(x)
        x in seen && return 0
        push!(seen, x)
    end
    n = 0
    for i in 1:nfields(x)
        isdefined(x, i) && (n += _array_bytes(getfield(x, i), seen, depth + 1))
    end
    return n
end
const OWN_MODULES = (:CorePotts, :LatticeFields, :LatticePDE, :PottsDynamics, :Problems)

"""The bytes that a run may still use on its device (on the CPU: in main memory)."""
function free_memory(run)
    lim = PaperBench._number(Float64, run.opts, "max-mem-gb", Inf) * 1.0e9
    free = if run.backend_name in ("rocm", "cuda")
        something(CP._device_free_memory(run.backend), Sys.free_memory())
    elseif run.backend_name == "metal"
        d = run.package.device()
        Int(d.recommendedMaxWorkingSetSize) - Int(d.currentAllocatedSize)
    else
        Sys.free_memory()
    end
    return min(Float64(free), lim)
end

# release the arrays of the last case before the next one is measured
function release!(run)
    GC.gc()
    run.backend_name in ("rocm", "cuda") && run.package.reclaim()
    return nothing
end

"""An error that says that the device or the host has no memory left."""
is_oom(err) = err isa OutOfMemoryError ||
    occursin(r"out ?of ?(gpu |device )?memory"i, first(sprint(showerror, err), 2000))

# ---------------------------------------------------------------------------------------
# The neighborhood of a copy attempt

"""
    stencil_bytes(integ) -> Int

The bytes of the ownership entries that one attempt can read: the target and every offset of
the run's resolved neighborhoods, each once (`PaperBench.roofline_pct` says what the number
is for).
"""
function stencil_bytes(integ)
    offsets = Set{Any}()
    for r in values(integ.ctx)
        r isa CP.Relation && union!(offsets, r.offsets)
    end
    n = count(o -> any(!iszero, o), offsets)
    return sizeof(eltype(integ.state.ownership)) * (1 + n)
end

attempts_per_mcs(integ) = integ.nmobile * integ.f.attempts

"""
    run_failed(integ) -> Union{Nothing, String}

The failure of a hand-stepped run (its status words are read here), or `nothing`.
"""
function run_failed(integ)
    CP.current_state(integ)
    c = Symbol(integ.retcode)
    return c in (:Default, :Success, :Terminated) ? nothing : "the run ended with $c"
end

# the columns that a problem and its integrator give
function run_columns(integ)
    u = integ.state
    return (;
        dims = size(u.ownership), sites = length(u.ownership),
        cells = count(>(0), Array(u.cell.volume)),
        vram_bytes_per_site = array_bytes(integ) / length(u.ownership),
        roofline_bytes_per_attempt = stencil_bytes(integ),
    )
end

"""
    bench_solo!(run, prob, alg; backend = run.backend, setup! = identity, mcs = nothing,
                columns...) -> Union{Nothing, NamedTuple}

Time one run of `prob` with `alg` and write its row. `setup!(integ)` can change the new
integrator before the warm-up. The run is checked afterwards: a run that failed gives a row
with the status `failed`. Returns the integrator and its time per MCS, or `nothing`. The row
has `trajectories = 1`, whatever `columns` say.
"""
function bench_solo!(
        run, prob, alg; backend = run.backend, setup!::F = identity, mcs = nothing,
        max_mcs::Int = 2000, columns...
    ) where {F}
    base = (;
        algorithm = alg_name(alg), float_type = CP_float(prob), seed = Int(prob.seed),
        place(run, backend)...,
    )
    kw = backend isa KA.CPU ? (;) : (; backend)
    integ = init(prob, alg; NOSAVE..., kw...)
    setup!(integ)
    cols = merge(base, run_columns(integ), values(columns), (; trajectories = 1))
    t = time_blocks(n -> steps!(integ, n, backend), run; mcs, max_mcs)
    bad = run_failed(integ)
    if bad !== nothing
        row!(run; status = "failed", note = bad, cols...)
        return nothing
    end
    row!(run; t.blocks, t.mcs, attempts = attempts_per_mcs(integ), cols...)
    return (; integ, ms = 1.0e3 * PaperBench.median(t.blocks) / t.mcs, cols)
end
# the number type of a problem's parameters and energies
CP_float(prob) = string(prob.f isa CP.CPMFunction ? _float_of(prob.p) : Float64)
function _float_of(p)
    for x in _leaves(p)
        T = x isa AbstractArray ? eltype(x) : typeof(x)
        T <: AbstractFloat && return T
    end
    return Float64
end
_leaves(p::NamedTuple) = Iterators.flatten(map(_leaves, values(p)))
_leaves(p::Tuple) = Iterators.flatten(map(_leaves, p))
_leaves(p::Union{Number, AbstractArray}) = (p,)
function _leaves(p)
    n = nfields(p)
    return n == 0 ? () : Iterators.flatten(_leaves(getfield(p, i)) for i in 1:n)
end

# ---------------------------------------------------------------------------------------
# Ensembles

"""
    bench_ensemble!(run, prob, alg, ens, R; mcs, prob_func, solve_kw, columns...)

Time ensembles of `R` trajectories of `prob` through the public `solve`. A block is one
`solve` of `mcs` MCS. The time of a `solve` of 1 MCS (the median of `run.blocks`, a row of
its own with the metric `ensemble_setup_s`) is subtracted, so `ms_per_mcs` is the warm time
of one MCS of all `R` trajectories, over `mcs - 1` MCS. A `mcs` of `nothing` takes about
`run.block_seconds` per block ([`ensemble_mcs`](@ref)). A last row,
`ensemble_setup_share`, is the share of the setup in the whole time of a block: the error of
the subtraction grows with it.
"""
function bench_ensemble!(
        run, prob, alg, ens, R::Int; backend = run.backend, mcs = nothing,
        prob_func = nothing, solve_kw = (;), note = "", columns...
    )
    kw = backend isa KA.CPU ? (;) : (; backend)
    codes = Symbol[]
    extra = prob_func === nothing ? (;) : (; prob_func)
    function once(n)
        ep = EnsembleProblem(
            remake(prob; tspan = (0, n));
            output_func = (s, _) -> (Symbol(s.retcode), false),
            extra...
        )
        t = @elapsed sol = solve(
            ep, alg, ens; trajectories = R, NOSAVE..., kw..., solve_kw...
        )
        append!(codes, sol.u)
        return t
    end
    once(2)                                         # compile
    setup = [once(1) for _ in 1:(run.blocks)]
    t1 = PaperBench.median(setup)
    if mcs === nothing
        if run.smoke
            # a device's few MCS are shorter than the noise of its setup of about 1 ms
            mcs = backend isa KA.CPU ? 3 : 101
        else
            mcs = ensemble_mcs(once, setup, run.block_seconds)
        end
    end
    GC.gc()
    blocks = [once(mcs) - t1 for _ in 1:(run.blocks)]
    integ = init(prob, alg; NOSAVE..., kw...)
    cols = (;
        algorithm = alg_name(alg), ensemble = alg_name(ens), trajectories = R,
        float_type = CP_float(prob), seed = Int(prob.seed), run_columns(integ)...,
        place(run, backend)..., columns...,
    )
    bad = filter(c -> c !== :Success, codes)
    if !isempty(bad)
        why = "$(length(bad)) of $(length(codes)) trajectories ended with $(first(bad))"
        row!(run; status = "failed", note = why, cols...)
        return nothing
    end
    if minimum(blocks) <= 0
        why = "the blocks of $mcs MCS are not longer than the setup: use more MCS"
        row!(run; status = run.smoke ? "unsupported" : "failed", note = why, cols...)
        return nothing
    end
    row!(
        run; blocks, mcs = mcs - 1, attempts = attempts_per_mcs(integ),
        note = join(filter(!isempty, ["setup subtracted", note]), "; "), cols...
    )
    s = PaperBench.block_stats(setup)
    row!(
        run; metric = "ensemble_setup_s", value = s.median, value_lo = s.q25,
        value_hi = s.q75, unit = "s", n_blocks = s.n, cols...
    )
    row!(
        run; metric = "ensemble_setup_share", unit = "1", cols...,
        value = t1 / (t1 + PaperBench.median(blocks))
    )
    return (; ms = 1.0e3 * PaperBench.median(blocks) / (mcs - 1), cols)
end

const MAX_ENSEMBLE_MCS = 20_000

"""
    ensemble_mcs(once, setup, block_seconds) -> Int

The MCS of an ensemble's block, so that it takes about `block_seconds` beyond the setup.
`once(n)` is the time of a `solve` of `n` MCS, and `setup` are times of `once(1)`. One short
`solve` cannot give the time per MCS: when the noise of the setup hides its few MCS, their
time reads as 0 and the block becomes hours long. So the trial grows fourfold until its time
beyond the setup is over 5 times the spread of `setup`, a fifth of the setup and 10 ms.
"""
function ensemble_mcs(once::F, setup, block_seconds) where {F}
    t1 = PaperBench.median(setup)
    clear = max(5 * (maximum(setup) - minimum(setup)), t1 / 5, 0.01)
    k = 5
    net = once(k) - t1
    while net < clear && k < MAX_ENSEMBLE_MCS
        k = min(4k, MAX_ENSEMBLE_MCS)
        net = once(k) - t1
    end
    net > 0 || return k
    target = max(block_seconds, clear)
    return clamp(ceil(Int, target * (k - 1) / net) + 1, 5, MAX_ENSEMBLE_MCS)
end

# ---------------------------------------------------------------------------------------
# Cases that may not fit

const MEMORY_MARGIN = 1.25          # beyond the arrays: the allocator, the code, staging
const HOST_BYTES_PER_SITE = 16      # the start and its copies in the problem, on the host

"""
    fits(run, sites, bytes_per_site) -> Union{Nothing, String}

`nothing` when a run of `sites` sites fits in memory, else the reason. A device that shares
the host's memory (`rocm` on an APU, `metal`) must hold both parts at once; this is assumed
for every device but CUDA's.
"""
function fits(run, sites, bytes_per_site)
    dev = MEMORY_MARGIN * bytes_per_site * sites
    host = Float64(HOST_BYTES_PER_SITE) * sites
    hostfree = Float64(min(Sys.free_memory(), Sys.total_memory()))
    gb(x) = string(round(x / 1.0e9; digits = 1))
    dev > free_memory(run) && return "needs about $(gb(dev)) GB on the device, \
        $(gb(free_memory(run))) GB are free"
    need = run.backend_name == "cuda" ? host : host + dev
    need > hostfree && return "needs about $(gb(need)) GB of host memory, \
        $(gb(hostfree)) GB are free"
    return nothing
end

"""
    bench_sized!(build, run, alg; sites, bytes_per_site, columns...)

`bench_solo!` of the problem `build()`, unless it does not fit: then a row with the status
`oom_skip`. An allocation that fails in spite of the estimate gives such a row too.
"""
function bench_sized!(
        build::F, run, alg; sites, bytes_per_site, columns...
    ) where {F}
    release!(run)
    why = fits(run, sites, bytes_per_site)
    skip(note) = row!(
        run; status = "oom_skip", note, sites, algorithm = alg_name(alg), trajectories = 1,
        columns...
    )
    why === nothing || (skip(why); return nothing)
    try
        return bench_solo!(run, build(), alg; columns...)
    catch err
        is_oom(err) || rethrow()
        why = PaperBench.clean(first(sprint(showerror, err), 200))
        skip("an allocation failed: $why")
        return nothing
    end
end

# The sweep algorithms of a run: a GPU has the checkerboard only
sweeps(run) = isgpu(run) ? (CheckerboardCPM(),) : (SequentialCPM(), CheckerboardCPM())
