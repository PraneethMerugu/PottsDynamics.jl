# What every paper benchmark shares before a package is loaded: the command line, the
# machine and its pinning, the statistics of timed blocks, the CSV and metadata files and
# the peak memory bandwidths. Standard library only (with `GPUEnv.jl` and `../machine.jl`),
# and of it only what has no version of its own (see `quantile`).
#
# A module starts like this, in this order:
#
#     include("common.jl")
#     const RUN = PaperBench.start(ARGS; name = "01_single_run_scaling", pin = :single)
#     using PottsDynamics, PottsModels     # before the GPU package (D-409)
#     PaperBench.load_device!(RUN)
#     include("measure.jl")
#
# The results of a run are `<out>/<module>.csv` (one row per measurement),
# `<out>/<module>_blocks.csv` (every timed block behind these rows) and
# `<out>/metadata.toml` (one table per module).
module PaperBench

using Dates: Dates
using FileWatching.Pidfile: mkpidlock
using Printf: @sprintf
using TOML: TOML

include("GPUEnv.jl")
include(joinpath(@__DIR__, "..", "machine.jl"))

const REPO = GPUEnv.REPO

# ---------------------------------------------------------------------------------------
# The command line

const MIN_BLOCKS = 5
const FLAGS = (
    "smoke", "require-gpu", "no-wait", "help", "overwrite",
)
const VALUES = (
    "backend", "env-dir", "out", "blocks", "seed", "cases", "panels", "pin", "tag",
    "peak-bw-gbs", "max-mem-gb", "hw-queues", "block-seconds", "rebuild-cap", "seeds",
)
const USAGE = """
Options of every module:
  --backend <cpu|rocm|cuda|metal|auto>   the device (default auto)
  --require-gpu         an error without a working GPU (never a run on the CPU)
  --env-dir <dir>       where the package overlay lives, outside the checkout
                        (default POTTS_BENCH_ENV_DIR, else in the first depot)
  --out <dir>           the result directory (default results/<machine>_<gpu>_<sha>)
  --smoke               tiny sizes, 2 blocks: a check of the code, not a measurement
  --blocks <n>          timed blocks per row, at least $MIN_BLOCKS (default 7)
  --block-seconds <s>   the target length of a block (default 0.5)
  --seed <n>            the base seed (default 20261231)
  --seeds <n>           replicates of the kinetics panels (default 64)
  --cases <regex>       only the cases whose name matches
  --panels <a,b>        only these panels
  --pin <auto|single|work|none>   the CPUs of the process (default auto: the module's)
  --peak-bw-gbs <x>     the device's peak memory bandwidth, if the table does not know it
  --max-mem-gb <x>      an upper limit of the memory that a case may need
  --hw-queues <n>       GPU_MAX_HW_QUEUES of a ROCm run (default 8)
  --rebuild-cap <n>     the most fresh rebuilds that module 06 times (default 100)
  --tag <s>             a suffix of the result files, for a second pass of one module
  --overwrite           replace the results of a module that has finished (else an error)
  --no-wait             do not wait for CI jobs or other GPU clients
"""

struct UsageError <: Exception
    msg::String
end
Base.showerror(io::IO, e::UsageError) = print(io, e.msg, "\n\n", USAGE)

"""
    parse_args(args) -> Dict{String, String}

The options in `args`, as `--name value` or `--name=value`; a flag has the value `"true"`.
Throws a `UsageError` for an unknown option, a missing value or a free argument.
"""
function parse_args(args)
    opts = Dict{String, String}()
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || throw(UsageError("unexpected argument $(repr(a))"))
        k, v = occursin('=', a) ? split(a[3:end], '='; limit = 2) : (a[3:end], nothing)
        if k in FLAGS
            v === nothing || throw(UsageError("--$k takes no value"))
            v = "true"
        elseif k in VALUES
            if v === nothing
                i < length(args) || throw(UsageError("--$k needs a value"))
                v = args[i += 1]
            end
        else
            throw(UsageError("unknown option --$k"))
        end
        opts[String(k)] = String(v)
        i += 1
    end
    return opts
end

# the number of option `k`, or `default`
function _number(::Type{T}, opts, k, default) where {T}
    haskey(opts, k) || return default
    x = tryparse(T, opts[k])
    x === nothing && throw(UsageError("--$k: $(repr(opts[k])) is not a number"))
    return x
end

# ---------------------------------------------------------------------------------------
# Statistics of timed blocks

# Not from Statistics: that package has versions, and one that is loaded before the overlay
# is active makes Julia precompile every package of the overlay again that uses it.
"""
    quantile(x, p) -> Float64

The `p`-quantile of `x`, interpolated between the order statistics (the default of
`Statistics.quantile`, type 7).
"""
function quantile(x::AbstractVector{<:Real}, p::Real)
    v = sort(x)
    h = (length(v) - 1) * p + 1
    i = clamp(floor(Int, h), 1, length(v))
    j = min(i + 1, length(v))
    return float(v[i] + (h - i) * (v[j] - v[i]))
end
median(x) = quantile(x, 0.5)

"""
    block_stats(x) -> (; median, q25, q75, iqr, min, max, n)

The median, the quartiles ([`quantile`](@ref)) and the range of the blocks `x`.
"""
function block_stats(x::AbstractVector{<:Real})
    isempty(x) && throw(ArgumentError("block_stats: no timed blocks"))
    q25, q75 = quantile(x, 0.25), quantile(x, 0.75)
    return (;
        median = median(x), q25, q75, iqr = q75 - q25, min = minimum(x), max = maximum(x),
        n = length(x),
    )
end

# ---------------------------------------------------------------------------------------
# Peak memory bandwidth

# Peak memory bandwidth by the device's name, in GB/s (10⁹ bytes): the vendors' numbers. A
# name that stands for several memory configurations is left out, and gives NaN: pass
# `--peak-bw-gbs`.
const PEAK_BANDWIDTH = [
    r"8060S|gfx1151"i => 256.0,                  # LPDDR5X-8000, 256 bits
    r"Tesla T4|\bT4\b" => 320.0,
    r"\bL4\b" => 300.0,
    r"A100.*80 ?GB" => 2039.0,
    r"A100.*40 ?GB" => 1555.0,
    r"H100 PCIe"i => 2000.0,
    r"H100.*(SXM|HBM3)"i => 3350.0,
    r"Apple M1 Pro" => 200.0,
    r"Apple M1 Max" => 400.0,
    r"Apple M[12] Ultra" => 800.0,
    r"Apple M2 Pro" => 200.0,
    r"Apple M2 Max" => 400.0,
    r"Apple M3 Ultra" => 819.0,
]

"""
    peak_bandwidth(device; override = nothing) -> Float64

The peak memory bandwidth of `device` in GB/s: `override`, else the table's, else `NaN`.
"""
function peak_bandwidth(device::AbstractString; override = nothing)
    if override !== nothing
        override > 0 || throw(ArgumentError("the peak bandwidth must be positive"))
        return Float64(override)
    end
    for (r, bw) in PEAK_BANDWIDTH
        occursin(r, device) && return bw
    end
    return NaN
end

"""
    roofline_pct(gattempts_per_s, bytes_per_attempt, peak_gbs) -> Float64

The share of the peak memory bandwidth, in percent, that the attempts need when each reads
`bytes_per_attempt` bytes from memory. `NaN` for an unknown peak.

`bytes_per_attempt` counts the ownership entries of the target and of its neighborhoods
(`measure.jl`, `stencil_bytes`). It leaves out the cell arrays, the fields and the unused
part of each cache line, and assumes that no entry is still in a cache. So this is a model
of the demand of the sweep, not a measured bandwidth.
"""
roofline_pct(gatts, bytes_per_attempt, peak_gbs) =
    100 * gatts * bytes_per_attempt / peak_gbs

# ---------------------------------------------------------------------------------------
# The CSV files

# One schema for all modules. A row fills the columns that apply, and the others stay empty.
# `ms_per_mcs…` are over the blocks: the median, the quartiles and the range, in ms per MCS
# (of all trajectories together, for an ensemble). A quantity that is no time per MCS is
# `metric`, `value`, `value_lo`, `value_hi` and `unit`. `backend` and `device` are where the
# row's algorithm ran: a host run beside a GPU has the CPU's (`host_columns`). `basis` says
# where the start or the length of a run in the atlas is from (module 03).
const COLUMNS = (
    :row_id, :module, :figure, :panel, :case, :model, :variant, :backend, :device,
    :algorithm, :ensemble, :dims, :sites, :cells, :trajectories, :threads, :float_type,
    :seed, :mcs_per_block, :n_blocks, :ms_per_mcs, :ms_per_mcs_q25, :ms_per_mcs_q75,
    :ms_per_mcs_iqr, :ms_per_mcs_min, :ms_per_mcs_max, :gattempts_per_s,
    :ensemble_mcs_per_s, :vram_bytes_per_site, :roofline_bytes_per_attempt,
    :roofline_pct_peak_bw, :metric, :value, :value_lo, :value_hi, :unit, :status, :basis,
    :note,
)
const BLOCK_COLUMNS = (:row_id, :block, :seconds, :mcs)

# What a row's `status` can say. `ok`: measured. `projected`: computed from measured rows.
# `oom_skip`: the case needs more memory than there is, so it did not run. `unsupported`:
# the backend cannot run it. `not_available`: the model or the package is not there.
# `failed`: the run ended with a failure code, so its time means nothing. `error`: an
# exception.
const STATUSES =
    ("ok", "projected", "oom_skip", "unsupported", "not_available", "failed", "error")

_cell(::Nothing) = ""
_cell(::Missing) = ""
_cell(x::AbstractFloat) = isnan(x) ? "NaN" : string(Float64(x))
_cell(x::Tuple) = join(x, 'x')
_cell(x) = string(x)
function csv_field(x)
    s = replace(_cell(x), "\r\n" => " ", '\n' => ' ', '\r' => ' ')
    return occursin(r"[\",]", s) ? "\"" * replace(s, '"' => "\"\"") * "\"" : s
end

"""
    read_csv(path) -> Vector{Dict{Symbol, String}}

The rows of a CSV file with a header: quoted fields may hold commas and doubled quotes.
"""
function read_csv(path)
    lines = filter(!isempty, readlines(path))
    isempty(lines) && return Dict{Symbol, String}[]
    head = Symbol.(csv_split(first(lines)))
    return map(lines[2:end]) do l
        f = csv_split(l)
        length(f) == length(head) || error(
            "$(basename(path)): a row has $(length(f)) fields, the header $(length(head))"
        )
        Dict(zip(head, f))
    end
end
function csv_split(line)
    out, buf, quoted = String[], IOBuffer(), false
    i = firstindex(line)
    while i <= lastindex(line)
        c = line[i]
        j = nextind(line, i)
        if quoted && c == '"' && j <= lastindex(line) && line[j] == '"'
            write(buf, '"')
            j = nextind(line, j)
        elseif c == '"'
            quoted = !quoted
        elseif c == ',' && !quoted
            push!(out, String(take!(buf)))
        else
            write(buf, c)
        end
        i = j
    end
    return push!(out, String(take!(buf)))
end

# ---------------------------------------------------------------------------------------
# A run

"""
    Run

One module's run: its options, where it writes and the device it uses (`load_device!`).
"""
mutable struct Run
    const name::String
    const opts::Dict{String, String}
    const smoke::Bool
    const blocks::Int
    const block_seconds::Float64
    const seed::Int
    const seeds::Int
    const backend_name::String
    const hw_queues::Int
    const env::String
    const cpus::String
    const started::Dates.DateTime
    const git::@NamedTuple{sha::String, short::String, dirty::Bool}
    const notes::Vector{String}
    out::String
    backend::Any
    package::Union{Nothing, Module}
    device::String
    peak_gbs::Float64
    nrows::Int
    counts::Dict{String, Int}
end

isgpu(run::Run) = run.backend_name != "cpu"
# the name of the result files
stem(name, opts) = name * (haskey(opts, "tag") ? "_" * opts["tag"] : "")
stem(run::Run) = stem(run.name, run.opts)
out_dir(path) = abspath(expanduser(path))

"""
    refuse_finished(dir, stem, opts)

Throws a `UsageError` when `dir` holds the results of a finished run of the module `stem`,
unless `opts` has `--overwrite`: a run starts with empty files, and some results took hours.
"""
function refuse_finished(dir, stem, opts)
    haskey(opts, "overwrite") && return nothing
    f = joinpath(dir, "metadata.toml")
    isfile(f) || return nothing
    done = get(get(TOML.parsefile(f), "module", Dict()), stem, Dict())
    get(done, "finished", false) && throw(
        UsageError(
            "$stem has finished in this result directory: choose another --out, or pass \
            --overwrite to replace its results"
        )
    )
    return nothing
end

"""
    start(args; name, pin = :single) -> Run

Parse the options, choose the device, activate the overlay and pin the process. `pin` is the
module's own choice for `--pin auto`: `:single` (one reserved benchmark CPU, with its SMT
sibling beside a GPU, for runs of one Julia thread), `:work` or `:none` (all CPUs, for
ensembles).
"""
function start(args; name::AbstractString, pin::Symbol = :single)
    git = git_state()               # the commit before the packages load
    opts = parse_args(args)
    haskey(opts, "help") && (println(USAGE); exit(0))
    smoke = haskey(opts, "smoke")
    blocks = _number(Int, opts, "blocks", smoke ? 2 : 7)
    blocks >= (smoke ? 1 : MIN_BLOCKS) ||
        throw(UsageError("--blocks: a measurement needs at least $MIN_BLOCKS blocks"))
    tag = get(opts, "tag", "")
    occursin(r"^[A-Za-z0-9-]*$", tag) ||
        throw(UsageError("--tag: letters, digits and hyphens only"))
    haskey(opts, "out") && refuse_finished(out_dir(opts["out"]), stem(name, opts), opts)
    # the device first: a run without the GPU that it needs must not prepare anything
    backend = GPUEnv.resolve_backend(
        get(opts, "backend", "auto"); require_gpu = haskey(opts, "require-gpu")
    )
    env = GPUEnv.activate!(backend; dir = get(opts, "env-dir", nothing))
    notes = String[]
    cpus = pin!(notes, get(opts, "pin", "auto"), pin, backend != "cpu", smoke)
    if !smoke && !haskey(opts, "no-wait")
        BenchMachine.wait_idle(; gpu = backend == "rocm") ||
            push!(notes, "the machine was busy until the deadline")
    end
    return Run(
        name, opts, smoke, blocks, _number(Float64, opts, "block-seconds", 0.5),
        _number(Int, opts, "seed", 20261231), _number(Int, opts, "seeds", smoke ? 2 : 64),
        backend, _number(Int, opts, "hw-queues", 8), env, cpus,
        Dates.now(Dates.UTC), git, notes, "", nothing, nothing, "", NaN, 0,
        Dict{String, Int}()
    )
end

# Pin this process and return its CPUs as text. A smoke run is not pinned: it times nothing
# that counts, and must not take a benchmark CPU from a run that does.
function pin!(notes, opt, default::Symbol, device::Bool, smoke::Bool)
    opt in ("auto", "single", "work", "none") ||
        throw(UsageError("--pin is auto, single, work or none, got $(repr(opt))"))
    how = opt == "auto" ? (smoke ? :none : default) : Symbol(opt)
    m = BenchMachine.machine()
    if BenchMachine.pins(m) && how === :single
        Threads.nthreads() == 1 || push!(notes, "pinned to one core with several threads")
        BenchMachine.repin!(getpid(), BenchMachine.bench_cpu(m); device) ||
            push!(notes, "pinning failed")
    elseif BenchMachine.pins(m) && how === :work
        BenchMachine.pin_self_to_work!(m) || push!(notes, "pinning failed")
    end
    cs = BenchMachine.allowed_cpus()
    return cs === nothing ? "all" : join(cs, ',')
end

"""
    load_device!(run) -> Run

Load the GPU package of the run (after PottsDynamics and PottsModels, D-409), open the
result directory and write the metadata of the start.
"""
function load_device!(run::Run)
    if isgpu(run)
        run.package = GPUEnv.load_backend!(
            run.backend_name; run.hw_queues, override = haskey(run.opts, "hw-queues")
        )
        run.backend = GPUEnv.backend_object(run.backend_name, run.package)
        run.device = Base.invokelatest(device_name, run.backend_name, run.package)
    else
        ka = Base.PkgId(
            Base.UUID(GPUEnv.TOOLS["KernelAbstractions"]), "KernelAbstractions"
        )
        run.backend = Base.invokelatest(Base.loaded_modules[ka].CPU)
        run.device = String(BenchMachine.cpu_model())
    end
    bw = _number(Float64, run.opts, "peak-bw-gbs", nothing)
    run.peak_gbs = isgpu(run) || bw !== nothing ?
        peak_bandwidth(run.device; override = bw) : NaN
    # Launches look up Tuple types in a table whose load changes their speed (D-145), so
    # each timed process fills it to the same size, as `gate.jl` and `ab_one.jl` do
    if !run.smoke
        c = BenchMachine.seed_type_cache!()
        push!(run.notes, "Tuple type cache: $(c.entries) of $(c.capacity) entries")
    end
    run.out = out_dir(get(run.opts, "out", joinpath(@__DIR__, "results", result_name(run))))
    refuse_finished(run.out, stem(run), run.opts)
    mkpath(run.out)
    for (f, cols) in ((csv_path(run), COLUMNS), (blocks_path(run), BLOCK_COLUMNS))
        write(f, join(cols, ',') * "\n")
    end
    write_metadata(run; finished = false)
    return run
end

csv_path(run) = joinpath(run.out, stem(run) * ".csv")
blocks_path(run) = joinpath(run.out, stem(run) * "_blocks.csv")

# The label of the machine in files: the key of `machine.jl`, or `POTTS_MACHINE`. It is
# never the host's name.
machine_key() = BenchMachine.machine().key

"""The result directory's name, `<machine>_<gpu>_<sha>`, after `smoke-` for a smoke run."""
function result_name(run::Run)
    gpu = isgpu(run) ? BenchMachine.slug(run.device) : "cpu"
    return (run.smoke ? "smoke-" : "") * "$(machine_key())_$(gpu)_$(run.git.short)"
end

function device_name(name, pkg)
    d = getglobal(pkg, :device)()
    name == "cuda" && return String(getglobal(pkg, :name)(d))
    name == "metal" && return String(d.name)
    s = try
        String(getglobal(getglobal(pkg, :HIP), :name)(d))
    catch
        string(d)
    end
    return s
end

function git_state(repo = REPO)
    g(args...) = try
        readchomp(pipeline(`git -C $repo $args`; stderr = devnull))
    catch
        ""
    end
    sha = g("rev-parse", "HEAD")
    return (;
        sha, short = isempty(sha) ? "nogit" : first(sha, 9),
        dirty = !isempty(g("status", "--porcelain")),
    )
end

"""
    row!(run; status = "ok", blocks = nothing, mcs = nothing, attempts = nothing,
         columns...) -> Int

Append one row to the module's CSV file and return its number. `blocks` are the times of the
timed blocks in seconds and `mcs` the MCS of a block: they fill the `ms_per_mcs…` columns,
`ensemble_mcs_per_s` and the block file. A block runs the `trajectories` of the row (1
without that column). With `attempts` (the copy attempts of one MCS of one trajectory) the
row also has `gattempts_per_s`. Throws for an unknown column or status.
"""
function row!(
        run::Run; status::AbstractString = "ok", blocks = nothing, mcs = nothing,
        attempts = nothing, columns...
    )
    status in STATUSES || throw(ArgumentError("unknown status $(repr(status))"))
    for k in keys(columns)
        k in COLUMNS || throw(ArgumentError("unknown column `$k`"))
    end
    r = Dict{Symbol, Any}(pairs(columns))
    replicas = get(r, :trajectories, 1)
    run.nrows += 1
    r[:row_id], r[:module], r[:status] = run.nrows, stem(run), status
    get!(r, :backend, run.backend_name)
    get!(r, :device, run.device)
    get!(r, :threads, Threads.nthreads())
    if blocks !== nothing
        s = block_stats(1.0e3 .* blocks ./ mcs)
        r[:mcs_per_block], r[:n_blocks] = mcs, s.n
        r[:ms_per_mcs], r[:ms_per_mcs_iqr] = s.median, s.iqr
        r[:ms_per_mcs_q25], r[:ms_per_mcs_q75] = s.q25, s.q75
        r[:ms_per_mcs_min], r[:ms_per_mcs_max] = s.min, s.max
        r[:ensemble_mcs_per_s] = 1.0e3 * replicas / s.median
        if attempts !== nothing
            r[:gattempts_per_s] = attempts * replicas / s.median * 1.0e-6
            b = get(r, :roofline_bytes_per_attempt, nothing)
            b === nothing ||
                (
                r[:roofline_pct_peak_bw] =
                    roofline_pct(r[:gattempts_per_s], b, run.peak_gbs)
            )
        end
        open(blocks_path(run), "a") do io
            for (i, t) in enumerate(blocks)
                println(io, join((run.nrows, i, t, mcs), ','))
            end
        end
    end
    open(csv_path(run), "a") do io
        println(io, join((csv_field(get(r, c, nothing)) for c in COLUMNS), ','))
    end
    run.counts[status] = get(run.counts, status, 0) + 1
    println(_line(r))
    flush(stdout)
    return run.nrows
end

"""
    settled(read; most = 5) -> Int

The first value of `read()` that the next one does not exceed, after `most` readings at the
latest. `read` releases memory and returns what is free: one pass can leave arrays of the
last case behind, which the next pass then frees.
"""
function settled(read::F; most::Int = 5) where {F}
    free = read()
    for _ in 2:most
        next = read()
        next > free || return next
        free = next
    end
    return free
end

"""
    peak_memory(before, after) -> NamedTuple

The columns of a `peak_device_bytes` row, from the device's free memory before and after a
case. A fall of zero or less is no measurement: every case holds arrays on the device, so
memory that was in use at `before` was freed or used again during the case. Such a row is
`not_available` with the value `NaN`, never 0.
"""
function peak_memory(before::Integer, after::Integer)
    cols = (; metric = "peak_device_bytes", unit = "B")
    fall = before - after
    fall > 0 && return (;
        cols..., status = "ok", value = fall,
        note = "fall of the device's free memory, with the pool of its package",
    )
    return (;
        cols..., status = "not_available", value = NaN,
        note = "no valid reading: the device's free memory changed by $(-fall) B, and a \
        case makes it fall",
    )
end

"""The columns `backend` and `device` of a row whose algorithm ran on the host's CPU."""
host_columns() = (; backend = "cpu", device = String(BenchMachine.cpu_model()))

_word(x) = _cell(x)
function _line(r)
    what = join(
        filter(
            !isempty, [
                _word(get(r, k, nothing)) for k in
                    (:panel, :case, :variant, :algorithm, :ensemble, :dims)
            ]
        ), ' '
    )
    haskey(r, :trajectories) && (what *= " R=$(r[:trajectories])")
    t = haskey(r, :ms_per_mcs) ?
        @sprintf("  %.4g ms/MCS (IQR %.2g)", r[:ms_per_mcs], r[:ms_per_mcs_iqr]) : ""
    v = haskey(r, :metric) ?
        "  $(r[:metric]) = $(_word(get(r, :value, nothing))) " *
        "$(_word(get(r, :unit, "")))" : ""
    n = r[:status] == "ok" ? "" : "  [$(r[:status])] $(_word(get(r, :note, "")))"
    return rpad(what, 60) * t * v * n
end

wanted(run::Run, case) =
    !haskey(run.opts, "cases") || occursin(Regex(run.opts["cases"]), String(case))
panel_on(run::Run, panel) =
    !haskey(run.opts, "panels") || String(panel) in split(run.opts["panels"], ',')

"""
    guarded(f, run; columns...)

Run `f()`. An exception becomes a row with `status = "error"` and the first line of its
message, and the module goes on with its next case. An interrupt is passed on.
"""
function guarded(f::F, run::Run; columns...) where {F}
    try
        return f()
    catch err
        err isa InterruptException && rethrow()
        msg = first(split(sprint(showerror, cause(err)), '\n'))
        @error "a benchmark case failed" columns exception = (err, catch_backtrace())
        row!(run; status = "error", note = clean(first(msg, 300)), columns...)
        return nothing
    end
end

"""
    run_panel(f, run, panel; figure)

`f(run)`, unless `--panels` leaves `panel` out. An exception costs this panel only: the
module goes on with the next one, and ends with exit code 1.
"""
function run_panel(f::F, run::Run, panel; figure) where {F}
    panel_on(run, panel) || return nothing
    guarded(() -> f(run), run; figure, panel, case = "panel $panel")
    return nothing
end

# The error inside the errors of failed tasks
function cause(err)
    err isa CompositeException && return cause(first(err.exceptions))
    err isa TaskFailedException && return cause(err.task.exception)
    return err
end

# A message without the paths of this machine: results are shared.
function clean(s)
    for (p, name) in ((REPO, "<repo>/"), (homedir(), "~"), (tempdir(), "<tmp>"))
        length(p) > 1 && (s = replace(s, p => name))
    end
    return s
end

# ---------------------------------------------------------------------------------------
# The metadata

function metadata(run::Run; finished::Bool)
    versions = Dict{String, Any}(
        "julia" => string(VERSION), "llvm" => string(Base.libllvm_version)
    )
    for (id, m) in Base.loaded_modules
        id.name in (
            "PottsDynamics", "CorePotts", "LatticeFields", "LatticePDE", "PottsModels",
            "KernelAbstractions", "AMDGPU", "CUDA", "Metal", "GPUCompiler",
        ) && (versions[id.name] = string(something(pkgversion(m), "unknown")))
    end
    if run.package !== nothing
        merge!(versions, Base.invokelatest(driver_versions, run.backend_name, run.package))
    end
    d = Dict{String, Any}(
        "git_sha" => run.git.sha, "git_dirty" => run.git.dirty, "machine" => machine_key(),
        "backend" => run.backend_name, "device" => run.device,
        "float_type" => isgpu(run) ? "Float32" : "Float64",
        "peak_bw_gbs" => run.peak_gbs, "smoke" => run.smoke, "blocks" => run.blocks,
        "block_seconds" => run.block_seconds, "seed" => run.seed, "seeds" => run.seeds,
        "threads" => Threads.nthreads(), "cpus" => run.cpus,
        "cpu" => String(BenchMachine.cpu_model()),
        # `--env-dir` and `--out` hold paths of this machine
        "options" => Dict(
            k => (k in ("env-dir", "out") ? "set" : v) for (k, v) in run.opts
        ),
        "started_utc" => string(run.started), "finished" => finished,
        "notes" => run.notes, "rows" => run.nrows, "row_status" => run.counts,
        "versions" => versions,
    )
    finished && (d["finished_utc"] = string(Dates.now(Dates.UTC)))
    run.backend_name == "rocm" && (d["gpu_max_hw_queues"] = run.hw_queues)
    return d
end

# the driver's versions; a query that this package version lacks gives no entry
function driver_versions(name, pkg)
    v = Dict{String, Any}()
    add(k, f) = try
        v[k] = string(f())
    catch
        nothing
    end
    if name == "cuda"
        add("cuda_driver", () -> pkg.driver_version())
        add("cuda_runtime", () -> pkg.runtime_version())
        add("cuda_capability", () -> pkg.capability(pkg.device()))
    elseif name == "rocm"
        add("hip_runtime", () -> pkg.HIP.runtime_version())
        add("rocm_isa", () -> pkg.HIP.gcn_arch(pkg.device()))
    elseif name == "metal"
        add("macos", () -> pkg.macos_version())
    end
    return v
end

"""
    write_metadata(run; finished) -> String

Write this module's table of `<out>/metadata.toml`; the tables of other modules stay. A lock
file lets the modules of a smoke run write at the same time.
"""
function write_metadata(run::Run; finished::Bool)
    f = joinpath(run.out, "metadata.toml")
    table = metadata(run; finished)
    mkpidlock(f * ".lock"; stale_age = 60) do
        all = isfile(f) ? TOML.parsefile(f) : Dict{String, Any}()
        all["schema"] = 1
        get!(all, "module", Dict{String, Any}())[stem(run)] = table
        open(io -> TOML.print(io, all; sorted = true), f * ".tmp", "w")
        mv(f * ".tmp", f; force = true)
    end
    return f
end

"""
    finish(run) -> Int

Write the final metadata, print where the results are and return the exit code of the
module: 1 when a row has the status `error` or `failed`, or when there is no row; else 0.
"""
function finish(run::Run)
    git_state().sha == run.git.sha || push!(
        run.notes, "the checkout moved to another commit during the run"
    )
    if !run.smoke
        c = BenchMachine.timed_cpu(something(BenchMachine.allowed_cpus(), Int[]))
        m = BenchMachine.machine()
        gpu = run.backend_name == "rocm"
        for d in BenchMachine.disturbances(c, m.bench; gpu)
            push!(run.notes, "disturbed at the end: $d")
        end
    end
    write_metadata(run; finished = true)
    bad = get(run.counts, "error", 0) + get(run.counts, "failed", 0)
    println(stem(run), ": ", run.nrows, " rows ", run.counts, " in ", clean(run.out))
    return bad > 0 || run.nrows == 0 ? 1 : 0
end

end # module PaperBench
