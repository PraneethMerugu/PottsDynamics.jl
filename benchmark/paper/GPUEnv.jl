# The environment of the paper benchmarks: an overlay project outside the repository.
#
# `benchmark/Project.toml` has no GPU package, no plot package and no frame format, and the
# workspace has one `Manifest.toml` that these benchmarks must not change. So the packages
# of a run come from an overlay: a project in a directory of its own that holds the five
# packages of this checkout by path, the benchmark's tools and one GPU package. The figures
# have an overlay of their own, `plot`, with CairoMakie alone, so that a machine that only
# measures never installs or compiles Makie. Nothing in the checkout is written:
# `ensure_overlay!` compares the files that it must not touch before and after, and throws
# when one changed.
#
# The overlay is kept between runs (`env_root`). It is resolved again when one of its inputs
# changes: the package lists, the checkout's Project files, its Manifest or Julia's version.
# Its versions start from the checkout's Manifest when there is one.
#
# Selection of the device (`resolve_backend`): `cpu`, `rocm`, `cuda`, `metal` or `auto`.
# `auto` looks for a device without loading a GPU package. With `--require-gpu`, a run
# without a working GPU is an error, never a run on the CPU.
#
# Standard library only: this file is loaded before the overlay is active.
module GPUEnv

using Pkg: Pkg
using TOML: TOML

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const BACKENDS = ("cpu", "rocm", "cuda", "metal")

"""An environment or a device that the run asked for and that is not there."""
struct GPUEnvError <: Exception
    msg::String
end
Base.showerror(io::IO, e::GPUEnvError) = print(io, "GPUEnv: ", e.msg)

# the GPU package of each backend, and its UUID. (The `[compat]` of CorePotts bounds its
# version)
const GPU_PACKAGES = Dict(
    "rocm" => ("AMDGPU", "21141c5a-9bdb-4563-92ae-f87d6854732e"),
    "cuda" => ("CUDA", "052768ef-5323-5732-b1bb-66c8b64840ba"),
    "metal" => ("Metal", "dde4c033-4e86-420c-a63e-0dd931031962"),
)
# this checkout's packages, by path
const LOCAL_PACKAGES = Dict(
    "PottsDynamics" => ("e4c62a4c-8889-4cc8-ad3a-75efc86c53b9", "."),
    "CorePotts" => ("047998c1-3edd-4edf-b561-cee99549c5a6", "lib/CorePotts"),
    "LatticeFields" => ("27141c10-c94d-4a11-8a68-94c33ddb5bc4", "lib/LatticeFields"),
    "LatticePDE" => ("8c13e429-a5cc-4e77-8f91-d2d1c866aeb6", "lib/LatticePDE"),
    "PottsModels" => ("7ddeed3b-134f-4313-a104-79862f0bd557", "lib/PottsModels"),
)
# the packages of the figures (08), which read CSV files and need nothing else
const PLOT_PACKAGES = Dict("CairoMakie" => "13f3f980-e62b-5c42-98c6-ff1f3baf88f0")
# the tools of the modules 01 to 07: frame formats and reference ODE solvers
const TOOLS = Dict(
    "ColorTypes" => "3da002f7-5984-5a60-b8a6-cbb66c0b333f",
    "FixedPointNumbers" => "53c48c17-4a7d-5ca2-90c5-79b7896eea93",
    "InteractiveUtils" => "b77e0a4c-d291-57a0-90e8-8db25a27a240",
    "JLD2" => "033835bb-8acc-5ee8-8aae-3f567f8a3819",
    "KernelAbstractions" => "63c18a36-062a-441e-b654-da1e3ab1ce7c",
    "LinearAlgebra" => "37e2e46d-f89d-539d-b4ee-838fcccc9c8e",
    "OrdinaryDiffEqRosenbrock" => "43230ef6-c299-4910-a778-202eb28ce4ce",
    "OrdinaryDiffEqTsit5" => "b1df2697-797e-41e3-8120-5422d3b24e4a",
    "Printf" => "de0858da-6303-5e67-8744-51eddeeeb8d7",
    "Random" => "9a3f8284-a2c9-5f02-9a11-845980a1fd5c",
    "Statistics" => "10745b16-79ce-11e8-11f9-7d13ad32a3b2",
    "SymbolicIndexingInterface" => "2efcf032-c050-4f8e-a9bb-153293bab1f5",
    "TOML" => "fa267f1f-6049-4f14-aa54-33bafae1ed76",
    "TiffImages" => "731e570b-9d59-4bfa-96dc-6df516fadf69",
    "WriteVTK" => "64499a7a-5c06-52f2-abe2-ccb03c286192",
    "ZarrCore" => "77f5b75c-4c08-499f-ba13-550b0a0af171",
    "ZarrZstd" => "1a1ab68b-db27-4b87-8dee-6752e2bcfa1e",
)

# ---------------------------------------------------------------------------------------
# The device

"""
    detect() -> String

The backend whose driver this machine has, without loading a GPU package: `"metal"`,
`"cuda"`, `"rocm"` or `"cpu"`.
"""
function detect()
    Sys.isapple() && Sys.ARCH === :aarch64 && return "metal"
    if Sys.which("nvidia-smi") !== nothing &&
            success(pipeline(`nvidia-smi -L`; stdout = devnull, stderr = devnull))
        return "cuda"
    end
    ispath("/dev/kfd") && return "rocm"
    return "cpu"
end

"""
    resolve_backend(requested; require_gpu = false, detect = detect) -> String

The backend of a run: `requested`, or the detected one for `"auto"`. Throws a `GPUEnvError`
for an unknown name, and with `require_gpu` when the result is the CPU.
"""
function resolve_backend(
        requested::AbstractString; require_gpu::Bool = false, detect::F = detect
    ) where {F}
    name = lowercase(strip(requested))
    name == "auto" || name in BACKENDS || throw(
        GPUEnvError("--backend is cpu, rocm, cuda, metal or auto, got $(repr(requested))")
    )
    name == "auto" && (name = detect())
    require_gpu && name == "cpu" && throw(
        GPUEnvError(
            "--require-gpu: no GPU backend is active (--backend $requested resolved to \
            the CPU). A run that needs a GPU does not fall back to the CPU"
        )
    )
    return String(name)
end

# ---------------------------------------------------------------------------------------
# The overlay

"""
    env_root(dir = nothing) -> String

The directory of the overlays: `dir`, else `POTTS_BENCH_ENV_DIR`, else a directory in the
first depot, one per checkout. Throws when it lies inside the checkout.
"""
function env_root(dir::Union{Nothing, AbstractString} = nothing)
    d = something(dir, get(ENV, "POTTS_BENCH_ENV_DIR", ""))
    if isempty(d)
        tag = string(hash(REPO); base = 16, pad = 16)
        d = joinpath(first(DEPOT_PATH), "environments", "potts-paper-bench-$tag")
    end
    d = abspath(expanduser(d))
    inside(d, REPO) && throw(
        GPUEnvError(
            "the overlay directory lies inside the checkout; choose one outside it \
            (--env-dir or POTTS_BENCH_ENV_DIR)"
        )
    )
    return d
end

# the real path of a path whose last parts may not exist yet (a link can lead into the
# checkout)
function _real(p)
    p = abspath(p)
    ispath(p) && return realpath(p)
    parent = dirname(p)
    return parent == p ? p : joinpath(_real(parent), basename(p))
end
function inside(p, root)
    a, b = splitpath(_real(p)), splitpath(_real(root))
    return length(a) >= length(b) && a[1:length(b)] == b
end

"""The files of the checkout that a benchmark never writes, with their contents."""
function guarded_files(repo = REPO)
    lib = joinpath(repo, "lib")
    dirs = ["", "benchmark", "test"]
    isdir(lib) && append!(dirs, joinpath.("lib", readdir(lib)))
    append!(dirs, [joinpath(d, "test") for d in dirs if startswith(d, "lib")])
    fs = [joinpath(repo, d, f) for d in dirs for f in ("Project.toml", "Manifest.toml")]
    return Dict(f => (isfile(f) ? read(f) : nothing) for f in fs)
end

"""
    overlay_project(name; repo = REPO) -> Dict

The `Project.toml` of the overlay `name`. For a backend: this checkout's packages by
absolute path, the tools, and the GPU package unless it is `"cpu"`. For `"plot"`: the
packages of the figures only.
"""
function overlay_project(backend::AbstractString; repo = REPO)
    backend == "plot" && return Dict{String, Any}("deps" => copy(PLOT_PACKAGES))
    deps = Dict{String, Any}(k => v[1] for (k, v) in LOCAL_PACKAGES)
    merge!(deps, TOOLS)
    haskey(GPU_PACKAGES, backend) && push!(deps, Pair(GPU_PACKAGES[backend]...))
    sources = Dict{String, Any}(
        k => Dict("path" => normpath(joinpath(repo, v[2]))) for (k, v) in LOCAL_PACKAGES
    )
    return Dict{String, Any}("deps" => deps, "sources" => sources)
end

# The checkout's Manifest with the paths of its own packages made absolute, for the overlay
# to start from. `nothing` without one.
function seed_manifest(repo = REPO)
    f = joinpath(repo, "Manifest.toml")
    isfile(f) || return nothing
    m = TOML.parsefile(f)
    for entries in values(get(m, "deps", Dict())), e in entries
        haskey(e, "path") && (e["path"] = normpath(joinpath(repo, e["path"])))
    end
    delete!(m, "project_hash")
    return m
end

function _stamp(project; repo = REPO)
    fs = [joinpath(repo, "Manifest.toml"); joinpath(repo, "benchmark", "Project.toml")]
    append!(fs, joinpath(repo, v[2], "Project.toml") for v in values(LOCAL_PACKAGES))
    h = hash(sprint(io -> TOML.print(io, project; sorted = true)))
    for f in sort!(fs)
        h = hash(isfile(f) ? read(f) : nothing, h)
    end
    return string(h; base = 16) * " julia-" * string(VERSION)
end

# The load path of a benchmark process: the overlay and the standard library. The process
# that prepares the overlay needs the same one, because a package's cache file depends on
# the preferences found along it.
const LOAD = ["@", "@stdlib"]
_julia(dir, code) = addenv(
    `$(Base.julia_cmd()) --startup-file=no --project=$dir -e $code`,
    "JULIA_LOAD_PATH" => join(LOAD, Sys.iswindows() ? ';' : ':')
)

"""
    ensure_overlay!(name; dir = nothing, repo = REPO) -> String

Make the overlay `name` (a backend or `"plot"`) ready and return its directory. The first
call resolves, downloads and precompiles, in processes of its own (`install!`). Throws a
`GPUEnvError` when that fails, or when a guarded file of the checkout changed.
"""
function ensure_overlay!(
        backend::AbstractString; dir::Union{Nothing, AbstractString} = nothing, repo = REPO
    )
    env = joinpath(env_root(dir), backend)
    project = overlay_project(backend; repo)
    stamp, stampfile = _stamp(project; repo), joinpath(env, "overlay.stamp")
    isfile(stampfile) && isfile(joinpath(env, "Manifest.toml")) &&
        read(stampfile, String) == stamp && return env
    before = guarded_files(repo)
    mkpath(env)
    rm(stampfile; force = true)
    write_toml(joinpath(env, "Project.toml"), project)
    m = seed_manifest(repo)
    manifest = joinpath(env, "Manifest.toml")
    m === nothing ? rm(manifest; force = true) : write_toml(manifest, m)
    @info "GPUEnv: preparing the overlay of `$backend` (the first time: some minutes)"
    ok = install!(env; seeded = m !== nothing)
    guarded_files(repo) == before ||
        throw(GPUEnvError("a Project.toml or Manifest.toml of the checkout changed"))
    ok || throw(
        GPUEnvError("the overlay of `$backend` did not resolve or precompile (see above)")
    )
    write(stampfile, stamp)
    return env
end

# `Pkg.resolve` does not install a registry by itself
const ADD_REGISTRY =
    "isempty(Pkg.Registry.reachable_registries()) && Pkg.Registry.add(\"General\"); "

"""
    install!(env; seeded, quiet = success_logged, shown = success_shown) -> Bool

Resolve, download and precompile the project in `env`. With the versions of the checkout's
Manifest (`seeded`), the installed packages are tried first, without the registry. That
attempt can fail for a good reason, so it prints one line then, and its output only when
the registry does not help either. A fresh clone has no Manifest and asks the registry at
once. A fresh Julia has no registry yet, and then that step installs General first.
"""
function install!(
        env; seeded::Bool, quiet::F = success_logged, shown::G = success_shown
    ) where {F, G}
    # (`instantiate` would precompile too, unseen in the quiet attempt)
    install(offline) = addenv(
        _julia(
            env, "using Pkg; $(offline ? "" : ADD_REGISTRY)Pkg.resolve(); Pkg.instantiate()"
        ),
        "JULIA_PKG_OFFLINE" => string(offline), "JULIA_PKG_PRECOMPILE_AUTO" => "0"
    )
    ok, log = seeded ? quiet(install(true)) : (false, "")
    if !ok
        seeded && @info "GPUEnv: the installed packages do not suffice; asking the registry"
        if !shown(install(false))
            isempty(log) || println(stderr, "The attempt without the registry:\n", log)
            return false
        end
    end
    return shown(_julia(env, "using Pkg; Pkg.precompile()"))
end

"""
    precompile!(name; dir = nothing) -> String

`ensure_overlay!`, then bring the cache files of its packages up to date, in a process of
its own. Julia does that by itself when a package loads, but processes that start together
would each build the same packages and replace each other's files. Fast when nothing has
changed.
"""
function precompile!(backend::AbstractString; dir::Union{Nothing, AbstractString} = nothing)
    env = ensure_overlay!(backend; dir)
    success_shown(_julia(env, "using Pkg; Pkg.precompile()")) ||
        throw(GPUEnvError("the overlay of `$backend` did not precompile (see above)"))
    return env
end

write_toml(f, x) = open(io -> TOML.print(io, x; sorted = true), f, "w")
success_shown(cmd) = success(run(pipeline(ignorestatus(cmd); stdout = stderr)))
# without showing it: whether it succeeded, and its output
function success_logged(cmd)
    log = IOBuffer()
    ok = success(run(pipeline(ignorestatus(cmd); stdout = log, stderr = log)))
    return ok, String(take!(log))
end

"""
    activate!(name; dir = nothing) -> String

`ensure_overlay!`, then make the overlay this process's active project. Only the overlay and
the standard library are on the load path afterwards, so no package comes from another
environment. Call it before the first package is loaded.
"""
function activate!(backend::AbstractString; dir::Union{Nothing, AbstractString} = nothing)
    env = ensure_overlay!(backend; dir)
    Pkg.activate(env; io = devnull)
    empty!(LOAD_PATH)
    append!(LOAD_PATH, LOAD)
    return env
end

# ---------------------------------------------------------------------------------------
# The GPU package

"""
    prepare_rocm!(queues; env = ENV, override = false) -> Vector{String}

Set the environment that HIP reads when AMDGPU loads: `GPU_MAX_HW_QUEUES = queues` (D-407),
and no `HSA_OVERRIDE_GFX_VERSION`. When the variable is already set to another count, a
`queues` that the user chose (`override`, the option `--hw-queues`) replaces it, and the
default count is an error: the shell and the run then disagree, and nobody said which is
right. Returns notes for the metadata.
"""
function prepare_rocm!(queues::Integer; env = ENV, override::Bool = false)
    notes = String[]
    set = get(env, "GPU_MAX_HW_QUEUES", "")
    isempty(set) || set == string(queues) || override || throw(
        GPUEnvError(
            "GPU_MAX_HW_QUEUES is $set, and this run needs $queues: unset it, or pass \
            --hw-queues $set"
        )
    )
    env["GPU_MAX_HW_QUEUES"] = string(queues)
    if haskey(env, "HSA_OVERRIDE_GFX_VERSION")
        delete!(env, "HSA_OVERRIDE_GFX_VERSION")
        push!(notes, "HSA_OVERRIDE_GFX_VERSION was set and is ignored")
    end
    return notes
end

"""
    load_backend!(name; hw_queues = 8, override = false, loaded = Base.loaded_modules)
        -> Module

Load the GPU package of the backend `name` and check that it has a device. PottsDynamics and
PottsModels must be loaded before it (D-409). Throws a `GPUEnvError` when they are not, or
when the package has no working device: a run on a GPU never continues on the CPU.
"""
function load_backend!(
        name::AbstractString; hw_queues::Integer = 8, override::Bool = false,
        loaded = Base.loaded_modules
    )
    haskey(GPU_PACKAGES, name) || throw(GPUEnvError("`$name` has no GPU package"))
    for p in ("PottsDynamics", "PottsModels")
        haskey(loaded, Base.PkgId(Base.UUID(LOCAL_PACKAGES[p][1]), p)) || throw(
            GPUEnvError("load $p before the GPU package (D-409)")
        )
    end
    name == "rocm" && prepare_rocm!(hw_queues; override)
    pkg, uuid = GPU_PACKAGES[name]
    m = Base.require(Base.PkgId(Base.UUID(uuid), pkg))
    Base.invokelatest(() -> getglobal(m, :functional)()) || throw(
        GPUEnvError("$pkg loaded, but it finds no working device")
    )
    return m
end

const BACKEND_TYPES = Dict(
    "rocm" => :ROCBackend, "cuda" => :CUDABackend, "metal" => :MetalBackend
)
"""The KernelAbstractions backend of the loaded GPU package `m` of `name`."""
backend_object(name, m::Module) =
    Base.invokelatest(() -> getglobal(m, BACKEND_TYPES[name])())

end # module GPUEnv
