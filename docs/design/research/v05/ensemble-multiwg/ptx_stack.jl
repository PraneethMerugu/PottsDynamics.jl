# The stack of the four sweep kernels on CUDA, without a GPU: the caches are built on the
# host, their device arrays are retyped as CUDA's, and the kernels are compiled to PTX for
# the L4 (sm_89) and through `ptxas` (a probe, from the root):
#   julia --project=<env> <this file> <gg256|zajac384> [output directory]
# <env> is a scratch environment with this checkout's packages (PottsDynamics, CorePotts,
# LatticeFields, LatticePDE), CUDA, CUDA_Compiler_jll, LLVM, Adapt, KernelAbstractions and
# SciMLBase. Without a driver, `ptxas` needs a version in its LocalPreferences.toml:
#   [CUDA_Compiler_jll]
#   version = "13.5"
# "byval": the launch argument is read in place. "depot": the bytes of `__local_depot` in
# the PTX. "stack": the cumulative stack size of `ptxas`, with its register spills.
const CASE = ARGS[1]
const OUT = length(ARGS) > 1 ? ARGS[2] : mktempdir()
empty!(ARGS)
ENV["POTTS_GPU"] = ""
mkpath(OUT)
module Light
    include(joinpath(@__DIR__, "pre.jl"))
end
import CUDA, LLVM, Adapt
import CorePotts as CP
using SciMLBase: SciMLBase, init
const CC, KA, GC_ = CUDA.CUDACore, CP.KernelAbstractions, CUDA.CUDACore.GPUCompiler
const CL = KA.POCL.CLDeviceArray
struct HostArena
    bytes::Vector{UInt8}
end
function CP._arena_slice_array(a::HostArena, ::Type{T}, d::Dims, off::Int) where {T}
    return unsafe_wrap(Array, Ptr{T}(pointer(a.bytes) + off), d)
end
@inline function CP.Exec.replica_array(a::CL{T, N, A}, off::Int) where {T, N, A}
    return CL{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end
@inline function CP.Exec.replica_array(a::Array, off::Int)
    return off == 0 ? a : unsafe_wrap(Array, pointer(a) + off, size(a))
end
struct ToCu end
function Adapt.adapt_storage(::ToCu, a::CL{T, N}) where {T, N}
    ptr = reinterpret(CC.LLVMPtr{T, 1}, UInt(1 << 20))         # never read
    return CC.CuDeviceArray{T, N, 1}(ptr, a.dims, a.maxsize)
end
function cu(a::CP._LaunchArgs)
    return CP._LaunchArgs(map(f -> Adapt.adapt(ToCu(), getfield(a, f)), (:once, :round))...)
end
function emit(name, k, L, a; opts = KA.compiler_options(k))
    b = CUDA.CUDABackend()
    _, tt = KA.prepare_arguments(b, k.f, CP._launch_context(k, L), (cu(a),))
    cfg = CC._compiler_config(nothing; arch = v"8.9", opts...)
    job = GC_.CompilerJob(GC_.methodinstance(typeof(k.f), tt), cfg)
    asm, ir = GC_.JuliaContext() do _
        asm, meta = GC_.compile(:asm, job)
        String(asm), string(meta.ir)
    end
    f = joinpath(OUT, "$CASE-$name")
    write(f * ".ll", ir); write(f * ".ptx", asm)
    out = IOBuffer()
    ptxas = CC.CUDA_Compiler.ptxas()
    cmd = `$ptxas --verbose --gpu-name sm_89 --output-file $f.cubin $f.ptx`
    run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    log = String(take!(out))
    write(f * ".ptxas.txt", log)
    st = match(r"(\d+) bytes cumulative stack size", log)
    sig = only(filter(startswith("define ptx_kernel"), split(ir, '\n')))
    m = match(r"__local_depot\d+\[(\d+)\]", asm)
    println(
        CASE, '\t', name, "\tbyval=", occursin("byval(", sig),
        "\tdepot=", m === nothing ? 0 : m[1],
        "\tstack=", st === nothing ? 0 : st[1],
        "\tfreezes of an argument=", count(r"= freeze [\{\[]", ir)
    )
    return flush(stdout)
end
function go()
    alg, kw = CP.CheckerboardCPM(), Light.kw0
    P = Light.reps(Light.problem(CASE), 2)
    ig = init(P[1], alg; kw...); c = ig.cache
    b = CUDA.CUDABackend()
    phs, kN = length(c.order), c.layout.k^length(c.layout.nblocks)
    plan = CP._ArenaAlloc(nothing, 0, 0)
    CP._arena_init(P[1], alg, plan; kw..., _rng_seeds = false)
    S = CP._arena_record(plan)
    ar = HostArena(zeros(UInt8, 2S))
    rec(r) = CP._ArenaAlloc(ar, (r - 1) * S, S)
    igs = [CP._arena_init(q, alg, rec(r); kw...) for (r, q) in enumerate(P)]
    B = CP._batch_check(igs, ar, S, KA.CPU(); group = 0)
    c1, p1 = B.integs[1].cache, B.integs[1].p
    q1 = (; mcs = 0, q = 1)
    off = CP.phase_offset(c.layout, 1)
    solo = CP._with_round(c.args, (; ig.p, q1..., off))
    batch = CP._with_round(c1.args, (; p = p1, q1..., kN, B.m, B.kargs...))
    solo_mcs = CP._with_round(c.args, CP._fused_round(c, ig.p, 0, 1, phs))
    batch_mcs = CP._batch_args(c1, p1, 0, (1, 1), 1, B.m, B.kargs)
    # `compiler_options` of this kernel asks the device, so the options for `sm_89` are
    # given here; with `always_inline` its PTX is the same as without it
    solo_opts = (; maxthreads = 512, always_inline = true, codegen = :nvptx)
    emit("solo_phase", CP.block_kernel!(b), 256, solo; opts = solo_opts)
    emit("batch_phase", CP.batched_phase_kernel!(b), (256, 1), batch)
    emit("solo_mcs", CP.fused_mcs_kernel!(b), 256, solo_mcs)
    emit("batch_mcs", CP.batched_mcs_kernel!(b), 256, batch_mcs)
    println("GPUCompiler ", pkgversion(GC_), " LLVM ", LLVM.version(), " Julia ", VERSION)
    return nothing
end
Base.invokelatest(go)
