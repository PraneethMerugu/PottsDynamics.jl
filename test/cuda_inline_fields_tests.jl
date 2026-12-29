# The per-site kernels on CUDA (`Exec._kernel!`, `Exec._batched_kernel!`,
# `Exec._kernel_cart!`) without a GPU. A generated body that is not inlined takes its
# arguments through the stack of each work item, so LatticeFieldsCUDAExt compiles these
# kernels with `always_inline = true`. The kernels are those of a batch of Merks2008 on
# 202², built on the host: the PDE step, the clamp of the masked sites and a site phase. The
# workgroup kernel (`Schedule._workgroups!`) has the same option; its bodies here are those
# of the implicit solvers, conjugate gradients and multigrid.
#
# No test environment lists CUDA.jl (test/README.md), so the first item compiles the kernels
# to the LLVM IR of their PTX with the GPUCompiler that KernelAbstractions loads. The other
# items need CUDA.jl in the environment, but no NVIDIA GPU: they check the options that the
# extension gives and the PTX that CUDA.jl's own compiler makes with them. The driver's
# version selects that compiler. Without a driver the PTX item is skipped, unless the
# environment has CUDA_Compiler_jll in its Project.toml and a version of it in its
# LocalPreferences.toml:
#
#     [CUDA_Compiler_jll]
#     version = "13.5"

@testsetup module CudaInlineSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts
using PottsDynamics.Layouts: layout
using PottsModels: Merks2008, merks2008_sprout_layout

const CP = CorePotts
const KA = CP.KernelAbstractions
const Exec = CP.Exec
const LFP = CP.Problems
const Schedule = CP.LatticeFields.Schedule
const Solvers = CP.LatticeFields.Solvers
const GPUCompiler = KA.POCL.GPUCompiler
const CLArray = KA.POCL.CLDeviceArray

const CUDA_ID = Base.identify_package("CUDA")
const CUDA = CUDA_ID === nothing ? nothing : Base.require(CUDA_ID)
# whether CUDA.jl can compile here: it has a toolkit's `ptxas` and libdevice
cuda_compiles() = CUDA !== nothing && CUDA.CUDACore.CUDA_Compiler.is_available()

# ---------------------------------------------------------------------------------------
# A batch on the CPU: an arena in host memory whose records are `Array`s, and PoCL's device
# array moved by a byte offset (as `CP_batched` in CorePotts' tests)
struct InlineArena
    bytes::Vector{UInt8}
end
function CP._arena_slice_array(
        a::InlineArena, ::Type{T}, dims::Dims, off::Int
    ) where {T}
    return unsafe_wrap(Array, Ptr{T}(pointer(a.bytes) + off), dims)
end
@inline function Exec.replica_array(a::CLArray{T, N, A}, off::Int) where {T, N, A}
    return CLArray{T, N, A}(a.dims, a.ptr + off, a.maxsize)
end

# a kernel object that keeps the arguments of its launch
struct Recorder
    calls::Vector{Any}
end
(k::Recorder)(args...; kw...) = (push!(k.calls, args); nothing)

# the arguments of the batched launch `l`, as `compile!` passes them to its kernel
function launch_args(l, w)
    rec = Recorder([])
    LFP.compile!(LFP.ReplicaLaunch(rec, (getfield(l, i) for i in 2:nfields(l))...), w)
    return only(rec.calls)
end
# the mask launch `m` with the clamp `c` in it, which only a device fuses (`_mask_fuse`)
function fused(m, c)
    lane = (first.(Tuple(c.S)),)
    steps = (first.(Tuple(c.strides)),)
    vals = (c.P,)
    return LFP.ReplicaLaunch(
        m.kernel, LFP._MaskClamp(m.body, vals), (m.S..., lane), (m.strides..., steps),
        m.P, m.G, m.rt, vals, m.derive, m.n, m.dims
    )
end

"""
The launches `name => args` of `_batched_kernel!(args...)` in one MCS of a batch of two
Merks2008 trajectories on `dims`, with host arrays: those of the field phase (the PDE step
from each slot, the mask launch with the clamp, the copy back), and one site phase through
`_batch_body!`.
"""
function merks_launches(dims)
    prob = PottsProblem(
        Merks2008(; name = :m8, lattice = dims),
        [layout(merks2008_sprout_layout(), dims); :t_relax => 0.0], (0, 10);
        T = Float32, field_solver = ExplicitEuler(substeps = 15)
    )
    alg = CheckerboardCPM()
    kw = (; save_start = false, save_everystep = false, save_end = false)
    probs = [remake(prob; replica = UInt32(r)) for r in 1:2]
    plan = CP._ArenaAlloc(nothing, 0, 0)
    CP._arena_init(first(probs), alg, plan; kw..., _rng_seeds = false)
    S = CP._arena_record(plan)
    arena = InlineArena(zeros(UInt8, 2S))
    integs = [
        CP._arena_init(q, alg, CP._ArenaAlloc(arena, (r - 1) * S, S); kw...)
            for (r, q) in enumerate(probs)
    ]
    B = CP._batch_check(integs, arena, S, KA.CPU(); group = 0)
    phases = [ph for e in B.order for ph in (e isa Tuple ? e : (e,))]
    launches = Pair{String, Any}[]

    field = only(ph for ph in phases if ph isa CP.BatchedFieldCache).phase
    b = CP.batched_field_cache(
        field, [ig.state for ig in integs], [ig.p for ig in integs],
        [ig.ctx for ig in integs], KA.CPU(); record = S, device = true
    ).batch
    d = b.dev
    w = LFP._Substep(b.backend, d.order, d.ended, b.order, b.hs, 0, 2, 0.0, 0, 0)
    clamp = fused(only(d.masks.launches), only(d.clamps.launches))
    for (name, l) in (
            "PDE step, slot 1" => only(d.odd.launches),
            "PDE step, slot 2" => only(d.even.launches),
            "masked clamp" => clamp, "copy" => only(d.copies.launches),
        )
        push!(launches, name => launch_args(l, w))
    end

    ph = first(ph for ph in phases if ph isa CP.SitePhase)
    args = (
        ph.f!, CP._batch_st(B), CP._batch_p(B), CP._batch_ctx(B), CP._batch_key(B),
        CP._batch_mcs(B),
    )
    site = (CP._batch_body!, (CP._site_phase_body!, B.hargs.slots, B.m, args), prod(dims))
    push!(launches, "site phase" => site)
    return launches
end

"""The kernel `k` in a launch over the sites of `dims` and two replicas: its function and
the types of its arguments in device form."""
function kernel_types(k, args, dims)
    nd, group, space, _ = KA.launch_config(k, (prod(dims), 2), (256, 1))
    mode = KA.select_launch(k, group, space)
    ctx = KA.mkcontext(k, nd, space, mode; subgroups = KA.kernel_subgroups(k))
    return k.f, KA.prepare_arguments(KA.backend(k), k.f, ctx, args)[2]
end

"""
The workgroup launches `name => args` of `_workgroups!(args...)` in one solve of a masked
128² field by `linsolve`, one for each body, with host arrays.
"""
function workgroup_launches(linsolve)
    dims = (128, 128)
    mask = [UInt8(sum(abs2, Tuple(c) .- 64.8) >= 51.2^2) for c in CartesianIndices(dims)]
    op = Solvers.CellOperator(dims; shift = 0.022, mask = "in.mask", value = 1.0)
    sv = Solvers.FieldSolver(KA.CPU(), op; T = Float32, linsolve)
    copyto!(Solvers.field(sv, "in.mask"), vec(mask))
    plans = (Solvers.rebuild_plan(sv), Solvers.lift_plan(sv), Solvers.solve_plan(sv, 1))
    seen = Dict{Type, Pair{String, Any}}()
    for sp in plans, seg in [sp.segments; sp.epilogue], l in seg
        l.wg == 0 && continue
        args = (
            l.body, l.S, l.P, l.G, Int32(l.phases), eltype(l.lds), Val(max(l.ldslen, 1)),
        )
        get!(seen, typeof(args), string(l.key) => args)
    end
    return sort!(collect(values(seen)); by = first)
end
function workgroup_types(k, args)
    nd, group, space, _ = KA.launch_config(k, 1024, nothing)
    mode = KA.select_launch(k, group, space)
    ctx = KA.mkcontext(k, nd, space, mode; subgroups = KA.kernel_subgroups(k))
    return k.f, KA.prepare_arguments(KA.backend(k), k.f, ctx, args)[2]
end

# ---------------------------------------------------------------------------------------
# Without CUDA.jl: PTX's LLVM IR with the device methods of PoCL (the index functions are
# calls of undefined functions; on the host the arrays' reads only throw)
module Runtime
    signal_exception() = return
    malloc(sz) = C_NULL
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end
struct Params <: GPUCompiler.AbstractCompilerParams end
const Job = GPUCompiler.CompilerJob{GPUCompiler.PTXCompilerTarget, Params}
GPUCompiler.runtime_module(::Job) = Runtime
GPUCompiler.method_tables(::Job) =
    (KA.POCL.method_table, KA.POCL.SPIRVIntrinsics.method_table)
GPUCompiler.isintrinsic(::Job, fn::String) = startswith(fn, "_Z")

function host_ir(f, tt; always_inline)
    target = GPUCompiler.PTXCompilerTarget(; cap = v"7.5", ptx = v"6.3")
    config = GPUCompiler.CompilerConfig(target, Params(); kernel = true, always_inline)
    job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(f), tt), config)
    return GPUCompiler.JuliaContext() do _
        string(first(GPUCompiler.compile(:llvm, job)))
    end
end

# With CUDA.jl: launch arguments with CUDA's device arrays (their pointer is never read),
# and the IR and the PTX of the kernel `k` for a T4 with its compiler options
if CUDA !== nothing
    struct ToCUDA end
    function CP.Adapt.adapt_storage(::ToCUDA, a::CLArray{T, N}) where {T, N}
        CC = CUDA.CUDACore
        ptr = reinterpret(CC.LLVMPtr{T, 1}, UInt(1 << 20))
        return CC.CuDeviceArray{T, N, 1}(ptr, a.dims, a.maxsize)
    end
    cuda_args(args) =
        CP.Adapt.adapt(ToCUDA(), KA.argconvert(Exec._batched_kernel!(KA.CPU()), args))
end
function cuda_ir(k, tt; options = KA.compiler_options(k))
    CC = CUDA.CUDACore
    G = CC.GPUCompiler
    config = CC._compiler_config(nothing; arch = v"7.5", options...)
    job = G.CompilerJob(G.methodinstance(typeof(k.f), tt), config)
    return G.JuliaContext() do _
        asm, meta = G.compile(:asm, job)
        string(meta.ir), String(asm)
    end
end

slots(ir) = count(" = alloca ", ir)
# the body is there: it writes an array of the launch (and not to a stack slot)
writes(ir) = occursin(r"store .* addrspace\(1\)\*? ", ir)

# with `--check-bounds=yes` the calls of the bounds errors have stack slots of their own
const BOUNDS = Base.JLOptions().check_bounds == 1
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "inlined, the per-site kernels have no stack slot in PTX's IR" setup = [
    CudaInlineSetup,
] tags = [:potts, :cuda_ir] begin
    @testset "inlined, the per-site kernels have no stack slot in PTX's IR" begin
        dims = (202, 202)
        launches = merks_launches(dims)
        names = first.(launches)
        @test names == [
            "PDE step, slot 1", "PDE step, slot 2", "masked clamp", "copy", "site phase",
        ]
        k = Exec._batched_kernel!(KA.CPU())
        @testset "$name" for (name, args) in launches
            f, tt = kernel_types(k, args, dims)
            ir = host_ir(f, tt; always_inline = true)
            @test writes(ir)
            @test slots(ir) == 0 skip = BOUNDS
        end
        # the control: without the option, calls take their arguments through slots (if this
        # fails, Julia inlines them itself and the option is not needed)
        @test any(launches) do (name, args)
            slots(host_ir(kernel_types(k, args, dims)...; always_inline = false)) > 0
        end
    end
end

@testitem "LatticeFieldsCUDAExt: the compiler options of the per-site kernels" setup = [
    CudaInlineSetup,
] tags = [:potts, :cuda_ir] begin
    @testset "LatticeFieldsCUDAExt: the compiler options of the per-site kernels" begin
        if CUDA === nothing
            @test_skip "CUDA.jl is not in this environment"
        else
            b = CUDA.CUDABackend()
            options(k) = @inferred KA.compiler_options(k)
            bytes(k::K) where {K} = @allocated KA.compiler_options(k)
            inl = (; always_inline = true)
            @testset "$make" for make in (
                    Exec._kernel!, Exec._batched_kernel!, Exec._kernel_cart!,
                    Schedule._workgroups!,
                )
                for (k, opts) in (
                        # a dynamic workgroup, a static one, and a static ndrange too
                        make(b) => inl,
                        make(b, 64) => (; maxthreads = 64, inl...),
                        make(b, (64, 2)) => (; maxthreads = 128, inl...),
                        make(b, 256, 1024) => (; maxthreads = 256, inl...),
                        make(b, (64, 1), (128, 128)) => (; maxthreads = 64, inl...),
                    )
                    @test options(k) === opts
                    bytes(k)
                    @test bytes(k) == 0
                end
            end
            # another kernel keeps CUDA.jl's options
            @test options(CP.recenter_kernel!(b)) === (;)
            @test options(CP.recenter_kernel!(b, 64)) === (; maxthreads = 64)
            ext = Base.get_extension(CP.LatticeFields, :LatticeFieldsCUDAExt)
            ours(p) = any(m -> m.name === :compiler_options, p)
            @test isempty(
                filter(ours, Test.detect_ambiguities(KA, CUDA, CUDA.CUDACore, ext))
            )
        end
    end
end

@testitem "LatticeFieldsCUDAExt: the per-site kernels have no stack in PTX" setup = [
    CudaInlineSetup,
] tags = [:potts, :cuda_ir] begin
    @testset "LatticeFieldsCUDAExt: the per-site kernels have no stack in PTX" begin
        if !cuda_compiles()
            @test_skip "CUDA.jl, or a CUDA compiler for it, is not in this environment"
        else
            dims = (202, 202)
            k = Exec._batched_kernel!(CUDA.CUDABackend())
            @testset "$name" for (name, args) in merks_launches(dims)
                _, tt = kernel_types(k, cuda_args(args), dims)
                ir, ptx = cuda_ir(k, tt)
                @test writes(ir)
                @test slots(ir) == 0 skip = BOUNDS
                @test !occursin("__local_depot", ptx) skip = BOUNDS
            end
        end
    end
end

@testitem "LatticeFieldsCUDAExt: the stack of the solvers' workgroup kernels" setup = [
    CudaInlineSetup,
] tags = [:potts, :cuda_ir] begin
    using PottsDynamics: LatticeMultigrid, LatticePCG
    @testset "$(nameof(typeof(alg)))" for alg in (LatticePCG(), LatticeMultigrid())
        launches = workgroup_launches(alg)
        @test length(launches) >= 4
        if !cuda_compiles()
            @test_skip "CUDA.jl, or a CUDA compiler for it, is not in this environment"
        else
            k = Schedule._workgroups!(CUDA.CUDABackend(), 256)
            depot = r"__local_depot\d+\[(\d+)\]"
            stack(ptx) = sum(m -> parse(Int, m[1]), eachmatch(depot, ptx); init = 0)
            @testset "$name" for (name, args) in launches
                _, tt = workgroup_types(k, cuda_args(args))
                _, ptx = cuda_ir(k, tt)
                @test !occursin(".f64", ptx)
                # (two bodies keep a stack of their own when they are inlined)
                name in ("bottom", "finish.1") || @test stack(ptx) == 0 skip = BOUNDS
                # the control: without the option its calls take arguments through the stack
                _, called = cuda_ir(k, tt; options = (; maxthreads = 256))
                @test stack(ptx) < stack(called) skip = BOUNDS
            end
        end
    end
end
