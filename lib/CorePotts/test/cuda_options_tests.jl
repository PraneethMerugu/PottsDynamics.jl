# The compiler options of the kernels on CUDA (`CorePottsCUDAExt`), without a GPU. The list
# of the kernels is checked everywhere. No test environment lists CUDA.jl (test/README.md),
# so the options are checked only where it was added.

@testsetup module CP_cuda_kernels
using CorePotts: CorePotts
const CP = CorePotts
# compiled with `always_inline`, and their `maxthreads` with a dynamic workgroup
const INLINED_KERNELS = Dict(
    :fused_mcs_kernel! => nothing, :batched_phase_kernel! => 512,
    :batched_mcs_kernel! => 512, :serial_kernel! => nothing,
    :batched_serial_kernel! => nothing, :batched_recenter_kernel! => nothing,
    :_alloc_count! => nothing, :_alloc_spine! => nothing, :_alloc_compact! => nothing,
    :_walk_regions! => nothing, :_walk_boxes! => nothing, :_walk_pass1! => nothing,
    :_walk_pass2! => nothing, :_walk_fold! => nothing, :_walk_join! => nothing,
    :_walk_label! => nothing,
    :_lc_cells! => nothing, :_lc_rules! => nothing, :_lc_slots! => nothing,
    :_lc_before! => nothing, :_lcc_stage! => nothing, :_replica_probe! => nothing,
    :_cv_prepare! => nothing, :_cv_middle! => nothing, :_cv_pre! => nothing,
    :_cv_wpart! => nothing, :_cv_cells! => nothing, :_cv_mark! => nothing,
    :_cv_root! => nothing, :_cv_tail! => nothing,
    :observe_kernel! => nothing, :batch_stop_kernel! => nothing,
    :batch_terminate_kernel! => nothing,
)
# not compiled with `always_inline`, and why
const EXEMPT_KERNELS = Dict(
    :block_kernel! => "no call is left: the PTX is the same with it",
    :recenter_kernel! => "16 bytes of stack with and without it",
    :_groupsize_probe! => "one store: no call, no stack",
    :handoff_kernel! => "empty",
)
# every `@kernel` of CorePotts: KernelAbstractions names its device function `gpu_<name>`
function kernel_names()
    all_names = filter(n -> startswith(string(n), "gpu_"), names(CP; all = true))
    return Set(Symbol(chopprefix(string(n), "gpu_")) for n in all_names)
end
# the same from the source
function source_kernels()
    found = Set{Symbol}()
    for (dir, _, files) in walkdir(pkgdir(CP, "src")), file in files
        endswith(file, ".jl") || continue
        source = read(joinpath(dir, file), String)
        for m in eachmatch(r"^@kernel\b.*?function (\w+!?)\("m, source)
            push!(found, Symbol(m[1]))
        end
    end
    return found
end
export INLINED_KERNELS, EXEMPT_KERNELS, kernel_names, source_kernels
end

@testitem "every kernel is inlined on CUDA or exempt" setup = [CP_cuda_kernels] tags = [
    :corepotts, :sciml,
] begin
    @testset "every kernel is inlined on CUDA or exempt" begin
        inlined, exempt = Set(keys(INLINED_KERNELS)), Set(keys(EXEMPT_KERNELS))
        @test kernel_names() == source_kernels()
        @test isempty(intersect(inlined, exempt))
        # a new kernel: into `InlinedFunction` of CorePottsCUDAExt and `INLINED_KERNELS`,
        # or into `EXEMPT_KERNELS` with its reason
        @test isempty(setdiff(kernel_names(), inlined, exempt))
        @test isempty(setdiff(union(inlined, exempt), kernel_names()))
    end
end

@testitem "compiler options of the kernels on CUDA" setup = [CP_cuda_kernels] tags = [
    :corepotts, :sciml,
] begin
    using CorePotts, Test
    using KernelAbstractions: KernelAbstractions, @index, @kernel
    const CP, KA = CorePotts, KernelAbstractions
    const ID = Base.identify_package("CUDA")
    const CUDA = ID === nothing ? nothing : Base.require(ID)

    @kernel function options_probe!(x)
        i = @index(Global, Linear)
    end
    # what `cufunction` is asked to compile for the kernel above
    struct Compiled <: Exception
        tt::Type
        options::NamedTuple
    end
    if CUDA !== nothing
        @eval begin
            const PROBE_OPTIONS = (; maxthreads = 320, always_inline = true)
            KA.compiler_options(
                ::KA.Kernel{
                    CUDA.CUDABackend, KA.NDIteration.DynamicSize,
                    KA.NDIteration.DynamicSize, typeof(gpu_options_probe!),
                }
            ) = PROBE_OPTIONS
            CUDA.cufunction(::typeof(gpu_options_probe!), tt::Type; kwargs...) =
                throw(Compiled(tt, values(kwargs)))
        end
    end
    compiled(f) = try
        f()
        nothing
    catch err
        err isa Compiled || rethrow()
        err
    end

    @testset "compiler options of the kernels on CUDA" begin
        if CUDA === nothing
            @test_skip "CUDA.jl is not in the test environment"
        else
            b = CUDA.CUDABackend()
            bytes(k) = @allocated KA.compiler_options(k)
            size = (; maxthreads = 128)
            inline = (; always_inline = true)
            @testset "$name" for name in sort!(collect(kernel_names()))
                kernel = getfield(CP, name)
                listed = haskey(INLINED_KERNELS, name)
                # the options of `block_kernel!` depend on the device: they are checked on
                # one in cuda_codegen_tests.jl
                if name !== :block_kernel!
                    bound = get(INLINED_KERNELS, name, nothing)
                    limit = bound === nothing ? (;) : (; maxthreads = bound)
                    k = kernel(b)
                    @test (@inferred KA.compiler_options(k)) ===
                        (listed ? (; limit..., inline...) : limit)
                    bytes(k)
                    @test bytes(k) == 0
                end
                # a static workgroup keeps CUDA.jl's `maxthreads`, its size
                for s in (kernel(b, (64, 2)), kernel(b, (64, 2), (128, 128)))
                    @test (@inferred KA.compiler_options(s)) ===
                        (listed ? (; size..., inline...) : size)
                end
            end

            @test KA.compiler_options(CP.batched_phase_kernel!(b)) ===
                (; maxthreads = 512, always_inline = true)

            ext = Base.get_extension(CP, :CorePottsCUDAExt)
            pairs = Test.detect_ambiguities(KA, CUDA.CUDACore, CP, ext; recursive = true)
            @test isempty(filter(p -> any(m -> m.name === :compiler_options, p), pairs))
            @test isempty(Test.detect_ambiguities(ext))

            # the occupancy query compiles the kernel that a launch runs, with all of its
            # options: those of the kernel and those of the backend
            @testset "occupancy query, $kw" for kw in (
                    (;), (; fastmath = true), (; always_inline = true), (; rdc = true),
                )
                k = options_probe!(CUDA.CUDABackend(; kw...))
                query = compiled(() -> CP._concurrent_groups(k.backend, k, 64, 1.0f0))
                launch = compiled(() -> k(1.0f0; ndrange = 64, workgroupsize = 64))
                @test query.tt === launch.tt
                @test query.options === launch.options
                @test query.options[keys(PROBE_OPTIONS)] === PROBE_OPTIONS
                @test query.options[keys(kw)] === kw
            end
        end
    end
end
