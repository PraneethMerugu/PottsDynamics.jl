# The compiler options of the kernels on CUDA (`CorePottsCUDAExt`), without a GPU. The list
# of the kernels is checked everywhere. No test environment lists CUDA.jl (test/README.md),
# so the options are checked only where it was added.

@testsetup module CP_cuda_kernels
using CorePotts: CorePotts
const CP = CorePotts
# compiled with `always_inline`
const INLINED_KERNELS = Set(
    (
        :fused_mcs_kernel!, :batched_phase_kernel!, :batched_mcs_kernel!,
        :serial_kernel!, :batched_serial_kernel!, :batched_recenter_kernel!,
        :_alloc_count!, :_alloc_spine!, :_alloc_compact!, :_walk_regions!, :_walk_boxes!,
        :_walk_pass1!, :_walk_pass2!, :_walk_fold!, :_walk_join!, :_walk_label!,
        :_lc_cells!, :_lc_rules!, :_lc_slots!, :_lc_before!, :_lcc_stage!,
        :_lcc_race!, :_replica_probe!, :_cv_prepare!, :_cv_middle!, :_cv_pre!, :_cv_wpart!,
        :_cv_cells!, :_cv_mark!, :_cv_root!, :_cv_tail!, :_pair_compact!,
        :observe_kernel!, :batch_stop_kernel!, :batch_terminate_kernel!,
        :cell_sites_kernel!, :batched_cell_sites_kernel!,
    )
)
# the kernels of the sweep: their code generator depends on the compiler of the driver
const SWEEP_KERNELS = Set(
    (
        :block_kernel!, :fused_mcs_kernel!, :batched_phase_kernel!, :batched_mcs_kernel!,
        :serial_kernel!, :batched_serial_kernel!,
    )
)
# not compiled with `always_inline`, and why
const EXEMPT_KERNELS = Dict(
    :block_kernel! => "no call is left: the PTX is the same with it",
    :recenter_kernel! => "16 bytes of stack with and without it",
    :_groupsize_probe! => "one store: no call, no stack",
    :handoff_kernel! => "empty",
    :walk_kernel! => "the CPU's phase only (`_phase_kernels`)",
    :walk_serial_kernel! => "the CPU's serial pass only (`_phase_kernels`)",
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
export INLINED_KERNELS, SWEEP_KERNELS, EXEMPT_KERNELS, kernel_names, source_kernels
end

@testitem "every kernel is inlined on CUDA or exempt" setup = [CP_cuda_kernels] tags = [
    :corepotts, :sciml,
] begin
    @testset "every kernel is inlined on CUDA or exempt" begin
        inlined, exempt = INLINED_KERNELS, Set(keys(EXEMPT_KERNELS))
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
                listed = name in INLINED_KERNELS
                # checked on a device, in cuda_codegen_tests.jl
                name in SWEEP_KERNELS && continue
                k = kernel(b)
                @test (@inferred KA.compiler_options(k)) === (listed ? inline : (;))
                bytes(k)
                @test bytes(k) == 0
                # a static workgroup keeps CUDA.jl's `maxthreads`, its size
                for s in (kernel(b, (64, 2)), kernel(b, (64, 2), (128, 128)))
                    @test (@inferred KA.compiler_options(s)) ===
                        (listed ? (; size..., inline...) : size)
                end
            end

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
