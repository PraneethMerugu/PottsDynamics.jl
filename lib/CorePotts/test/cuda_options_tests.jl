# The compiler options of the kernels on CUDA (`CorePottsCUDAExt`), without a GPU. No test
# environment lists CUDA.jl (test/README.md), so the item runs only where it was added.

@testitem "compiler options of the kernels on CUDA" tags = [:corepotts, :sciml] begin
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
            inlined = (; always_inline = true)
            capped = (; maxthreads = 512, always_inline = true)
            expected = [
                CP.block_kernel! => capped, CP.batched_phase_kernel! => capped,
                CP.fused_mcs_kernel! => inlined, CP.batched_mcs_kernel! => inlined,
                CP._alloc_count! => inlined, CP._alloc_spine! => inlined,
                CP._alloc_compact! => inlined, CP._walk_regions! => inlined,
                CP._walk_boxes! => inlined, CP._walk_pass1! => inlined,
                CP._walk_pass2! => inlined, CP._walk_fold! => inlined,
                CP._walk_join! => inlined, CP._walk_label! => inlined,
                CP._replica_probe! => inlined,
                # not listed in the extension: CUDA.jl's own options
                CP.recenter_kernel! => (;), CP._groupsize_probe! => (;),
            ]
            bytes(k) = @allocated KA.compiler_options(k)
            @testset "$kernel" for (kernel, options) in expected
                k = kernel(b)
                @test (@inferred KA.compiler_options(k)) === options
                bytes(k)
                @test bytes(k) == 0
                # a static workgroup keeps CUDA.jl's `maxthreads`, its size
                own = (; maxthreads = 128)
                static = isempty(options) ? own : (; own..., inlined...)
                for s in (kernel(b, (64, 2)), kernel(b, (64, 2), (128, 128)))
                    @test (@inferred KA.compiler_options(s)) === static
                end
            end

            ext = Base.get_extension(CP, :CorePottsCUDAExt)
            pairs = Test.detect_ambiguities(KA, CUDA.CUDACore, CP, ext; recursive = true)
            @test isempty(filter(p -> any(m -> m.name === :compiler_options, p), pairs))
            @test isempty(Test.detect_ambiguities(ext))

            # the occupancy query compiles the kernel that a launch runs
            k = options_probe!(b)
            query = compiled(() -> CP._concurrent_groups(b, k, 64, 1.0f0))
            launch = compiled(() -> k(1.0f0; ndrange = 64, workgroupsize = 64))
            @test query.tt === launch.tt
            @test query.options === PROBE_OPTIONS
            @test launch.options[keys(PROBE_OPTIONS)] === PROBE_OPTIONS
        end
    end
end
