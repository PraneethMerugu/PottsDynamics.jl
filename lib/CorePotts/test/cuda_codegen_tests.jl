# The compiler options of the sweep's kernels on CUDA (`CorePottsCUDAExt`). The choice of
# the code generator is a function without CUDA.jl, so the host checks every branch; the
# methods themselves need CUDA.jl, and those for a kernel's device need a GPU.

@testitem "CUDA: the code generator of the sweep's kernels" tags = [:corepotts] begin
    module Codegen
    include(joinpath(@__DIR__, "..", "ext", "cuda_codegen.jl"))
    end
    codegen = Codegen._sweep_codegen
    # any `default` comes back unchanged
    for default in (:nvptx, :nvvm, :other)
        # below `sm_86` with a compiler of 13.5 or later (`ptxas` reports a patch version)
        for cap in (v"5.0", v"7.0", v"7.5", v"8.0"), ver in (v"13.5", v"13.5.79", v"14.0")
            @test codegen(cap, ver, default, false) === :nvvm
            # the user's `codegen` preference holds here too
            @test codegen(cap, ver, default, true) === default
        end
        # `sm_86` and later: CUDA.jl's default
        for cap in (v"8.6", v"8.7", v"8.9", v"9.0", v"10.0", v"12.0"),
                ver in (v"12.9", v"13.4.92", v"13.5.79", v"14.0"), chosen in (false, true)

            @test codegen(cap, ver, default, chosen) === default
        end
        # an older compiler: CUDA.jl's `:nvvm` would throw
        for cap in (v"7.5", v"8.0"), ver in (v"11.8", v"12.9", v"13.0", v"13.4.92"),
                chosen in (false, true)

            @test codegen(cap, ver, default, chosen) === default
        end
    end
    @test @inferred(codegen(v"7.5", v"13.5.79", :nvptx, false)) === :nvvm
    n(cap, ver, default) = @allocated codegen(cap, ver, default, false)
    for cap in (v"7.5", v"8.9")
        n(cap, v"13.5.79", :nvptx)
        @test n(cap, v"13.5.79", :nvptx) == 0
    end
end

@testitem "CUDA: the compiler options of the phase kernels" setup = [CP_gpu] tags = [
    :corepotts, :gpu, :device, :gpu_only,
] begin
    if PottsDevices.device_name() == "cuda"
        CUDA = PottsDevices.device_package()
        KA = CorePotts.KernelAbstractions
        b = CUDA.CUDABackend()
        solo = CorePotts.block_kernel!(b)
        batched = CorePotts.batched_phase_kernel!(b)
        ext = Base.get_extension(CorePotts, :CorePottsCUDAExt)
        opts = @inferred KA.compiler_options(solo)      # one type on every device
        @test typeof(opts) === @NamedTuple{maxthreads::Int, codegen::Symbol}
        @test opts.maxthreads == 512
        old_device = CUDA.capability(CUDA.device()) < v"8.6"
        codegen = if old_device && CUDA.compiler_version() >= v"13.5" && !ext.CODEGEN_CHOSEN
            :nvvm
        else
            CUDA.CUDACore.default_codegen
        end
        @test opts.codegen === codegen
        # every kernel that runs the sweep has the same generator
        @test KA.compiler_options(batched) ===
            (; maxthreads = 512, codegen, always_inline = true)
        @test KA.compiler_options(CorePotts.batched_mcs_kernel!(b)) ===
            (; maxthreads = 512, codegen, always_inline = true)
        others = map(
            k -> k(b), (
                CorePotts.fused_mcs_kernel!, CorePotts.serial_kernel!,
                CorePotts.batched_serial_kernel!,
            )
        )
        for k in others
            @test KA.compiler_options(k) === (; codegen, always_inline = true)
        end
        # They run at every launch. The function is an argument: `KA` is a global that is
        # not constant here, and a lookup through it allocates.
        bytes(f::F, k) where {F} = @allocated f(k)
        for k in (solo, batched, others...)
            bytes(KA.compiler_options, k)
            @test bytes(KA.compiler_options, k) == 0
        end
        # a static workgroup keeps CUDA.jl's own bound
        @test KA.compiler_options(CorePotts.block_kernel!(b, 256)) === (; maxthreads = 256)
        @test isempty(Test.detect_ambiguities(ext))
    else
        @test_skip "the options are those of CUDA"
    end
end
