# Two-sided face coefficients (`DivKGrad(:face)`) on a device (POTTS_GPU = rocm | cuda |
# metal), Float32: the device run equals the host's, and the totals hold.

@testsetup module LP_face_device
include("shared/face.jl")
const pgpu = lowercase(get(ENV, "POTTS_GPU", ""))
if pgpu == "metal"
    using Metal: Metal
    const PDEV = Metal.MetalBackend()
elseif pgpu == "cuda"
    using CUDA: CUDA
    isdefined(Main, :CUDANoFMA) || Base.include(
        Main, joinpath(@__DIR__, "..", "..", "..", "test", "shared", "cuda_no_fma.jl")
    )
    const PDEV = CUDA.CUDABackend()
else
    using AMDGPU: AMDGPU
    const PDEV = AMDGPU.ROCBackend()
end
include("shared/export_all.jl")
end

@testitem "face coefficients on a device" setup = [LP_face_device] tags = [
    :latticepde, :device, :gpu_only,
] begin
    h = 0.5
    plain(c, o, κ) = DivKGrad(:face)(gate(o, κ), c)
    biased(c, o, κ) = DivKGrad(:face)(gate(o, κ), bias(o, κ), c)
    @testset "$(length(dims))D, $name, periodic = $per, $(nameof(typeof(alg)))" for
        (dims, per) in (((24, 20), true), ((12, 10, 8), false)),
            (name, rhs, vals) in (
                ("closed membrane", plain, [P => zeros(3, 3)]),
                ("bias", biased, [P => PM, B => BM]),
            ),
            alg in (ExplicitEuler(), BackwardEuler())

        sys = facesystem(rhs, dims, h, [Dc, h_, P, B]; per)
        run(backend) = final(
            solve(faceproblem(sys, dims; T = Float32, backend, vals), alg; dt = 0.1f0), dims
        )
        ud, uh, u0, o = run(PDEV), run(KernelAbstractions.CPU()), rough(dims), cells(dims)
        @test ud ≈ uh rtol = (alg isa ExplicitEuler ? 1.0e-6 : 1.0e-4)
        @test sum(ud) ≈ sum(u0) rtol = 1.0e-5
        if name == "closed membrane"
            @test celltotals(ud, o) ≈ celltotals(u0, o) rtol = 1.0e-5
            @test maximum(abs, ud .- u0) > 0.05
        end
    end
    # a steady state behind a biased membrane
    dims = (24, 20)
    st = facesystem(
        (c, o, κ) -> biased(c, o, κ) - kd * c + sc * (o == 1), dims, h,
        [Dc, h_, kd, sc, P, B]; steady = true
    )
    A = facematrix(dims, true, h, siteK(cells(dims), 0.1, h, PM), siteb(cells(dims), BM))
    us = final(
        solve(
            faceproblem(st, dims; T = Float32, backend = PDEV, vals = [P => PM, B => BM]),
            QuasiSteady(); dt = 1.0f0
        ), dims
    )
    @test vec(us) ≈ (0.2I - A) \ vec(0.3 .* (cells(dims) .== 1)) rtol = 1.0e-4
end
