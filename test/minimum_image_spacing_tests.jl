# `minimum_image` on a lattice with `spacing ≠ 1`. `position` and `direction` are the
# lattice coordinates times the spacing, so their differences repeat after
# `spacing[k] * dims[k]`. `centroid`, `separation` and `displacement` count sites, so theirs
# repeat after `dims[k]`. The oracles below count neighbor offsets in integers.

@testsetup module MinimumImageSpacingSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

# `gₖ`: the summed displacements to the unlike neighbors, at every site. `cd`: a centroid
# difference across the seam of axis 1, and `sep` the same from `separation`. `off`: the
# offset of a site from its cell's centroid, in physical lengths. `err`: the largest
# difference, over the accepted copies, of a wrapped position difference from `direction`.
@potts_model MISpacing begin
    @structural_parameters begin
        dims = (20, 12)
        h = nothing
        boundary = Periodic()
        hx = 1.0
    end
    @kinds medium A
    @variables begin
        g1(site) = 0.0
        g2(site) = 0.0
        g3(site) = 0.0
        off(site) = 0.0
        start(site) = minimum_image(position[1] - 1.0, 1)
        cd(cell) = 0.0
        sep(cell) = 0.0
        err(cell) = 0.0
    end
    @lattice Lattice(dims; boundary, spacing = h, neighborhood = Moore(1))
    @energy begin
        cells => 2.0 * (volume - 16.0)^2
        contacts => 1.0 * (owner != neighbor_owner)
    end
    @on_copy err[new] ~ max(
        err[new],
        abs(minimum_image(position[target][1] - position[source][1], 1) - direction[1]),
        abs(minimum_image(position[target][2] - position[source][2], 2) - direction[2])
    )
    @after_mcs begin
        g1 ~ sum(
            minimum_image(position[n][1] - position[1], 1)
                for n in Moore(1)(site) if owner[n] != owner
        )
        g2 ~ sum(
            minimum_image(position[n][2] - position[2], 2)
                for n in Moore(1)(site) if owner[n] != owner
        )
        off ~ ifelse(
            owner > 0, minimum_image(position[1] - hx * centroid(owner, 1), 1), 0.0
        )
        cd ~ minimum_image(centroid(1) - centroid(3 - id, 1), 1)
        sep ~ separation(id, 3 - id)[1]
    end
    if length(dims) == 3
        @after_mcs g3 ~ sum(
            minimum_image(position[n][3] - position[3], 3)
                for n in Moore(1)(site) if owner[n] != owner
        )
    end
    @observed begin
        from_first ~ position[1] - 1.0
        wrapped ~ minimum_image(from_first, 1) * (owner >= 0)
    end
    @sweep Metropolis(; temperature = 4.0)
end

# two cells: 1 across the seam of every periodic axis, 2 inside
function mi_sigma(dims, periodic)
    σ = zeros(Int32, dims)
    seam(d) = periodic[d] ? [dims[d] - 1, dims[d], 1, 2] : [1, 2, 3, 4]
    r = ntuple(seam, length(dims))
    σ[r...] .= 1
    σ[ntuple(d -> 5:7, length(dims))...] .= 2
    return σ
end

function mi_problem(dims, h, periodic; T = Float64, tspan = (0, 5))
    boundary = map(p -> p ? Periodic() : Closed(), periodic)
    sys = MISpacing(; name = :mi, dims, h, boundary, hx = h === nothing ? 1.0 : h[1])
    σ = mi_sigma(dims, periodic)
    return PottsProblem(sys, [ownership => σ, kind => [:A, :A]], tspan; T, seed = 3)
end

# the sum of the physical offsets to the unlike Moore neighbors, from integer offsets
function mi_oracle(σ, h, periodic)
    N = ndims(σ)
    g = [zeros(size(σ)) for _ in 1:N]
    for I in CartesianIndices(σ), o in Iterators.product(ntuple(_ -> -1:1, N)...)
        y = ntuple(N) do d
            periodic[d] ? mod1(I[d] + o[d], size(σ, d)) : I[d] + o[d]
        end
        checkbounds(Bool, σ, y...) || continue
        σ[y...] == σ[I] && continue
        foreach(d -> g[d][I] += o[d] * h[d], 1:N)
    end
    return g
end

# d wrapped by the period P (`nothing`: a closed axis)
mi_wrap(d, P) = P === nothing ? d : d - P * round(d / P)

# every value of the final state `u` against its oracle
function mi_check(prob, u, h, periodic; atol)
    hs = something(h, map(_ -> 1.0, periodic))
    σ = Array(u.ownership)
    g = mi_oracle(σ, hs, periodic)
    N = ndims(σ)
    for d in 1:N
        @test isapprox(Array(getfield(u.site, (:g1, :g2, :g3)[d])), g[d]; atol)
    end
    # copies crossed a periodic face or not: the wrapped difference is `direction`
    @test maximum(Array(u.cell.err)[1:2]) <= atol
    # centroid differences stay in sites at any spacing
    @test all(>(0), Array(u.cell.volume)[1:2])
    @test isapprox(Array(u.cell.cd)[1:2], Array(u.cell.sep)[1:2]; atol)
    # the offset from the centroid, from the sites alone: a circular mean on a periodic axis
    n1 = size(σ, 1)
    P = periodic[1] ? n1 : nothing
    o = zeros(size(σ))
    for c in 1:2
        I = findall(==(c), σ)
        x0 = I[1][1]
        m = x0 + sum(i -> mi_wrap(i[1] - x0, P), I) / length(I)
        foreach(i -> o[i] = hs[1] * mi_wrap(i[1] - m, P), I)
    end
    @test isapprox(Array(u.site.off), o; atol)
    return nothing
end

const MI_2D = (20, 12)
const MI_3D = (12, 11, 9)
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "minimum_image with spacing: position and centroid differences in 2D" setup = [
    MinimumImageSpacingSetup,
] tags = [:potts, :ref_helpers] begin
    @testset "h = $h, periodic = $periodic, $T" for h in (
                nothing, (0.5, 0.5), (2.0, 2.0), (0.5, 2.0), (0.3, 0.7),
            ), periodic in ((true, true), (true, false), (false, false)),
            T in (Float64, Float32)

        prob = mi_problem(MI_2D, h, periodic; T)
        u = solve(prob, SequentialCPM()).u[end]
        @test eltype(u.site.g1) === T
        mi_check(prob, u, h, periodic; atol = T === Float64 ? 1.0e-11 : 1.0e-4)
        # a default and an @observed that read `position`
        hx = h === nothing ? 1.0 : h[1]
        x = [mi_wrap(hx * i - 1.0, periodic[1] ? 20 * hx : nothing) for i in 1:20]
        @test Array(prob.u0.site.start)[:, 1] ≈ x
        @test observe(prob, :wrapped, u)[:, 1] ≈ x
    end
end

@testitem "minimum_image with spacing: 3D" setup = [MinimumImageSpacingSetup] tags = [
    :potts, :ref_helpers,
] begin
    @testset "h = $h, periodic = $periodic" for (h, periodic) in (
            ((0.5, 0.5, 0.5), (true, true, true)), ((0.5, 1.0, 2.0), (true, false, true)),
        )
        prob = mi_problem(MI_3D, h, periodic; tspan = (0, 2))
        u = solve(prob, SequentialCPM()).u[end]
        mi_check(prob, u, h, periodic; atol = 1.0e-11)
    end
end

@testitem "minimum_image with spacing: the period in the generated code" setup = [
    MinimumImageSpacingSetup,
] tags = [:potts, :ref_helpers] begin
    lat = CorePotts.Lattice((20, 12); boundary = (Periodic(), Closed()))
    ctx = (; lattice = lat, spacing = (0.5f0, 2.0f0))
    wrap(d, k) = PottsDynamics._minimum_image_physical(Float32, ctx, d, k)
    @test wrap(9.5f0, 1) === -0.5f0                  # the period is 20 × 0.5
    @test wrap(5.0f0, 1) === 5.0f0                   # a tie keeps d
    @test wrap(-5.0f0, 1) === -5.0f0
    @test wrap(23.0f0, 2) === 23.0f0                 # a closed axis
    @test wrap(9, 1) === -1.0f0                      # an integer in T
    # unit spacing, written or not, generates the code it did before
    code(h) = string(
        PottsDynamics.generated_code(MISpacing(; name = :c, h, boundary = Periodic()))
    )
    @test !occursin("_minimum_image_physical", code(nothing))
    @test !occursin("_minimum_image_physical", code((1.0, 1.0)))
    @test occursin("_minimum_image_physical", code((0.5, 0.5)))
    # a centroid difference in the same model still wraps in sites
    @test occursin("_minimum_image_axis", code((0.5, 0.5)))
end

@testitem "minimum_image with spacing: a warm step allocates nothing" setup = [
    MinimumImageSpacingSetup,
] tags = [:potts, :ref_helpers] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    function warm_bytes(alg)
        prob = mi_problem(MI_2D, (0.5, 2.0), (true, true); tspan = (0, 1000))
        integ = init(prob, alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:3)
        call() = (step!(integ); nothing)
        call()
        return minimum(call_allocated(call) for _ in 1:5)
    end
    @test warm_bytes(SequentialCPM()) == 0
    @test warm_bytes(CheckerboardCPM()) == 0
end

@testitem "minimum_image with spacing on the device (PottsDevices)" setup = [
    MinimumImageSpacingSetup,
] tags = [:potts, :ref_helpers, :device] begin
    if PottsDevices.on_device()
        backend = PottsDevices.device_backend()
        @testset "h = $h, periodic = $periodic" for (dims, h, periodic) in (
                (MI_2D, (0.5, 0.5), (true, true)), (MI_2D, (0.5, 2.0), (true, false)),
                (MI_3D, (0.5, 1.0, 2.0), (true, false, true)),
            )
            prob = mi_problem(dims, h, periodic; T = Float32, tspan = (0, 2))
            u = solve(prob, CheckerboardCPM(); backend).u[end]
            mi_check(prob, u, h, periodic; atol = 1.0e-4)
        end
    else
        @test_skip "device (POTTS_GPU=metal|rocm)"
    end
end
