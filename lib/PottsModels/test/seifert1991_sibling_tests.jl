# The sibling of `SeifertVesicle` (see siblings_tests.jl): vesicles on a hexagonal lattice
# with a bending modulus for each cell, held by a line tension instead of a contour length.
# It is built from public primitives only.

@testsetup module SeifertSiblingSetup
include(joinpath(@__DIR__, "shared", "common.jl"))
include(joinpath(@__DIR__, "shared", "selfcheck.jl"))
@potts_model HexVesicles begin
    @kinds medium vesicle
    @parameters begin
        A₀ = 400.0
        γ = 0.5
        T = 3.0
    end
    @variables stiffness(cell) = 0.0
    @lattice Lattice(
        (90, 50); geometry = Hexagonal(), boundary = Periodic(), neighborhood = Hex(2)
    )
    @neighborhoods proposal = Hex(1)
    @energy begin
        Volume(vesicle; target = A₀, strength = 0.5)
        contacts(; per_length = true) => γ
        PottsDynamics.Bending(vesicle; modulus = stiffness, reach = 5)
    end
    @constraint connectivity(vesicle; rule = Simple())
    @observed contour(cell) ~ surface(; per_length = true)
    @sweep Metropolis(; temperature = T)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "SeifertVesicle sibling: a modulus for each vesicle" setup = [
    SeifertSiblingSetup,
] tags = [:pottsmodels, :core] begin
    σ = zeros(Int32, 90, 50)
    for (c, x0) in enumerate((24, 68)), y in 1:50, x in 1:90
        (x - x0)^2 + (x - x0) * (y - 25) + (y - 25)^2 <= 127 && (σ[x, y] = c)
    end
    op = [ownership => σ, kind => [:vesicle, :vesicle], :stiffness => [0.0, 20.0]]
    sys = HexVesicles(; name = :h)
    prob = PottsProblem(sys, op, (0, 6000); seed = 1)
    @test selfcheck(prob) < 1.0e-9
    sol = solve(prob, SequentialCPM(); saveat = 1000:100:6000, save_start = false)
    # the contour of the stiff vesicle is smoother at the same area
    lengths = sol[sys.contour]
    length_of(c) = mean(
        l[c] / sqrt(u.cell.volume[c]) for (l, u) in zip(lengths, sol.u)
    )
    @test length_of(2) < 0.97 * length_of(1)
end
