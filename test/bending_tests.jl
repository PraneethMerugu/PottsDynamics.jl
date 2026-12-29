# The 2D bending energy: the weight tables of `BendingPair(reach)`, and
# `Bending(kinds…; modulus, reach)`, the energy B∮κ² ds of each cell, against a sum over the
# bonds of each cell written here with its own copy of the tables.

@testsetup module BendingSetup
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
using PottsDynamics
using PottsDynamics: PottsDynamics, CorePotts, BendingPair
using LinearAlgebra: Symmetric, eigvals

const GEOMETRY = (; square = Square(), hex = Hexagonal())
const TABLES = ((:square, 5), (:square, 6), (:hex, 5))
const SQUARE_CLASSES = [
    (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (3, 3),
    (4, 2), (4, 3), (5, 0), (5, 1), (5, 2), (4, 4), (5, 3), (6, 0),
]
const SQUARE_5 = [
    -0.0061691, 0.019884, 0.0050785, 0.0621993, 0.0555034, 0.0335502, 0.0418016, 0.0767808,
    0.0475973, -0.0242905, -0.0012952, -0.0533807, -0.062713, -0.0531937,
]
const SQUARE_6 = [
    0.0056989, 0.013825, 0.0122458, 0.0238443, 0.0226587, 0.0182894, 0.0218927, 0.0263218,
    0.0200952, 0.0116214, 0.0157772, 0.0109121, -0.0020284, 0.00596, -0.0113709, -0.0170393,
    -0.0237027, -0.0284946, -0.0313345,
]
const HEX_5 = Dict(
    zip(
        [1, 3, 4, 7, 9, 12, 13, 16, 19, 21, 25],
        [
            -0.0134644, 0.0478484, 0.0204081, 0.0440563, 0.0442696, 0.0244693, 0.0410324,
            0.036093, -0.0480446, -0.0336744, -0.0547421,
        ]
    )
)
"The squared length of the lattice offset (a, b)."
sq(geo, a, b) = geo === :hex ? a^2 + a * b + b^2 : a^2 + b^2
embedded(geo, a, b) = geo === :hex ? (a + b / 2, b * sqrt(3) / 2) : (float(a), float(b))
function weight(geo, reach, a, b)
    geo === :hex && return HEX_5[sq(geo, a, b)]
    k = findfirst(==((max(abs(a), abs(b)), min(abs(a), abs(b)))), SQUARE_CLASSES)
    return (reach == 5 ? SQUARE_5 : SQUARE_6)[k]
end
"The offsets of a table and their weights, as the relation stores them."
function bonds(geo, reach)
    return [
        (a, b, Float64(Float32(weight(geo, reach, a, b))))
            for a in (-2reach):(2reach) for b in (-2reach):(2reach)
            if 0 < sq(geo, a, b) <= reach^2
    ]
end

"The sum over the cells c of `B(c)` times the weights of the bonds that leave c."
function per_cell(B::F, σ, geo, reach) where {F}
    L = size(σ)
    e = 0.0
    for I in CartesianIndices(σ), (a, b, w) in bonds(geo, reach)
        c = σ[I]
        c == 0 && continue
        σ[mod1(I[1] + a, L[1]), mod1(I[2] + b, L[2])] == c || (e += B(c) * w)
    end
    return e
end

"A 6 × 6 tissue of 9 × 9 cells in medium."
function tissue()
    σ = zeros(Int32, 72, 72)
    for i in 0:5, j in 0:5
        σ[(9i + 10):(9i + 18), (9j + 10):(9j + 18)] .= 6i + j + 1
    end
    return σ
end

@potts_model BDPlain begin
    @structural_parameters geometry = Square()
    @kinds medium cell other
    @parameters begin
        λ = 1.0
        V₀ = 81.0
        T = 10.0
    end
    @lattice Lattice((72, 72); boundary = Periodic(), neighborhood = Moore(1), geometry)
    @energy begin
        cells(cell, other) => λ * (volume - V₀)^2
        contacts => 2.0
    end
    @sweep Metropolis(; temperature = T)
end
@potts_model BDBending begin
    @structural_parameters begin
        geometry = Square()
        reach = 5
    end
    @extend cell, other = base = BDPlain(; geometry)
    @parameters B = 75.0
    @energy Bending(cell; modulus = B, reach)
end
# the same energy written by hand
@potts_model BDWritten begin
    @extend cell, other = base = BDPlain()
    @parameters B = 75.0
    @neighborhoods bend = BendingPair(5)
    @energy contacts(bend) =>
        weight * (ifelse(kind == cell, B, 0.0) + ifelse(neighbor_kind == cell, B, 0.0))
end
# one term per kind, of two reaches
@potts_model BDTwo begin
    @extend cell, other = base = BDPlain()
    @parameters begin
        B = 75.0
        Bo = 40.0
    end
    @energy begin
        Bending(cell; modulus = B, reach = 5)
        Bending(other; modulus = Bo, reach = 6)
    end
end
@potts_model BDKinds begin
    @extend cell, other = base = BDPlain()
    @parameters Bk[kind] = [0.0, 75.0, 40.0]
    @energy Bending(cell, other; modulus = Bk[kind])
end
@potts_model BDCells begin
    @extend cell, other = base = BDPlain()
    @variables kb(cell) = 0.0
    @energy Bending(; modulus = kb)
end
@potts_model BDExtended begin
    @extend B, cell = bent = BDBending()
    @energy cells(cell) => 0.0 * B * volume
end
@potts_model BDDivide begin
    @extend B, cell = bent = BDBending()
    @divide cells(cell) Every(5) when = rand() < 0.3
end

const KINDS = [isodd(c) ? :cell : :other for c in 1:36]
"The model `M` on the tissue."
function on_tissue(
        M; σ = tissue(), kinds = fill(:cell, 36), op = Any[], tspan = (0, 40),
        T = Float64, track = (), kw...
    )
    return PottsProblem(
        M(; name = :m, kw...), [ownership => σ, PottsDynamics.kind => kinds, op...], tspan;
        seed = 1, T, track
    )
end
"The energy of the bending term of `prob` (modulus `B`) in state `u`."
bending(prob, u = prob.u0; off = [:B => 0.0]) =
    total_energy(prob, u) - total_energy(remake(prob; p = off), u)

"The exception of `f()`, unwrapped, or `nothing`."
function thrown(f::F) where {F}
    try
        f()
        return nothing
    catch e
        while e isa LoadError
            e = e.error
        end
        return e
    end
end

include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "bending: the weight tables" setup = [BendingSetup] tags = [
    :potts, :bending,
] begin
    using PottsDynamics
    using PottsDynamics: CorePotts, BendingPair
    @testset "$geo, reach $reach" for (geo, reach) in TABLES
        r = CorePotts.relation(
            BendingPair(reach), Lattice((40, 40); geometry = GEOMETRY[geo])
        )
        @test length(r) == Dict((:square, 5) => 80, (:square, 6) => 112, (:hex, 5) => 90)[
            (geo, reach),
        ]
        table = Dict((a, b) => w for (a, b, w) in bonds(geo, reach))
        @test length(table) == length(r)
        for k in 1:length(r)
            @test CorePotts.weight(r, k) === Float32(table[Tuple(Int.(r.offsets[k]))])
        end
        @test CorePotts.is_symmetric(r)
        @test CorePotts.radius(r) == (geo === :hex ? 5 : reach)
        # the mean tension and the modulus of a smooth wall (src/bending.jl)
        len(o) = hypot(embedded(geo, o...)...)
        site = geo === :hex ? sqrt(3) / 2 : 1.0
        W = map(1:length(r)) do k
            (len(Tuple(Int.(r.offsets[k]))), Float64(CorePotts.weight(r, k)))
        end
        @test abs(sum(w * l for (l, w) in W)) < 1.0e-5
        @test abs(-sum(w * l^3 for (l, w) in W) / (24π * site) - 1) < 1.0e-5
        # the tension of one direction of a wall, in units of B (docs: manual/energy.md)
        across(θ) = sum(1:length(r)) do k
            x = embedded(geo, Tuple(Int.(r.offsets[k]))...)
            Float64(CorePotts.weight(r, k)) * abs(x[1] * cos(θ) + x[2] * sin(θ))
        end / (2 * site)
        lo, hi = Dict(
            (:square, 5) => (-0.0095, 0.016), (:square, 6) => (-0.0049, 0.009),
            (:hex, 5) => (-0.0105, 0.0132),
        )[(geo, reach)]
        tensions = map(across, range(0, π; length = 7201))
        @test minimum(tensions) ≈ lo atol = 1.0e-4
        @test maximum(tensions) ≈ hi atol = 1.0e-4
        # discs: the mean over 100 centers of the energy at B = 1, against 2π / R
        function disc(R)
            s = 0.0
            for q in 1:100
                c = embedded(
                    geo, mod(0.7548776662q, 1) - 0.5, mod(0.569840291q, 1) - 0.5
                )
                inside(i, j) = sum(abs2, embedded(geo, i, j) .- c) <= R^2
                m = ceil(Int, 1.3R) + 1
                for i in (-m):m, j in (-m):m
                    inside(i, j) || continue
                    for ((a, b), w) in table
                        inside(i + a, j + b) || (s += w)
                    end
                end
            end
            return s / 100 / (2π / R)
        end
        expected = Dict(
            (:square, 5) => (1.02, 1.01, 1.04), (:square, 6) => (1.04, 1.02, 1.01),
            (:hex, 5) => (1.03, 1.02, 1.01),
        )[(geo, reach)]
        @test all(map((R, e) -> abs(disc(R) - e) < 0.012, (7, 10, 14), expected))
    end
end

@testitem "bending: the energy per cell and ΔH" setup = [BendingSetup] tags = [
    :potts, :bending,
] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    @testset "$geo, reach $reach" for (geo, reach) in TABLES
        prob = on_tissue(
            BDBending; reach, geometry = GEOMETRY[geo], track = (:energy_change,)
        )
        σ = tissue()
        full = per_cell(c -> 75.0, σ, geo, reach)
        # the sums of these Float32 weights are exact in Float64: equal to the last bit
        plain = remake(prob; p = [:B => 0.0, :λ => 0.0])
        bent = remake(prob; p = [:λ => 0.0])
        contact = total_energy(plain)
        @test contact == round(contact)
        @test total_energy(bent) - contact == full
        # a wall between two cells counts for both: twice the sum over the walls
        walls(σ) = sum(
            w for I in CartesianIndices(σ), (a, b, w) in bonds(geo, reach)
                if σ[I] != σ[mod1(I[1] + a, 72), mod1(I[2] + b, 72)]
        ) / 2
        solid = Int32.(σ .> 0)
        @test full ≈ 75 * (2walls(σ) - walls(solid)) rtol = 1.0e-10
        for alg in (SequentialCPM(), CheckerboardCPM())
            sol = solve(prob, alg; saveat = [0, 20, 40])
            @test Symbol(sol.retcode) === :Success
            dH = total_energy(prob, sol.u[end]) - total_energy(prob, sol.u[1])
            @test abs(sol.stats.accepted_energy_change - dH) < 1.0e-9
            u = sol.u[end]
            e = per_cell(c -> 75.0, Array(u.ownership), geo, reach)
            @test bending(prob, u) ≈ e rtol = 1.0e-10
            integ = init(prob, alg; save_everystep = false)
            foreach(_ -> step!(integ), 1:3)
            @test minimum(call_allocated(step!, integ) for _ in 1:5) == 0
        end
    end
end

# a pair that leaves a closed lattice is dropped: the energy of each end of a wall, without
# the tension of the wall (docs: manual/energy.md)
@testitem "bending: the ends of a wall on a closed lattice" setup = [BendingSetup] tags = [
    :potts, :bending,
] begin
    using PottsDynamics
    @potts_model BDClosed begin
        @structural_parameters dims = (180, 60)
        @kinds medium cell
        @lattice Lattice(dims; boundary = Closed(), neighborhood = Moore(1))
        @energy Bending(cell; modulus = 1.0, reach = 5)
        @sweep Metropolis(; temperature = 1.0)
    end
    for (dims, inside, normal, len, expected) in (
            ((180, 60), (x, y) -> x <= 90, (1.0, 0.0), 60.0, 0.9),
            ((180, 60), (x, y) -> x + y <= 120, (1.0, 1.0) ./ sqrt(2), 60 * sqrt(2), 1.4),
            ((60, 60), (x, y) -> x + y <= 60, (1.0, 1.0) ./ sqrt(2), 60 * sqrt(2), 2.2),
        )
        σ = [inside(x, y) ? 1 : 0 for x in 1:dims[1], y in 1:dims[2]]
        prob = PottsProblem(
            BDClosed(; name = :m, dims),
            [ownership => σ, PottsDynamics.kind => [:cell]], (0, 1)
        )
        tension = sum(bonds(:square, 5)) do (a, b, w)
            w * abs(a * normal[1] + b * normal[2]) / 2
        end
        @test (total_energy(prob) - tension * len) / 2 ≈ expected atol = 0.05
    end
end

@testitem "bending: AllocCheck and JET on the generated ΔH" setup = [BendingSetup] tags = [
    :potts, :qa,
] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    using AllocCheck: check_allocs
    using JET: @test_opt
    for T in (Float64, Float32), reach in (5, 6)
        integ = init(on_tissue(BDBending; T, reach), SequentialCPM(); save_start = false)
        step!(integ)
        st, p, ctx = integ.state, integ.p, integ.ctx
        args = (st, integ.kf, p, ctx, integ.law, integ.key, 1)
        @test isempty(check_allocs(CorePotts.sequential_mcs!, typeof.(args)))
        prop = CorePotts.Proposal{2}(1, 2, (1, 1), 1, Int32(1), Int32(0))
        @test isempty(check_allocs(integ.sol.prob.f.delta_H, typeof.((st, p, prop, ctx))))
        @test_opt target_modules = (CorePotts, PottsDynamics) step!(integ)
    end
end

@testitem "bending: parameters, extension and division" setup = [BendingSetup] tags = [
    :potts, :bending,
] begin
    using PottsDynamics
    using PottsDynamics: CorePotts, BendingPair
    using PottsDynamics.SymbolicIndexingInterface: setp, getp
    prob = on_tissue(BDBending)
    E = bending(prob)
    σ = tissue()
    @testset "the expansion" begin
        sys = BDBending(; name = :m)
        rels = PottsDynamics.part(sys).relations
        @test rels[:bending_pair_5] == BendingPair(5)
        term = only(
            string(p.second) for p in PottsDynamics.hamiltonian(sys)
                if occursin("weight", string(p.second))
        )
        @test occursin("B", term) && occursin("neighbor_kind", term)
        written = on_tissue(BDWritten)
        @test total_energy(written) == total_energy(prob)
        code(M) = generated_code(M(; name = :m))
        renamed = s"\1bending_pair_5"
        by_hand = replace(string(code(BDWritten).delta_H), r"(\.|_)bend\b" => renamed)
        @test (by_hand == string(code(BDBending).delta_H))
    end
    @testset "remake and setp" begin
        double = remake(prob; p = [:B => 150.0])
        @test bending(double) ≈ 2E rtol = 1.0e-12
        @test double.f === prob.f
        integ = init(prob, SequentialCPM(); save_everystep = false)
        step!(integ)
        setp(integ, :B)(integ, 10.0)
        @test getp(integ, :B)(integ) == 10.0
        step!(integ)
        u = CorePotts.current_state(integ)
        # the term in force is the one of the new value
        @test integ.p.B == 10.0
        @test bending(remake(prob; p = [:B => 10.0]), u) ≈
            per_cell(c -> 10.0, Array(u.ownership), :square, 5) rtol = 1.0e-10
    end
    @testset "@extend and @divide" begin
        @test total_energy(on_tissue(BDExtended)) == total_energy(prob)
        for alg in (SequentialCPM(), CheckerboardCPM())
            p = on_tissue(BDDivide)
            sol = solve(p, alg; save_everystep = false)
            @test Symbol(sol.retcode) === :Success
            s = Array(sol.u[end].ownership)
            @test length(unique(s)) > 60
            @test bending(p, sol.u[end]) ≈ per_cell(c -> 75.0, s, :square, 5) rtol = 1.0e-10
        end
    end
    @testset "mixed kinds, two reaches, a modulus per kind and per cell" begin
        is_cell(c) = KINDS[c] === :cell
        one = on_tissue(BDBending; kinds = KINDS)
        @test bending(one) ≈ per_cell(c -> 75.0 * is_cell(c), σ, :square, 5) rtol = 1.0e-12
        two = on_tissue(BDTwo; kinds = KINDS, track = (:energy_change,))
        off = [:B => 0.0, :Bo => 0.0]
        expected(s) = per_cell(c -> 75.0 * is_cell(c), s, :square, 5) +
            per_cell(c -> 40.0 * !is_cell(c), s, :square, 6)
        @test bending(two; off) ≈ expected(σ) rtol = 1.0e-12
        kinds = on_tissue(BDKinds; kinds = KINDS, track = (:energy_change,))
        by_kind(s) = per_cell(c -> is_cell(c) ? 75.0 : 40.0, s, :square, 5)
        base = total_energy(on_tissue(BDPlain; kinds = KINDS))
        @test total_energy(kinds) - base ≈ by_kind(σ) rtol = 1.0e-10
        kb = [5.0 * mod(7c, 11) for c in 1:36]
        cells = on_tissue(BDCells; op = [:kb => kb], track = (:energy_change,))
        by_cell = per_cell(c -> kb[c], σ, :square, 5)
        @test total_energy(cells) - base ≈ by_cell rtol = 1.0e-10
        for p in (two, kinds, cells)
            sol = solve(p, CheckerboardCPM(); save_everystep = false)
            dH = total_energy(p, sol.u[end]) - total_energy(p)
            @test abs(sol.stats.accepted_energy_change - dH) < 1.0e-9
        end
    end
    @testset "fingerprints" begin
        f = prob.f.fingerprint
        @test on_tissue(BDBending).f.fingerprint == f
        @test on_tissue(BDBending; reach = 6).f.fingerprint != f
        @test on_tissue(BDPlain).f.fingerprint != f
    end
end

@testitem "bending: units and refusals" setup = [BendingSetup] tags = [
    :potts, :bending,
] begin
    using PottsDynamics
    using PottsDynamics: CorePotts, BendingPair
    using DynamicQuantities: @u_str
    @testset "relation: $words" for (reach, lat, words) in (
            (5, Lattice((20, 20, 20)), ("BendingPair(5)", "2D", "3D")),
            (4, Lattice((40, 40)), ("reach 4", "square", "5 or 6")),
            (7, Lattice((40, 40)), ("reach 7", "5 or 6")),
            (6, Lattice((40, 40); geometry = Hexagonal()), ("reach 6", "hexagonal")),
        )
        e = thrown(() -> CorePotts.relation(BendingPair(reach), lat))
        @test e isa ArgumentError
        @test all(w -> occursin(w, e.msg), words)
    end
    # a model with one bending term
    @potts_model BDLattice begin
        @structural_parameters begin
            lattice = PottsDynamics.lattice_spec((40, 40))
            reach = 5
            pair = nothing
        end
        @kinds medium cell
        @parameters B = 75.0
        @lattice lattice
        if pair !== nothing
            @neighborhoods bending_pair_5 = pair
        end
        @energy begin
            cells(cell) => (volume - 81.0)^2
            Bending(cell; modulus = B, reach)
        end
        @sweep Metropolis(; temperature = 10.0)
    end
    @test mtkcompile(BDLattice(; name = :m)) isa CompiledPottsSystem
    # a number as the modulus, and no kinds: every cell
    d, E = PottsDynamics.Bending(; modulus = 2.0)
    @test d.relation === :bending_pair_5 && occursin("weight", string(E))
    e = thrown(() -> BDLattice(; name = :m, reach = 4))
    @test e isa ArgumentError
    @test occursin("reach 4", e.msg) && occursin("5 or 6", e.msg)
    @test thrown(() -> BDLattice(; name = :m, pair = Moore(1))) isa ArgumentError
    @test thrown(() -> BDLattice(; name = :m, pair = BendingPair(5))) === nothing
    @test thrown(() -> PottsDynamics.Bending(0; modulus = 1.0)) isa ArgumentError
    spec = PottsDynamics.lattice_spec
    @testset "mtkcompile: $words" for (kw, words) in (
            ((; lattice = spec((20, 20, 20))), ("2D", "3D")),
            (
                (; lattice = spec((40, 40); geometry = Hexagonal()), reach = 6),
                ("reach 6", "hexagonal"),
            ),
            (
                (; lattice = spec((40, 40); spacing = (1.0, 2.0))),
                ("isotropic", "spacing", "(1.0, 2.0)"),
            ),
        )
        e = thrown(() -> mtkcompile(BDLattice(; name = :m, kw...)))
        @test e isa PottsDynamics.PottsCompileError
        @test all(w -> occursin(w, e.msg), words)
        @test occursin("in @energy contacts(bending_pair_", e.msg)
        @test occursin("bending_tests.jl", e.msg)
    end
    even = spec((40, 40); spacing = (2.0, 2.0))
    @test mtkcompile(BDLattice(; name = :m, lattice = even)) isa CompiledPottsSystem
    # every other way to read the weights: the lattice's neighborhood, a named or an inline
    # neighborhood of a fold, a neighbor write, and a named neighborhood that nothing reads
    @potts_model BDPaths begin
        @structural_parameters begin
            lattice = PottsDynamics.lattice_spec((40, 40))
            path = :none
        end
        @kinds medium cell
        @variables q(site) = 0.0
        @lattice lattice
        if path === :named || path === :unread
            @neighborhoods bend = BendingPair(5)
        end
        @energy cells(cell) => (volume - 81.0)^2
        if path === :contacts
            @energy contacts => weight
        elseif path === :named
            @after_mcs q ~ sum(weight for n in bend(site) if owner[n] != owner)
        elseif path === :inline
            @after_mcs q ~ sum(weight for n in BendingPair(5)(site) if owner[n] != owner)
        elseif path === :drive
            @drive copy => sum(weight for n in BendingPair(5)(target) if owner[n] == old)
        elseif path === :write
            @on_copy (q[n] ~ 1.0 for n in BendingPair(5)(target))
        end
        @sweep Metropolis(; temperature = 10.0)
    end
    on_lattice(dims, path; kw...) = BDPaths(;
        name = :m, path, lattice = spec(
            dims; neighborhood = path in (:contacts, :lattice) ? BendingPair(5) : Moore(1),
            kw...
        )
    )
    @testset "refused on every path: $path" for (path, words) in (
            (:contacts, ("`contact`", "in @energy")),
            (:lattice, ("the neighborhood of `@lattice`",)),
            (:named, ("`bend`", "in @after_mcs")),
            (:inline, ("BendingPair(5)", "in @after_mcs")),
            (:drive, ("BendingPair(5)", "in @drive")),
            (:write, ("BendingPair(5)", "in @on_copy")),
            (:unread, ("`bend`",)),
        )
        @test mtkcompile(on_lattice((40, 40), path)) isa CompiledPottsSystem
        even = on_lattice((40, 40), path; spacing = (2.0, 2.0))
        @test mtkcompile(even) isa CompiledPottsSystem
        for (sys, why) in (
                (on_lattice((40, 40), path; spacing = (1.0, 2.0)), ("isotropic", "2.0")),
                (on_lattice((20, 20, 20), path), ("2D", "3D")),
            )
            e = thrown(() -> mtkcompile(sys))
            @test e isa PottsDynamics.PottsCompileError
            @test all(w -> occursin(w, e.msg), (words..., why...))
        end
    end
    # the modulus is multiplied by the weights once
    for modulus in (PottsDynamics.B.weight, 2.0 * PottsDynamics.B.weight)
        e = thrown(() -> PottsDynamics.Bending(1; modulus))
        @test e isa ArgumentError && occursin("does not read `weight`", e.msg)
    end
    e = thrown() do
        @eval @potts_model BDSquared begin
            @kinds medium cell
            @lattice Lattice((40, 40))
            @energy Bending(cell; modulus = weight)
            @sweep Metropolis(; temperature = 10.0)
        end
        Base.invokelatest(() -> BDSquared(; name = :m))
    end
    @test e isa ArgumentError && occursin("does not read `weight`", e.msg)
    # the modulus is an energy; the weights have no unit
    @potts_model BDJoule begin
        @kinds medium cell
        @parameters begin
            λ = 1.0, [unit = u"J"]
            T = 10.0, [unit = u"J"]
            B = 75.0, [unit = u"J"]
        end
        @lattice Lattice((40, 40))
        @energy begin
            cells(cell) => λ * (volume - 81.0)^2
            Bending(cell; modulus = B)
        end
        @sweep Metropolis(; temperature = T)
    end
    @potts_model BDJouleMeter begin
        @kinds medium cell
        @parameters begin
            λ = 1.0, [unit = u"J"]
            T = 10.0, [unit = u"J"]
            B = 75.0, [unit = u"J*m"]
        end
        @lattice Lattice((40, 40))
        @energy begin
            cells(cell) => λ * (volume - 81.0)^2
            Bending(cell; modulus = B)
        end
        @sweep Metropolis(; temperature = T)
    end
    @test mtkcompile(BDJoule(; name = :m)) isa CompiledPottsSystem
    e = thrown(() -> mtkcompile(BDJouleMeter(; name = :m)))
    @test e isa PottsDynamics.PottsCompileError
    @test occursin("bending_pair_5", e.msg) && occursin("volume", e.msg)
end

# 25 separate ellipses of semi-axes 18 and 6 at modulus / T = 7.5, the documented limit of
# reach 5: they relax towards the disc. The reference is the same run without bending.
@testitem "bending: droplets relax at modulus / T = 7.5" setup = [BendingSetup] tags = [
    :potts, :bending,
] begin
    using PottsDynamics
    using LinearAlgebra: Symmetric, eigvals
    @potts_model BDDrops begin
        @structural_parameters begin
            geometry = Square()
            reach = 5
        end
        @kinds medium cell
        @parameters begin
            B = 75.0
            V₀ = 340.0
        end
        @lattice Lattice(
            (240, 240); boundary = Periodic(), neighborhood = NeighborOrder(4), geometry
        )
        @energy begin
            cells(cell) => (volume - V₀)^2
            contacts => 1.0
            Bending(cell; modulus = B, reach)
        end
        @sweep Metropolis(; temperature = 10.0)
    end
    # a 48² tile per droplet
    function ellipses(geo)
        σ = zeros(Int32, 240, 240)
        for I in CartesianIndices(σ)
            tile, x = (Tuple(I) .- 1) .÷ 48, (Tuple(I) .- 1) .% 48 .- 23
            sum(abs2, embedded(geo, x...) ./ (18.0, 6.0)) <= 1 &&
                (σ[I] = 5tile[2] + tile[1] + 1)
        end
        return σ
    end
    "The ratio of the long to the short axis of each droplet."
    function aspects(σ, geo)
        return map(1:25) do c
            sites = findall(==(c), σ)
            ref = first(sites)
            x = [
                embedded(geo, (mod.(Tuple(I - ref) .+ 120, 240) .- 120)...) for I in sites
            ]
            m = reduce((a, b) -> a .+ b, x) ./ length(x)
            C = sum(collect(v .- m) * collect(v .- m)' for v in x)
            l = eigvals(Symmetric(C))
            sqrt(l[2] / l[1])
        end
    end
    mean(v) = sum(v) / length(v)
    @testset "$geo, reach $reach" for (geo, reach) in TABLES
        σ = ellipses(geo)
        V₀ = round(count(!=(0), σ) / 25)
        prob = PottsProblem(
            BDDrops(; name = :d, geometry = GEOMETRY[geo], reach),
            [ownership => σ, PottsDynamics.kind => fill(:cell, 25), :V₀ => V₀], (0, 600);
            seed = 1
        )
        run(p) = solve(p, SequentialCPM(); saveat = 0:20:600)
        bent = map(u -> mean(aspects(Array(u.ownership), geo)), run(prob).u)
        late = mean(bent[20:end])
        half = 20 * (findfirst(<=(2.08), bent) - 1)
        @info "droplets at modulus / T = 7.5" geo reach late half
        @test bent[1] > 2.7
        # the standalone runs gave 1.244 (square 5), 1.229 (square 6) and 1.164 (hex 5),
        # ± 0.01, and half times of 89, 73 and 56 MCS
        @test late < 1.3
        @test half <= 140
    end
end
