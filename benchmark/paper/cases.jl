# The problems of the paper benchmarks. Included after `measure.jl`.
#
# Each function returns a `PottsProblem` in the number type `T`. The published models come
# from PottsModels with their own starts and solvers. `Tissue3D` and the starts of
# `colony_state` are synthetic, and the tables say so.
using PottsDynamics, PottsModels
using PottsDynamics: @potts_model, PottsProblem, BackwardEuler, ExplicitEuler, Rosenbrock23,
    SSA, ownership, kind
using PottsDynamics.Layouts: layout

const FOREVER = (0, 10^7)

# Graner–Glazier in 3D: cells of 4 × 4 × 5 sites of two kinds in a margin of medium, the
# model of docs/design/research/v05/ensemble-multiwg/big3d.jl
@potts_model Tissue3D begin
    @structural_parameters begin
        lattice = (32, 32, 32)
    end
    @kinds medium dark light
    @parameters begin
        J[kind, kind] = [0 16 16; 16 2 11; 16 11 14]
        λ = 1.0
        V₀ = 80.0
        T = 10.0
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy begin
        cells => λ * (volume - V₀)^2
        contacts => J[kind, neighbor_kind]
    end
    @sweep Metropolis(; temperature = T)
end
function tissue3d_state(dims, side = (4, 4, 5))
    m = max.(dims .÷ 32, 2)
    n = (dims .- 2 .* m) .÷ side
    σ = zeros(Int32, dims)
    Threads.@threads for k in 0:(n[3] * side[3] - 1)
        for j in 0:(n[2] * side[2] - 1), i in 0:(n[1] * side[1] - 1)
            c = 1 + i ÷ side[1] + n[1] * (j ÷ side[2] + n[2] * (k ÷ side[3]))
            σ[m[1] + 1 + i, m[2] + 1 + j, m[3] + 1 + k] = c
        end
    end
    return σ, [1 + (k * 7 % 13) % 2 for k in 1:prod(n)]
end
tissue3d_cells(dims, side = (4, 4, 5)) = prod((dims .- 2 .* max.(dims .÷ 32, 2)) .÷ side)
function tissue3d(T, dims; seed)
    σ, k = tissue3d_state(dims)
    sys = Tissue3D(; name = :tissue, lattice = dims)
    return PottsProblem(sys, [ownership => σ, kind => k], FOREVER; T, seed)
end

function graner(T, scale; seed)
    σ, k = graner_glazier_state(scale)
    sys = GranerGlazier(; name = :sorting, lattice = size(σ))
    return PottsProblem(sys, [ownership => σ, kind => k], FOREVER; T, seed)
end

# A square colony of `side²`-site cells in the middle of the lattice
function colony_state(dims, side, n)
    σ = zeros(Int32, dims)
    m = min(n, (minimum(dims) - 4) ÷ side)
    lo = (dims .- m * side) .÷ 2
    for i in 0:(m * side - 1), j in 0:(m * side - 1)
        σ[lo[1] + 1 + i, lo[2] + 1 + j] = 1 + i ÷ side + m * (j ÷ side)
    end
    return [ownership => σ, kind => fill(:cell, m^2)]
end

# The growing monolayer from a colony: `τ` long, so that the number of cells stays the same
# while it is timed, and the lifecycle's checks run in every MCS
function monolayer(T, L; seed, n = L ÷ 10, τ = 1.0e6)
    sys = OpenVTGrowingMonolayer(; name = :monolayer, lattice = (L, L), τ)
    start = colony_state((L, L), 5, n)
    N = length(start[2].second)
    return PottsProblem(sys, start, FOREVER; T, seed, capacity = N + 64)
end

function merks2008(T, L; seed)
    sys = Merks2008(; name = :sprout, lattice = (L, L))
    # the paper's density: 360 clusters on 202²
    n = max(4, round(Int, 360 * (L / 202)^2))
    start = L == 202 ? merks2008_sprout_layout(; seed = 1) :
        merks2008_denovo_layout(; lattice = (L, L), n, seed = 1)
    return PottsProblem(
        sys, [layout(start, (L, L)); :t_relax => 0.0], FOREVER; T, seed,
        field_solver = ExplicitEuler(substeps = 15)
    )
end

function wortel(T, L; seed)
    σ = zeros(Int32, L, L)
    c = L ÷ 2
    σ[(c - 10):(c + 12), (c - 10):(c + 12)] .= 1
    sys = WortelAct(; name = :act, lattice = (L, L))
    return PottsProblem(sys, [ownership => σ, kind => [:cell]], FOREVER; T, seed)
end

# The vesicle of Seifert 1991, whose bending energy reads 112 sites (reach 6)
function vesicle(T, L; seed, area = L >= 100 ? 1000 : 300)
    sys = SeifertVesicle(; name = :vesicle, lattice = (L, L))
    return PottsProblem(sys, seifert_state(sys; area), FOREVER; T, seed)
end
# The same energies on many vesicles with a bending energy of reach 5 or 6, for the scaling
# with the lattice: one vesicle of about 300 sites on each 32² tile (synthetic)
@potts_model VesicleArray begin
    @structural_parameters begin
        lattice = (64, 64)
        reach = 6
    end
    @kinds medium vesicle
    @parameters begin
        A₀ = 300.0
        L₀ = 69.5
        λ_A = 0.2
        λ_L = 1.0
        B = 60.0
        T = 0.8
    end
    @lattice Lattice(lattice; neighborhood = NeighborOrder(4))
    @neighborhoods proposal = NeighborOrder(1)
    @energy begin
        Volume(vesicle; target = A₀, strength = λ_A)
        cells(vesicle) => λ_L * (surface(; per_length = true) - L₀)^2
        PottsDynamics.Bending(vesicle; modulus = B, reach = reach)
    end
    @constraint connectivity(vesicle; rule = Simple())
    @sweep Metropolis(; temperature = T)
end
function vesicles(T, L, reach; seed)
    σ = zeros(Int32, L, L)
    m = L ÷ 32
    for I in CartesianIndices(σ)
        t = (Tuple(I) .- 1) .÷ 32
        x = Tuple(I) .- 32 .* t .- 16.5
        all(<(m), t) && (x[1] / 11.4)^2 + (x[2] / 8.4)^2 <= 1 || continue
        σ[I] = 1 + t[1] + m * t[2]
    end
    sys = VesicleArray(; name = :vesicles, lattice = (L, L), reach)
    return PottsProblem(
        sys, [ownership => σ, kind => fill(:vesicle, m^2)], FOREVER; T, seed
    )
end

function fortuna(T, R; seed, φ_l = R == 15 ? 0.1 : 0.05)
    sys = FortunaMigration(; name = :nucleus, lattice = fortuna_dims(R, φ_l))
    return PottsProblem(
        sys, [fortuna_state(R, sys); :R => float(R); :φ_l => φ_l], FOREVER; T, seed,
        field_solver = ExplicitEuler(substeps = 1)
    )
end
function dalcastel(T, R; seed)
    sys = DalCastelChemotaxis(; name = :chemotaxis, lattice = dalcastel_dims(R, 0.05))
    return PottsProblem(
        sys, [dalcastel_state(R, 0.05, sys); :R => float(R)], FOREVER; T, seed
    )
end

function foam(T, L; seed)
    sys = ShearedFoam(; name = :foam, lattice = (L, L))
    start = [
        sheared_foam_state(; lattice = (L, L)); :ytop => float(L); :ymid => (L + 1) / 2;
        :γ0 => 2.0
    ]
    return PottsProblem(sys, start, FOREVER; T, seed)
end

function mulberry(T, L; seed, dynamics = :ode, solver = nothing)
    sys = Mulberry2020(; name = :layers, lattice = (L, L), dynamics)
    start = mulberry2020_state(; lattice = (L, L))
    ode_solver = something(solver, Rosenbrock23())
    return PottsProblem(sys, start, FOREVER; T, seed, ode_solver)
end

function mori(T; seed, moving = false)
    sys = MoriWavePinning(; name = :polarity)
    return PottsProblem(
        sys, mori_state(sys; moving), FOREVER; T, seed,
        field_solver = ExplicitEuler(; substeps = 100)
    )
end

has_heldring() = isdefined(PottsModels, :Heldring2022)
# Model 16, once it is in PottsModels: looked up by name, so this file does not need it
function heldring(T; seed)
    m = PottsModels
    sys = getglobal(m, :Heldring2022)(; name = :lobule)
    start = getglobal(m, :heldring2022_state)()
    return PottsProblem(
        sys, start, FOREVER; T, seed, capacity = 2048, ode_solver = Rosenbrock23(),
        field_solver = ExplicitEuler(substeps = 64)
    )
end

# ---------------------------------------------------------------------------------------
# The atlas (module 03)

# The entries. `start` says whether the start is the model's own (`:published`, with the
# size of the paper or of its reproduction) or made here (`:synthetic`). `mcs` is the length
# of a full run, `source` where it is from, and `length` what it is: the paper's run
# (`:paper`), a run of our reproduction (`:reproduction`) or its pilot (`:pilot`), or the
# example in the model's documentation (`:example`), which can be shorter than the paper's.
# `full` builds the problem, and `small` a small one for a smoke run
function atlas()
    implicit = BackwardEuler()
    return [
        (
            id = "01", model = "Merks2006", mcs = 5760,
            start = :published, length = :paper,
            source = "the paper's Fig. 4, 48 h",
            full = (T, seed) -> merks2006(T, 500, 282; seed),
            small = (T, seed) -> merks2006(T, 48, 6; seed),
        ),
        (
            id = "01b", model = "Merks2008", mcs = 10_100,
            start = :published, length = :reproduction,
            source = "the docstring's run",
            full = (T, seed) -> merks2008(T, 202; seed),
            small = (T, seed) -> merks2008(T, 48; seed),
        ),
        (
            id = "04", model = "ShearedFoam", mcs = 3000,
            start = :published, length = :reproduction,
            source = "reproductions/04_foam.jl",
            full = (T, seed) -> foam(T, 256; seed), small = (T, seed) -> foam(T, 32; seed),
        ),
        (
            id = "05", model = "Bauer2009", mcs = 840,
            start = :published, length = :reproduction,
            source = "the docstring's 14 h run",
            full = (T, seed) -> PottsProblem(
                Bauer2009(; name = :b), bauer2009_state(), FOREVER; T, seed, capacity = 256,
                field_solver = implicit
            ),
            small = (T, seed) -> PottsProblem(
                Bauer2009(; name = :b, lattice = (48, 40)),
                bauer2009_state(;
                    lattice = (48, 40), fibers = bauer2009_fibers(0.4; lattice = (48, 40))
                ),
                FOREVER; T, seed, capacity = 64, field_solver = implicit
            ),
        ),
        (
            id = "07", model = "Bauer2007", mcs = 398,
            start = :published, length = :reproduction,
            source = "the page's 16.6 days",
            full = (T, seed) -> PottsProblem(
                Bauer2007(; name = :b), bauer2007_state(), FOREVER; T, seed, capacity = 64,
                field_solver = implicit
            ),
            small = (T, seed) -> PottsProblem(
                Bauer2007(; name = :b, lattice = (60, 48)),
                bauer2007_state(; lattice = (60, 48)), FOREVER; T, seed, capacity = 32,
                field_solver = implicit
            ),
        ),
        (
            id = "09", model = "GranerGlazier", mcs = 160_000,
            start = :published, length = :paper,
            source = "the docstring's paper run (1000 cells)",
            full = (T, seed) -> aggregate(T, 1000; seed),
            small = (T, seed) -> graner(T, 1; seed),
        ),
        (
            id = "10", model = "AkeebInvasion", mcs = 701,
            start = :published, length = :paper,
            source = "the authors' MCS 700",
            full = (T, seed) -> akeeb(T, (500, 300), 4000; seed),
            small = (T, seed) -> akeeb(T, (24, 30), 1000; seed),
        ),
        (
            id = "11a", model = "JafariTumorAngiogenesis", mcs = 1440,
            start = :published, length = :example,
            source = "the docstring's 1-day run",
            full = (T, seed) -> PottsProblem(
                JafariTumorAngiogenesis(; name = :j), jafari_state(), FOREVER; T, seed,
                capacity = 2000, field_solver = implicit
            ),
            small = (T, seed) -> PottsProblem(
                JafariTumorAngiogenesis(; name = :j, lattice = (80, 80), D_n = 25.0),
                jafari_state(; lattice = (80, 80), center = (51, 40)), FOREVER; T, seed,
                capacity = 256, field_solver = ExplicitEuler()
            ),
        ),
        (
            id = "13", model = "StarrussMyxobacteria", mcs = 5000,
            start = :published, length = :reproduction,
            source = "reproductions/data/13, kinetics of 100 rods",
            full = (T, seed) -> starruss(T, starruss_dims(8, 0.3), 100, 8; seed),
            small = (T, seed) -> starruss(T, (40, 40), 2, 4; seed),
        ),
        (
            id = "14a", model = "FortunaMigration", mcs = 100_000,
            start = :published, length = :paper,
            source = "the paper's Figs. 5 and 6",
            full = (T, seed) -> fortuna(T, 15; seed),
            small = (T, seed) -> fortuna(T, 6; seed),
        ),
        (
            id = "14c", model = "DalCastelChemotaxis", mcs = 20_000,
            start = :published, length = :pilot,
            source = "the pilot in reproductions/data/14c",
            full = (T, seed) -> dalcastel(T, 10; seed),
            small = (T, seed) -> dalcastel(T, 6; seed),
        ),
        (
            id = "15", model = "OpenVTGrowingMonolayer", mcs = nothing,
            start = :synthetic, length = nothing,
            source = "synthetic colony of 1600 cells",
            full = (T, seed) -> monolayer(T, 400; seed, n = 40),
            small = (T, seed) -> monolayer(T, 40; seed),
        ),
        (
            id = "15r", model = "OpenVTReferenceMonolayer", mcs = nothing,
            start = :synthetic, length = nothing,
            source = "synthetic colony of 10,000 cells",
            full = (T, seed) -> reference_monolayer(T, 1400, 100; seed),
            small = (T, seed) -> reference_monolayer(T, 60, 4; seed),
        ),
        (
            id = "S1", model = "Mulberry2020", mcs = 40_000,
            start = :published, length = :example,
            source = "the docstring's run",
            full = (T, seed) -> mulberry(T, 300; seed),
            small = (T, seed) -> mulberry(T, 48; seed),
        ),
        (
            id = "S2", model = "MoriWavePinning", mcs = 60,
            start = :published, length = :example,
            source = "the docstring's run",
            full = (T, seed) -> mori(T; seed), small = (T, seed) -> mori(T; seed),
        ),
        (
            id = "S3", model = "SeifertVesicle", mcs = 50_000,
            start = :published, length = :reproduction,
            source = "reproductions/data/S3, Figure 3",
            full = (T, seed) -> vesicle(T, 100; seed),
            small = (T, seed) -> vesicle(T, 48; seed),
        ),
        (
            id = "A", model = "WortelAct", mcs = nothing,
            start = :synthetic, length = nothing, source = "one cell on 200²",
            full = (T, seed) -> wortel(T, 200; seed),
            small = (T, seed) -> wortel(T, 40; seed),
        ),
    ]
end
# Heldring et al. 2022 (Model 16), with the length of its paper run
const HELDRING_MCS = 2112 * 148

function merks2006(T, L, n; seed)
    dims = (L, L)
    side = L >= 100 ? 10 : 5
    return PottsProblem(
        Merks2006(; name = :m, lattice = dims),
        layout(merks2006_layout(; lattice = dims, n, side), dims), FOREVER; T, seed,
        field_solver = ExplicitEuler(substeps = 15)
    )
end
function aggregate(T, n; seed)
    a = graner_glazier_aggregate(n; seed = 1)
    σ, k = a[1], a[2]
    sys = GranerGlazier(; name = :sorting, lattice = size(σ))
    return PottsProblem(sys, [ownership => σ, kind => k], FOREVER; T, seed)
end
akeeb(T, lattice, capacity; seed) = PottsProblem(
    AkeebInvasion(; name = :a, lattice), akeeb_state(; lattice), FOREVER; T, seed, capacity
)
function starruss(T, lattice, rods, segments; seed)
    sys = StarrussMyxobacteria(; name = :rods, lattice)
    start = starruss_state(sys; rods, segments, seed = 1)
    return PottsProblem(sys, start, FOREVER; T, seed)
end
function reference_monolayer(T, L, n; seed)
    sys = OpenVTReferenceMonolayer(; name = :r, lattice = (L, L))
    start = colony_state((L, L), 7, n)
    N = length(start[2].second)
    return PottsProblem(sys, [start; :σ_X => 0.0], FOREVER; T, seed, capacity = 2N)
end
