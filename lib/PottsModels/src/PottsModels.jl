"""
    PottsModels

Published cellular Potts models written in the `PottsDynamics` authoring surface, with the
initial conditions used to validate them against the legacy implementations.
Each model is an ordinary `@potts_model` constructor: `GranerGlazier(; name = :sorting)`,
keywords override structural parameters and parameter defaults, and `@extend` builds on it.
"""
module PottsModels

using PottsDynamics: PottsDynamics, @potts_model, Closed, DiscreteCallback, Hex, Hexagonal,
    Lattice, Metropolis, Moore, NeighborOrder, Periodic, RandomPlane, UnlikeNeighbor,
    VonNeumann, cluster, kind, major_length, ownership, points, terminate!
using PottsDynamics.Layouts: Border, Center, Chains, Circle, Eden, Fibers, Fill, Group,
    InsertUntil, Interior, Objects, Point, RandomPoints, Rod, Scattered, Sphere, Splits,
    Tiling, Voronoi, layout, overlay
# for the compile workload (end of this file)
using PottsDynamics: BackwardEuler, CheckerboardCPM, ExplicitEuler, PottsProblem,
    Rosenbrock23, SequentialCPM, init, mtkcompile, step!
using DelimitedFiles: readdlm
using Printf: @sprintf
using PrecompileTools: PrecompileTools
using SciMLBase: ReturnCode

export GranerGlazier, WortelAct, MerksVasculogenesis, OpenVTGrowingMonolayer,
    AkeebInvasion, OpenVTChain, OpenVTReferenceMonolayer, Merks2006, Merks2008,
    ShearedFoam, FortunaMigration, DalCastelChemotaxis, PersistentMotion,
    StarrussMyxobacteria, JafariTumorAngiogenesis, Bauer2007, Bauer2009, SeifertVesicle,
    Mulberry2020, MoriWavePinning
export graner_glazier_state, graner_glazier_aggregate, akeeb_state, akeeb_layout,
    akeeb_contacts, akeeb_observables,
    akeeb_phenotype, openvt_monolayer_state, merks_state, openvt_reference_state,
    merks_layout, merks2006_layout,
    merks2008_sprout_layout, merks2008_denovo_layout, sheared_foam_state, fortuna_dims,
    fortuna_state, dalcastel_dims, dalcastel_state, starruss_dims, starruss_state,
    starruss_rod_state, jafari_dims, jafari_state, jafari_phenotype,
    bauer2007_dims, bauer2007_state, bauer2007_observables,
    bauer2009_cords, bauer2009_dims, bauer2009_fibers, bauer2009_observables,
    bauer2009_state,
    seifert_dims, seifert_state, seifert_reduced_area, seifert_shape,
    seifert_observables, seifert_contour, seifert_contact_curvature, seifert_spectrum,
    seifert_fluctuations,
    mulberry2020_state, mulberry2020_observables, mori_dims, mori_state, mori_front
export openvt_chain, openvt_release, spring_dashpot_width

include("analysis/Analysis.jl")
public Analysis
export openvt_metrics, openvt_metrics_line, openvt_neighbor_histogram,
    openvt_inhibition_code,
    openvt_inhibition_fractions, write_openvt, read_openvt, openvt_filename

include("graner_glazier.jl")
include("wortel_act.jl")
include("merks.jl")
include("openvt.jl")
include("openvt_chain.jl")
include("openvt_reference.jl")
public openvt_snapshot, openvt_frame, stop_at_cells, edge_guard
include("akeeb.jl")
include("foam.jl")
include("fortuna.jl")
include("dalcastel.jl")
include("persistent_motion.jl")
include("bauer2009.jl")
include("starruss.jl")
include("jafari.jl")
include("bauer2007.jl")
include("seifert1991.jl")
include("mulberry2020.jl")
include("mori2008.jl")

include("benchmarks/openvt_analysis.jl")

# Precompile the models (D-047; in this file because the guardrails build every other src
# file from `using PottsDynamics` alone): every constructor and its `mtkcompile`, and for
# the published models the first `PottsProblem` and sequential MCS in their usual
# configuration (Akeeb also in Float32, sequential and checkerboard; Merks, Fortuna and
# Dal-Castel and Starruß also in Float32 under checkerboard), so a session's first
# construction, problem and MCS reuse cached code. The generated code does not depend on
# the lattice size and RGF ids are content hashes, so the small lattices here compile the
# same functions as any other. Developers switch it off with the PrecompileTools preference
# `precompile_workload = false`.
function _first_mcs(c, op, alg = SequentialCPM(); kw...)
    prob = PottsProblem(c, op, (0, 10); kw...)
    step!(init(prob, alg; save_start = false, save_everystep = false))
    return nothing
end

# The workload: also run by the AMDGPU extension (PottsModelsAMDGPUExt), since loading
# AMDGPU invalidates much of this cache (PG-11)
function _precompile_workload()
    σ = zeros(Int32, 24, 24)
    σ[8:14, 8:14] .= 1
    gg = graner_glazier_state()
    _first_mcs(mtkcompile(GranerGlazier(; name = :gg)), [ownership => gg[1], kind => gg[2]])
    _first_mcs(
        mtkcompile(WortelAct(; name = :w, lattice = (24, 24))), [
            ownership => σ, kind => [:cell],
        ]
    )
    _first_mcs(
        mtkcompile(MerksVasculogenesis(; name = :m, lattice = (24, 24))),
        merks_state(; lattice = (24, 24), n = 2, side = 5); field_solver = ExplicitEuler(
            substeps = 15, lower_bound = 0.0
        )
    )
    # Float32 under CheckerboardCPM: the configuration of a device run (PG-11)
    _first_mcs(
        mtkcompile(MerksVasculogenesis(; name = :m, lattice = (24, 24))),
        merks_state(; lattice = (24, 24), n = 2, side = 5), CheckerboardCPM(); T = Float32,
        field_solver = ExplicitEuler(substeps = 15, lower_bound = 0.0)
    )
    _first_mcs(
        mtkcompile(Merks2006(; name = :m6, lattice = (24, 24))),
        layout(merks2006_layout(; lattice = (24, 24), n = 2, side = 5), (24, 24));
        field_solver = ExplicitEuler(substeps = 15)
    )
    _first_mcs(
        mtkcompile(Merks2008(; name = :m8, lattice = (24, 24))),
        layout(merks2008_denovo_layout(; lattice = (24, 24), n = 4, rounds = 2), (24, 24));
        field_solver = ExplicitEuler(substeps = 15)
    )
    _first_mcs(
        mtkcompile(OpenVTGrowingMonolayer(; name = :o, lattice = (24, 24))),
        openvt_monolayer_state(; lattice = (24, 24)); capacity = 64
    )
    _first_mcs(mtkcompile(OpenVTChain(; name = :c)), openvt_chain(11))
    _first_mcs(
        mtkcompile(OpenVTReferenceMonolayer(; name = :r, lattice = (24, 24))),
        openvt_reference_state(; lattice = (24, 24)); capacity = 64
    )
    _first_mcs(
        mtkcompile(ShearedFoam(; name = :f, lattice = (32, 32))),
        [sheared_foam_state(; lattice = (32, 32)); :ytop => 32.0; :ymid => 16.5],
        SequentialCPM(;
            skip_interior = true
        )
    )
    a = mtkcompile(AkeebInvasion(; name = :a, lattice = (24, 30)))
    op = akeeb_state(; lattice = (24, 30))
    _first_mcs(a, op; capacity = 1000)
    _first_mcs(a, op; T = Float32, capacity = 1000)
    _first_mcs(a, op, CheckerboardCPM(); T = Float32, capacity = 1000)
    # 3D, compartments and `@convert_sites`: Fortuna at R = 6 (48×48×12), sequential and
    # Float32 checkerboard
    fsys = FortunaMigration(; name = :ft, lattice = fortuna_dims(6, 0.05))
    fop = [fortuna_state(6, fsys); :R => 6.0; :φ_l => 0.05]
    ft = mtkcompile(fsys)
    _first_mcs(ft, fop; field_solver = ExplicitEuler(substeps = 1))
    _first_mcs(
        ft, fop, CheckerboardCPM(); T = Float32, field_solver = ExplicitEuler(substeps = 1)
    )
    # the chemotaxis variant at R = 6 (36×36×12)
    dsys = DalCastelChemotaxis(; name = :dc, lattice = dalcastel_dims(6, 0.05))
    dop = [dalcastel_state(6, 0.05, dsys); :R => 6.0]
    dc = mtkcompile(dsys)
    _first_mcs(dc, dop)
    _first_mcs(dc, dop, CheckerboardCPM(); T = Float32)
    _first_mcs(
        mtkcompile(Bauer2007(; name = :b, lattice = (60, 48))),
        bauer2007_state(; lattice = (60, 48)); capacity = 32,
        field_solver = BackwardEuler()
    )
    # ordered chains, link and angle terms on a hexagonal lattice: Starruß, sequential and
    # Float32 checkerboard
    ssys = StarrussMyxobacteria(; name = :s, lattice = (40, 40))
    sop = starruss_state(ssys; rods = 2, segments = 4, seed = 1)
    rods = mtkcompile(ssys)
    _first_mcs(rods, sop)
    _first_mcs(rods, sop, CheckerboardCPM(); T = Float32)
    _first_mcs(
        mtkcompile(JafariTumorAngiogenesis(; name = :j, lattice = (80, 80), D_n = 25.0)),
        jafari_state(; lattice = (80, 80), center = (51, 40)); capacity = 256,
        field_solver = ExplicitEuler()
    )
    vsys = SeifertVesicle(; name = :v, lattice = (48, 48))
    _first_mcs(mtkcompile(vsys), seifert_state(vsys; area = 300, wall = 8))
    for dynamics in (:ode, :ssa)
        _first_mcs(
            mtkcompile(Mulberry2020(; name = :mu, lattice = (48, 48), dynamics)),
            mulberry2020_state(; lattice = (48, 48), senders = 3, receivers = 2);
            ode_solver = Rosenbrock23()
        )
    end
    psys = MoriWavePinning(; name = :p)
    _first_mcs(
        mtkcompile(psys), mori_state(psys); field_solver = ExplicitEuler(; substeps = 100)
    )
    return nothing
end
PrecompileTools.@setup_workload begin
    PrecompileTools.@compile_workload begin
        _precompile_workload()
    end
end

end
