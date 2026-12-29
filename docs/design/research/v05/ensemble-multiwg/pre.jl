# models and device of the scripts here, without PottsModels (Graner-Glazier copied from it)
using PottsDynamics, Printf
import CorePotts
import CorePotts as CP
get!(ENV, "POTTS_GPU", "rocm")
push!(LOAD_PATH, joinpath(pwd(), "test"))
include(joinpath(pwd(), "test", "shared", "devices.jl"))
const device_backend = PottsDevices.device_backend
const CPU_RUN = false
@potts_model GranerGlazier begin
    @structural_parameters begin
        lattice = (72, 72)
    end
    @kinds medium dark light
    @parameters begin
        λ = 1.0
        V₀ = 40.0
        T = 10.0
        J[medium, medium] = 0
        J[medium, dark] = 16
        J[medium, light] = 16
        J[dark, dark] = 2
        J[dark, light] = 11
        J[light, light] = 14
    end
    @lattice Lattice(lattice; boundary = Periodic(), neighborhood = Moore(1))
    @neighborhoods proposal = Moore(1)          # the paper copies from the 8 neighbours
    @energy begin
        cells(dark, light) => λ * (volume - V₀)^2
        contacts => J[kind, neighbor_kind]
    end
    @sweep Metropolis(; temperature = T)
end
@potts_model Zajac384 begin
    @kinds medium cell
    @parameters begin
        λ = 1.0
        V₀ = 400.0
        κ = 1.0e-7
        P₀ = 31800.0
        α = 0.3
        T = 10.0
        J[kind, kind] = [0 16; 16 8]
    end
    @lattice Lattice((384, 384); boundary = Closed(), neighborhood = Moore(1))
    @energy begin
        cells(cell) => λ * (volume - V₀)^2 + κ * (polar_moment - P₀)^2
        contacts => J[kind, neighbor_kind]
        interfaces(cell, cell) => -common_surface_area *
            (α * eccentricity[a] * axis_distance(a, interface_centroid)) *
            (α * eccentricity[b] * axis_distance(b, interface_centroid))
    end
    @sweep Metropolis(; temperature = T)
end
@potts_model GG3D begin
    @kinds medium dark light
    @parameters begin
        J[kind, kind] = [0 16 16; 16 2 11; 16 11 14]
        λ = 1.0
        V₀ = 216.0
        T = 10.0
    end
    @lattice Lattice((128, 128, 128); neighborhood = Moore(1))
    @energy begin
        cells => λ * (volume - V₀)^2
        contacts => J[kind, neighbor_kind]
    end
    @sweep Metropolis(; temperature = T)
end
# a tiling of side^D cells with a medium margin of an eighth of the lattice, two kinds
function tiled(dims, side)
    σ = zeros(Int32, dims)
    n = 0
    m = dims[1] ÷ 8
    for c in CartesianIndices(map(d -> (m + 1):side:(d - m - side + 1), dims))
        n += 1
        σ[map(i -> i:(i + side - 1), Tuple(c))...] .= n
    end
    return σ, [1 + (k * 7 % 13) % 2 for k in 1:n]
end
@isdefined(USE_F64) || (const USE_F64 = false)
const TT = USE_F64 ? Float64 : Float32
function problem(case)
    if startswith(case, "gg3d")
        σ, k = tiled((128, 128, 128), 6)
        return PottsProblem(GG3D(; name = :g3), [ownership => σ, kind => k], (0, 10^7); T = TT)
    elseif startswith(case, "gg")
        d = parse(Int, case[3:end])
        σ, k = tiled((d, d), 6)
        return PottsProblem(
            GranerGlazier(; name = :g, lattice = (d, d)), [ownership => σ, kind => k],
            (0, 10^7); T = TT
        )
    else
        σ, _ = tiled((384, 384), 20)
        return PottsProblem(
            Zajac384(; name = :z), [ownership => σ, kind => fill(:cell, maximum(σ))],
            (0, 10^7); T = TT
        )
    end
end
const kw0 = (; save_start = false, save_everystep = false, save_end = false)
reps(PROB, R) = [remake(PROB; replica = PROB.replica + UInt32(r)) for r in 1:R]
load() = first(split(read("/proc/loadavg", String)))
