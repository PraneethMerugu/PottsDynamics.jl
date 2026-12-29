# Units: dimensional analysis when parameters/variables carry `[unit = …]`
# (PottsDynamicQuantitiesExt).

@testsetup module UnitsSetup
using PottsDynamics, Test
using PottsDynamics: CorePotts, Fields
using PottsDynamics.Fields: laplacian, Differential, @parameters, @variables
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))
using DynamicQuantities: @u_str

@potts_model UnitSorting begin
    @kinds medium A
    @parameters begin
        λ = 1.0, [unit = u"J"]
        V₀ = 25.0
        J[kind, kind] = [0 2; 2 1], [unit = u"J"]
        T = 4.0, [unit = u"J"]
        k = 0.1, [unit = u"mol/s"]
    end
    @variables begin
        c(field) = 0.0, [unit = u"mol"]
        m(cell) = 0.0, [unit = u"mol"]
    end
    @lattice Lattice((16, 16))
    @energy begin
        cells => λ * (volume - V₀)^2
        contacts => J[kind, neighbor_kind]
    end
    @after_mcs m ~ Pre(m) + integral(c)
    @observed total ~ sum(m for n in cells)
    @sweep Metropolis(; temperature = T)
end

@potts_model UnitCase begin
    @structural_parameters kind_case = :divide_good_integral
    @kinds medium A
    @parameters begin
        λ = 1.0, [unit = u"J"]
        μ = 1.0, [unit = u"m"]
        a0 = 1.0, [unit = u"m"]
        T = 4.0, [unit = u"J"]
    end
    @variables begin
        c(field) = 0.0, [unit = u"mol"]
        m(cell) = 0.0, [unit = u"mol"]
        r(model) = 0.0, [unit = u"mol"]
    end
    @lattice Lattice((8, 8))
    @energy cells => λ * (volume - 16)^2
    if kind_case === :drive_bad_unit
        @drive copy => μ * (new == 1)
    elseif kind_case === :after_bad_add
        @after_mcs m ~ Pre(m) + μ
    elseif kind_case === :after_bad_mul
        @after_mcs m ~ integral(c) * μ
    elseif kind_case === :divide_bad_unit
        @divide cells(A) when = m > 1
    elseif kind_case === :obs_bad_unit
        @observed q ~ sum(m + μ for n in cells)
    elseif kind_case === :divide_good_integral
        @divide cells(A) when = m > integral(c)
    elseif kind_case === :drive_good_zero
        @drive copy => ifelse(old == 0, λ * (c[target] - c[source]) / c[source], 0.0)
    elseif kind_case === :after_good_max
        @after_mcs m ~ max(Pre(m) - integral(c), 0)
    elseif kind_case === :after_bad_max
        @after_mcs m ~ max(Pre(m), μ)
    elseif kind_case === :drive_bad_cond
        @drive copy => ifelse(μ, λ, 0.0)
    elseif kind_case === :divide_good_zero
        @divide cells(A) when = m >= 0, m => 0.0
    elseif kind_case === :after_good_zero
        @after_mcs m ~ 0
    elseif kind_case === :eq_bad_unit
        @equations D(m) ~ μ
    elseif kind_case === :eq_good_rate
        @equations D(m) ~ -m
    elseif kind_case === :divide_good_logic
        @divide cells(A) when = (m > integral(c)) & !(volume < 4)
    elseif kind_case === :terminate_bad_unit
        @terminate when = r > μ
    elseif kind_case === :terminate_good_unit
        @terminate when = (sum(m for c in cells) > r) & (mcs > 3)
    elseif kind_case === :contact_good_unit
        @after_mcs m ~ mean(
            m[n] for n in neighbors(id); weights = common_surface_area(id, n), default = m
        ) * contact_point(id, 0, 1) * common_surface_area(id, 0; per_length = true)
    elseif kind_case === :contact_bad_unit
        @after_mcs m ~ sum(μ * common_surface_area(id, n) for n in neighbors(id))
    elseif kind_case === :contact_bad_default
        @after_mcs m ~ mean(m[n] for n in neighbors(id); weights = 1.0, default = μ)
    elseif kind_case === :image_good
        @drive copy =>
            λ * minimum_image(position[target][1] - position[source][1], 1)
        @after_mcs m ~ integral(c) * minimum_image(centroid(1) - centroid(3 - id, 1), 1)
    elseif kind_case === :image_bad_quantity
        @after_mcs r ~ sum(m * minimum_image(μ, 1) for n in cells)
    elseif kind_case === :image_bad_difference
        @after_mcs m ~ Pre(m) * minimum_image(centroid(1) - μ, 1)
    elseif kind_case === :image_bad_scaled
        @drive copy => λ * minimum_image(μ * position[target][1] - a0, 1) / μ
    elseif kind_case === :image_good_scaled
        @drive copy => λ * (μ * minimum_image(position[target][1] - a0 / μ, 1)) / a0
    end
    @sweep Metropolis(; temperature = T)
end

unit_compile(kind_case) = mtkcompile(UnitCase(; name = :u, kind_case))
function unit_refuses(kind_case)
    err = try
        unit_compile(kind_case)
        nothing
    catch e
        e isa PottsDynamics.PottsCompileError || rethrow()
        e
    end
    return err isa PottsDynamics.PottsCompileError &&
        occursin("units", sprint(showerror, err))
end

# a difference with the value before the block, `m - Pre(m)`: the unit check keeps `Pre(m)`
# apart from `m` (the two must not cancel to a dimensionless zero)
@potts_model UnitPreDiff begin
    @kinds medium A
    @parameters begin
        λ = 1.0, [unit = u"J"]
        T = 4.0, [unit = u"J"]
        k = 1.0, [unit = u"mol"]
    end
    @variables begin
        m(cell) = 0.0, [unit = u"mol"]
        dm(cell) = 0.0, [unit = u"mol"]
    end
    @lattice Lattice((8, 8))
    @energy cells => λ * (volume - 16)^2
    @after_mcs begin
        m ~ Pre(m) + k
        dm ~ m - Pre(m)
    end
    @sweep Metropolis(; temperature = T)
end

@potts_model UnitRate begin
    @kinds medium A
    @parameters begin
        k = 0.1, [unit = u"1/s"]
        T = 4.0
    end
    @variables m(cell) = 1.0, [unit = u"mol"]
    @lattice Lattice((8, 8))
    @energy cells => (volume - 16)^2
    @equations D(m) ~ -k * m
    @sweep Metropolis(; temperature = T)
end

# `maximum(x)`, `minimum(x)` have the unit of `x`; the acceptance probability has none, with
# `ΔH` and `temperature` in the unit of H
@potts_model UnitLaw begin
    @structural_parameters case = :good
    @kinds medium A
    @parameters begin
        λ = 1.0, [unit = u"J"]
        δ = 1.0, [unit = u"J"]
        μ = 1.0, [unit = u"m"]
        T = 4.0, [unit = u"J"]
    end
    @variables begin
        c(field) = 0.0, [unit = u"mol"]
        m(cell) = 0.0, [unit = u"mol"]
    end
    @lattice Lattice((8, 8))
    @energy cells => λ * (volume - 16)^2
    if case === :extremum_bad
        @after_mcs m ~ maximum(c) * μ
    else
        @after_mcs m ~ maximum(c) - minimum(c)
    end
    if case === :law_shift_bad
        @sweep Acceptance(exp(-(ΔH - μ) / temperature); temperature = T)
    elseif case === :law_energy_bad
        @sweep Acceptance(ΔH - δ; temperature = T)
    elseif case === :law_metre_bad
        @sweep Acceptance(ΔH / μ; temperature = T)
    elseif case === :temperature_bad
        @sweep Acceptance(0.5; temperature = μ)
    else
        @sweep Acceptance(
            ifelse(ΔH <= δ, 1.0, max(0, 1 - (ΔH - δ) / temperature));
            temperature = T
        )
    end
end

# a membrane quantity in mol, fed by a site variable in mol
@potts_model UnitMembrane begin
    @structural_parameters begin
        sys = nothing
        case = :good
    end
    @kinds medium A
    @parameters begin
        E = 1.0, [unit = u"J"]
        μ = 1.0, [unit = u"J/mol"]
        T = 4.0, [unit = u"J"]
    end
    @variables begin
        c(site) = 0.0, [unit = u"mol"]
        w(site) = 0.0, [unit = u"m"]
        q(cell) = 0.0, [unit = u"mol"]
    end
    @lattice Lattice((12, 12))
    @membrane m[1:8] = sys (s => c)
    @energy contacts => E * (kind != neighbor_kind)
    if case === :drive_bad
        @drive copy => E * m[target]
    elseif case === :atan_bad
        @drive copy => E * atan(c[target], w[target])
    elseif case === :update_bad
        @after_mcs q ~ E * m[1]
    else
        @drive copy => μ * m[target] + E * atan(c[target], c[source])
        @after_mcs q ~ m[1] + m[2]
    end
    @sweep Metropolis(; temperature = T)
end
function unit_ring(input = u"mol")
    @parameters φ ks = 1.0 [unit = u"mol" / input]
    @variables m(..) = 0.0 [unit = u"mol"] s(..) [input = true, unit = input]
    M, S = m(Fields.t, φ), s(Fields.t, φ)
    return Fields.PDESystem(
        [Differential(Fields.t)(M) ~ laplacian(M) + ks * S - M], [], [], [Fields.t, φ],
        [M, S], [ks]; name = :ring
    )
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "units: dimensional analysis" setup = [UnitsSetup] tags = [:potts, :units] begin
    @testset "units: dimensional analysis" begin
        # consistent: compiles
        c = mtkcompile(UnitSorting(; name = :s))
        σ = zeros(Int32, 16, 16)
        σ[5:9, 5:9] .= 1
        @test Symbol(
            solve(
                PottsProblem(c, [ownership => σ, kind => [1]], (0, 2)),
                SequentialCPM()
            ).retcode
        ) ==
            :Success
        @test unit_refuses(:drive_bad_unit)              # H in J, drive in m
        @test unit_refuses(:after_bad_add)               # mol ≠ mol + m
        @test unit_refuses(:after_bad_mul)               # mol·m ≠ mol
        @test unit_refuses(:divide_bad_unit)             # mol vs unitless
        @test unit_refuses(:obs_bad_unit)
        @test unit_compile(:divide_good_integral) isa CompiledPottsSystem     # mol vs mol
        # literal zeros take any unit (published-model patterns); real clashes in max/min
        # still fail
        @test unit_compile(:drive_good_zero) isa CompiledPottsSystem
        @test unit_compile(:after_good_max) isa CompiledPottsSystem
        @test unit_refuses(:after_bad_max)
        # SymbolicUtils rejects non-Bool ifelse condition before compile
        @test_throws ArgumentError unit_compile(:drive_bad_cond)
        # A-56: zero in comparisons and rules; equations need x's units per unit of time
        @test unit_compile(:divide_good_zero) isa CompiledPottsSystem
        @test unit_compile(:after_good_zero) isa CompiledPottsSystem
        @test unit_refuses(:eq_bad_unit)                 # m per time ≠ m
        @test unit_compile(:eq_good_rate) isa CompiledPottsSystem             # per MCS
        # `&`, `!` of conditions
        @test unit_compile(:divide_good_logic) isa CompiledPottsSystem
        # `@terminate` (#123), and the contact reads: lattice units (#247, #248, #245)
        @test unit_refuses(:terminate_bad_unit)          # mol vs m
        @test unit_compile(:terminate_good_unit) isa CompiledPottsSystem
        @test unit_compile(:contact_good_unit) isa CompiledPottsSystem
        @test unit_refuses(:contact_bad_unit)            # m ≠ mol
        @test unit_refuses(:contact_bad_default)         # the mean in mol, its default in m
        # `minimum_image` wraps plain numbers: a length in m has no period on the lattice
        @test unit_compile(:image_good) isa CompiledPottsSystem
        @test unit_refuses(:image_bad_quantity)
        @test unit_refuses(:image_bad_difference)
        # a scaled argument is refused, and the message gives the form that compiles
        @test_throws "Scale the result" unit_compile(:image_bad_scaled)
        @test unit_compile(:image_good_scaled) isa CompiledPottsSystem
        # `m - Pre(m)` in mol
        @test mtkcompile(UnitPreDiff(; name = :pd)) isa CompiledPottsSystem
    end
end

@testitem "units: the face operators of a PDESystem" setup = [UnitsSetup] tags = [
    :potts, :units,
] begin
    using PottsDynamics.Fields
    using DynamicQuantities: dimension
    unit(x) = PottsDynamics.ModelingToolkitBase.get_unit(x)
    @parameters K0 [unit = u"m^2/s"]
    @variables u(..) [unit = u"mol"] q(..) [unit = u"m"] on(..)::Bool
    ce, w, r = u(t, x, y), q(t, x, y), on(t, x, y)
    @test dimension(unit(across(w))) == dimension(u"m")
    @test dimension(unit(across(r))) == dimension(unit(r))
    rate = dimension(u"mol*m^2/s")
    @test dimension(unit(K0 * laplacian(ce))) == rate
    K = ifelse(across(w) > w, K0, 2 * K0)
    for op in (DivKGrad(:harmonic), DivKGrad(:arithmetic), DivKGrad(:face))
        @test dimension(unit(op(K0, ce))) == rate
    end
    @test dimension(unit(DivKGrad(:face)(K, ifelse(across(r), 2.0, 0.5), ce))) == rate
    # an error in the coefficient is found
    @test_throws Exception unit(DivKGrad(:face)(ifelse(across(w) > K0, K0, 2 * K0), ce))
end

# PottsDynamics' unit rules for `Pre` and the logic operations live in PottsDynamics' own
# unit check (the model cases above); MTK's `get_unit` answers those operations with its own
# methods for every other expression, so loading PottsDynamics changes no MTK model's unit
# check
@testitem "units: MTK's get_unit is not extended for MTK's operations" setup = [
    UnitsSetup,
] tags = [
    :potts, :units,
] begin
    @testset "units: MTK's get_unit is not extended for MTK's operations" begin
        MTK = PottsDynamics.ModelingToolkitBase
        ext = Base.get_extension(PottsDynamics, :PottsDynamicQuantitiesExt)
        @test ext !== nothing
        for op in (MTK.Pre, typeof(&), typeof(|), typeof(!), typeof(xor))
            @test parentmodule(which(MTK.get_unit, Tuple{op, Vector{Any}})) !== ext
        end
    end
end

# `weight` in a fold has no unit: a weighted sum has the unit of its values
@testitem "units: `weight` in a fold" setup = [UnitsSetup] tags = [:potts, :units] begin
    @potts_model UnitWeight begin
        @structural_parameters bad = false
        @kinds medium A
        @parameters μ = 1.0, [unit = u"m"]
        @variables begin
            q(site) = 0.0, [unit = u"mol"]
            r(site) = 0.0, [unit = u"mol"]
        end
        @lattice Lattice((8, 8))
        @neighborhoods wd = Weighted(Moore(1), o -> 1 / sqrt(sum(abs2, o)))
        @energy cells => (volume - 16)^2
        if bad
            @after_mcs r ~ sum(weight * q[n] * μ for n in wd(site))
        else
            @after_mcs r ~ sum(weight * q[n] for n in wd(site) if weight > 0.8)
        end
        @sweep Metropolis(; temperature = 4.0)
    end
    @test mtkcompile(UnitWeight(; name = :u)) isa CompiledPottsSystem
    @test_throws "units: in @after_mcs" mtkcompile(UnitWeight(; name = :u, bad = true))
end

# `offset(n)` is in lattice units, as `position` and `direction` are, and a boundary normal
# has no unit: a coefficient in the unit of the energy fits both, and J·m fits neither
@testitem "units: `offset` and `boundary_normal`" setup = [UnitsSetup] tags = [
    :potts, :units,
] begin
    @potts_model UnitNormal begin
        @structural_parameters begin
            term = :normal
            wrong = false
        end
        @kinds medium A
        @parameters begin
            λ = 1.0, [unit = u"J"]
            T₀ = 4.0, [unit = u"J"]
            μ = 1.0, [unit = wrong ? u"J*m" : u"J"]
            c = 1.0, [unit = wrong ? u"mol" : u"m"]
        end
        @variables begin
            gx(site) = 0.0, [unit = u"m"]
            h(site) = 0.0
        end
        @lattice Lattice((16, 16); spacing = (0.5, 0.5))
        @energy cells => λ * (volume - 16)^2
        if term === :normal
            @drive copy => μ * boundary_normal(source)[1]
        elseif term === :offset
            @drive copy => μ * sum(offset(n)[1] for n in Moore(1)(target))
        elseif term === :position
            @drive copy => μ * position[target][1]
        else
            @after_mcs begin
                gx ~ c * (
                    sum(offset(n)[1] for n in Moore(1)(site)) + boundary_normal()[2]
                )
                h ~ sum(offset(n)[1] for n in Moore(1)(site)) + boundary_normal()[1]
            end
        end
        @sweep Metropolis(; temperature = T₀)
    end
    for term in (:normal, :offset, :position, :update)
        @test mtkcompile(UnitNormal(; name = :u, term)) isa CompiledPottsSystem
        @test_throws "units: " mtkcompile(UnitNormal(; name = :u, term, wrong = true))
    end
end

@testitem "units: rates per unit of time (A-56)" setup = [UnitsSetup] tags = [
    :potts,
    :units,
] begin
    @testset "units: rates per unit of time (A-56)" begin
        @test mtkcompile(UnitRate(; name = :r)) isa CompiledPottsSystem
    end
end

@testitem "units: maximum, minimum and the acceptance probability" setup = [UnitsSetup] tags = [
    :potts, :units,
] begin
    compile(case) = mtkcompile(UnitLaw(; name = :u, case))
    @test compile(:good) isa PottsDynamics.CompiledPottsSystem
    for case in (
            :extremum_bad, :law_shift_bad, :law_energy_bad, :law_metre_bad,
            :temperature_bad,
        )
        @test_throws "units: " compile(case)
    end
    @test_throws "the acceptance probability has units" compile(:law_energy_bad)
end

@testitem "units: a membrane quantity, its inputs and atan" setup = [UnitsSetup] tags = [
    :potts, :units,
] begin
    compile(case; sys = unit_ring()) = mtkcompile(UnitMembrane(; name = :u, sys, case))
    @test compile(:good) isa PottsDynamics.CompiledPottsSystem
    for case in (:drive_bad, :atan_bad, :update_bad)
        @test_throws "units: " compile(case)
    end
    @test_throws "the input `s`" compile(:good; sys = unit_ring(u"m"))
end
