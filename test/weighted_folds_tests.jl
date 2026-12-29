# Folds over a weighted neighborhood (`Weighted`): `weight` in the body or the filter is the
# weight of the fold's bond to `n`, checked against sums written here, in an update, a
# drive and a contact term. Folds that would ignore the weights are refused.

@testsetup module WeightedFoldsSetup
include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
using PottsDynamics
using PottsDynamics: PottsDynamics, CorePotts

const DIMS = (24, 24)
winv(o) = 1 / sum(abs2, o)
const WD = CorePotts.Weighted(Moore(1), winv)
"The offsets of `Moore(1)` with the weights of `WD`."
const BONDS = [
    (CartesianIndex(a, b), 1 / (a^2 + b^2))
        for a in -1:1 for b in -1:1 if (a, b) != (0, 0)
]
at(I) = CartesianIndex(mod1.(Tuple(I), DIMS))
function two_cells()
    σ = zeros(Int32, DIMS)
    σ[8:15, 8:15] .= 1
    σ[16:20, 8:15] .= 2
    return σ
end
operating_point() = [ownership => two_cells(), PottsDynamics.kind => [:cell, :cell]]

"`f` over the `(differs, q, weight)` of the bonds of every site of σ."
function reference(f::F, σ, q) where {F}
    return [
        f([(σ[at(I + d)] != σ[I], q[at(I + d)], w) for (d, w) in BONDS])
            for I in CartesianIndices(σ)
    ]
end

# every fold, over the weighted neighborhood `wd` and over an unweighted one
@potts_model WFFolds begin
    @kinds medium cell
    @variables begin
        q(site) = 0.0
        sum_product(site) = 0.0
        sum_ifelse(site) = 0.0
        sum_filter(site) = 0.0
        mean_product(site) = 0.0
        max_product(site) = 0.0
        min_product(site) = 0.0
        heavy(site) = 0.0
        any_plain(site) = 0.0
        all_plain(site) = 0.0
        unweighted_sum(site) = 0.0
        unweighted_count(site) = 0.0
        unweighted_mean(site) = 0.0
        inline_sum(site) = 0.0
        nested(site) = 0.0
    end
    @lattice Lattice(DIMS; boundary = Periodic(), neighborhood = Moore(1))
    @neighborhoods begin
        wd = WD
        near = Moore(1)
    end
    @energy begin
        cells(cell) => (volume - 60.0)^2
        contacts => 2.0
    end
    @after_mcs begin
        sum_product ~ sum(weight * q[n] for n in wd(site))
        sum_ifelse ~ sum(ifelse(owner[n] != owner, weight, 0.0) for n in wd(site))
        sum_filter ~ sum(weight for n in wd(site) if owner[n] != owner)
        mean_product ~ mean(weight * q[n] for n in wd(site))
        max_product ~ maximum(weight * q[n] for n in wd(site))
        min_product ~ minimum(weight * q[n] for n in wd(site))
        heavy ~ sum(q[n] for n in wd(site) if weight > 0.75)
        any_plain ~ any(owner[n] != owner for n in wd(site))
        all_plain ~ all(owner[n] != owner for n in wd(site))
        unweighted_sum ~ sum(weight * q[n] for n in near(site))
        unweighted_count ~ count(owner[n] != owner for n in near(site))
        unweighted_mean ~ mean(q[n] for n in near(site))
        inline_sum ~ sum(weight * q[n] for n in CorePotts.Weighted(Moore(1), winv)(site))
        nested ~ sum(weight * sum(weight * q[m] for m in near(n)) for n in wd(site))
    end
    @sweep Metropolis(; temperature = 5.0)
end

# a drive with weighted folds beside a contact term with the pair's own `weight`, and a
# contact term over an unweighted neighborhood whose fold, around site 300, has a `weight`
@potts_model WFCopy begin
    @kinds medium cell
    @variables q(site) = 0.0
    @parameters begin
        A = 2.0
        C = 0.3
        S = 0.5
    end
    @lattice Lattice(DIMS; boundary = Periodic(), neighborhood = Moore(1))
    @neighborhoods begin
        wd = WD
        near = Moore(1)
    end
    @energy begin
        cells(cell) => (volume - 60.0)^2
        contacts(wd) => A * weight
        contacts(near) => C * weight * sum(weight * q[n] for n in wd(300))
    end
    @drive copy => S * (
        sum(weight for n in wd(target) if owner[n] == old) -
            sum(weight for n in wd(target) if owner[n] == new)
    )
    @sweep Metropolis(; temperature = 5.0)
end

"The model `name` with the update `q ~ fold` over the neighborhood `wd = nb`."
function fold_model(name, fold; nb = WD)
    return @eval begin
        @potts_model $name begin
            @kinds medium cell
            @variables q(site) = 0.0
            @lattice Lattice((24, 24); neighborhood = Moore(1))
            @neighborhoods wd = $nb
            @energy cells(cell) => (volume - 60.0)^2
            @after_mcs q ~ $fold
            @sweep Metropolis(; temperature = 5.0)
        end
    end
end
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

@testitem "weighted folds: every fold against weighted and unweighted sums" setup = [
    WeightedFoldsSetup,
] tags = [:potts] begin
    using PottsDynamics
    q = [mod(7a + 13b, 11) - 5.0 for a in 1:24, b in 1:24]
    prob = PottsProblem(
        WFFolds(; name = :m), [operating_point(); :q => q], (0, 4); seed = 3
    )
    unlike(v, f) = sum(x -> x[1] * f(x), v)
    for alg in (SequentialCPM(), CheckerboardCPM())
        u = solve(prob, alg; save_everystep = false).u[end]
        σ = Array(u.ownership)
        @test σ != two_cells()
        s = map(Array, u.site)
        # the weights, 1 and 1/2, are exact in Float32, and so are the sums
        @test s.sum_product == reference(v -> sum(x -> x[2] * x[3], v), σ, q)
        @test s.sum_ifelse == reference(v -> unlike(v, last), σ, q)
        @test s.sum_filter == s.sum_ifelse
        @test s.mean_product == reference(v -> sum(x -> x[2] * x[3], v) / 8, σ, q)
        @test s.max_product == reference(v -> maximum(x -> x[2] * x[3], v), σ, q)
        @test s.min_product == reference(v -> minimum(x -> x[2] * x[3], v), σ, q)
        @test s.heavy == reference(v -> sum(x -> x[2] * (x[3] > 0.75), v), σ, q)
        @test s.any_plain == reference(v -> any(first, v), σ, q)
        @test s.all_plain == reference(v -> all(first, v), σ, q)
        # over an unweighted neighborhood `weight` is 1
        plain = reference(v -> sum(x -> x[2], v), σ, q)
        @test s.unweighted_sum == plain
        @test s.unweighted_count == reference(v -> count(first, v), σ, q)
        @test s.unweighted_mean == plain ./ 8
        # control: the weighted and the unweighted folds differ
        @test s.sum_product != plain
        @test s.sum_filter != s.unweighted_count
        @test s.inline_sum == s.sum_product
        # an inner fold has its own `weight`
        @test s.nested == reference(v -> sum(x -> x[2] * x[3], v), σ, plain)
    end
end

@testitem "weighted folds: a drive and contact terms against an oracle" setup = [
    WeightedFoldsSetup,
] tags = [:potts] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    q = [mod(7a + 13b, 11) - 5.0 for a in 1:24, b in 1:24]
    prob = PottsProblem(
        WFCopy(; name = :m), [operating_point(); :q => q], (0, 20); seed = 1,
        track = (:energy_change,)
    )
    σ = two_cells()
    F = reference(v -> sum(x -> x[2] * x[3], v), σ, q)[300]
    @test F != 0
    # H, each unordered pair once
    function H(σ)
        e = sum(k -> (count(==(k), σ) - 60.0)^2, 1:2)
        for I in CartesianIndices(σ), (d, w) in BONDS
            J = at(I + d)
            σ[J] == σ[I] && continue
            e += 2.0 * w / 2 + 0.3 * F / 2
        end
        return e
    end
    @test total_energy(prob) ≈ H(σ) rtol = 1.0e-12
    ctx = PottsDynamics._host_ctx(prob)
    L = LinearIndices(σ)
    worst, copies, drives = 0.0, 0, 0
    for t in CartesianIndices(σ), (d, _) in BONDS
        s = at(t + d)
        old, new = σ[t], σ[s]
        old == new && continue
        prop = CorePotts.Proposal(L[t], L[s], Tuple(t), 1, old, new)
        τ = copy(σ)
        τ[t] = new
        drive = 0.5 * sum(BONDS) do (e, w)
            w * ((σ[at(t + e)] == old) - (σ[at(t + e)] == new))
        end
        dH = H(τ) - H(σ)
        worst = max(
            worst, abs(energy_change(prob, prob.u0, prop) - dH),
            abs(prob.f.delta_H(prob.u0, prob.p, prop, ctx) - dH - drive)
        )
        copies += 1
        drives += drive != 0
    end
    @test copies > 100 && drives > 100
    @test worst < 1.0e-9
    # the summed ΔH of a run counts the drive's work too: compared without the drive
    still = remake(prob; p = [:S => 0.0])
    for alg in (SequentialCPM(), CheckerboardCPM())
        sol = solve(still, alg; save_everystep = false)
        change = total_energy(prob, sol.u[end]) - total_energy(prob)
        @test sol.stats.accepted_energy_change ≈ change atol = 1.0e-9
        @test total_energy(prob, sol.u[end]) ≈ H(Array(sol.u[end].ownership)) rtol = 1.0e-12
        integ = init(prob, alg; save_everystep = false)
        foreach(_ -> step!(integ), 1:3)
        @test minimum(call_allocated(step!, integ) for _ in 1:5) == 0
    end
end

@testitem "weighted folds: folds that ignore the weights are refused" setup = [
    WeightedFoldsSetup,
] tags = [:potts] begin
    using PottsDynamics
    model(name) = Base.invokelatest(getfield(WeightedFoldsSetup, name); name = :m)
    compiled(name) = mtkcompile(model(name))
    function refused(name, fold; kw...)
        fold_model(name, fold; kw...)
        return thrown(() -> compiled(name))
    end
    @testset "$name" for (name, fold, words) in (
            (
                :WFCount, :(count(owner[n] != owner for n in wd(site))),
                ("`count` over the weighted neighborhood `wd`", "unweighted neighborhood"),
            ),
            (:WFSum, :(sum(q[n] for n in wd(site))), ("`sum` over", "`weight`", "`wd`")),
            (:WFMean, :(mean(q[n] for n in wd(site))), ("`mean` over", "`weight`")),
            (:WFMax, :(maximum(q[n] for n in wd(site))), ("`maximum` over", "`weight`")),
            (
                :WFMin, :(minimum(q[n] for n in wd(site) if owner[n] != 0)),
                ("`minimum` over", "`weight`"),
            ),
            (
                :WFProd, :(prod(q[n] for n in wd(site))),
                ("`prod` over", "`exp(sum(weight * log(x[n]) for n in wd(site)))`"),
            ),
            (
                :WFVar, :(var(q[n] for n in wd(site); corrected = false)),
                ("`var` over", "`sum(weight * (x[n] - m)^2 for n in wd(site)) / "),
            ),
            (
                :WFGeo, :(geomean(q[n] for n in wd(site))),
                (
                    "`geomean` over",
                    "`exp(sum(weight * log(x[n]) for n in wd(site)) / \
                        sum(weight for n in wd(site)))`",
                ),
            ),
            (
                :WFLog1p, :(log1p_geomean(q[n] for n in wd(site))),
                ("`log1p_geomean` over", "`expm1(sum(weight * log1p(x[n])"),
            ),
            # the weight that an inner fold reads is not the outer fold's
            (
                :WFInner,
                :(sum(sum(weight * q[m] for m in Moore(1)(n)) for n in wd(site))),
                ("`sum` over", "`wd`"),
            ),
            (
                :WFInline, :(sum(q[n] for n in $WD(site))),
                ("`sum` over a weighted neighborhood",),
            ),
        )
        e = refused(name, fold)
        @test e isa PottsDynamics.PottsCompileError
        # the statement and its line
        for w in (words..., "in @after_mcs q(t) ~", "weighted_folds_tests.jl")
            @test occursin(w, e.msg)
        end
        # these folds are not weighted by a factor in their body
        op = String(fold.args[1])
        op in ("prod", "var", "geomean", "log1p_geomean") &&
            @test !occursin("$op(weight", e.msg)
    end
    @testset "allowed: $name" for (name, fold, nb) in (
            (:WFAny, :(any(owner[n] != owner for n in wd(site))), WD),
            (:WFAll, :(all(owner[n] != owner for n in wd(site))), WD),
            (:WFArgmax, :(q[argmax(q[n] for n in wd(site))]), WD),
            (:WFOnly, :(only(owner[n] for n in wd(site) if q[n] > 1)), WD),
            (:WFDistinctPlain, :(distinct(owner[n] for n in wd(site))), WD),
            # the forms that the errors suggest
            (:WFProdForm, :(exp(sum(weight * log(q[n] + 1) for n in wd(site)))), WD),
            (
                :WFGeoForm,
                :(
                    exp(
                        sum(weight * log(q[n] + 1) for n in wd(site)) /
                            sum(weight for n in wd(site))
                    )
                ),
                WD,
            ),
            (
                :WFLog1pForm,
                :(
                    expm1(
                        sum(weight * log1p(q[n]) for n in wd(site)) /
                            sum(weight for n in wd(site))
                    )
                ),
                WD,
            ),
            (:WFPlainGeo, :(geomean(q[n] for n in wd(site))), Moore(1)),
            (:WFPlainCount, :(count(owner[n] != owner for n in wd(site))), Moore(1)),
            (:WFPlainSum, :(sum(q[n] for n in wd(site))), Moore(1)),
        )
        @test refused(name, fold; nb) === nothing
    end
    @testset "an extension that replaces the neighborhood" begin
        fold_model(:WFBase, :(sum(q[n] for n in wd(site))); nb = Moore(1))
        @test compiled(:WFBase) isa CompiledPottsSystem
        @eval WeightedFoldsSetup @potts_model WFReplaced begin
            @extend q = base = WFBase()
            @neighborhoods wd = $WD
        end
        e = thrown(() -> compiled(:WFReplaced))
        @test e isa PottsDynamics.PottsCompileError
        @test occursin("weighted neighborhood `wd`", e.msg)
    end
    @testset "an energy, a drive and an observed quantity" begin
        for (name, line) in (
                (:WFEnergy, :(@energy sites => sum(q[n] for n in wd(site)))),
                (:WFDrive, :(@drive copy => count(owner[n] == old for n in wd(target)))),
                (:WFObserved, :(@observed r(site) ~ maximum(q[n] for n in wd(site)))),
            )
            @eval WeightedFoldsSetup @potts_model $name begin
                @kinds medium cell
                @variables q(site) = 0.0
                @lattice Lattice((24, 24); neighborhood = Moore(1))
                @neighborhoods wd = $WD
                @energy cells(cell) => (volume - 60.0)^2
                $line
                @sweep Metropolis(; temperature = 5.0)
            end
            e = thrown(() -> compiled(name))
            @test e isa PottsDynamics.PottsCompileError
            @test occursin("weighted neighborhood `wd`", e.msg)
            @test occursin("in $(line.args[1])", e.msg)
        end
    end
    @testset "`weight` where there is none: $name" for (name, fold, word) in (
            (:WFShell, :(sum(weight for n in shell(site))), "shell"),
            (:WFPieces, :(pieces(n for n in shell(site) if weight > 0)), "shell"),
            (
                :WFDistinct, :(distinct(owner[n] for n in wd(site) if weight > 0.5)),
                "distinct",
            ),
        )
        fold_model(name, fold)
        e = thrown(() -> model(name))
        @test e isa ArgumentError
        @test occursin("`weight`", e.msg) && occursin(word, e.msg)
    end
end
