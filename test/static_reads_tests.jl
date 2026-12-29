# Reads that no copy changes, in the energy terms that refused them before: the kinds of a
# link's or triple's own cells (`α[kind[a]]`, #233), and a fold over a neighborhood of
# static site values in a `sites` term. ΔH of random copies against the total energy
# after minus before, and against a sum written here. Reads that a copy does change stay
# refused.

@testitem "link and angle terms: per-kind parameters of the term's cells (#233)" setup = [
    LinkExactSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    A, J = [0.0, 1.5, -2.0], [0.0 0.0 0.0; 0.0 1.0 3.0; 0.0 3.0 -2.0]
    extra = (
        :(@parameters α[kind] = [0.0, 1.5, -2.0]),
        :(@parameters J[kind, kind] = [0.0 0.0 0.0; 0.0 1.0 3.0; 0.0 3.0 -2.0]),
    )
    KINDS = [:seg, :other, :other, :seg, :other, :seg]
    K = [1, 2, 2, 1, 2, 1]
    problem(body; ordered = true) = PottsProblem(
        chain_model(body; ordered, extra, kinds = [:medium, :seg, :other]),
        [ownership => zigzag((40, 24)), :chain => LINKS, kind => KINDS], (0, 4)
    )
    # the link energy of `prob` against Σ over the alive links of f(p, q) d_pq
    function oracle(prob, f)
        flat = remake(prob; p = [:k => 0.0])
        lat = prob.lattice
        alive(u, c) = u.cell.volume[c] > 0
        H(u) = sum(
            f(p, q) * CorePotts.centroid_distance(Float64, u.cell, lat, p, q)
                for (p, q) in LINKS if alive(u, p) && alive(u, q);
            init = 0.0
        )
        return maximum(copies(prob; n = 100)) do (u, prop)
            a = after(prob, u, prop)
            d = energy_change(prob, u, prop) - energy_change(flat, u, prop)
            abs(d - (H(a) - H(u)))
        end
    end
    @testset "a link term, ordered = $ordered" for ordered in (true, false)
        prob = problem(
            quote
                links(chain) => k * (α[kind[a]] + J[kind[a], kind[b]]) * distance
            end; ordered
        )
        r = selfcheck(prob, copies(prob))
        @test r.finite && r.worst < 1.0e-8 && r.both > 10
        # an unordered link means the mean of its two orders (D-398)
        f(p, q) = J[K[p] + 1, K[q] + 1] +
            (ordered ? A[K[p] + 1] : (A[K[p] + 1] + A[K[q] + 1]) / 2)
        @test oracle(prob, f) < 1.0e-8
    end
    @testset "an angle term" begin
        prob = problem(
            quote
                angles(chain) => k * (α[kind[pivot]] + J[kind[a], kind[b]]) *
                    volume[pivot] / 25 * curvature^2
            end
        )
        r = selfcheck(prob, copies(prob))
        @test r.finite && r.worst < 1.0e-8 && r.both > 10
        flat = remake(prob; p = [:k => 0.0])
        @test abs(total_energy(prob, prob.u0) - total_energy(flat, flat.u0)) > 1.0e-3
    end
    # the kind of another cell, or of a site's owner, is σ or an unrelated cell
    @testset "refused: $E" for E in (
            :(α[kind[3]] * distance), :(α[kind[owner[40]]] * distance),
        )
        term = Expr(:block, :(links(chain) => $E))
        e = refusal(term; extra, kinds = [:medium, :seg, :other])
        @test says(e, "this energy reads", "which a copy changes")
    end
end

@testsetup module StaticReadsSetup
using PottsDynamics
const NMODEL = Ref(0)
# Cells near 25 sites with a static site variable `q`, a site variable `act` that a copy
# writes, and the site term `E`
function site_model(
        E; lattice = :(Lattice((24, 20); neighborhood = Moore(1))), more = ()
    )
    m = Module()
    Core.eval(m, :(using PottsDynamics))
    name = Symbol(:StaticSites, NMODEL[] += 1)
    return Core.eval(
        m, quote
            @potts_model $name begin
                @kinds medium c d
                @parameters begin
                    k = 1.0
                    J[kind] = [0.0, 2.0, -3.0]
                end
                @variables begin
                    q(site) = 0.0
                    act(site) = 0.0
                    y(cell) = 0.0
                end
                @neighborhoods wide = Moore(2)
                @lattice $lattice
                $(more...)
                @energy begin
                    cells => (volume - 25.0)^2
                    sites => $E
                end
                @on_copy act[target] ~ 1.0
                @sweep Metropolis(; temperature = 8.0)
            end
            $name(; name = :x)
        end
    )
end
function refusal(E; kw...)
    try
        mtkcompile(site_model(E; kw...))
    catch e
        while e isa LoadError
            e = e.error
        end
        return e
    end
    return nothing
end
# Two-kind square cells of side 5
function blocks(dims)
    σ = zeros(Int32, dims)
    for (c, (i, j)) in enumerate(((3, 3), (8, 3), (3, 8), (8, 8)))
        r = (i:(i + 4), j:(j + 4))
        length(dims) == 2 ? (σ[r...] .= c) : (σ[r..., 2:4] .= c)
    end
    return σ
end
const KINDS = [:c, :d, :d, :c]
end

@testitem "site terms: a fold over static neighbor values is exact" setup = [
    LinkExactSetup, StaticReadsSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    using PottsDynamics: CorePotts
    using .StaticReadsSetup: site_model, blocks, KINDS
    using Random: Xoshiro
    # The change of Σ_s J[kind(s)] Σ_{n ∈ wide(s)} q[n] by a copy at `t`, from a loop
    # written here (periodic lattices): the sums of the other sites do not change
    function dH_oracle(u, a, q, t)
        J = (0.0, 2.0, -3.0)
        table(u) = (o = u.ownership[t]; J[o == 0 ? 1 : Int(u.cell.kind[o]) + 1])
        I = Tuple(CartesianIndices(q)[t])
        Q = 0.0
        for d in CartesianIndices(ntuple(_ -> -2:2, ndims(q)))
            iszero(d) || (Q += q[mod1.(I .+ Tuple(d), size(q))...])
        end
        return (table(a) - table(u)) * Q
    end
    for (lattice, dims) in (
            (:(Lattice((24, 20); neighborhood = Moore(1))), (24, 20)),
            (:(Lattice((14, 14, 6); neighborhood = Moore(1))), (14, 14, 6)),
        )
        @testset "$(length(dims))D" begin
            sys = site_model(:(k * J[kind] * sum(q[n] for n in wide(site))); lattice)
            q = rand(Xoshiro(3), dims...)
            prob = PottsProblem(
                sys, [ownership => blocks(dims), kind => KINDS, :q => q], (0, 4)
            )
            flat = remake(prob; p = [:k => 0.0])
            pairs = copies(prob; n = 60)
            @test length(pairs) > 20
            worst = self = 0.0
            for (u, prop) in pairs
                a = after(prob, u, prop)
                dH = energy_change(prob, u, prop)
                dsite = dH - energy_change(flat, u, prop)
                worst = max(worst, abs(dsite - dH_oracle(u, a, q, prop.target)))
                dtot = total_energy(prob, a) - total_energy(prob, u) +
                    PottsDynamics._killing_credit(prob, u, prop, a)
                self = max(self, abs(dH - dtot))
            end
            @test worst < 1.0e-9
            @test self < 1.0e-8
        end
    end
    # the center's own values beside the fold, a filter and another fold kind
    @testset "the site's own reads inside and beside the fold" begin
        sys = site_model(
            :(
                k * ifelse(owner != 0, 1.0 + q, act) *
                    maximum(q[n] + (kind == d) for n in wide(site) if q[n] > 0.2)
            )
        )
        q = rand(Xoshiro(4), 24, 20)
        prob = PottsProblem(
            sys, [ownership => blocks((24, 20)), kind => KINDS, :q => q], (0, 4)
        )
        worst = 0.0
        for (u, prop) in copies(prob; n = 60)
            a = after(prob, u, prop)
            dtot = total_energy(prob, a) - total_energy(prob, u) +
                PottsDynamics._killing_credit(prob, u, prop, a)
            worst = max(worst, abs(energy_change(prob, u, prop) - dtot))
        end
        @test worst < 1.0e-8
    end
end

@testitem "site terms: reads of the neighbors' owners are refused" setup = [
    LinkExactSetup, StaticReadsSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    for (E, read) in (
            (:(count(owner[n] != owner for n in wide(site)) * 1.0), "owner[n]"),
            (:(sum(q[n] for n in wide(site) if kind[n] == c)), "kind[n]"),
            (:(sum(y[owner[n]] for n in wide(site))), "y[owner[n]]"),
            (:(sum(act[n] for n in wide(site))), "act[n]"),
            (:(sum(q[n] * act for n in wide(site))), "act"),
            (:(q * (owner[40] == 1)), "owner[40]"),
            (:(q * act[40]), "act[40]"),
        )
        e = StaticReadsSetup.refusal(E)
        @test says(e, "this energy reads `$read`", "which a copy changes", "site energy")
    end
end
