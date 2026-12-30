# Jumps in components (#175): a `JumpSystem` per cell or for the model, simulated exactly by
# `PottsDynamics.SSA`. The references are the exact law of the Markov chain (the exponential
# of its generator) and the method written out on the host with the documented draws.

@testsetup module JumpSetup
using PottsDynamics, Test
using PottsDynamics.SciMLBase: ReturnCode
using PottsDynamics: CorePotts, SSA, t, D
using PottsDynamics.ModelingToolkitBase: ModelingToolkitBase, System, JumpSystem, Pre,
    MassActionJump, ConstantRateJump, VariableRateJump, @variables, @parameters
isdefined(@__MODULE__, :PottsDevices) || include(joinpath(@__DIR__, "shared", "devices.jl"))

@variables N(t) = 0.0 Q(t) = 0.0 a(t) = 0.0 b(t) = 0.0 c(t) = 0.0
@parameters k = 3.0 γ = 0.2 β = 0.1 u = 1.0
mass(r, from, to) = MassActionJump(r, from, to; scale_rates = false)

# production, decay and dimerization of `N`, and a burst that splits a dimer `Q`
gene() = JumpSystem(
    [
        mass(k, [0 => 1], [N => 1]), mass(γ, [N => 1], [N => -1]),
        mass(β, [N => 2], [N => -2, Q => 1]),
        ConstantRateJump(0.3 * Q, [Q ~ Pre(Q) - 1, N ~ Pre(N) + 2]),
    ], t, [N, Q], [k, γ, β]; name = :gene
)
# only production and decay: Poisson with the mean `k / γ (1 - exp(-γ t))` from 0
birth_death() = JumpSystem(
    [mass(k, [0 => 1], [N => 1]), mass(γ, [N => 1], [N => -1])], t, [N], [k, γ];
    name = :gene
)
# A Boolean network in continuous time, as MaBoSS writes one: each node has a rate up and a
# rate down that depend on the others.
on(x) = x > 0.5
node(x, up, down) = ConstantRateJump(ifelse(on(x), down, up), [x ~ 1 - Pre(x)])
network() = JumpSystem(
    [
        node(a, ifelse(on(c), 0.2u, 1.0u), 0.3),
        node(b, ifelse(on(a), 1.5, 0.1), 0.4),
        node(c, ifelse(on(a) & on(b), 2.0, 0.05), 0.5),
    ], t, [a, b, c], [u]; name = :gene
)

@potts_model Host begin
    @structural_parameters begin
        sys = gene()
        n = 20
    end
    @kinds medium cell other
    @parameters V₀ = 25.0
    @components cells(cell) gene = sys
    @lattice Lattice((n, n))
    @energy cells => (volume - V₀)^2
    @sweep Metropolis(; temperature = 5.0)
end
function two()
    σ = zeros(Int32, 20, 20)
    σ[4:8, 4:8] .= 1
    σ[12:16, 12:16] .= 2
    return [ownership => σ, kind => [:cell, :other]]
end

"""`4096` cells of 2 × 2 sites at rest: one sample of the jumps per cell."""
function many()
    σ = [Int32((i - 1) ÷ 2 * 64 + (j - 1) ÷ 2 + 1) for i in 1:128, j in 1:128]
    return [ownership => σ, kind => fill(:cell, 4096), :V₀ => 4.0]
end

"""
`mcs` MCS of the direct method for one cell on the host, with the documented draws.
`rates(x)` gives the rates and `fire(x, j)` the state after jump `j`.
"""
function direct(rates, fire, x, mcs; T = Float64, seed = 0, replica = 0, entity, name)
    key = CorePotts.RNGKey(seed, replica, 0)
    s = CorePotts.stream_id("Potts.jumps.$name")
    for m in 0:(mcs - 1)
        left, e = one(T), 0
        while true
            sums = cumsum(T.(rates(x)))
            sums[end] > 0 || break
            w = CorePotts.draw(key, m, entity, s, e)
            left -= CorePotts.exponential(T, w[1]) / sums[end]
            left > 0 || break
            x = fire(x, findfirst(>(CorePotts.uniform(T, w[2]) * sums[end]), sums))
            e += 1
        end
    end
    return x
end
gene_rates((n, q)) = (3.0, 0.2 * n, 0.1 * n * (n - 1), 0.3 * q)
gene_fire((n, q), j) = ((n + 1, q), (n - 1, q), (n - 2, q + 1), (n + 2, q - 1))[j]
cell(i, generation = 1) = CorePotts.cell_entity(i, generation)
failed(s) = s.retcode == ReturnCode.Failure

# Every lifecycle rule beside jumps, at fixed times
@potts_model Events begin
    @structural_parameters sys = gene()
    @kinds medium cell other
    @parameters V₀ = 25.0
    @components cells(cell) gene = sys
    @lattice Lattice((24, 24))
    @energy cells => (volume - V₀)^2
    @remove cells(other) when = mcs == 2
    @create cell when = mcs == 4, at = Sphere((18.0, 18.0), 2.5)
    @divide cells(cell) when = mcs == 6
    @transition cells(cell) => other when = mcs == 9
    @transition cells(other) => cell when = mcs == 12
    @sweep Metropolis(; temperature = 2.0)
end
function events_problem(; kw...)
    σ = zeros(Int32, 24, 24)
    σ[4:9, 4:9] .= 1
    σ[4:8, 15:19] .= 2
    return PottsProblem(
        Events(; name = :e), [ownership => σ, kind => [:cell, :other]], (0, 15);
        seed = 6, capacity = 8, kw...
    )
end
events_state(st) = map(
    n -> Array(getproperty(st.cell, n)), (:gene₊N, :gene₊Q, :kind, :generation)
)

function says(f, words...)
    m = try
        f()
        ""
    catch e
        e isa Union{ArgumentError, PottsDynamics.PottsCompileError} || rethrow()
        sprint(showerror, e)
    end
    return all(w -> occursin(w, m), words) || (println(m); false)
end
include(joinpath(@__DIR__, "shared", "export_visible.jl"))
end

@testitem "jumps: Gillespie's direct method with the documented draws" setup = [
    JumpSetup,
] tags = [:potts, :symbolic, :jumps] begin
    J = JumpSetup
    @testset "$(nameof(typeof(alg))) $T" for alg in (SequentialCPM(), CheckerboardCPM()),
            T in (Float64, Float32)
        h = J.Host(; name = :h)
        sol = solve(PottsProblem(h, two(), (0, 12); seed = 3, T), alg)
        @test sol.retcode == ReturnCode.Success
        for m in (1, 5, 12)
            i = findfirst(==(m), sol.t)
            n, q = J.direct(
                J.gene_rates, J.gene_fire, (0, 0), m;
                T, seed = 3, entity = J.cell(1), name = "gene"
            )
            # whole numbers, exactly
            @test sol[h.gene.N][i][1] == n && sol[h.gene.Q][i][1] == q
        end
        @test sol[h.gene.N][end][1] > 0
        # the cell of the other kind is dormant
        @test all(x -> x[2] == 0, sol[h.gene.N])
    end
    @testset "one instance for the model" begin
        @potts_model Whole begin
            @structural_parameters sys = JumpSetup.gene()
            @kinds medium cell
            @components model gene = sys
            @lattice Lattice((20, 20))
            @energy cells(cell) => (volume - 25.0)^2
            @sweep Metropolis(; temperature = 5.0)
        end
        σ, _ = two()
        sol = solve(
            PottsProblem(Whole(; name = :w), [σ, kind => [:cell, :cell]], (0, 8); seed = 3),
            SequentialCPM()
        )
        @test (sol[:gene₊N][end], sol[:gene₊Q][end]) == J.direct(
            J.gene_rates, J.gene_fire, (0, 0), 8; seed = 3, entity = 0, name = "gene"
        )
    end
end

@testitem "jumps: the exact law of the chain" setup = [JumpSetup] tags = [
    :potts, :symbolic, :jumps,
] begin
    using LinearAlgebra: exp
    J = JumpSetup
    sample(sys, mcs; kw...) = solve(
        PottsProblem(J.Host(; name = :h, sys, n = 128), J.many(), (0, mcs); kw...),
        CheckerboardCPM(); save_everystep = false
    )
    # Pearson's statistic of the counts `o` against the probabilities `p`, and a bound that
    # a true law passes with a probability above 0.9999 (Wilson and Hilferty, z = 3.9)
    χ²(o, p) = sum((o .- sum(o) .* p) .^ 2 ./ (sum(o) .* p))
    bound(df) = df * (1 - 2 / 9df + 3.9 * sqrt(2 / 9df))^3
    @testset "a Boolean network in continuous time, $T" for T in (Float64, Float32)
        G = zeros(8, 8)
        for s in 0:7
            a, b, c = (s >> i & 1 == 1 for i in 0:2)
            flips = (
                a ? 0.3 : c ? 0.2 : 1.0, b ? 0.4 : a ? 1.5 : 0.1,
                c ? 0.5 : a & b ? 2.0 : 0.05,
            )
            for (i, r) in enumerate(flips)
                G[xor(s, 1 << (i - 1)) + 1, s + 1] += r
                G[s + 1, s + 1] -= r
            end
        end
        for mcs in (1, 3)
            sol = sample(J.network(), mcs; seed = 11, T)
            a, b, c = (Int.(sol[Symbol("gene₊", n)][end]) for n in "abc")
            @test all(in((0, 1)), a) && length(a) == 4096
            o = [count(==(s), a .+ 2 .* b .+ 4 .* c) for s in 0:7]
            @test χ²(o, exp(mcs .* G)[:, 1]) < bound(7)
            # the law one MCS later is told apart
            @test χ²(o, exp((mcs + 1) .* G)[:, 1]) > 2 * bound(7)
        end
    end
    @testset "production and dimerization" begin
        # `(N, dimers formed)` with `N ≤ 30`: only `N` is needed
        sys = J.JumpSystem(
            [
                J.mass(J.k, [0 => 1], [J.N => 1]), J.mass(J.γ, [J.N => 1], [J.N => -1]),
                J.mass(J.β, [J.N => 2], [J.N => -2]),
            ], J.t, [J.N], [J.k, J.γ, J.β]; name = :gene
        )
        G = zeros(31, 31)
        for n in 0:30, (to, r) in ((n + 1, 3.0), (n - 1, 0.2n), (n - 2, 0.1n * (n - 1)))
            0 <= to <= 30 && r > 0 || continue
            G[to + 1, n + 1] += r
            G[n + 1, n + 1] -= r
        end
        p = exp(4 .* G)[:, 1]
        n = Int.(sample(sys, 4; seed = 5)[:gene₊N][end])
        @test minimum(n) >= 0
        o = [[count(==(i), n) for i in 0:9]; count(>=(10), n)]
        @test χ²(o, [p[1:10]; sum(p[11:end])]) < bound(10)
    end
    @testset "the rates mean what JumpProcesses means" begin
        using PottsDynamics.ModelingToolkitBase: complete, JumpProblem
        using PottsDynamics.ModelingToolkitBase.JumpProcesses: SSAStepper
        jp = JumpProblem(complete(J.gene()), [J.N => 0, J.Q => 0], (0.0, 4.0))
        ends = [solve(jp, SSAStepper(); seed = s).u[end] for s in 1:4000]
        sol = sample(J.gene(), 4; seed = 8)
        for (i, x) in enumerate((:gene₊N, :gene₊Q))
            ref, own = Float64[u[i] for u in ends], sol[x][end]
            mean(v) = sum(v) / length(v)
            var(v) = sum(abs2, v .- mean(v)) / (length(v) - 1)
            se = sqrt(var(ref) / length(ref) + var(own) / length(own))
            @test abs(mean(ref) - mean(own)) < 4.5se
            @test abs(var(ref) / var(own) - 1) < 0.15
        end
    end
end

@testitem "jumps: rare events" setup = [JumpSetup] tags = [
    :potts, :symbolic, :jumps,
] begin
    J, CP = JumpSetup, PottsDynamics.CorePotts
    @testset "the waiting time, $T" for T in (Float32, Float64)
        # The words whose waiting time is below `r`: `1 - exp(-r)` of all of them. The
        # waiting time increases with the word, so the first 2^18 hold them all.
        for r in (1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5)
            n = count(x -> CP.exponential(T, x) < T(r), UInt32(0):UInt32(2^18))
            @test n ≈ -expm1(-r) * 2.0^32 atol = 1
        end
        # the largest words
        ends = [CP.exponential(T, typemax(UInt32) - x) for x in UInt32(0):UInt32(1000)]
        @test issorted(ends; rev = true) && all(x -> 14 < x < 24, ends)
    end
    # An event at the rate 3e-8 per MCS, below the resolution 6e-8 of a uniform `Float32`.
    # (The seed was searched for: its first word is small enough for the event.)
    seed, rate = 90751112, 3.0e-8
    word = CP.draw(CP.RNGKey(seed, 0, 0), 0, J.cell(1), CP.stream_id("Potts.jumps.gene"), 0)
    @test word[1] < rate * 2.0^32
    rare = J.JumpSystem([J.mass(rate, [0 => 1], [J.N => 1])], J.t, [J.N], []; name = :gene)
    for T in (Float64, Float32), alg in (SequentialCPM(), CheckerboardCPM())
        prob = PottsProblem(J.Host(; name = :h, sys = rare), two(), (0, 3); seed, T)
        @test [n[1] for n in solve(prob, alg)[:gene₊N]] == [0, 1, 1, 1]
    end
end

@testitem "jumps: the event cap and bad rates end the run" setup = [JumpSetup] tags = [
    :potts, :symbolic, :jumps,
] begin
    J = JumpSetup
    system(jumps) = J.JumpSystem(jumps, J.t, [J.N], []; name = :gene)
    fast(r) = system([J.mass(r, [0 => 1], [J.N => 1])])
    run(sys; alg = SequentialCPM(), kw...) = solve(
        PottsProblem(J.Host(; name = :h, sys), two(), (0, 6); seed = 1, kw...), alg
    )
    @testset "$(nameof(typeof(alg)))" for alg in (SequentialCPM(), CheckerboardCPM())
        sys = fast(40.0)
        few = PottsDynamics.SSA(; max_events = 5)
        sol = @test_logs (:warn, r"max_events") match_mode = :any run(
            sys; alg, ode_solver = few
        )
        @test sol.retcode == ReturnCode.Failure
        @test run(sys; alg).retcode == ReturnCode.Success
        # a negative rate, and one that is not finite
        for r in (J.N - 1.0, 1 / J.N)
            bad = system([J.ConstantRateJump(r, [J.N ~ J.Pre(J.N) + 1])])
            s = @test_logs (:warn, r"rate of a jump") match_mode = :any run(bad; alg)
            @test s.retcode == ReturnCode.Failure
        end
    end
    @testset "exactly max_events events are allowed" begin
        # five molecules decay at once: five events, and then the sum of the rates is 0
        decay = system([J.mass(1000.0, [J.N => 1], [J.N => -1])])
        h = J.Host(; name = :h, sys = decay)
        five = [two(); h.gene.N => 5.0]
        for (n, code) in ((5, ReturnCode.Success), (4, ReturnCode.Failure))
            prob = PottsProblem(
                h, five, (0, 2); ode_solver = PottsDynamics.SSA(; max_events = n)
            )
            s = solve(prob, SequentialCPM(); verbose = false)
            @test s.retcode == code
            n == 5 && @test s[h.gene.N][end] == [0, 5]
        end
    end
    @testset "the state of a failed run holds the failure" begin
        prob = PottsProblem(
            J.Host(; name = :h, sys = fast(40.0)), two(), (0, 6);
            ode_solver = PottsDynamics.SSA(; max_events = 5)
        )
        bad = solve(prob, SequentialCPM(); verbose = false)
        # also with a cap that would do
        again = remake(prob; u0 = bad.u[end], ode_solver = PottsDynamics.SSA())
        @test solve(again, SequentialCPM(); verbose = false).retcode == ReturnCode.Failure
        fresh = remake(prob; ode_solver = PottsDynamics.SSA())
        @test solve(fresh, SequentialCPM()).retcode == ReturnCode.Success
    end
end

@testitem "jumps: solvers, couplings and symbols" setup = [JumpSetup] tags = [
    :potts, :symbolic, :jumps,
] begin
    using PottsDynamics.SymbolicIndexingInterface: setp, getp
    using PottsDynamics.ModelingToolkitBase: @poissonians
    J = JumpSetup
    SSA = PottsDynamics.SSA
    h = J.Host(; name = :h)
    build(; kw...) = PottsProblem(h, two(), (0, 6); seed = 3, kw...)
    run(p) = solve(p, SequentialCPM())[h.gene.N]
    @testset "solvers" begin
        ref = run(build())
        # an ODE solver does not apply to jumps
        for s in (ExplicitEuler(), PottsDynamics.RK4(), EulerMaruyama())
            @test run(build(; ode_solver = s)) == ref
        end
        # the cap is no part of the law
        @test run(build(; ode_solver = SSA(; max_events = 77))) == ref
        @test run(build(; solvers = [h.gene => SSA(; max_events = 77)])) == ref
        @test run(remake(build(); solvers = [h.gene.N => SSA(), h.gene.Q => SSA()])) == ref
        @test J.says(
            () -> build(; solvers = [h.gene => PottsDynamics.RK4()]), "gene₊", "SSA", "RK4"
        )
        @test J.says(
            () -> build(; solvers = [h.gene.N => SSA(; max_events = 7)]), "one component",
            "gene₊N", "gene₊Q"
        )
        @test J.says(() -> SSA(; max_events = 0), "at least 1")
        # an ODE takes no `SSA`
        ode = J.System([J.D(J.N) ~ -J.N], J.t; name = :gene)
        d = J.Host(; name = :h, sys = ode)
        @test J.says(
            () -> PottsProblem(d, two(), (0, 6); ode_solver = SSA()), "gene₊N", "ODE"
        )
    end
    @testset "beside an ODE component, and coupled to it" begin
        @potts_model Coupled begin
            @structural_parameters begin
                jumps = JumpSetup.birth_death()
                ode = JumpSetup.System(
                    [JumpSetup.D(JumpSetup.a) ~ JumpSetup.u - 0.5 * JumpSetup.a],
                    JumpSetup.t; name = :sig
                )
            end
            @kinds medium cell other
            @components cells(cell) gene = jumps
            @components cells(cell) sig = ode
            @equations begin
                gene.k ~ 2.0 * sig.a + 0.1 * volume / 25
                sig.u ~ gene.N
            end
            @lattice Lattice((20, 20))
            @energy cells => (volume - 25.0)^2
            @sweep Metropolis(; temperature = 1.0)
        end
        w = Coupled(; name = :w)
        prob = PottsProblem(w, two(), (0, 8); seed = 2, ode_solver = PottsDynamics.RK4())
        sol = solve(prob, SequentialCPM())
        N, A = sol[w.gene.N], sol[w.sig.a]
        # both read the state at the start of the MCS (the volume after the sweep)
        for i in 1:8
            f(y) = N[i][1] - 0.5 * y
            k1 = f(A[i][1]); k2 = f(A[i][1] + k1 / 2); k3 = f(A[i][1] + k2 / 2)
            k4 = f(A[i][1] + k3)
            @test A[i + 1][1] ≈ A[i][1] + (k1 + 2k2 + 2k3 + k4) / 6
        end
        @test N[end][1] > 0
        ks = [2.0 * A[i][1] + 0.1 * sol.u[i + 1].cell.volume[1] / 25 for i in 1:8]
        # the direct method with the coupled rate of each MCS
        x = 0
        key, s = CorePotts.RNGKey(2, 0, 0), CorePotts.stream_id("Potts.jumps.gene")
        for i in 1:8
            left, e = 1.0, 0
            while true
                total = ks[i] + 0.2x
                d = CorePotts.draw(key, i - 1, J.cell(1), s, e)
                left -= CorePotts.exponential(Float64, d[1]) / total
                left > 0 || break
                x += CorePotts.uniform(Float64, d[2]) * total < ks[i] ? 1 : -1
                e += 1
            end
            @test N[i + 1][1] == x
        end
    end
    @testset "an unknown given twice in a mass-action jump" begin
        final(net) = solve(
            PottsProblem(
                J.Host(;
                    name = :h, sys = J.JumpSystem(
                        [J.mass(J.k, [0 => 1], net)], J.t, [J.N, J.Q], [J.k]; name = :gene
                    )
                ), two(), (0, 6); seed = 3
            ), SequentialCPM()
        )
        twice, once = final([J.N => 1, J.Q => 1, J.N => 1]), final([J.N => 2, J.Q => 1])
        @test twice[:gene₊N] == once[:gene₊N] == 2 .* twice[:gene₊Q]
        @test twice[:gene₊N][end][1] > 0
        @test all(iszero, final([J.N => 1, J.N => -1])[:gene₊N][end])
    end
    @testset "symbols" begin
        prob = build()
        @test prob.ps[h.gene.k] == 3
        @test remake(prob; p = [h.gene.k => 9.0]).ps[h.gene.k] == 9
        integ = init(prob, SequentialCPM())
        setp(integ, h.gene.k)(integ, 0.0)
        @test getp(integ, h.gene.k)(integ) == 0
        solve!(integ)
        @test integ[h.gene.N][1] == 0
        # the jumps stay in the inner System as MTK's own
        M = PottsDynamics.ModelingToolkitBase
        @test length(M.jumps(PottsDynamics.inner(h))) == 4
        # `@poissonians` is the same process
        @poissonians P(J.k) R(J.γ * J.N)
        q = J.Host(;
            name = :h, sys = J.System([J.D(J.N) ~ P - R], J.t; name = :gene)
        )
        s = solve(
            PottsProblem(q, two(), (0, 40); seed = 3), SequentialCPM();
            save_everystep = false
        )
        @test s.retcode == ReturnCode.Success && s[q.gene.N][end][1] > 0
    end
    @testset "composed and extended models" begin
        @potts_model Plain begin
            @kinds medium cell
            @lattice Lattice((20, 20))
            @energy cells(cell) => (volume - 25.0)^2
            @sweep Metropolis(; temperature = 5.0)
        end
        σ, _ = two()
        op = [σ, kind => [:cell, :cell]]
        g = compose(Plain(; name = :g), J.gene())
        s = solve(PottsProblem(g, op, (0, 8); seed = 3), SequentialCPM())
        @test (s[g.gene.N][end], s[g.gene.Q][end]) == J.direct(
            J.gene_rates, J.gene_fire, (0, 0), 8; seed = 3, entity = 0, name = "gene"
        )
        @potts_model Child begin
            @extend b = JumpSetup.Host()
            @equations b.gene.k ~ 0.0
        end
        c = solve(PottsProblem(Child(; name = :c), two(), (0, 8)), SequentialCPM())
        @test all(iszero, c[:gene₊N][end])
    end
    @testset "a remake adds and removes the status word" begin
        word = PottsDynamics.CorePotts.MODEL_STATUS
        ode = J.Host(; name = :h, sys = J.System([J.D(J.N) ~ -J.N], J.t; name = :gene))
        p = PottsProblem(ode, two(), (0, 4))
        @test !haskey(p.u0.model, word) && haskey(build().u0.model, word)
        r = remake(p; ode_solver = PottsDynamics.Rosenbrock23())
        @test haskey(r.u0.model, word)
        @test solve(r, SequentialCPM()).retcode == ReturnCode.Success
        @test keys(remake(r; ode_solver = ExplicitEuler()).u0.model) == keys(p.u0.model)
    end
end

@testitem "jumps: lifecycle events, in single runs and in a batch on the host" setup = [
    JumpSetup,
] tags = [:potts, :symbolic, :jumps] begin
    using PottsDynamics.CorePotts: CorePotts, KernelAbstractions
    include(
        joinpath(@__DIR__, "..", "lib", "CorePotts", "test", "shared", "host_batch.jl")
    )
    J = JumpSetup
    @testset "single runs, $(nameof(typeof(alg)))" for alg in
        (SequentialCPM(), CheckerboardCPM())
        sol = solve(J.events_problem(), alg; saveat = 1)
        @test sol.retcode == ReturnCode.Success
        at(m) = sol.u[findfirst(==(m), sol.t)].cell      # the state after `m` MCS
        # one MCS (`m`) of the events of cell `c`, of the generation at its start
        function next(st, c, m)
            key = CorePotts.RNGKey(6, 0, 0)
            s = CorePotts.stream_id("Potts.jumps.gene")
            x, left, e = (st.gene₊N[c], st.gene₊Q[c]), 1.0, 0
            while true
                sums = cumsum(collect(J.gene_rates(x)))
                w = CorePotts.draw(key, m, J.cell(c, st.generation[c]), s, e)
                left -= CorePotts.exponential(Float64, w[1]) / sums[end]
                left > 0 || return x
                j = findfirst(>(CorePotts.uniform(Float64, w[2]) * sums[end]), sums)
                x, e = J.gene_fire(x, j), e + 1
            end
        end
        state(st, c) = (st.gene₊N[c], st.gene₊Q[c])
        # cell 1 beside the removal and the creation
        @test all(m -> state(at(m + 1), 1) == next(at(m), 1, m), 0:5)
        # the created cell starts at the default and has events from the next MCS
        c = only(findall(i -> at(5).volume[i] > 0 && at(4).volume[i] == 0, 1:8))
        @test state(at(5), c) == (0, 0) && state(at(6), c) == next(at(5), c, 5)
        # a daughter takes the counts of its parent, then its own events
        born = findall(i -> at(7).volume[i] > 0 && at(6).volume[i] == 0, 1:8)
        @test length(born) == 2
        for d in born
            @test any(i -> state(at(7), d) == state(at(7), i), setdiff(1:8, born))
            @test state(at(8), d) == next(at(7), d, 7)
        end
        # dormant in the other kind, and again active in its own
        live = findall(>(0), at(10).volume)
        for i in live
            @test allequal(state(at(m), i) for m in 10:13)
            @test state(at(14), i) == next(at(13), i, 13)
        end
    end
    @testset "batch, $T, workgroup $G" for T in (Float64, Float32), G in (0, 64)
        alg = CheckerboardCPM()
        prob = J.events_problem(; T)
        probs = [remake(prob; replica = r) for r in 0:3]
        B = host_batch(probs, alg; group = G, fuse = 4)
        CorePotts._batch_solve!(B)
        ends = [J.events_state(b.state) for b in B.integs]
        for (q, b, e) in zip(probs, B.integs, ends)
            solo = host_solo(q, alg; save_start = false, save_everystep = false)
            foreach(_ -> step!(solo), 1:15)
            @test b.t == 15 && e == J.events_state(solo.state)
        end
        @test allunique(first.(ends))
    end
    @testset "failures of some trajectories, $T" for T in (Float64, Float32)
        alg = CheckerboardCPM()
        prob = J.events_problem(; T, ode_solver = PottsDynamics.SSA(; max_events = 16))
        probs = [remake(prob; replica = r) for r in 0:5]
        B = host_batch(probs, alg; run = (; verbose = false))
        CorePotts._batch_solve!(B)
        quiet = (; verbose = false, save_everystep = false)
        solo = [solve!(host_solo(q, alg; quiet...)) for q in probs]
        @test [b.retcode for b in B.integs] == [s.retcode for s in solo]
        @test 0 < count(J.failed, solo) < 6
        for (b, s) in zip(B.integs, solo)
            J.failed(s) || @test J.events_state(b.state) == J.events_state(s.u[end])
        end
    end
end

@testitem "jumps: warm steps allocate nothing" setup = [JumpSetup] tags = [
    :potts, :symbolic, :jumps,
] begin
    include(joinpath(@__DIR__, "shared", "call_allocs.jl"))
    @testset "$(nameof(typeof(alg))) $T" for alg in (SequentialCPM(), CheckerboardCPM()),
            T in (Float64, Float32)
        for sys in (JumpSetup.gene(), JumpSetup.network())
            prob = PottsProblem(JumpSetup.Host(; name = :h, sys), two(), (0, 50); T)
            integ = init(prob, alg; save_everystep = false)
            step!(integ)
            @test (call_allocated(step!, integ)) == 0
        end
    end
end

@testitem "jumps: what is refused, by name" setup = [JumpSetup] tags = [
    :potts, :symbolic, :jumps,
] begin
    J = JumpSetup
    using PottsDynamics.ModelingToolkitBase: System, JumpSystem, Pre, ConstantRateJump,
        VariableRateJump, @brownians, @poissonians
    N, Q, t, k = J.N, J.Q, J.t, J.k
    comp(js; ps = [k]) = mtkcompile(
        J.Host(; name = :h, sys = JumpSystem(js, t, [N, Q], ps; name = :gene))
    )
    up = [N ~ Pre(N) + 1]
    # Julia functions, which nothing could read or compile for a device
    rate(u, p, t) = 1.0
    affect!(integ) = (integ.u[1] += 1)
    @test J.says(() -> comp([ConstantRateJump(rate, up)]), "Julia function", "symbolic")
    @test J.says(() -> comp([ConstantRateJump(k, affect!)]), "affect", "N ~ Pre(N) + 1")
    @test J.says(() -> comp([ConstantRateJump(rate, affect!)]), "Julia function")
    # a reactant given twice, which JumpProcesses would let react with itself
    @test J.says(() -> comp([J.mass(k, [N => 1, N => 1], [N => -2])]), "twice", "N(t) => n")
    # what is not an exact simulation of constant rates
    @test J.says(() -> comp([VariableRateJump(k * (1 + sin(t)), up)]), "time", "gene.p")
    @test J.says(() -> comp([ConstantRateJump(k, [N ~ Q + 1])]), "Pre(", "after the event")
    # ODEs or noise in the same System
    @brownians W
    @poissonians P(k)
    for eq in (J.D(N) ~ -N + P, J.D(N) ~ W + P)
        @test J.says(
            () -> mtkcompile(J.Host(; name = :h, sys = System([eq], t; name = :gene))),
            "gene", "two components"
        )
    end
    # an affect that MTKBase leaves without its subsystem's name
    inner = JumpSystem([ConstantRateJump(k, up)], t, [N], [k]; name = :low)
    top = System(PottsDynamics.Equation[], t; systems = [inner], name = :gene)
    @test J.says(() -> mtkcompile(J.Host(; name = :h, sys = top)), "low", "own component")
    # mass-action jumps are renamed
    low = System(PottsDynamics.Equation[], t; systems = [J.birth_death()], name = :gene)
    s = solve(
        PottsProblem(J.Host(; name = :h, sys = low), two(), (0, 9)), SequentialCPM()
    )
    @test s[Symbol("gene₊gene₊N")][end][1] > 0
end

@testitem "jumps: units" setup = [JumpSetup] tags = [:potts, :units, :jumps] begin
    using DynamicQuantities: @u_str
    using PottsDynamics.ModelingToolkitBase: @variables, @parameters
    J = JumpSetup
    @variables n(J.t) = 0.0 m(J.t) = 0.0 [unit = u"mol"]
    @parameters r = 1.0 [unit = u"s^-1"] w = 1.0 [unit = u"m"] q = 1.0 [unit = u"mol"]
    comp(js, x) = mtkcompile(
        J.Host(;
            name = :h,
            sys = J.JumpSystem(js, J.t, [x], [r, w, q]; name = :gene, checks = false)
        )
    )
    P = J.Pre
    @test comp([J.mass(r, [0 => 1], [n => 1]), J.mass(r, [n => 1], [n => -1])], n) isa
        CompiledPottsSystem
    @test comp([J.ConstantRateJump(r, [m ~ P(m) + q])], m) isa CompiledPottsSystem
    @test J.says(
        () -> comp([J.ConstantRateJump(w, [n ~ P(n) + 1])], n), "the rate of", "per unit"
    )
    @test J.says(
        () -> comp([J.ConstantRateJump(r, [m ~ P(m) + r])], m), "units"
    )
end

@testitem "jumps on the device (Float32)" setup = [JumpSetup] tags = [
    :potts, :device,
] begin
    @testset "jumps on the device (Float32)" begin
        if isdefined(@__MODULE__, :PottsDevices) && PottsDevices.on_device()
            J = JumpSetup
            backend = PottsDevices.device_backend()
            alg = CheckerboardCPM()
            nosave = (; save_everystep = false)
            for (sys, names) in (
                    (J.gene(), (:gene₊N, :gene₊Q)),
                    (J.network(), (:gene₊a, :gene₊b, :gene₊c)),
                )
                h = J.Host(; name = :h, sys, n = 128)
                prob = PottsProblem(h, J.many(), (0, 6); seed = 3, T = Float32)
                gpu = solve(prob, alg; backend, nosave...)
                cpu = solve(prob, alg; nosave...)
                @test gpu.retcode == ReturnCode.Success
                # the same events: a rounding of the last digit can change one in thousands
                for n in names
                    @test count(Array(gpu[n][end]) .!= Array(cpu[n][end])) <= 4
                end
            end
            # the cap is reported
            prob = PottsProblem(
                J.Host(; name = :h), two(), (0, 6); T = Float32,
                ode_solver = PottsDynamics.SSA(; max_events = 1)
            )
            @test solve(prob, alg; backend, nosave..., verbose = false).retcode ==
                ReturnCode.Failure
            # some trajectories of a batch fail, as in solo runs
            prob = J.events_problem(;
                T = Float32, ode_solver = PottsDynamics.SSA(; max_events = 16)
            )
            quiet = (; backend, nosave..., verbose = false)
            batch = solve(
                EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 6, quiet...
            )
            solo = [
                solve(remake(prob; replica = s.prob.replica), alg; quiet...)
                    for s in batch.u
            ]
            @test [s.retcode for s in batch.u] == [s.retcode for s in solo]
            @test 0 < count(J.failed, solo) < 6
            for (b, s) in zip(batch.u, solo)
                J.failed(s) || @test J.events_state(b.u[end]) == J.events_state(s.u[end])
            end
            # a batch equals solo runs, with every lifecycle event
            prob = J.events_problem(; T = Float32)
            batch = solve(
                EnsembleProblem(prob), alg, EnsembleBatched(); trajectories = 4, backend,
                nosave...
            )
            for sol in batch.u
                solo = solve(
                    remake(prob; replica = sol.prob.replica), alg; backend, nosave...
                )
                @test J.events_state(sol.u[end]) == J.events_state(solo.u[end])
                @test sum(Array(sol.u[end].cell.gene₊N)) > 0
            end
        else
            @test_skip "device (POTTS_GPU=metal|rocm)"
        end
    end
end
