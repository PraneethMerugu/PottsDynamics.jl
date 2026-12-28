# Two-sided face coefficients (`DivKGrad(:face)`, `across`): the systems and the oracle, a
# dense matrix built from the face formula site by site, with no code of the package.
using Test, LatticePDE
using ModelingToolkitBase: ModelingToolkitBase as MTKB, @parameters, @variables,
    PDESystem, t_nounits as t, D_nounits as D
using Symbolics: Symbolics, Num, Equation, unwrap
using LatticeFields: LatticeFields, Problems as LFP
using KernelAbstractions: KernelAbstractions
using LinearAlgebra: I, eigvals
# the byte-identity gate of the update pass
get!(ENV, "LATTICEPDE_CHECK_FUSION", "1")

@parameters x y z Dc = 0.1 h_ = 0.5 kd = 0.2 sc = 0.3
@parameters P[1:3, 1:3] = zeros(3, 3) B[1:3, 1:3] = ones(3, 3)
@variables c(..) own(..)::Int32 [input = true, bounds = (0, 10^6)]
@variables kin(..)::Int32 [input = true, bounds = (0, 2)]
@variables rim(..)::Bool [input = true, bounds = (0, 1)]
@variables inside(..)::Bool [input = true]

# permeabilities (length per time, symmetric) and the bias of each ordered pair of kinds
const PM = [0.0 0.02 0.0; 0.02 0.05 0.03; 0.0 0.03 0.04]
const BM = [1.0 0.5 1.0; 2.0 1.0 0.25; 1.0 1.5 1.0]

# four touching cells (two kinds) in a medium frame, on 2D and 3D grids
function cells(dims)
    return map(CartesianIndices(dims)) do s
        any(d -> s[d] == 1 || s[d] == dims[d], 1:2) && return Int32(0)
        return Int32(1 + (2s[1] > dims[1]) + 2 * (2s[2] > dims[2]))
    end
end
kinds(o) = Int32.(ifelse.(o .== 0, 0, 1 .+ (o .+ (o .> 2)) .% 2))
function rough(dims)
    w = (1, 7, 5)[1:length(dims)]
    return [1 + 0.4sin(3.1 * sum(Tuple(s) .* w)) for s in CartesianIndices(dims)]
end

"""
The matrix `A` of `Σ_faces K_f (b(j, i) c_j - b(i, j) c_i) / h²`: `K(i, j)` and `b(i, j)`
functions of two sites, `K_f` their mean, `ok(i)` whether a site is in the domain.
"""
function facematrix(dims, per, h, K, b; ok = _ -> true)
    A, L = zeros(prod(dims), prod(dims)), LinearIndices(dims)
    for s in CartesianIndices(dims), d in 1:length(dims), σ in (-1, 1)
        n = ntuple(e -> s[e] + (e == d) * σ, length(dims))
        if !(1 <= n[d] <= dims[d])
            per || continue
            n = ntuple(e -> mod1(n[e], dims[e]), length(dims))
        end
        q = CartesianIndex(n)
        (ok(s) && ok(q)) || continue
        Kf = (K(s, q) + K(q, s)) / 2
        A[L[s], L[q]] += Kf * b(q, s) / h^2
        A[L[s], L[s]] -= Kf * b(s, q) / h^2
    end
    return A
end

# `n` Euler and Backward Euler steps `dt` of `u' = A u + r`
function euler(A, u, dt, n, r = zero(u))
    return foldl((v, _) -> v + dt * (A * v + vec(r)), 1:n; init = vec(u))
end
function backward(A, u, dt, n, r = zero(u))
    return foldl((v, _) -> (I - dt * A) \ (v + dt * vec(r)), 1:n; init = vec(u))
end

"""
A field on `dims` with spacing `h`: `rhs(c, o, κ)` its rate, `ps` its parameters.
"""
function facesystem(rhs, dims, h, ps; per = true, steady = false, extra = [])
    N = length(dims)
    xs = [x, y, z][1:N]
    ce, o, κ = c(t, xs...), own(t, xs...), kin(t, xs...)
    ends = h .* dims
    dom = [t ∈ Interval(0.0, 1.0); [xs[d] ∈ Interval(0.0, ends[d]) for d in 1:N]]
    at(d, v) = c(t, [e == d ? v : xs[e] for e in 1:N]...)
    pairs = per ? [at(d, 0) ~ at(d, ends[d]) for d in 1:N] : Equation[]
    eq = steady ? (0 ~ rhs(ce, o, κ)) : (D(ce) ~ rhs(ce, o, κ))
    return PDESystem(
        [eq], [c(0, xs...) ~ 1.0; pairs], dom, [t; xs], [ce; o; κ; extra], ps;
        name = :facesys
    )
end
function faceproblem(
        sys, dims; T = Float64, backend = KernelAbstractions.CPU(), u0 = rough(dims),
        tend = 1.0, vals = [], more = [], kw...
    )
    N = length(dims)
    xs = [x, y, z][1:N]
    o = cells(dims)
    prob = discretize(
        sys, LatticeDiscretization(Grid(dims); T, backend, kw...);
        inputs = [own(t, xs...) => o, kin(t, xs...) => kinds(o), more...]
    )
    return remake(prob; u0 = [c(t, xs...) => T.(u0)], tspan = (0.0, tend), p = vals)
end
# the explicit bound of the system at the tables `P` and `B`
function facebound(sys, dims, tables)
    cf = symbolic_discretize(sys, LatticeDiscretization(Grid(dims); T = Float64))
    vs = Pair{String, Vector{Float64}}[k => vec(v) for (k, v) in tables]
    p = LFP.ParamsTables(collect(Any, cf.defaults), vs)
    return stability_bound(cf, sys)(p)
end
final(sol, dims) = reshape(Float64.(Array(sol.u[end])), dims)
celltotals(u, o) = [sum(u[o .== a]) for a in 0:maximum(o)]

# the coefficients, symbolic and as functions of two sites
gate(o, κ) = ifelse(o == across(o), Dc, h_ * value_at(P, κ + 1, across(κ) + 1))
bias(o, κ) = ifelse(o == across(o), 1, value_at(B, κ + 1, across(κ) + 1))
function siteK(o, D, h, P)
    k = kinds(o)
    return (i, j) -> o[i] == o[j] ? D : h * P[k[i] + 1, k[j] + 1]
end
function siteb(o, B)
    k = kinds(o)
    return (i, j) -> o[i] == o[j] ? 1.0 : B[k[i] + 1, k[j] + 1]
end
