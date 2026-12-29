# [Membrane quantities: `@membrane`](@id manual-membrane)

!!! warning "Experimental"
    `@membrane` is experimental: it can change or be removed in any 0.x release, without
    deprecation. [Experimental API](@ref experimental-api) lists every experimental name.

A membrane quantity has one value per angular bin around each cell, for example the
concentration of a polarity protein. It follows a 1D periodic PDE on the cell's outline, and a
drive reads it in the direction of the copy. It needs a 2D square lattice.

## Declaration

Write the PDE as a ModelingToolkit `PDESystem` on the time and one angle, and couple it with
`@membrane`, in the form of [`@fields`](@ref manual-equations):

```@example membrane
using PottsDynamics
using PottsDynamics.Fields     # PDESystem, laplacian, t, …

@parameters φ Dm = 0.5 ks = 1.0 kd = 0.2
@variables m(..) = 0.0 s(..) [input = true]
M, S = m(t, φ), s(t, φ)
polar = PDESystem([Differential(t)(M) ~ Dm * laplacian(M) + ks * S - kd * M],
    [], [], [t, φ], [M, S], [Dm, ks, kd]; name = :polar)

@potts_model Polarized begin
    @kinds medium cell
    @parameters χ = 4.0
    @variables c(site) = 0.0
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @membrane m[1:16] = polar (s => c)
    @energy Volume(cell; target = 60.0, strength = 1.0)
    @drive copy => -χ * m[target]
    @observed front(cell) ~ m[1]
    @sweep Metropolis(; temperature = 5.0)
end
nothing # hide
```

`m[1:16]` gives each cell 16 bins. The number of bins is an integer of 3 or more, or a structural
parameter. A system with several unknowns declares them all:
`@membrane u[1:12], v[1:12] = pair (…)`, with one number of bins.

```@example membrane
σ = zeros(Int32, 40, 40)
σ[17:24, 17:24] .= 1
signal = [i / 40 for i in 1:40, j in 1:40]          # increases along the first axis
prob = PottsProblem(Polarized(; name = :polarized),
    [ownership => σ, kind => [:cell], :c => signal], (0, 50); seed = 1)
sol = solve(prob, SequentialCPM())
size(sol[:m][end])                                   # bins × cells
```

## The bins

Bin `b` of `N` covers the angles from `(b - 1) 2π/N` to `b 2π/N`. The angle is measured at the
cell's centroid, from the first axis toward the second, and takes the nearest image on a periodic
axis. A site at the centroid is in bin 1. The centroid moves with the cell, and the bins keep
their directions: a cell's motion does not turn its membrane.

## The equation

- **Lengths are arc lengths.** `laplacian(m)` is the second derivative along the outline, with
  `R` the radius of the disc that has the cell's area. With `Δφ = 2π/N`, it is
  `(m[b+1] - 2m[b] + m[b-1]) / (R Δφ)²`. `R` is set once per MCS, from the volume at that time.
  A cell that is not round has a longer outline than this disc.
- **The terms** are `laplacian(m)`, `DivKGrad(:harmonic)(K, m)`, and expressions of the unknowns,
  the inputs, the parameters, the time and the angle. Each unknown has one rate equation.
- **The ring is closed.** Give no boundary condition, or the periodic one,
  `m(t, 0) ~ m(t, 2π)`. An initial condition `m(0, φ) ~ 2 + cos(φ)` is taken at the center of
  each bin.
- **Values are concentrations.** The PDE keeps the sum of the bins under diffusion alone. The
  amount on the membrane is that mean concentration times the perimeter, so it changes when the
  cell's area changes. No dilution term is added. To keep the amount, write the term in the
  equation.

## Inputs

An input `s => expr` takes a site expression, as in `@fields`. Its value in a bin is the mean of
`expr` over the cell's rim sites in that bin. A rim site has a neighbor of another owner, over the
neighborhood of the contact energy. The inputs are set once per MCS, before the PDE steps.

A small cell can have bins with no rim site. Such a bin takes the value of the nearest bin that
has one, and of the bin at the lower angle when two are equally near. A cell with no rim site
has 0 in every bin.

## Reading a bin

| Where | Read | Value |
|:---|:---|:---|
| `@drive` | `m[target]` | the bin of `target`, seen from the centroid of the cell `new`; 0 for the medium |
| `@drive` | `m[target, old]` | the same for the cell `old` |
| cell updates and equations, `when` of a lifecycle rule, `@observed` | `m[3]` | bin 3 of the cell |

The centroid is the one before the copy. Only the equation in `@membrane` changes `m`: updates and
division rules cannot write it. Energies and constraints cannot read it, because a copy moves
the centroid and so changes the bin of every site.

`sol[:m]` gives a matrix of bins × cells at each saved time, and `:m => m0` in the operating
point takes a number, a vector of bins for every cell, or a matrix of bins × cells.

At a division, both daughters keep the parent's bins, so each has the parent's concentrations.
A cell made by `@create` starts from the declared initial value.

## Solvers

`solvers = [:m => alg]` in `PottsProblem` chooses the time stepper: `ExplicitEuler()` or
`BackwardEuler()`. The unknowns of one `@membrane` take the same solver.

`ExplicitEuler()` chooses its substeps from a bound that holds for a cell of one site, the
smallest radius. The count therefore increases as `Dm N²`. With large `Dm` or many bins,
use `BackwardEuler(; substeps = n)`:

```@example membrane
implicit = remake(prob; solvers = [:m => BackwardEuler(; substeps = 4)])
solve(implicit, SequentialCPM()).retcode
```

## Limits

| Not allowed | Why |
|:---|:---|
| a 3D or a hexagonal lattice | the bins are angles in the plane of a square lattice |
| `DivKGrad(:arithmetic)`, `Advect` and other derivatives of `φ` | the ring has only the harmonic flux along the outline |
| `CrankNicolson`, `QuasiSteady` and `Adaptive` | not available for a membrane |
| derivatives of a solution with ForwardDiff | not available for a model with a membrane |
