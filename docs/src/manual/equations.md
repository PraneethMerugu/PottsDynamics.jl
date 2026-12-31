# [Equations and solvers: `@fields`, `@equations`, `@components`](@id manual-equations)

A model can hold fields on the lattice, ODEs in every cell, and ODEs for the whole model:

- **Fields** are reaction–diffusion PDEs. Write a ModelingToolkit `PDESystem`, and couple it with
  `@fields` ([below](#Fields:-@fields)).
- **Cell and model equations** go into `@equations`, in ModelingToolkit syntax with `D` as the time
  derivative ([below](#Cell-and-model-ODEs-are-ModelingToolkit-systems)). So do the equations of
  [site variables](@ref manual-site-odes).
- **Existing ModelingToolkit systems** plug in with `@components` ([below](#Components)).

| Equation | Where | Meaning | Integrated by |
|:---|:---|:---|:---|
| `Dt(c) ~ Dc * laplacian(c) + s * src - δ * c` | a `PDESystem` | a reaction–diffusion PDE on the lattice | `field_solver` |
| `Shift(t, 1)(m) ~ g * m + q` | a `PDESystem` | a map: one application per MCS | `field_solver` (`ExplicitMap()`) |
| `K ~ K₀ * (1 + 0.05 * u)` | a `PDESystem` | an aux field: its value from the others at every substep | — |
| `D(x) ~ k₁ - k₂ * x` | `@equations`, `x(cell)` | one ODE per live cell | `ode_solver` |
| `D(N) ~ k * free[owner]` | `@equations`, `N(site)` | one ODE per site of a cell, with live cell sums | `solvers` (no default) |
| `D(g) ~ -g + count(true for c in cells)` | `@equations`, `g(model)` | one ODE for the model | `ode_solver` |
| `y ~ volume / V₀` | `@equations`, `y(cell)` or `y(model)` | an algebraic variable (see below) | — |
| `comp.p ~ volume / V₀` | `@equations`, a component parameter | a coupling (see below) | — |

In the table and in the text below, a field `c` stands for `c(t, x, y)`.

## Fields: `@fields`

A field is a dependent variable of a `PDESystem` on the lattice's domain. The `PDESystem`
does not read the cells. It reads **input fields**, declared `[input = true]`, and
`@fields` binds each input to an expression of the site:

```@example equations
using PottsDynamics
using PottsDynamics.Layouts
using PottsDynamics.Fields     # PDESystem, laplacian, lattice_domain, t, x, y, …

Dt = Differential(t)
@parameters Dc = 0.2 s = 0.5 kd = 0.1 av = 0.01
@variables c(..) = 0.0 endo(..)::Bool [input = true] vol(..) [input = true]
C = c(t, x, y)
attractant = PDESystem([Dt(C) ~ Dc * laplacian(C) + s * endo(t, x, y) - kd * C + av * vol(t, x, y)], [],
    lattice_domain(t, (x, y), (24, 20)), [t, x, y], [C, endo(t, x, y), vol(t, x, y)], [Dc, s, kd, av];
    name = :attractant)

@potts_model Secreting begin
    @kinds medium A
    @parameters χ = 400.0
    @lattice Lattice((24, 20); boundary = Closed())
    @energy cells(A) => (volume - 16.0)^2
    @fields c = attractant (endo => kind == A, vol => volume[owner])
    @drive Chemotaxis(c; strength = χ, kinds = (A,))
    @sweep Metropolis(; temperature = 4.0)
end

@named secreting = Secreting()
σ = zeros(Int32, 24, 20); σ[5:8, 5:8] .= 1; σ[14:17, 10:13] .= 2
sol = solve(PottsProblem(secreting, [ownership => σ, kind => [:A, :A]], (0, 12); seed = 3), SequentialCPM(); save_everystep = false)
maximum(sol[:c][end])
```

- **Lines.** `@fields c = sys (bindings…)` adds the fields, parameters, equations and
  conditions of `sys` to the model at that line. The names before `=` (`c`, or a list
  `c, u`) are bound to fields of `sys` for the lines after it, so a drive or an energy
  reads `c[target]`. Without names, `@fields sys (…)`, the fields are reached by name only
  (`sol[:c]`). Write `@fields` after `@kinds` and `@lattice`, and above every line that
  reads its names. A model can have several `@fields` lines. A later one can bind an input
  to a field of an earlier one: `@fields sys2 (cin => c)`.
- **Names.** Each field keeps its own name: `sol[:c]`, `FieldGroups(:c => …)`,
  `solvers = [:c => …]` and the operating point `:c => values` read it. Each parameter of
  `sys` becomes a model parameter with its value. The operating point (`:kd => 0.3`),
  `remake` and the constructor keyword (`Secreting(; kd = 0.3)`) change it. A name that the
  model already has is an error.
- **Domain.** The domain of `sys` is the lattice's, in the model's length unit: axis `d`
  spans `[0, dims[d] · spacing[d]]`. `lattice_domain(t, (x, y), dims; spacing)` gives it.
  Another interval is an error that names both. The time interval of `sys` is not read:
  the problem's `tspan` is. A field wraps on the lattice's periodic axes and is closed on
  its closed axes, unless its own conditions say otherwise (see Boundary conditions).
- **Initial value.** A field starts at its default (`c(..) = 0.0`) or at a condition at the
  start time (`c(0, x, y) ~ v`). An operating-point entry `:c => values` replaces it.
  LatticePDE's `discretize` reads only the condition, so a `PDESystem` that you also solve
  on its own needs `c(0, x, y) ~ v`.
- **Bindings.** `input => expression` takes any site expression of the model: `kind == A`,
  `volume[owner]`, site variables, `position`, folds over the neighbors and helper
  functions of `site`. A `Bool` input (`endo(..)::Bool`) takes a truth value, and a numeric
  input takes a number. PottsDynamics fills every input at every site once per MCS, before the
  fields step, and holds it over the substeps. An input that reads an algebraic cell variable
  can change with every substep: see [live cell sums](@ref manual-live-sums). An input can also
  read a [component](@ref manual-component-inputs): `src => clock.x[owner]`.
- **Unbound inputs.** An input without a binding is filled by its `lattice_input_name`, or
  else by its own name: `kind` (the kind number of the site, 0 for the medium), `owner`,
  `position`, `site`, `mcs`, `time`, or a field or site variable of the model. A `Bool`
  input that such a word fills with numbers is an error that gives the binding.

The right side of a field equation reads the fields of its `PDESystem`, its inputs, its
parameters, the coordinates and `t`. In a field equation `t` is the time of the substep:
the time at the start of the field step plus `j h` at substep `j` (`h` the substep
length). An input named `mcs` reads the absolute MCS number, held over the substeps: a
problem whose span starts at MCS 2 reads 2 first. `step_index(t)` is the step index:

- in a coupled `PDESystem` (`@fields`, `PottsDynamics.couple`) it is the model's MCS number, the
  same absolute count as `mcs`;
- in a standalone or SciML solve (`discretize`, which then needs
  `LatticeDiscretization(…; clock = τ)`) it counts from the start of the problem's
  `tspan`.

**A source on a site predicate.** A binding can be any predicate of the site: its `kind`, a
fold over a neighborhood of `site` (the neighbors), site variables or a helper function of
`site` defined in the model. F-actin made only at lamellipodium sites with a face neighbor
in the substrate (Fortuna et al. 2020, Eq. 6) binds the input `edge` of its `PDESystem`:

```julia
@variables F(..) = 0.0 edge(..) [input = true]
actin = PDESystem([Dt(F(t, x, y)) ~ D_F * laplacian(F(t, x, y)) - k_decay * F(t, x, y) + k_source * edge(t, x, y)], [],
    lattice_domain(t, (x, y), dims), [t, x, y], [F(t, x, y), edge(t, x, y)], [D_F, k_decay, k_source]; name = :actin)

# in the model
@fields F = actin (edge => (kind == lamellipodium) * any(kind[n] == substrate for n in VonNeumann(1)(site)))
```

and `count(true for n in VonNeumann(1)(site) if kind[n] == substrate) > 0` is the same test.
The predicate reads the cells once per MCS, before the field steps. A neighbor beyond a closed edge is skipped and a periodic edge wraps, as
in every neighbor fold. Only the source is gated: diffusion and decay act everywhere, so
the field spreads beyond the source sites.

!!! warning "Write a kind set as `ismember`, not with `∈`"
    In a `PDESystem` equation, write `ismember(k, (1, 2))`. `k ∈ Set([1, 2])` is `false` before any
    symbolic term exists, so the term silently disappears from the equation
    ([Symbolics.jl#2126](https://github.com/JuliaSymbolics/Symbolics.jl/issues/2126)). The spellings
    `k ∈ (1, 2)` and `k ∈ [1, 2]` are errors. A binding (`inner => kind == A`) keeps most kind tests out
    of the `PDESystem`.

**The operators of a PDESystem.** A field equation takes every operator of LatticePDE
(`using PottsDynamics.Fields` brings `DivKGrad`, `across`, `Advect` and `Upwind1`):

- `DivKGrad(:harmonic)(K, c)` and `DivKGrad(:arithmetic)(K, c)`: the conservative diffusion
  `∇⋅(K ∇c)`, with the face mean of `K`;
- `DivKGrad(:face)(K, c)` and `DivKGrad(:face)(K, b, c)`: the same with a `K` that reads both
  sides of a face, and a directional bias `b` ([Membranes between cells](@ref fields-membranes));
- `Advect(Upwind1())([ux, uy], c)`: first-order upwind advection, with one velocity term per
  axis (parameters, fields or any lowered term);
- a raw flux `Differential(x)(K * Differential(x)(c))`, the same as `DivKGrad` along `x`;
- the coordinates `x`, `y` and `z` of the `PDESystem` (cell centers, from 0 at the low
  face), such as a source `s * x`.

The coordinates are read by field equations; a site update reads the site's `position`
instead. `position` is the site's corner and `x` its center: `x = position[1] - h/2`, with
`h` the spacing. An operator applies to a field. To apply one to a cell quantity, hold the
quantity in a field.

**Aux fields and maps.** `K ~ expr` in a `PDESystem` defines the field `K` by its value:
every field group computes it from the values it reads, at every substep. A model whose
only fields are aux fields has no field to step: its field phase computes them once per
MCS, in its place in the schedule (in the first pass of a `repeat`), and once at the start,
so the first sweep reads `expr`, not the declared value. Such a model takes no
`field_solver`. `Shift(t, 1)(m) ~ rhs` is a map: one application per MCS, stepped by
`ExplicitMap()` (the default for a map). Under `repeat(R, sweep(…), fields)`, a map steps in
the first pass only, so it reads the CPM state after the first part of the sweep. A model
has rate equations or maps, not both ([Limits](#Limits)).

### [Live cell sums: a pool of the cell](@id manual-live-sums)

A field can share a pool with the rest of its cell. In wave pinning (Mori, Jilkine and
Edelstein-Keshet 2008, [Biophys. J. 94:3684](https://doi.org/10.1529/biophysj.107.120824)) a protein
has an active form `G`, which diffuses slowly in the membrane, and an inactive form in the
cytosol. The cell has a fixed total, so the inactive form falls as `G` spreads, and this stops the front:

```@example equations
@variables G(..) = 0.0 pool(..) [input = true] D_in(..) [input = true]
@parameters k₀ = 0.067
A, B, K = G(t, x, y), pool(t, x, y), D_in(t, x, y)
rho = PDESystem([Dt(A) ~ DivKGrad(:harmonic)(K, A) + B * (k₀ + A^2 / (1 + A^2)) - A], [],
    lattice_domain(t, (x, y), (26, 26); spacing = 0.4), [t, x, y], [A, B, K], [k₀]; name = :rho)

@potts_model Polarity begin
    @kinds medium cell
    @parameters begin
        total = 2.268                       # mean of G + inactive over the cell
        D_G = 0.1                           # µm²/s
    end
    @variables inactive(cell)               # algebraic
    @lattice Lattice((26, 26); spacing = (0.4, 0.4))
    @energy cells => (volume - 377.0)^2
    @fields G = rho (pool => inactive[owner], D_in => ifelse(owner != 0, D_G, 0))
    @equations inactive ~ total - integral(G) / volume
    @sweep Metropolis(; temperature = 1.0e-9, mcs_duration = 5.0)
end
disc = Int32[hypot(i - 13, j - 13) <= 11 for i in 1:26, j in 1:26]
stimulus = [0.27 + 1.5 * (i > 19) for i in 1:26, j in 1:26] .* disc
pinned = solve(PottsProblem(Polarity(; name = :polarity),
        [ownership => disc, kind => [:cell], :G => stimulus], (0, 24);
        field_solver = ExplicitEuler(; substeps = 100)), SequentialCPM())
spread(k) = count(>(0.8), pinned[:G][k]) / count(==(1), disc)
(start = spread(1), after_60_s = spread(13), after_120_s = spread(25), inactive = only(pinned[:inactive][end]))
```

The region where `G` is high grows, then stops. The two kinds of cell variable differ as in a
[site ODE](@ref manual-site-odes):

- A **stored** cell variable (`@after_mcs held ~ …`, `pool => held[owner]`) is read once per MCS and
  held over the substeps.
- An **algebraic** cell variable is its definition. When the definition reads a field that the
  equations step (`integral`, `maximum`, `minimum`), PottsDynamics computes it again before every substep. It can go through other algebraic variables.

The difference matters when an MCS is long against the reactions. With a 0.25 µm lattice, a cell of
radius 5 µm and MCS of 10 s, the largest error of `G` after 60 s is above 0.05 with a stored pool, and
below 0.001 with the algebraic one. More substeps do not reduce the first error.

The total `integral(G) + volume * inactive` is constant by the definition of `inactive`. This does not show that `G`
is accurate: compare a run with twice as many substeps.

**What it needs.**

- `ExplicitEuler(; substeps)` with a count of your own. The automatic count bounds each site alone, and
  the feedback through a sum grows with the number of sites of the cell. A map (`ExplicitMap`) reads the
  sum just before its one application.
- `BackwardEuler`, `CrankNicolson`, `BDF2` and `QuasiSteady` are errors with a live sum. They would hold
  it over the MCS.
- The sum is of fields of the same solver group. With several groups, a field that reads the sum of
  another group's field is an error: give both one solver. An aux field may read
  such a sum if no equation reads the aux field, and the other fields that it reads step in the group of
  the sum or before it (`QuasiSteady` fields step first).
- A sum over other cells (`sum(integral(G) for c in cells)`) is an error in such a definition. Store it in
  a cell or model variable. The same holds for such a sum written in an input.
- Derivatives with ForwardDiff are errors. Take finite differences.

**The medium.** `inactive[owner]` is 0 at a site of the medium. Diffusion across the border of the cell is a
separate choice: `DivKGrad(:harmonic)(K, u)` with `K = 0` in the medium closes it, and `laplacian(u)`
does not.

**Aux fields.** An aux field `K ~ rhs` of a field group with a live sum is evaluated once more at the end of
the field step, so the `K` at the end of an MCS is its definition at the fields, sums and time of that end.
Without a live sum, `K` keeps the value of the last substep. When an equation reads `K`, that value comes
from the fields before the substep.

**Units.** `integral(G)` has the unit of `G`, without the area of a site. For a concentration, divide by
`volume` as above. The unit check does not read the `[unit = …]` of a PDESystem: its fields count as
plain numbers there.

**The lifecycle.** The sum is computed from the current sites of the cell, so a copy, `@divide`,
`@remove` or `@transition` leaves no old pool. The field keeps its values at its sites. After a division,
each daughter cell has the full `total`.

**Cost.** Each substep sums over the lattice and writes the input again. On a device these are about five
more launches per substep.

### [Membranes between cells](@id fields-membranes)

In a coefficient of `DivKGrad(:face)`, `across(u)` is the input `u` on the other side of the
face. A coefficient can so depend on the owners and the kinds of both sites:

```@example membranes
using PottsDynamics
using PottsDynamics.Fields

@variables c(..) = 0.0 own(..)::Int32 [input = true] k(..)::Int32 [input = true]
@parameters D_c = 0.1 h = 1.0 P_AB = 0.05 b_AB = 2.0 b_BA = 0.5
C, o, κ = c(t, x, y), own(t, x, y), k(t, x, y)        # kinds: 0 medium, 1 A, 2 B
closed = (κ == 0) | (across(κ) == 0)                  # nothing enters the medium
K = ifelse(o == across(o), D_c, ifelse(closed, 0.0, h * P_AB))
b = ifelse((κ == 1) & (across(κ) == 2), b_AB, ifelse((κ == 2) & (across(κ) == 1), b_BA, 1.0))
dye = PDESystem([Differential(t)(C) ~ DivKGrad(:face)(K, b, C)], [],
    lattice_domain(t, (x, y), (20, 20)), [t, x, y], [C, o, κ],
    [D_c, h, P_AB, b_AB, b_BA]; name = :dye)

@potts_model Membranes begin
    @kinds medium A B
    @lattice Lattice((20, 20); neighborhood = Moore(1))
    @energy Volume(A, B; target = 36.0, strength = 1.0)
    @fields c = dye (own => owner, k => kind)
    @sweep Metropolis(; temperature = 1.0e-6)
end

@named membranes = Membranes()
σ = zeros(Int32, 20, 20); σ[5:10, 8:13] .= 1; σ[11:16, 8:13] .= 2      # two touching cells
op = [ownership => σ, kind => [:A, :B], :c => Float64.(σ .== 1)]
sol = solve(PottsProblem(membranes, op, (0, 200)), SequentialCPM(); save_everystep = false)
final = sol[:c][end]
(A = sum(final[σ .== 1]), B = sum(final[σ .== 2]), medium = sum(final[σ .== 0]))
```

- **The flux.** The flux into site ``i`` from its neighbor ``j`` is
  ``K_f (b_{ji} c_j - b_{ij} c_i) / h``. ``K_f`` is the mean of `K` read from the two sides, and
  ``b_{ij}`` is `b` read at ``i`` with `across` at ``j``. What leaves one site enters the
  other, so the total of the field is conserved for any `K` and `b`.
- **Permeability.** A permeability `P` is a length per time and `K` is a diffusion
  coefficient, so write `K = h * P`, with `h` the grid spacing. `P = 0` closes the membrane.
  `ifelse(own == across(own), D_c, 0)` keeps a field inside each cell.
- **Bias.** `b_AB` is the weight of the flux that leaves A for B. At a
  membrane with no net flux, ``b_{ij} c_i = b_{ji} c_j``. This is the flux of CompuCell3D's
  `SimplePermInt` with `PermIntBias`.
- **Signs.** `K` and `b` must not be negative. Both solver types refuse a table entry or
  `ifelse` branch that makes `K` (or, with a bias, the product ``K_f b_{ij}``) negative. If
  the sign depends on a coordinate or on a field's declared interval, `ExplicitEuler()` finds
  no bound and asks for `substeps`, and the implicit solvers do not check it.
- **Edges.** At a closed or fixed-value face of the lattice, `across(u)` reads the site's own
  input, and the bias has no effect: the face condition of `c` applies.
- **Solvers.** `ExplicitEuler` keeps a closed membrane closed exactly. The implicit solvers
  solve a linear system to a tolerance, so a small amount can cross (in tests, below `1e-6` of
  the total with `BackwardEuler()` in `Float64`). A biased term makes the matrix
  nonsymmetric. The time steppers correct it by Newton iterations and can raise their
  substep count for a strong bias. `QuasiSteady` solves such a field with GMRES. A strong
  bias can use up its iterations: the run then warns that the linear solve reached its
  budget, and the result can be far from the steady state. Give it more, for example
  `QuasiSteady(; linsolve = LatticeGMRES(; maxiters = 2000, reltol = 1e-8))`.
- **Tables.** A `PDESystem` of `@fields` cannot hold a table, so select the permeabilities
  and biases of a model by kind, as above. A `PDESystem` that `LatticePDE.discretize` solves
  on its own can read a pair table: `value_at(P, κ + 1, across(κ) + 1)`.
  A bias written out for every pair of more than three cell kinds has no stability bound: give
  `ExplicitEuler(; substeps = n)` first. An implicit solver is the second choice, because the
  biased part of the flux limits its substeps too.
- **Limits.** `:face` is refused on a hexagonal lattice and for a field on a `Coarse` grid.
  A field on the boundary sites of each cell is
  `K = D_m * rim * across(rim) * (own == across(own))`, with `rim` an input
  declared as `rim(..)::Bool [input = true, bounds = (0, 1)]` (`ExplicitEuler()` needs the
  bounds to choose its substeps). Bind `rim` to a comparison, such as `rim => onrim > 0` with
  a site variable `onrim`, or
  `rim => count(owner[n] != owner for n in VonNeumann(1)(site)) > 0`. An input bound to
  another CPM expression, such as `any(…)`, loses its declared bounds, and `ExplicitEuler()`
  then needs `substeps = n`. The paths of the field
  follow the lattice axes, so the speed of diffusion along the rim depends on the
  direction of the rim. A site that leaves the rim keeps its value.

## Cell and model ODEs are ModelingToolkit systems

The cell equations of a model are one ModelingToolkit `System`, the template of one cell, and
its model equations another. Each goes through ModelingToolkit's `mtkcompile`, and PottsDynamics
advances the simplified equations for every cell in one batched kernel.
`PottsDynamics.ode_system(mtkcompile(sys), :cell)` returns the compiled system (`:model` for the model
equations, `:site` for [site ODEs](@ref manual-site-odes), `nothing` for a scope without equations). Quantities MTK cannot express, such as
`volume`, neighbor gathers, folds over cells and reads of other cells, appear in it as input
parameters.

A cell ODE reads cell quantities (`volume`, cell variables, `integral(c)` of a field `c`)
and can read other cells' values (`y[j]`); every ODE step reads the state at the start of
the step. `time` is the current time.

An algebraic equation `y ~ expr` defines a cell or model variable `y` by an expression.
`mtkcompile` eliminates `y` as an observed variable, as in ModelingToolkit:

- `y` is not stored. Wherever the model reads it (ODEs, updates, energies, division
  conditions, observed quantities), it reads its definition on the current state.
- `sol[:y]` and `getu` evaluate it on saved states, one value per cell for a cell variable.
- It has no value of its own. An operating-point entry `y => v` is the initial condition `y ~ v`: the
  variables of its definition that have no value are solved for
  ([Initialization equations](@ref manual-variables)).
- Read `y` without an index. Only a [site ODE](@ref manual-site-odes) reads a cell variable `y` as
  `y[owner]`. Write a fold over cells as `sum(y for c in cells)`.

```julia
@equations begin
    D(x) ~ -k * excess
    excess ~ x - volume / V₀
end
```

[Limits](#Limits) lists what a definition cannot do.

### [Noise: `@brownians`](@id manual-noise)

`@brownians W` declares a brownian, as in ModelingToolkit. A rate `D(x) ~ f + g * W` is then
the stochastic differential equation `dx = f dt + g dW` in the Itô sense. `f` and `g` read what
a rate reads, but no brownian.

```@example equations
@potts_model Polarity begin
    @kinds medium cell
    @parameters begin
        τ = 5.0
        s = 0.2
    end
    @variables z(cell) = 0.0
    @brownians W
    @equations D(z) ~ -z / τ + s * W
    @lattice Lattice((30, 30))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @sweep Metropolis(; temperature = 5.0)
end
@named polarity = Polarity()
op_z = layout(Tiling((5, 5); region = (11:20, 11:20), kinds = [:cell]), polarity)
prob_z = PottsProblem(polarity, op_z, (0, 50); ode_solver = EulerMaruyama(substeps = 4))
solve(prob_z, SequentialCPM(); save_everystep = false)[:z][end]
```

- In cell equations, each cell has its own `W`. In model equations, `W` is one process. One
  brownian cannot be in both.
- Equations of one cell that read the same `W` get the same noise. Use one brownian per
  independent source.
- `EulerMaruyama(; substeps)` integrates the noise. It is the default solver of the cell (or
  model) equations when one of them has noise. `ExplicitEuler`, `PottsDynamics.RK4` and
  `Adaptive` throw an `ArgumentError` for an equation with noise.
- A run with the same seed and `substeps` gets the same noise in every algorithm and backend.
  Another `substeps` is another noise path.
- The states can still differ slightly between the CPU and a GPU, because their floating-point
  operations round differently. If an energy reads a variable with noise, such a difference can
  change whether a copy is accepted, and from there the two trajectories separate. This is most
  likely with `Float32`. Compare such runs by their statistics.
- A step can make `x` negative, also where the exact solution stays positive. Write an amplitude
  with a square root as `sqrt(max(x, 0))`. On the CPU, `sqrt(x)` of a negative `x` throws a
  `DomainError`. More `substeps` make a negative value less likely, but do not exclude it.
- `rand()` and `randn()` in a rate are not white noise: each is one number that is held over the
  MCS, so its effect depends on `mcs_duration`.
- A brownian has no value at a time. An update, an energy or an `@observed` quantity cannot read
  it.

## [Jumps: `JumpSystem`](@id manual-jumps)

A component can be a ModelingToolkit `JumpSystem`: reactions between whole numbers of molecules, or
a Boolean network in continuous time (as in MaBoSS). [`PottsDynamics.SSA`](@ref) simulates it
exactly in every cell, with Gillespie's direct method:

```@example equations
using PottsDynamics.ModelingToolkitBase: JumpSystem, MassActionJump, ConstantRateJump, Pre,
    @variables, @parameters
@variables N(t) = 0.0 active(t) = 0.0
@parameters k = 2.0 γ = 0.1
@named gene = JumpSystem([
    # a gene that switches on at the rate 0.2 and off at the rate 0.1
    ConstantRateJump(ifelse(active > 0.5, 0.1, 0.2), [active ~ 1 - Pre(active)]),
    MassActionJump(k * active, [0 => 1], [N => 1]; scale_rates = false),    # production
    MassActionJump(γ, [N => 1], [N => -1]; scale_rates = false),            # decay
], t, [N, active], [k, γ])

@potts_model Expressing begin
    @kinds medium cell
    @components cells(cell) gene = gene
    @lattice Lattice((30, 30))
    @energy Volume(cell; target = 25.0, strength = 1.0)
    @sweep Metropolis(; temperature = 5.0)
end
@named expressing = Expressing()
op_n = layout(Tiling((5, 5); region = (11:20, 11:20), kinds = [:cell]), expressing)
prob_n = PottsProblem(
    expressing, op_n, (0, 50);
    solvers = [expressing.gene => PottsDynamics.SSA(max_events = 500)]
)
solve(prob_n, SequentialCPM(); save_everystep = false)[expressing.gene.N][end]
```

- `SSA(; max_events = 1000)` is the default solver of a component with jumps, also when the model
  has another `ode_solver`. A cell that needs more than `max_events` events in one MCS stops the run
  with `ReturnCode.Failure`. Events are never dropped.
- The state of a failed run holds the failure. A run that starts from its `sol.u[end]` fails too:
  start again from the problem, or from a state that was saved before the failure.
- The jumps are not equations, so `equations(mtkcompile(model))` can be empty. To see them, use
  `ModelingToolkitBase.jumps(PottsDynamics.inner(model))`.
- In a `MassActionJump`, changes of one unknown that is given twice are added. A reactant that is
  given twice is an error: write `[N => 2]`.
- Rates and affects are symbolic. A rate or an affect that is a Julia function is an error. In an
  affect, `Pre(N)` is the value before the event.
- A rate has the unit events per unit of time, and one MCS is `mcs_duration` units. In a
  `MassActionJump` with `scale_rates = false`, the rate of `2N → …` is `k N (N - 1)`.
- Give each jump a rate that is 0 when the event is impossible. A `MassActionJump` does this. A
  `ConstantRateJump` that removes a molecule at a constant rate makes `N` negative.
- What a rate reads outside its component (`volume`, a coupled parameter) is held over the MCS. A
  rate cannot read the time `t`: couple a parameter to `time`.
- A component has jumps or ODEs, not both. Make two components and couple them with `@equations`.
- At a division both cells take the counts of the parent, as every cell variable does. A rule
  `N => Halve()` can give a half: mass-action jumps then stop below one molecule, but the total is
  not a whole number.
- The counts are stored in the number type of the problem. `Float32` holds whole numbers up to
  about 1.6 × 10⁷ exactly.
- With `Float32`, rates down to about 10⁻⁹ events per MCS are simulated correctly. The choice between
  the jumps has 23 bits: a jump that has less than about 10⁻⁷ of the sum of the rates can occur too
  often, too rarely or never. Use `T = Float64` for such a model.

## [Site ODEs](@id manual-site-odes)

An equation `D(N) ~ rhs` of a site variable `N(site)` is one ODE per lattice site. Use it for
quantities that stay at their site but share a pool of the cell, such as the bonds of focal
adhesions. It has no diffusion: a quantity that spreads is a [field](#Fields:-@fields), which can share
a pool too ([live cell sums](@ref manual-live-sums)).

A rate reads the pool through an algebraic cell variable. In this model each cell has `P`
molecules, and the free ones bind at all of its sites:

```@example equations
@potts_model Binding begin
    @kinds medium cell
    @parameters begin
        k = 0.01
        P = 100.0
    end
    @variables begin
        N(site) = 1.0                       # bound molecules at a site
        free(cell)                          # algebraic: it has no equation `D(free) ~ …`
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    @equations begin
        free ~ P - integral(N)
        D(N) ~ k * free[owner]
    end
    @sweep Metropolis(; temperature = 1.0e-9)
end
one_cell = zeros(Int32, 20, 20); one_cell[4:8, 4:8] .= 1
binding = PottsProblem(Binding(; name = :binding), [ownership => one_cell, kind => [:cell]], (0, 1);
    solvers = [:N => PottsDynamics.Rosenbrock23(; reltol = 1e-5, abstol = 1e-6)])
bound = solve(binding, SequentialCPM())[:N][end]
(solved = bound[6, 6], exact = 4 - 3 * exp(-0.25))
```

**When a sum is live.** The solver takes many steps in one MCS, and binding at one site lowers the
rate at the others. The two kinds of cell variable differ in this:

- A **stored** cell variable, with a value of its own, is held over the MCS, as in every ODE here.
- An **algebraic** cell variable is its definition. An `integral`, `maximum` or `minimum` of a
  site-ODE unknown in it is computed again at every stage of the solver.

With a stored pool (`S ~ integral(N)` in an update, `S[owner]` in the rate) the model above gives
1.75 in place of 1.6636, and more steps do not help.

Only the read `free[owner]` is live. A fold over cells is held over the MCS, also when it reads the
same variable:

```julia
D(N) ~ k * free[owner]                  # live: 1.6636
D(N) ~ k * sum(free for c in cells)     # held: 1.75, also with one cell
```

The site ODEs run before the cell and model ODEs of the same MCS, which read the solved `N`.

**The solver.** There is no default, and `ode_solver` does not apply: `solvers` must name each
site-ODE unknown.

| Solver | Use |
|:---|:---|
| `PottsDynamics.Rosenbrock23(; reltol, abstol, maxiters)` | the first choice: error control, and stiff rates |
| `PottsDynamics.RK4(; substeps)` | smooth rates that are not stiff |
| `ExplicitEuler(; substeps)` | comparison with a published explicit scheme |

- All sites of a cell advance together, with one step size and one error estimate: the largest error
  of a site. A cell with sites that change fast at different times needs many steps. Raise
  `maxiters` (1000 attempts per MCS by default) for it.
- `Rosenbrock23` includes the coupling of the sites through `integral` in its Jacobian. A pool that
  binds very fast then costs few steps. In `Float32`, rounding limits this: with the default
  tolerances, the model above works at `k = 1e4` and ends with `ReturnCode.Failure` at `k = 1e5`.
  `Float64` works at both.
- A live `maximum` or `minimum` is not in the Jacobian. It is still computed again at every stage, but
  fast feedback through it limits the step size as in an explicit method. With `top ~ maximum(N)` and
  `D(N) ~ k * (4 - top[owner])`, `k = 1e3` works, and `k = 1e4` uses up the 1000 attempts of
  `maxiters` and ends with `ReturnCode.Failure`.
- The tolerance bounds the error of one step. For the model above, `reltol = abstol = 1e-6` gives an
  error of 1.4 × 10⁻⁵ after 1 MCS, and `1e-8` an error below 10⁻⁶ (`T = Float64`).
- `Adaptive`, `EulerMaruyama` and `PottsDynamics.SSA` are errors for a site ODE.
- Unknowns that read each other, directly or through a sum, need the same solver.
- A rate or a sum that is not finite ends the run with `ReturnCode.Failure`. So does a cell that does
  not reach the end of the MCS. A solver clips a value only where you ask for it, with
  `ExplicitEuler(; lower_bound)`.

**Which sites.** Only the sites of cells are integrated. A site of the medium keeps its value, also
when `rhs` is not zero there. For one kind only, write `ifelse(kind == cell, rhs, 0)`.

**What a rate reads.** Site variables and fields, `kind`, `position`, `time`, parameters, model
variables, stored and algebraic cell variables at `[owner]`, and other sites (`c[n]` in a gather).
All of them are held over the MCS except `time`, the unknowns of the site and the live sums. An
unknown at another site is an error: hold a copy in another site variable.

`PottsDynamics.ode_system(mtkcompile(sys), :site)` is the ModelingToolkit system of one site.

### Bonds under tension

This model has the bonds of Rens and Merks (2020, [iScience 23:101488](https://doi.org/10.1016/j.isci.2020.101488),
Eq. 11 and 12). Free integrins `N_a` bind at a site, and `N` bonds break as catch-slip bonds under the
tension `φ`. One MCS is 10 s:

```@example equations
@potts_model Adhesions begin
    @kinds medium cell
    @parameters begin
        γ = 0.01
        N_m = 1.0e5                         # integrins of a cell
        N_b = 390.0                         # the most bonds at a site
        N₀ = 50.0                           # bonds of a new adhesion
        φ_s = 4.02
        φ_c = 7.76
        s_max = 15.0                        # not in the paper: see below
    end
    @variables begin
        N(site) = 0.0
        φ(site) = 0.0                       # the tension at the site
        N_a(cell)
    end
    @lattice Lattice((20, 20))
    @energy cells => (volume - 25.0)^2
    s = min(φ / max(N, 1.0e-6), s_max)      # the tension of one bond
    @equations begin
        N_a ~ N_m - integral(N)
        D(N) ~ ifelse(owner != 0,
            γ * N_a[owner] * (1 - N / N_b) - (exp(s - φ_s) + exp(φ_c - s)) * N, 0)
    end
    @on_copy N[target] ~ ifelse(new != 0, N₀, 0)
    @after_mcs N ~ ifelse(owner != 0, max(Pre(N), N₀), 0)
    @schedule sweep, components, after_mcs
    @sweep Metropolis(; temperature = 1.0, mcs_duration = 10.0)
end
adhesions = PottsProblem(Adhesions(; name = :adhesions),
    [ownership => one_cell, kind => [:cell], :N => 50.0 .* one_cell, :φ => 300.0 .* one_cell], (0, 5);
    solvers = [:N => PottsDynamics.Rosenbrock23(; reltol = 1e-3, abstol = 1e-3)])
adhered = solve(adhesions, SequentialCPM())
(retcode = adhered.retcode, bonds = round(maximum(adhered[:N][end])),
    free = round(only(adhered[:N_a][end])))
```

- **The cap `s_max` is a regularization of this model.** It is not in the paper. Eq. 12 divides the
  tension by `N`, so the rate is infinite when `N` goes to 0 under tension. The cap belongs in the
  model, where a reader sees it. Check that your result does not depend on its value.
- **The order of the phases matters.** By default the `@after_mcs` updates run before the ODEs. The
  floor `N₀` must follow the bonds' 10 s, so `@schedule` puts `components` before `after_mcs`.
- The example holds `φ` fixed. The tension model of the paper is not in it. At `φ = 300` the bonds
  stay above the floor. At `φ = 1000` they break, and every site is at the floor `N₀`.

### Site ODEs and the lifecycle

- `@divide`: the sites keep `N`. Each daughter cell has its own sum over its sites, and a parameter
  such as `P` applies to each. So a division doubles the total of the pool. When the total must be
  shared, make it a cell variable and halve it (`@divide cells when = …, total => Halve()`).
- `@remove` and `@transition`: the sites keep `N`. The ODE stops at a site of the medium, or of a kind
  that the rate leaves out. To clear the value, write an update
  (`@after_mcs N ~ ifelse(owner != 0, Pre(N), 0)`).
- A copy does not move `N`. State in `@on_copy` what a site holds when it changes its cell.

## Solvers are part of the problem

The model states the equations; the problem states how to integrate them:

```@example equations
using OrdinaryDiffEqTsit5: Tsit5

@parameters Dc = 0.5
@variables incell(..)::Bool [input = true]
chemical = PDESystem([Dt(C) ~ Dc * laplacian(C) + 0.1 * incell(t, x, y) - 0.05 * C], [],
    lattice_domain(t, (x, y), (30, 30)), [t, x, y], [C, incell(t, x, y)], [Dc]; name = :chemical)

@potts_model Chem begin
    @kinds medium cell
    @variables begin
        q(cell) = 1.0
        g(model) = 0.0
    end
    @lattice Lattice((30, 30); neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        contacts => 8.0 * (kind != neighbor_kind)
    end
    @fields c = chemical (incell => kind == cell)
    @equations begin
        D(q) ~ 0.2 * integral(c) / volume - 0.1 * q
        D(g) ~ count(true for k in cells) - g
    end
    @sweep Metropolis(; temperature = 8.0)
end

@named chem = Chem()
op = layout(Tiling((5, 5); region = (11:20, 11:20), kinds = [:cell]), chem)
prob = PottsProblem(chem, op, (0, 50); field_solver = ExplicitEuler(substeps = 4, lower_bound = 0.0))
sol = solve(prob, SequentialCPM(); save_everystep = false)
sol[:q][end], sol[:g][end]
```

| Keyword | Takes | Default |
|:---|:---|:---|
| `field_solver` | one field solver for every field (below) | `ExplicitEuler()` |
| `ode_solver` | `ExplicitEuler(; substeps)`, `PottsDynamics.RK4(; substeps)`, `PottsDynamics.Rosenbrock23(; reltol, abstol)`, `Adaptive(alg; kwargs...)`, `EulerMaruyama(; substeps)` | `ExplicitEuler()`, one step per MCS; `EulerMaruyama()` with [noise](@ref manual-noise); `PottsDynamics.SSA()` for [jumps](@ref manual-jumps) |
| `solvers` | `[x => solver, …]`, per variable or component | — |

| Field solver | Steps |
|:---|:---|
| `ExplicitEuler(; substeps, lower_bound)` | explicit; without `substeps` the count is automatic; values below `lower_bound` are clipped |
| `BackwardEuler(; substeps, nlsolve, lower_bound, linsolve, solver_type)` | implicit; each step is a linear solve with `linsolve` |
| `CrankNicolson(…)`, `BDF2(…)` | second-order implicit; the same keywords |
| `QuasiSteady(; nlsolve, linsolve, solver_type)` | the steady state in each MCS |

Each field solver also takes `init = :steady` (a steady start) and `compute_type`, the number type of
its kernels (`Float32` or `Float64`; default: the problem's `T`).

[Solvers](@ref fields-solvers) gives the linear solvers, the implicit steppers, the
Newton modes and the rules for substep counts and groups. In a Potts model the window of
those rules is one MCS times `mcs_duration`. These rules hold only in a Potts model:

- The inputs of a field (`kind`, bound cell reads, neighbor counts) are filled once per MCS,
  before the fields step, and held over the substeps; so is `mcs`. `t` advances with the
  substeps. A field equation has no draws. `rand()` written in a `PDESystem` equation is
  Julia's `rand()`: it is evaluated once, when the equation is built, and the field reads
  that one number at every site and every step. For a random source, draw in a site update
  (`@after_mcs s ~ rand()`) and read `s` as an input.
- `Adaptive(alg; reltol, abstol, …)` integrates cell and model ODEs on the host with any
  SciML ODE algorithm (load its package, e.g. OrdinaryDiffEqTsit5). Equations with
  `rand()` cannot be integrated adaptively. Its keywords and the algorithm's fields are
  part of the problem's identity (a checkpoint resumes only under an equal solver), so a
  value in them may be at most 8 levels deep and must not refer to itself. A closure or
  anonymous function there (`isoutofdomain = (u, p, t) -> …`) works, but its checkpoints
  load only in the same Julia session; use a named function or a callable struct to resume
  in a new session (see [Checkpoints](@ref)).
- `PottsDynamics.Rosenbrock23(; reltol = 1e-4, abstol = 1e-6, maxiters = 1000)` is an
  error-controlled solver for stiff cell and model ODEs. It runs where the model runs: on the CPU,
  on a GPU and in an `EnsembleBatched` run, which refuses `Adaptive`. Its tolerances bound the error
  of one step. The error of a trajectory can be larger: on a stiff system with six variables,
  `reltol = 1e-4` gave an error of 3 × 10⁻³ and `reltol = 1e-5, abstol = 1e-7` an error of
  5 × 10⁻⁴ after 200 MCS.
  Keep the default `reltol` with `T = Float32`. When a stiff system with several variables needs a
  smaller error, use `reltol = 1e-5` with `T = Float64`. Use the solver for up to about 8 coupled
  unknowns.
- `Float32` rounds the `time`: to 0.001 at the time 10⁴ and to 0.008 at 10⁵. A stiff rate that reads
  `time` then sees a staircase, and `Rosenbrock23` can end the run with `ReturnCode.Failure`: a
  variable that follows `cos(time)` at the rate 1000 did so at 10⁴ MCS. Use `T = Float64` for such a
  model.
- `remake(prob; ode_solver = …)` regenerates the code with the new solver and keeps the
  state, parameters and seed.
- `field_solver = FieldGroups(u => ExplicitEuler(substeps = 4); default = ExplicitEuler())`
  and `solvers = [u => ExplicitEuler(substeps = 4)]` give the same groups. The linear
  solvers (`LatticePCG`, `LatticeMultigrid`, `LatticeGMRES`) are not field solvers:
  `field_solver`, `solvers` and `FieldGroups` refuse them and name the `linsolve` route.
- A loop of groups past the coupling limit has a PottsDynamics route of its own: step the fields
  more often, with `repeat(n, …)` of the fields or a smaller `mcs_duration`.
- A field that reads `mcs`, or a diffusion multiplier that reads a bound cell quantity
  (`vol * laplacian(c)` with `vol => volume[owner]`), is a term the stability bound cannot
  see: give `substeps = n`.
- A reaction coefficient that reads a kind table is bounded at every entry, the medium's
  entry included.
- A field that reads `kind`, a binding or `mcs` has data that can jump every MCS, so
  `CrankNicolson` damps the first substep of every MCS. A move of the cells is no start for
  `BDF2`.
- `QuasiSteady` solves at the cells of each MCS. A mask does not count in the gain of a
  steady field in a loop, since it moves with the cells. A region that the cells cut off
  with neither a decay nor a fixed value (a decay only inside the cells, and a medium
  pocket with none) stops the run with `ReturnCode.ConvergenceFailure`.
- The growth check of a coupled steady group runs at the start only: a parameter write and
  a change of the cells' kinds are not checked again. In LatticePDE every parameter write
  is.
- `field_report` takes a `PottsProblem`, a `PottsIntegrator` or a `PottsSolution`.
- An implicit solver can cost more per MCS than `ExplicitEuler` with enough substeps. Time both on your
  model before you choose.

```@example equations
prob2 = remake(prob; ode_solver = Adaptive(Tsit5(); reltol = 1e-8), solvers = [:g => PottsDynamics.RK4(substeps = 4)])
solve(prob2, SequentialCPM(); save_everystep = false).retcode
```

`field_report` of an integrator of the first model on this page (`secreting`) gives the
substep count of its field `c` and its cause, the bound, and the counters of three MCS:

```@example equations
integ = init(PottsProblem(secreting, [ownership => σ, kind => [:A, :A]], (0, 12); seed = 3), SequentialCPM(); save_everystep = false)
for _ in 1:3
    step!(integ)
end
field_report(integ)
```

The time step is one MCS times `mcs_duration` (default 1), set in `@sweep`.

## Boundary conditions

A coupled field takes the conditions of its `PDESystem`, written as in
[Boundary conditions](@ref fields-boundaries). This model holds the low `x` face at a value,
closes the high one, and absorbs at an obstacle that the cells' kinds mark:

```@example equations
@parameters Dd = 0.2 S = 1.0
@variables wall(..)::Bool [input = true]
adom = lattice_domain(t, (x, y), (30, 20))
Lx = maximum(adom[2].domain)                 # 30.0, from the domain
absorbing = PDESystem([Dt(C) ~ Dd * laplacian(C) + 0.1 * incell(t, x, y)],
    [c(t, 0, y) ~ S,                         # the low x face held at S
     Differential(x)(c(t, Lx, y)) ~ 0,       # the high x face closed
     C ~ masked(wall(t, x, y), 0.0)],        # an absorbing obstacle
    adom, [t, x, y], [C, incell(t, x, y), wall(t, x, y)], [Dd, S]; name = :absorbing)

@potts_model Absorbed begin
    @kinds medium cell border[frozen]
    @lattice Lattice((30, 20); boundary = (Closed(), Periodic()), neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        contacts => 8.0 * (kind != neighbor_kind)
    end
    @fields absorbing (incell => kind == cell, wall => kind == border)
    @sweep Metropolis(; temperature = 8.0)
end

@named absorbed = Absorbed()
σ = zeros(Int32, 30, 20); σ[14:17, 1:20] .= 1; σ[4:8, 8:12] .= 2
prob = PottsProblem(absorbed, [ownership => σ, kind => [:border, :cell]], (0, 20);
    field_solver = ExplicitEuler(substeps = 2))
cend = solve(prob, SequentialCPM(); save_everystep = false)[:c][end]
(wall = maximum(cend[14:17, :]), low_face = sum(cend[1, :]) / 20)
```

[Boundary conditions](@ref fields-boundaries) gives the face conditions, their values,
Robin faces and site masks. In a Potts model they work as on their own, with these
additions:

- **The lattice sets the default.** A closed axis without a condition is zero flux. A
  site variable or a field with no condition that a spatial operator reads
  (`laplacian(v)`) has zero-flux faces on each closed axis, and wraps on each periodic
  axis.
- **A field can differ from the lattice.** A periodic pair (`c(t, x, 0) ~ c(t, x, L)`)
  makes that field wrap on that axis, also where the lattice is closed. A face condition
  on an axis the lattice wraps closes that field there; the other fields still wrap.
  [Periodicity per field](@ref fields-how-periodicity) gives the rules for reads across
  fields that wrap differently.
- **A mask moves with the cells.** The condition is evaluated once per MCS, before the
  substeps, so a mask on an input bound to a kind (`wall => kind == border`) moves with
  its cells. A site that a cell has just reached holds `v` when its neighbors read it.
  `PottsDynamics.anneal` does not clamp.
- **The conditions are part of the model's identity** (the fingerprint): a checkpoint
  does not cross them.

`laplacian` is a field operator: it appears in `PDESystem` equations, where it reads the faces. It
does not work in a model line (site updates, energies, drives, `@observed`).
`PottsDynamics.fields(model)` holds the conditions, so `discretize` runs them as written.

## Components

`@components` adds ModelingToolkit systems to the model:

- `@components cells(k) name = sys`: one copy of `sys` in every cell of kind `k` (bare
  `@components name = sys`: every cell);
- `@components model name = sys`: one copy for the whole model.

The system's unknowns become cell (or model) variables named `name₊x`, read in the model as
`name.x`. A coupling `@equations name.p ~ expression` replaces the parameter `p` by an
expression of the cell; the other parameters become model parameters `name₊p`, which
`remake` can change. Division rules can read and set component variables
(`when = name.x >= 1`, `name.x => 0.0`). The component's own symbols name its quantities
everywhere: `sol[model.name.x]`, `remake(prob; p = [model.name.p => 0.5])`.

A system with `@brownians`, or a flat `SDESystem`, is a component with
[noise](@ref manual-noise). A `JumpSystem` is a component with [jumps](@ref manual-jumps). In a
cell of a kind without the component, its state does not change.

A Catalyst reaction network or an SBML file becomes a component too:
[Reaction networks and SBML files](@ref reaction-networks-sbml) gives the recipe.

Discrete-time systems with a `ShiftIndex` clock (Boolean or discrete networks) tick once
per MCS, or every `n` MCS with `ShiftIndex(Clock(n))`; continuous and discrete components
can be coupled. [The guide to ODEs in cells](@ref tutorial-cell-odes) shows both kinds.

```@example equations
using PottsDynamics.ModelingToolkitBase: System, @variables, @parameters
@variables drug(PottsDynamics.t) = 0.0
@parameters dose = 0.0 clearance = 0.2
@named pk = System([PottsDynamics.D(drug) ~ dose - clearance * drug], PottsDynamics.t)

@potts_model Dosed begin
    @kinds medium cell
    @components model pk = pk
    @equations pk.dose ~ 0.1 * count(true for c in cells)
    @lattice Lattice((30, 30); neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        contacts => 8.0 * (kind != neighbor_kind)
    end
    @sweep Metropolis(; temperature = 8.0)
end
@named dosed = Dosed()
s = solve(PottsProblem(dosed, layout(Tiling((5, 5); region = (11:20, 11:20), kinds = [:cell]), dosed), (0, 20)),
    SequentialCPM(); save_everystep = false)
s[:pk₊drug][end]
```

### [Fields that read a component](@id manual-component-inputs)

A binding of `@fields` reads an unknown of a component at a cell, as it reads a cell variable. Write
`@components` above the `@fields` line:

```@example equations
@variables R(PottsDynamics.t) = 1.0
@parameters ku = 0.1
@named receptor = System([PottsDynamics.D(R) ~ -ku * R], PottsDynamics.t)
@variables s(..) = 0.0 make(..) [input = true]
signal = PDESystem([Dt(s(t, x, y)) ~ 0.2 * laplacian(s(t, x, y)) + make(t, x, y)], [],
    lattice_domain(t, (x, y), (20, 20)), [t, x, y], [s(t, x, y), make(t, x, y)], []; name = :signal)

@potts_model Secretor begin
    @kinds medium A
    @lattice Lattice((20, 20))
    @components cells(A) hep = receptor
    @fields s = signal (make => ifelse(kind == A, hep.R[owner], 0.0))
    @energy cells(A) => (volume - 25.0)^2
    @sweep Metropolis(; temperature = 1.0)
end
secretor = Secretor(; name = :secretor)
sol = solve(PottsProblem(secretor, layout(Tiling((5, 5); region = (6:15, 6:15), kinds = [:A]), secretor), (0, 10)),
    SequentialCPM(); save_everystep = false)
sum(sol[:s][end])
```

| Binding | Reads |
|:---|:---|
| `hep.R[owner]` | the unknown in the cell that owns the site; 0 in the medium |
| `sum(hep.R[owner[n]] for n in Moore(1)(site))` | the unknown in the owners of the neighbors |
| `sum(hep.R[k] for k in cells)` | the unknown in every cell |
| `pk.x` | an unknown of a component of the model (`@components model pk = …`) |
| `hep.ku` | a parameter of the component: one value for the model, without an index |

- **Gate on the kind.** Every cell has a value of `hep.R`, also a cell of a kind without the component.
  There it stays at its start value. Write `ifelse(kind == A, …, 0.0)` as above.
- **Discrete components** work the same way. The input reads the value of the latest tick.
- **Algebraic quantities.** A quantity that the component gives by an algebraic equation (`y ~ 2R`) has no
  stored value to read at a cell. Store it in a cell variable, `@before_mcs v ~ hep.y`, and bind
  `v[owner]`.

!!! warning "The field reads the value of the previous MCS"
    The fields step before the components, and an unknown is held over the field's substeps. So the
    field step of an MCS reads `hep.R` from the end of the MCS before. This operator split has an error
    that falls with `mcs_duration`, and more substeps do not reduce it. To step the components first,
    write `@schedule components, fields, sweep`: the field then reads the value of the same MCS, still
    held over the substeps.

`compose(model, PottsDynamics.component(:pk, sys, model))` adds the same system outside the
macro. `PottsDynamics.component` gives it the model's kinds and lattice, which a component must have.

### A `PDESystem` as a namespaced component

`@fields` and `PottsDynamics.couple` add a `PDESystem` under its own names. To keep its names apart
from the model's, compose it as a component instead: `compose(model,
PottsDynamics.component(:drug, pdesys, model))`. Each dependent variable `c` becomes the field
`drug₊c`, and each parameter `k` the parameter `drug₊k`. The fields run as the others do:
with the problem's `field_solver`, or by name in `FieldGroups(:drug₊c => BackwardEuler())`.

- The domain rule and the initial value are those of `@fields`.
- A component takes no bindings. Each input is filled by its `lattice_input_name` (or else
  its own name), as an unbound input of `@fields` is: `"kind"` is the kind of each site (0
  for the medium), and the name of a field or site variable of the model reads that
  variable.

```@example equations
@parameters Dk = 0.5 kk = 0.1
@variables kin(..)::Int32 [input = true, lattice_input_name = "kind"]
pde = PDESystem([Dt(C) ~ Dk * laplacian(C) - kk * C + (kin(t, x, y) == 1)], [],
    lattice_domain(t, (x, y), (30, 30)), [t, x, y], [C, kin(t, x, y)], [Dk, kk]; name = :drug)
withdrug = compose(dosed, PottsDynamics.component(:drug, pde, dosed))
s = solve(PottsProblem(withdrug, layout(Tiling((5, 5); region = (11:20, 11:20), kinds = [:cell]), withdrug), (0, 5)),
    SequentialCPM(); save_everystep = false)
maximum(s[:drug₊c][end])
```

## [The SciML path: `PottsDynamics.couple` and `PottsDynamics.field_inputs`](@id manual-sciml-path)

`PottsDynamics.couple(model, pdesys; inputs = [...])` is `@fields` as a function. It returns
`model` with the fields of `pdesys` under their own names. A binding compares a kind by its
number, which `PottsDynamics.lookup(model, :A)` gives:

```@example equations
@potts_model Host begin
    @kinds medium A[frozen]
    @lattice Lattice((24, 20); boundary = Closed())
    @energy cells(A) => (volume - 16.0)^2
    @sweep Metropolis(; temperature = 4.0)
end
@named host = Host()
@parameters Ds = 0.2 ss = 0.5 ks = 0.1
source = PDESystem([Dt(C) ~ Ds * laplacian(C) + ss * endo(t, x, y) - ks * C], [c(0, x, y) ~ 0.0],
    lattice_domain(t, (x, y), (24, 20)), [t, x, y], [C, endo(t, x, y)], [Ds, ss, ks]; name = :source)
coupled = PottsDynamics.couple(host, source; inputs = [endo => PottsDynamics.kind == PottsDynamics.lookup(host, :A)])
nothing # hide
```

The `PDESystem` stays a plain ModelingToolkit system. `PottsDynamics.fields(coupled)` is the
`PDESystem` of the model's fields: the equations of `source`, with each binding written in
as its CPM input (`endo` becomes `kind == 1`, read from the input `kind`).
`PottsDynamics.field_inputs(integ)` gives the current values of those inputs at the CPM state of an
integrator, by the names `PottsDynamics.fields` gives them (`PottsDynamics.field_inputs(prob)` at the
problem's initial state). `PottsDynamics.field_inputs(integ, source)` gives the inputs of `source`
itself instead (`endo`, its binding's truth value at each site), for `discretize(source, …)`.
With them, LatticePDE's `discretize` builds an `ODEProblem` of the fields, which any SciML
solver steps. Here Tsit5 steps one MCS from the field at MCS 5 of a
run, and the owned run steps the same MCS with 400 explicit substeps:

```@example equations
using PottsDynamics.LatticePDE: discretize, LatticeDiscretization, Grid
σs = zeros(Int32, 24, 20); σs[5:8, 5:8] .= 1; σs[14:17, 10:13] .= 2
integ = init(PottsProblem(coupled, [ownership => σs, kind => [:A, :A]], (0, 6); seed = 3,
    field_solver = ExplicitEuler(; substeps = 400)), SequentialCPM(); save_everystep = false)
for _ in 1:5
    step!(integ)
end
c5 = copy(Array(integ[:c]))
fprob = discretize(PottsDynamics.fields(coupled), LatticeDiscretization(Grid((24, 20)); T = Float64);
    inputs = collect(PottsDynamics.field_inputs(integ)))
fsol = solve(remake(fprob; u0 = vec(c5), tspan = (0.0, 1.0)), Tsit5(); abstol = 1e-11, reltol = 1e-11)
step!(integ)
maximum(abs, reshape(fsol.u[end], 24, 20) .- Array(integ[:c]))
```

The difference is the time error of the owned run's 400 explicit substeps.

!!! warning "The SciML path holds the cells fixed"
    The SciML problem carries a snapshot, and two things are not in it:

    - **The cells.** The inputs are a snapshot of one CPM state. The ODE path matches the
      owned run only while σ is frozen, as with the frozen kind `A` here. When the cells
      move, the owned run fills the inputs again at every MCS, and a SciML solve over
      several MCS still reads the snapshot.
    - **The clock.** The solve above starts at MCS 5 with `tspan = (0.0, 1.0)`. In it,
      `step_index(t)` counts from 0, not from 5, and `tspan = (5.0, 6.0)` also counts from
      0. A rate gated on the step index (`ifelse(step_index(t) >= 3, …, 0.0)`) is on in the
      owned run and off in the SciML solve.

[SciML interop](@ref fields-sciml) shows a field system on its own: inputs that change in
time, sparse Jacobians and the integrator.

## Limits

These are errors when the model is built or compiled:

| Where | Not allowed |
|:---|:---|
| `@fields` | a name that the model already has; a domain that is not the lattice's; a `Bool` input that would be filled with numbers |
| an input of `@fields` | `integral(c)` without an algebraic variable; a live cell sum with an implicit solver, without `substeps`, or of another solver group's field |
| a model with fields | rate equations and maps together: write the map as a site update, `@after_mcs m ~ rhs` on a site variable |
| `laplacian` | anywhere but in a `PDESystem` equation |
| an algebraic variable `y ~ …` | a declared value other than zero (`y(cell) = 2.0`); an indexed read (`y[j]`, `y[new]`, `sum(y[c] for c in cells)`), and `y[owner]` outside a site ODE and the inputs of `@fields`; a site or field variable as `y` |
| a site ODE `D(N) ~ …` | a bare cell quantity (`y`, `volume`, `integral(N)`); an unknown at another site (`N[n]`); noise; a problem without a solver for `N` |
| the definition of `y` | `rand()` and `Pre`; an implicit form (`y + x ~ 1`); a cycle; two definitions of one variable; `D(y)` beside `y ~ …` |
| an update or division rule | writing an algebraic `y`, or reading `Pre(y)` |
| an operating-point entry `y => v` | a `y` whose definition reads only fixed variables ("overdetermined") |
| a component made from a `PDESystem` | a kind table: declare it in the model |

A model definition folds cell quantities (`sum(x for c in cells)`). A cell definition reads site
quantities through `integral(c)` or at a site (`c[…]`).
