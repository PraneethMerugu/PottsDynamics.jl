# Changelog

All notable changes to PottsDynamics are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor release can
contain breaking changes, and this file lists them.

The other packages of the repository have their own changelogs:
[CorePotts](lib/CorePotts/CHANGELOG.md), [LatticeFields](lib/LatticeFields/CHANGELOG.md),
[LatticePDE](lib/LatticePDE/CHANGELOG.md) and [PottsModels](lib/PottsModels/CHANGELOG.md).

## [0.5.0] - Unreleased

This is the first version for Julia's General registry. The entries compare it with the
unregistered development versions `0.4.0-DEV` of the package `Potts`. The old names have no
deprecation shims. From this release on, a renamed or removed public name keeps a shim for at
least one minor release. Names marked experimental are exempt.

### Breaking

- The package `Potts` is now `PottsDynamics`, and the repository `Potts.jl` is now
  `PottsDynamics.jl`. The UUID is unchanged. `@potts_model`, `PottsProblem` and the other
  `Potts*` types keep their names (#356).
- A checkpoint saved before the package rename does not load, because the model fingerprint
  includes the package name (#356).
- The package `MakiePotts` is removed. Load a Makie backend, such as CairoMakie, to get
  `pottsplot`, `pottsboundaries`, `contactmap` and `fieldplot` from package extensions.
  `record_potts`, `record_field`, `explore_potts`, `potts_legend`, `potts_theme`,
  `pottsvolume` and the render-frame types have no replacement of the same name. Use
  `Makie.record`, `axislegend` and `Colorbar` with the plot object (#352).
- `using PottsDynamics` no longer brings in 74 low-level CorePotts names. They are public:
  write them qualified, as in `CorePotts.min_image` (#293).
- Model language names (#262, #263, #272):

  | Before | Now |
  |:-- | :-- |
  | `@relations` | `@neighborhoods` |
  | `edges(rel)` | `links(rel)` |
  | `rest(edge)` | `rest(link)` |
  | `@retire` | `@remove` |
  | `@convert` | `@convert_sites` |
  | `Pre(x, k)` | `lag(x, k)` (`Pre(x)` is unchanged) |
  | `AspherityConstraint` | `Aspherity` |
  | `Split()` in a division rule | `Halve()` |
  | the layout layer `Frame` | `Border` |
  | `principal_axis()` in `@divide` | `minor_axis()`, the default plane |

- Names outside the model language:

  | Before | Now |
  |:-- | :-- |
  | `Potts.retire` | `PottsDynamics.remove` (#263) |
  | the `PottsSystem` keyword `retirements` | `removals` (#263) |
  | `sol.stats.lifecycle.retire_unresolved` | `remove_unresolved` (#263) |
  | the `boundary_lengths` keyword `relation` | `neighborhood` (#262) |

- `@divide ... along =` takes named planes only. Write a plane given by its normal vector as
  `normal = v` (#263).
- A division gives the daughter cell a random side of the plane by default. Pass
  `side = CanonicalSide()` for the earlier fixed side (#182).
- Fields are declared as a ModelingToolkit `PDESystem`, with `@fields` or
  `PottsDynamics.couple`. The field lines of `@equations`, `@boundary` and `@bcs` are removed.
- Link and angle terms use the values of the two cells after the copy, and population folds in
  them are taken once per MCS. A link term that is not symmetric in `a` and `b` now means the
  mean of its two orders, or the chain order on a chain. Energies of such models change
  (#305).
- Contact and site terms that read a shape descriptor, such as `eccentricity[owner]`, are
  refused when the model is built (#315).
- Masked conditions under a `discretization` that is not a lattice are refused (#314).
- Initial values in a `Float32` problem are computed in `Float64` from the rounded parameter
  values, then rounded once. The last bits of an initial value can change (#313).
- KernelAbstractions 0.10 is required. The AMDGPU extension requires AMDGPU 2.13 (#316).
- A fold that ignores the weights of a `Weighted` neighborhood is refused when the model is
  built: every `count`, and a `sum`, `mean`, `maximum`, `minimum`, `prod`, `var`, `geomean` or
  `log1p_geomean` that does not read `weight`. Before, such a fold gave every site the weight 1.
  For a number of sites, declare an unweighted neighborhood with the same offsets (#402).
- `offset` and `boundary_normal` are now words of `@potts_model`: a parameter or variable with
  one of these names is refused. Rename it. The keyword `offset` of `Metropolis` and `Barker`
  is unchanged, but the short form `Metropolis(; offset)` needs `offset = name` (#406).

### Added

- An Experimental API page in the documentation. It lists every name that can change without
  deprecation, and the docstring of each one says so (#295).
- Lags in energies: `lag(x, k)` and `window_mean(x, n)` in every kind of energy term, and lags
  of `volume`, `surface` and the shape descriptors (#311).
- Random defaults of cell variables, and `position` in the defaults of site variables (#296).
- The `interfaces` energy domain, for the shared interface of two touching cells
  (experimental) (#231, #239).
- `neighbors(c)` folds over the cells that touch a cell, and `common_surface_area(a, b)`
  (experimental) (#234).
- Shape descriptors `minor_length`, `eccentricity`, `orientation` and `polar_moment`
  (experimental) (#193).
- `@on_copy` writes to the neighbors of the target site (#192).
- `per_length` normalization of contact and surface energies (#181).
- `time` in drives, constraints, `@on_copy` and the copy temperature (#285).
- Noise in cell and model ODEs: `@brownians W` and `D(x) ~ f + g * W`, in `@potts_model` and
  in a component's `System`, or a flat `SDESystem` as a component. `EulerMaruyama(; substeps)`
  integrates it and is the default solver for equations with noise (#392, refs #175).
- A component can be a `JumpSystem` with symbolic rates and affects (reactions between counts,
  or a continuous-time Boolean network); `PottsDynamics.SSA(; max_events)` simulates it
  exactly in every cell on CPU, GPU and in `EnsembleBatched` (#396, refs #175).
- `PottsDynamics.Rosenbrock23(; reltol, abstol, maxiters)`: an error-controlled stiff ODE
  solver in the cell/model kernel on CPU, GPU and in `EnsembleBatched` (#396, refs #175).
- `@terminate when = cond, check_every = k` ends a run declaratively from the model with
  `ReturnCode.Terminated` on CPU, GPU and in `EnsembleBatched` (experimental) (#123, #397).
- `neighbors(c; relation = name)`, `common_surface_area(a, b; relation = name, per_length = true)`,
  weighted `mean(x for n in neighbors(c); weights = w, default = d)`, and `contact_point(a, b)`
  (experimental) (#245, #247, #248, #397).
- `kind[a]`, `kind[b]` and `kind[pivot]` in link, angle and `interfaces` energies, and folds over
  static site values in `sites` energies (#233, #397).
- `maximum(x)` and `minimum(x)` give the largest and smallest value of a site expression over a
  cell's sites (#219, #399).
- `@sweep Acceptance(expr; temperature = T)` takes the acceptance probability as an expression of
  `ΔH`, `temperature` and parameters (`+Inf` accepts, `-Inf` rejects, `NaN` ends `Unstable`)
  (#219, #399).
- `@membrane` (experimental) couples a 1D periodic `PDESystem` to the outline of every cell of a
  2D square lattice (#217, #399).
- The manual shows how to put a Catalyst reaction network or an SBML file in every cell
  (#178, #400).
- Two-sided face coefficients `DivKGrad(:face)(K, c)` and biased `DivKGrad(:face)(K, b, c)`
  with `across(u)` (in `PottsDynamics.Fields`) for cell-membrane permeability and active
  transport, plus manual recipes for membranes and per-cell mass conservation (#219, #177,
  #394).
- A model with an `interfaces` term can have `@divide`, `@transition`, `@remove`, `@create`
  and `@convert_sites`. In an MCS with events, a cell's neighbors from before and after them
  count together against `max_neighbors` (experimental) (#215, #393).
- `@create … at = Weighted(w; within = Sphere(center, r), radius = r_cell)` puts the new cell at
  a random site, with probability proportional to the site expression `w` (experimental).
- `weight` in neighborhood folds, for example `sum(weight * c[n] for n in wd(site))` (#402).
- `PottsDynamics.Bending(kinds...; modulus, reach)`: the bending energy of cell boundaries on 2D
  square and hexagonal lattices, and its neighborhood `PottsDynamics.BendingPair(reach)`
  (experimental) (#402).
- Site ODEs: `D(N) ~ rhs` of a site variable in `@equations`. A rate reads an algebraic cell
  variable as `y[owner]`, and the `integral`, `maximum` or `minimum` of an unknown in it is
  re-evaluated at every stage of the solver. `solvers` must name `ExplicitEuler`, `RK4` or
  `Rosenbrock23` for each unknown. `PottsDynamics.ode_system(sys, :site)` returns the
  ModelingToolkit system (#405).
- `offset(n)` in neighborhood folds: the displacement from the fold's site to `n`, in the units
  of `position`, for example `sum(offset(n)[1] for n in ball(site) if owner[n] != owner)`
  (experimental) (#406).
- `boundary_normal(s; reach)`: the unit outward normal, at site `s`, of the cell that owns `s`,
  in updates, `@observed`, `@fields` inputs, drives, constraints, copy-scope temperatures and
  on-copy updates. It is zero off the boundary, and energies refuse it (experimental) (#406).
- An input of `@fields` can read an algebraic cell variable, as in `pool => free[owner]` with
  `free ~ P - integral(c)`. PottsDynamics takes the sum again before every substep, so a field
  can share a pool with its cell, as in wave pinning. It needs `ExplicitEuler(; substeps = n)`
  (#407).
- `Chemotaxis` takes a strength per cell: `strength = χ`, `μ[kind]` or an expression of cell
  quantities, read at the gaining cell `new`. Before, it needed the index, `χ[new]`.
- An input of `@fields` can read an unknown of a component, continuous or discrete, as in
  `src => hep.R[owner]`. The value is held over the MCS.
- The manual shows how to store a 3D shape once per MCS (`@after_mcs ecc ~ eccentricity`),
  which is much faster in a contact term than `lag(eccentricity[owner], 1)` (#393).
- Staggered `Tiling` layouts: `stagger = (s, 0)` and `partial = :wrap` (#286).
- `EnsembleBatched`, from CorePotts: the trajectories of an ensemble run together in batches on
  an AMD GPU, also with explicit fields and lifecycle rules. It can compute observables on the
  device and stop each trajectory by its own rule. On an NVIDIA GPU, pass `EnsembleBatched()`
  yourself: on a T4 it was faster for many trajectories of most models, also with fields, and
  slower for the `interfaces` model at 384² and for a 128³ lattice (experimental) (#330, #350,
  #380, #386).
- NVIDIA GPUs were tested by hand: a T4 and, with earlier code, an L4. CUDA is not in CI. On the
  T4, the GPU tests of PottsDynamics gave 6460 passes, 3 failures and 4 errors. The 4 errors
  are fixed by #386. On that code, 29 of the 82 test items ran again. See the known issues below
  (#380, #386).
- The keyword `devices` of `solve`, from CorePotts: an ensemble runs on several GPUs
  (experimental, not yet tested on two or more physical GPUs) (#379).
- `table_reduction`, from CorePotts: a large ensemble writes its observables and division logs to
  disk in batches, so host memory does not grow with the number of trajectories (experimental)
  (#381).
- `ZarrFrames`, from CorePotts: `FrameWritingCallback` writes the frames of a run as a compressed
  Zarr group that Python and OME-Zarr readers can open (experimental) (#382).
- The keyword `region` of `FrameWritingCallback`, from CorePotts: a frame holds only some of the
  sites, for example `region = (:, :, 256)` (#384).
- `EnsembleBatched` accepts `FrameWritingCallback`, from CorePotts: each trajectory of a batch
  writes its own frames, also with a `region`. Every other callback is refused (#385, #388).
- `VTKFrames` and `TiffFrames`, from CorePotts: `FrameWritingCallback` writes the frames of a run
  as VTK files for ParaView or as TIFF images for Fiji (experimental) (#218, #388).
- The layers `FromImage`, `FromMask` and `FromTable` of `PottsDynamics.Layouts`: a start from a
  label image, a mask or a table of cells. They take plain arrays and tables, so load the file
  with a package of your choice (experimental) (#218, #388).
- `checkpoint(sol)`, from CorePotts: makes a checkpoint from a solution so
  `checkpoint.(ens_sol.u)` gives one per trajectory of an ensemble, resumable via `prob_func`
  and `remake(p; checkpoint = cks[ctx.sim_id])`, including in `EnsembleBatched` (#390).
- Support for Julia 1.12, beside 1.13 (#351).

### Changed

- A full lifecycle names the `capacity` that the run needs (#282).
- Precompilation covers more of a first session, including the CPU checkerboard, `remake` and
  `EnsembleThreads` (#334).
- On an NVIDIA GPU, the kernels no longer pass arguments through the stack of each work item. On a
  T4, 64 trajectories in a batch ran 6 to 12 times as fast for the Merks models and 19 times for a
  model with divisions in every MCS. Not timed on another NVIDIA GPU (#386).
- On an NVIDIA T4, the Zajac `interfaces` model at 384² takes `0.333` of the time in a batch,
  `0.599` with threads, and `0.702` in a single run, and `BackwardEuler` field solves at 200²
  take `0.736`–`0.786` of the time (`Schedule._workgroups!` inlined on CUDA). Kernels keep fewer
  values in registers and shape helpers use faster division/square root on CUDA and ROCm. **The
  last digits of eccentricity, cell axis and contact points change, so trajectories of models
  that use them can differ from earlier versions.** Below `sm_86` with CUDA compiler ≥ 13.5,
  `codegen = :nvvm` compiles all sweep kernels (an explicit `"codegen"` preference still wins).
  A lattice axis of `2^30` sites or more is an `ArgumentError` (#395).
- On an NVIDIA GPU, `FrameWritingCallback` pins its host buffers of 64 KiB or more. On a T4, large
  arrays are copied 2 to 3 times as fast, and the copy of a pinned buffer does not block the run.
  A batch copies its frames through one buffer. A single run copies each array by itself, so a
  frame with an array under 64 KiB, such as a cell array of fewer than 16,384 cells, is still
  expected to block. The effect on the time of a whole run is not measured (#387).
- A non-finite energy change under `SequentialCPM` now warns, as under `CheckerboardCPM`
  (#375, #389).
- `EnsembleBatched` now logs once per session when an implicit or `QuasiSteady` field falls back
  to per-trajectory execution, naming `EnsembleThreads()` (#390).
- A lagged shape descriptor (`lag(eccentricity, k)`, …) now reads a cached per-MCS ring instead
  of decomposing the moment tensor per copy attempt (18–23× faster 3D ΔH). Checkpoints of such
  models from earlier development versions do not load (#397).
- In `Float32` and `Float16` models, comparing an integer quantity (`id`, `kind`, `surface`,
  counts, …) with a float now widens to `Int64` so device kernels stay free of `Float64` without
  `2^24` rounding loss; fingerprints of `Float32` models with such comparisons change (#397).
- `CheckerboardCPM()`, from CorePotts, now covers wide read/write footprints (over 7 sites in
  2D, over 3 in 3D) with more `parts` and `region = 1`, fixing the `19%` (2D) / `25%` (3D)
  kinetic slowdown of `region = 2` on large lattices (#398).
- Indexing a vector cell variable with a value that is neither a cell, a site, nor a literal
  component is now an error (#217, #399).
- Clearer refusals: a reserved name says what it means, `position` in a cell update or rule
  names `centroid(k)`, a `cluster` entry without compartments names `overlay`, and `@fields`
  above the `@components` that it reads names the order.
- A population fold in the rate of a model ODE (`D(M) ~ sum(y for c in cells) - M`) is
  computed once per MCS, before the step, and not at every solver stage. A fold that reads a
  model ODE unknown or `time` stays in the rate. The value of the fold is the same. The last
  bits of a rate of three or more terms can move, and the fingerprint of such a model changes,
  so its older checkpoints do not load.
- Adjacent `integral(…)` refreshes share their passes over the sites, up to four in one phase.
  The values are the same bit for bit.

### Fixed

- A cluster division plane can read model and site variables, as the plane of a single cell
  can (#289).
- The build-time refusals of `@on_copy` also check the index of a write (#281).
- `@on_copy` writes a site variable that is read only beside a lag, as in `w * lag(s, 2)`.
  Before, the write was missing (#351).
- A fold that picks or counts sites (`argmax`, `only`, `count`) no longer wraps on a lattice of
  2³¹ sites or more. A checkpoint of a model with such a fold, saved before this change, does
  not load (#378).
- `total_energy` of a `Float32` problem is correct on large lattices. Its terms were summed in
  `Float32`, so the sum stopped growing: on a 3D Graner–Glazier tissue it was about 8 % low at
  128³ and 79 % low at 256³. They are now summed in `Float64`, and the result is still a
  `Float32`. Trajectories do not change. The fingerprint of every `Float32` problem changes, so
  a `Float32` checkpoint saved before this change does not load (#383).
- Population folds (`sum` and `mean` over `sites`, `cells` or `members`) in a `Float32` problem
  no longer lose accuracy on large lattices. The mean of a constant site value was 1.7 % low at
  128³ and 15 % high at 256³, and energies that read it had the same error. Results and
  fingerprints of `Float32` models with such folds change. `Float64` models do not change. Such
  a fold takes 7.3–7.5× as long on the CPU and 1.6–1.7× as long on ROCm (at 256³, 46 ms and
  315 ms more per MCS) (#391).
- `extend` and `@extend` refuse a base that writes out vectors (`centroid()`, `displacement(c)`,
  `DirectedMotion`, …) on a lattice with another number of axes. Before, a 2D base on a 3D
  lattice ignored the third axis without a message (#391).
- `setp`, `prob.ps[…]` and `remake` accept the symbols of a component's parameters, such as
  `model.ou.θ` (#392).
- `@components cells(kind)` compiles with `DynamicQuantities` loaded (#392).
- A model that reads both `integral(x)` and `neighbors(…)` or `common_surface_area(a, b)` now
  builds without a `BoundsError` (#397).
- On the CPU, a loop of `step!` now ends at the MCS that failed (a full row of the contact
  store of `interfaces(…)`, a non-finite energy change, or a draw or a fold without a value).
  `step!` warns and sets `integ.retcode`; the next `step!` throws. Before, under
  `CheckerboardCPM` (and for `PAIR_STATUS`/`MODEL_STATUS` under `SequentialCPM`) the run
  continued from a wrong state without a message, while `SequentialCPM` stopped silently on a
  non-finite energy change. `solve` without saves stops at that MCS too (#375, #389).
- On a GPU, `current_state(integ)`, `integ[:name]`, `checkpoint(integ)`, `integ.stats`,
  `integ.sol` and callback saves now report fatal status failures. `step!` itself still does
  not synchronize (#375, #389).
- A run ended by `terminate!` or `maxiters` no longer hides a full contact row, a failed field
  solve, or a same-MCS failure such as a non-finite energy change under `SequentialCPM`
  (#375, #389).
- `@components` accepts a `complete`d ModelingToolkit system (such as from SBMLToolkit's
  `readSBML`, refusing silent post-`complete` edits), SBML rate rules (`f ~ D(x)`) and linear
  assignment rules (`0 ~ f - y`), and the mass-action jumps of Catalyst's `jump_model` (which
  previously threw a `TypeError`), and refuses a bare `ReactionSystem` or `missing` parameter
  default with an actionable message (#178, #400).
- An ensemble with one shared `checkpoint` for several trajectories previously ran identical
  copies without warning. It is now an `ArgumentError`, as is a `prob_func` that passes a
  `checkpoint` alongside a different `seed` or `replica` (#390).
- `minimum_image` of a difference that reads `position` or `direction` now wraps at the physical
  length of the axis (`spacing[k] * dims[k]`) instead of the number of sites, fixing wrong wraps
  when `@lattice spacing` differs from 1. Differences of `centroid` (and positions stored in
  another variable) still wrap in sites; read `position` inside `minimum_image`, and divide
  outside `minimum_image` rather than wrapping `position[1] / h - 3.0`. At `spacing != 1`, a sum
  mixing `position` or `direction` with an unscaled `centroid`, `separation` or `displacement` is
  refused (`position[k] - h * centroid(c, k)`). Hexagonal site defaults using `minimum_image` and
  dimensional arguments under `DynamicQuantities` are also refused (#404).
- `CheckerboardCPM` keeps enough distance between copies for a fold nested in another fold in a
  drive, constraint, copy-scope temperature or on-copy update, and for such folds and neighbor
  writes in systems joined by `extend`. The distance was too small, so copies that ran at the
  same time could read sites that another one was changing (#406).
- `integral(c)`, `maximum(c)` and `minimum(c)` of a field are now current in every phase after
  the field step: cell and model equations, `@divide`, `@remove`, `@transition`, and `@after_mcs`
  updates that `@schedule` puts after the fields. They held the value from before the step unless
  the fields read a live cell sum. Results of such models change; their fingerprints do not (#412).
- In an `@after_mcs` block that `@schedule` puts after the fields and that writes the field `c`,
  `integral(Pre(c))` is the sum after the field step and before the block's write (#412).
- In `@schedule repeat(n, …)`, a sweep temperature that reads an integral now sees the pass
  before (#412).
- `sibling(…)` leaves no `throw_inexacterror` exit in device code (#412).
- Problems built on several threads at once no longer get wrong code. `Symbolics.derivative` is
  not safe on several threads, so a build could lose an entry of the Jacobian of
  `Rosenbrock23` or take a wrong factor into an equation, with no error. Compilation and code
  generation (`mtkcompile`, `PottsProblem`, `generated_code`, `remake` with a new solver, and
  LatticePDE's `discretize`) now run on one thread at a time (#419).
- A model whose only rule that makes cells is `@create` gets spare cell slots by default (twice
  the initial cells plus 64), as a model with `@divide` does. It had none, so `@create` made no
  cell and gave no warning. In such a model `birth` now numbers the new cells, also in a reused
  slot. Before, it was the slot number. As in dividing models, `sol[birth]` is refused if the
  model never reads `birth`, and a model that reads `birth` refuses saved states without that
  column.
- From CorePotts: `EnsembleBatched` now accepts lattices with a `domain` mask by sharing one
  read-only device copy of the mask per batch round (while keeping `MaskMobility` frozen masks
  per trajectory and refusing differing domains in the same round). On ROCm, eligible masked
  models now batch automatically from 16 replicates; for field-heavy models with many substeps
  per MCS, pass `EnsembleThreads()` or a smaller `batch_size` if needed.

### Known issues

- NVIDIA's compiler `ptxas` 13.5 crashes on the kernel of the test model with an `interfaces`
  term on periodic lattices of 288² and 672², for GPUs older than `sm_86` such as the T4.
  CorePotts now works around it there by compiling all sweep kernels with CUDA.jl's code
  generator `:nvvm`, which CUDA.jl 6.6 calls experimental. The model runs on a T4. For the A100
  (`sm_80`) the kernels were only compiled, not run. If you set CUDACore's preference `codegen`
  to `"nvptx"`, the crash returns (#380, #386, #395).
- The sweep and field kernels of this version were not timed on an L4. On a T4, all 68 GPU test
  items of CorePotts, all 18 of LatticeFields, all 26 of LatticePDE, and all 82 of PottsDynamics
  pass (with the one known `interfaces` default-`region` check below `sm_86` marked broken)
  (#386, #387, #395).
- Three checks failed on the T4. The energy bookkeeping of the `interfaces` term was 1.3 to
  2.7 % off on a 36 × 30 lattice at the default `region`, above the limit of 1 % (at 256² with
  `region = 3` it passes). Two timing checks failed while other tests used the same GPU, and
  were not repeated on a quiet GPU (#380).

[0.5.0]: https://github.com/PraneethMerugu/PottsDynamics.jl/releases/tag/v0.5.0
