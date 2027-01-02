# Changelog

All notable changes to CorePotts are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor release can
contain breaking changes, and this file lists them.

## [0.3.0] - Unreleased

This is the first version for Julia's General registry. The entries compare it with the
unregistered development versions `0.3.0-DEV`. The old names have no deprecation shims.

### Breaking

- 74 names move from `export` to `public`: the tracker, link-store and trigger hooks, the
  lattice and mobility plumbing, `in_domain` and `min_image`. Write them qualified, as in
  `CorePotts.min_image` (#293).
- The random number primitives `normal` and `bounded_normal` are now `gaussian` and
  `bounded_gaussian` (#293).
- `principal_axis` is public and no longer exported (#263).
- The `Lifecycle` keyword `retire` is now `remove`, `CorePotts.RetireTo` is now
  `CorePotts.RemoveTo`, and the count `sol.stats.lifecycle.retire_unresolved` is now
  `remove_unresolved` (#263).
- KernelAbstractions 0.10 is required. The GPU extensions require AMDGPU 2.13, CUDA 6.6 or
  Metal 1.12.1. CUDA 6.6 was tested by hand on an NVIDIA T4 and, with earlier code, on an L4.
  The CorePotts tests passed on both. CUDA is not in CI, and Metal is not tested. See the known
  issue below (#316, #350, #380, #386).
- `DeviceTimeoutError` is removed: a wait for a device has no timeout (#316).
- The copy-time read layer and `CPMFunction.reads` are removed. `CheckerboardCPM` always
  reads the live state (#206).
- A zero division normal skips the division, and a `NaN` normal fails the run (#205).

### Added

- `CorePotts.CreateCells(…; weight, weighted, reach)`: rules that draw the center of the new
  cell, site `i` with probability `w_i / Σ w`. The state needs the status word
  (`CorePotts.MODEL_STATUS`).
- `FieldPhase(…; live)` and the experimental `CorePotts.LiveInputs`: inputs of a field group
  that follow cell reductions of its own fields from substep to substep (#407).
- `CorePotts.boundary_normal(T, σ, ctx, relation, i)`: the unit outward normal of a cell at a
  site, from an integer sum of the offsets to the unlike sites (experimental) (#406).
- `CorePottsMakieExt`, a package extension with the plots `pottsplot`, `pottsboundaries` and
  `contactmap`. It loads with a Makie backend and replaces the package `MakiePotts` (#352).
- `EnsembleBatched`, which runs the trajectories of a `CheckerboardCPM` ensemble on a device as
  one or more batches (experimental). Each launch runs one MCS, or one checkerboard phase, of
  all trajectories of a batch. Lattices of any size, explicit fields, conversions, lifecycles
  and whole-cell connectivity batch. It is the default on AMD GPUs when the whole MCS can be
  batched and enough trajectories run. Every other device ensemble uses `EnsembleThreads()`.
  On CUDA it is an explicit choice. On an NVIDIA T4 with 64 trajectories, it was 1.4 to 6.8
  times as fast as `EnsembleThreads()` for models of up to 256², also with fields. With 16
  trajectories it was slower for the Zajac model at 384² (0.71) and on a 128³ lattice (0.73).
  On Metal it is an explicit choice and not tested (#330, #350, #380, #386).
- `EnsembleBatched(; observe, every, stop)`, which folds `CorePotts.BatchObservable`s on the
  device and ends each trajectory by its own stop rule. The samples are in `sol.observables`
  (experimental) (#350).
- A `Lifecycle` and a `ConvertPass` keep the per-pair contact store (`ContactPairs`) exact.
  The `commit!` of a `CreateCells` must call `commit_contact_pairs!` in a problem with a store
  (#215, #393).
- The keyword `devices` of `solve` for an `EnsembleProblem`, which splits the trajectories over
  several GPUs, for example `devices = 1:4` (experimental). It is tested with mock devices and
  one AMD GPU, not yet on two or more physical GPUs (#379).
- `table_reduction(write, dir; ext)`, the `reduction` of an `EnsembleProblem` that writes the
  tables of its trajectories to disk, one file per table and batch of `batch_size`
  trajectories. `write` is any `write(path, table)`, such as `Arrow.write` or `CSV.write`
  (experimental) (#381).
- `ZarrFrames(path; chunks, compressor)`, a second frame writer and reader beside `FrameFile`:
  a compressed Zarr v3 group with the metadata of an OME-Zarr 0.5 label image.
  `PottsFrames(path)` reads it. It loads with `using ZarrCore, ZarrZstd` or `using Zarr`
  (experimental) (#382).
- The keyword `region` of `FrameWritingCallback`, which writes only some of the sites, for
  example `region = (:, :, 256)` or `region = (1:4:512, 1:4:512, 1:4:512)`. Only these sites
  are copied from the device. Such frames cannot restart a run and do not record their region
  (#384).
- `EnsembleBatched` accepts `FrameWritingCallback`: each trajectory of a batch writes its own
  frames, also with `devices`. Make the callback in `prob_func`, as for the other ensemble
  algorithms. With a `region`, the host buffers hold only the selected sites. Every other
  callback is refused (#385, #388).
- `VTKFrames(path; cells, spacing, origin, compress)`, a frame writer of VTK image data with a
  `.pvd` time series, for ParaView. It loads with `using WriteVTK` (experimental) (#218, #388).
- `TiffFrames(path; labels, cells)`, a frame writer and reader of TIFF images, for Fiji. It loads
  with `using TiffImages` (experimental) (#218, #388).
- `SidedPlane(normal, side)`, a division normal of `Lifecycle` with the side that the daughter
  takes: `RandomSide()` or `CanonicalSide()`. A bare normal keeps the canonical side. All
  three names are experimental (#182).
- `plot(sol; idxs)` through SciMLBase's plot recipe (#352).
- Lattice-exact cell descriptors: `minor_length`, `eccentricity`, `orientation` and
  `polar_moment` (experimental) (#193).
- `checkpoint(sol)` makes a checkpoint from a solution so `checkpoint.(ens_sol.u)` gives one per
  trajectory of an ensemble, resumable with `prob_func` and `remake`, including in
  `EnsembleBatched` (#390).
- `raise_status!`, status bits `STATUS_ODE_STEPS`, `STATUS_JUMP_EVENTS` and `STATUS_JUMP_RATE`
  for generated solver code, and `exponential(T, word)` keeping relative precision near 0 in
  `Float32` (#396).
- `TerminatePhase` (experimental), `PottsStats.terminated`, and `ContactPhase(relation; table)`
  / `empty_contacts(…; table, points)` (#123, #245, #247, #397).
- `AcceptanceProbability`, `MembraneFill`, `membrane_scratch`, and `membrane_value` for model
  compilers (#217, #219, #399).
- `CorePotts.CellSitePhase`, a model-compiler phase that runs one function per cell over all
  sites of the cell with exact order-independent Int64 fixed-point `cell_sum` / `cell_max`
  inside one launch (matching `CellReduce` bit for bit), batched by `EnsembleBatched` (#401).

### Changed

- `FrameFile` resolves a relative path when it is made, and refuses a path that holds a Zarr
  group or a `frames.csv`, which `VTKFrames` and `TiffFrames` write (#382, #388).
- On a device, `CheckerboardCPM` runs one MCS in one launch when its blocks fit one workgroup
  of at most 640 work items (#327).
- The copy commits of `CheckerboardCPM` use relaxed atomics. On an AMD GPU, a single run took 3 %
  to 28 % less time in the 14 benchmark models (#350).
- A warm `step!` allocates zero bytes at 1, 2, 4 and 8 threads (#317).
- `init` and `solve` warn once per session when a model with an `interfaces` term runs under
  `CheckerboardCPM` on a GPU at the default `region`, because the energy change is not exact
  there (#369).
- On CUDA, the kernels of one checkerboard phase read their launch arguments in place and no
  longer copy them to the stack of each work item. On an NVIDIA T4, the Graner–Glazier
  kernels use no stack. The effect on the time is not measured. Results do not change
  (#377, #380).
- `gaussian` and `bounded_gaussian` use `cospi`, so that CUDA kernels hold no `Float64`. Normal
  draws change in their last digits, and with them the trajectories of models that use them
  (#392).
- On CUDA, the kernels of the sweep, the lifecycle, the conversions and the batch observables are
  compiled with every call inlined, so their arguments no longer go through the stack of each
  work item. On an NVIDIA T4, together with the same change in LatticeFields, a batch ran 19
  times as fast for a model with divisions in every MCS, 6 to 12 times for the Merks models, 3.7
  to 4.5 times for the OpenVT monolayer and 2.2 times for the Zajac model. Graner–Glazier 256²
  did not change. Not timed on an L4 (#386).
- On CUDA, `FrameWritingCallback` pins its host buffers of 64 KiB or more, for single runs and in
  `EnsembleBatched`. The copy of a pinned buffer does not block the run: on an NVIDIA T4 with
  20 ms of queued kernels, a copy of 256 MiB returns after 32 µs instead of 75 ms. With an idle
  queue, the copies are 2 to 3 times as fast. A batch copies its frames through one buffer. A
  single run copies each array by itself, and one under 64 KiB, such as a cell array of fewer
  than 16,384 cells, is not pinned. A frame with such an array is still expected to block the
  run. To avoid it on a large lattice, save only large arrays, as with
  `save_idxs = [:ownership]`. The effect on the time of a whole run is not measured. When a pin
  fails, a warning says so and the copy blocks as before. The buffers of finished runs stay
  pinned until CUDA.jl reclaims memory; `CUDA.reclaim()` releases them (#387).
- `EnsembleThreads()` on a GPU runs at most 16 trajectories at once, and fewer on a large
  lattice. On an AMD Radeon 8060S, more at once took longer per trajectory. On an NVIDIA T4, the
  limit was the best at 128³ and 12 % slower than one trajectory at a time at 1024² (#379, #380).
- A non-finite energy change under `SequentialCPM` now warns, as under `CheckerboardCPM`
  (#375, #389).
- `EnsembleBatched` logs once per session when an implicit or `QuasiSteady` field runs once per
  trajectory, naming `EnsembleThreads()` (#390).
- On an NVIDIA T4, the Zajac model with an `interfaces` term at 384² takes `0.333` of the time in
  a batch, `0.599` with threads and `0.702` in a single run. Kernels keep fewer values in
  registers, and shape helpers use faster division and square root on CUDA and ROCm. **The last
  digits of eccentricity, cell axis and contact points change, so trajectories of models that use
  them can differ from earlier versions** (#395).
- With a CUDA compiler of 13.5 or later, NVIDIA's libNVVM (`codegen = :nvvm`, experimental in
  CUDA.jl 6.6) compiles all sweep kernels on GPUs older than `sm_86`, such as the T4 and the
  A100. A `codegen` preference that you set still holds (#395).
- A lattice axis of `2^30` sites or more is an `ArgumentError` (#395).
- `CheckerboardCPM()` now covers a wide read/write footprint (over 7 sites in 2D, over 3 in 3D)
  with more `parts` and `region = 1` instead of widening `region`, fixing the `19%` (2D) and
  `25%` (3D) kinetic slowdown of `region = 2` on large lattices. Runs of such wide-footprint
  models change; pass explicit `region` and `parts` to keep the previous layout. Errors and
  notices for wide footprints now name `parts` (#398).
- The text of the ODE failure status (`STATUS_ODE_STEPS`) also names a non-finite sum over a
  cell (#405).
- `ContactPhase` clears only the filled slots of each row, in one launch and not four, so
  the time of a clear does not grow with `maxdeg`. The table is the same bit for bit. Among
  the `at_init` phases it still clears the whole table.
- The atomic updates of `ContactPhase` no longer order the memory around them, which costs a
  device its caches. The table is the same bit for bit.
- The other atomic updates of the package do the same, except the two that a later step of
  the same launch relies on. No result changes.
- On a device, `ContactPhase` makes one atomic add per site and neighboring cell, not one per
  link, for a neighborhood of at most 31 sites. In a row that overflows, other neighbors than
  before can stay.
- `ContactPhase` reads no row of a cell without neighbors, such as a free cell slot. The
  table is the same bit for bit. It needs the new column `#contact_filled` of
  `empty_contacts`.
- `CellReduce(a, b, …)` joins up to `CorePotts.MAX_JOINED_SUMS` (4) sums into one phase, with
  the launches and site passes of one sum and the same results bit for bit. The state needs
  `reduce_scratch(ncell; outputs = n)` (experimental).

### Fixed

- A warm step of a model with a contact table over a weighted relation allocates nothing. It
  allocated 0.9 to 3.6 kB in the runs measured, solo and in a batch.
- A declared 64-bit site minimum (`SiteMin`) is no longer below its true value (#291).
- `init` refuses a state whose contact pair store does not match its cells (#209).
- On CUDA, a `deepcopy` of an integrator with a field no longer writes into the original's
  field (#350).
- `init` refuses a site update, or another phase with one work item per site, above 2³² − 1024
  sites on an AMD GPU. A cell or cluster of more than 2³¹ − 1 sites in the initial state is an
  `ArgumentError` (#378).
- On a machine with several GPUs, `EnsembleThreads()`, the compile tasks of fields and the frame
  writer use the GPU that the caller selected, not the default one (#379).
- On the CPU, a loop of `step!` now ends at the MCS that failed (`PAIR_STATUS`, `MODEL_STATUS`,
  or `STATUS_NONFINITE`): `step!` warns and sets `integ.retcode`, and the next `step!` throws.
  On a GPU, `current_state`, `checkpoint`, symbolic reads, `integ.stats`, `integ.sol` and
  callback saves now report fatal status failures while `step!` stays sync-free (#375, #389).
- `terminate!` and `maxiters` no longer mask a full contact row, a failed field solve, or a
  same-MCS failure such as a non-finite energy change under `SequentialCPM` (#375, #389).
- An ensemble with one shared `checkpoint` for several trajectories previously ran identical
  copies without warning. It is now an `ArgumentError`, as is a `prob_func` that gives a
  `checkpoint` with another `seed` or `replica` (#390).
- `init` of an MCS order that mixes a `Repeat` with other phase tuples, such as
  `(Repeat(2, ((a,), SweepPhase())), (b,), LifecyclePhase())`, no longer crashes Julia 1.13.4
  with an illegal instruction (#403).
- `CheckerboardCPM` on the CPU no longer pushes growing or crawling cells to one side. Each
  phase ran its blocks in the same order, and the first blocks acted on a cell's volume before
  the others. The direction of the order is now random along each axis. Runs on one Julia
  thread still repeat from their seed, but give other trajectories than before. GPU runs do
  not change (D-452).
- A creation (`CreateCells`) that finds no free cell slot now gives the capacity warning.
  Before, only `stats.lifecycle.create_deferred` counted it.
- `EnsembleBatched` accepts a lattice with a `domain`. The trajectories of a round share one
  device copy of the domain mask (do not mutate a shared host mask in place inside `prob_func`).
  Before, every such ensemble was refused, or ran with `EnsembleThreads()` by default. A
  trajectory with another lattice or domain than the first in the same round is still refused,
  and the error now says so. For field-heavy masked models with many substeps per MCS, pass
  `EnsembleThreads()` or `EnsembleBatched(; batch_size = ...)` if the default round size is
  slower.

### Known issues

- NVIDIA's compiler `ptxas` 13.5, which CUDA 6.6 installs, crashes on the checkerboard kernel
  of one large model for GPUs older than `sm_86`: the test model of PottsDynamics with an
  `interfaces` term on periodic lattices of 288² and 672². CorePotts works around it: with a CUDA
  compiler of 13.5 or later, it compiles all sweep kernels on those GPUs with `codegen = :nvvm`,
  which CUDA.jl 6.6 calls experimental. The model runs on a T4, and a single run and a batch
  agree bit for bit at `region = 3`. For the A100 (`sm_80`) the kernels were only compiled, not
  run. A `codegen` preference of CUDACore that you set always holds, and with `"nvptx"` the crash
  returns (#380, #386, #395).

[0.3.0]: https://github.com/PraneethMerugu/PottsDynamics.jl/releases/tag/CorePotts-v0.3.0
