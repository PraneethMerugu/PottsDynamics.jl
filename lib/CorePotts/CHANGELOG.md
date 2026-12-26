# Changelog

All notable changes to CorePotts are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor release can
contain breaking changes, and this file lists them.

## [Unreleased]

### Added

- `EnsembleBatched` now runs lattices past 640 blocks. Each trajectory gets one workgroup, and
  all the sweeps of an MCS, or of several MCS, share one launch. With few trajectories on a
  large lattice, each checkerboard phase is one launch for all of them. The default on AMD GPUs
  batches up to 3200 blocks, and up to 5200 with at least 16 trajectories (#350).
- `EnsembleBatched` runs these phases in shared launches: `CellReduce`, `ContactPhase`,
  `HistoryFill`, explicit fields, conversion passes and lifecycles. On AMD GPUs these models batch
  by default with at least 16 trajectories and at most 1024 blocks (256 × 256 sites). Whole-cell
  connectivity also batches (#350).
- `EnsembleBatched` on CUDA, with an explicit choice only. It is not tested on a device (#350).
- `EnsembleBatched(; observe, every, stop)` folds `CorePotts.BatchObservable`s on the device and
  ends each trajectory by its own stop rule. The samples are in `sol.observables` (#350).

### Changed

- A trajectory that ends early leaves its batch, and the others run on in it (#350).
- The copy commits of `CheckerboardCPM` use relaxed atomics. On an AMD GPU, a single run takes 3 %
  to 28 % less time in the 14 gate models (#350).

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
- KernelAbstractions 0.10 is required. The GPU extensions require AMDGPU 2.13, CUDA 6.5 or
  Metal 1.12.1. The CUDA and Metal versions are not tested (#316).
- `DeviceTimeoutError` is removed: a wait for a device has no timeout (#316).
- The copy-time read layer and `CPMFunction.reads` are removed. `CheckerboardCPM` always
  reads the live state (#206).
- A zero division normal skips the division, and a `NaN` normal fails the run (#205).

### Added

- `CorePottsMakieExt`, a package extension with the plots `pottsplot`, `pottsboundaries` and
  `contactmap`. It loads with a Makie backend and replaces the package `MakiePotts` (#352).
- `EnsembleBatched`, which runs the trajectories of a `CheckerboardCPM` ensemble on a device as
  one batch (experimental). It is the default on AMD GPUs when the whole MCS can be batched.
  Every other device ensemble uses `EnsembleThreads()` (#330).
- `SidedPlane(normal, side)`, a division normal of `Lifecycle` with the side that the daughter
  takes: `RandomSide()` or `CanonicalSide()`. A bare normal keeps the canonical side. All
  three names are experimental (#182).
- `plot(sol; idxs)` through SciMLBase's plot recipe (#352).
- Lattice-exact cell descriptors: `minor_length`, `eccentricity`, `orientation` and
  `polar_moment` (experimental) (#193).

### Changed

- On a device, `CheckerboardCPM` runs one MCS in one launch when its blocks fit one workgroup
  of at most 640 work items (#327).
- A warm `step!` allocates zero bytes at 1, 2, 4 and 8 threads (#317).
- `init` and `solve` warn once per session when a model with an `interfaces` term runs under
  `CheckerboardCPM` on a GPU at the default `region`, because the energy change is not exact
  there (#369).

### Fixed

- A declared 64-bit site minimum (`SiteMin`) is no longer below its true value (#291).
- `init` refuses a state whose contact pair store does not match its cells (#209).

[0.3.0]: https://github.com/PraneethMerugu/PottsDynamics.jl/releases/tag/CorePotts-v0.3.0
