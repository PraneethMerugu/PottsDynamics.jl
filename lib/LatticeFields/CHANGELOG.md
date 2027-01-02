# Changelog

All notable changes to LatticeFields are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor release can
contain breaking changes, and this file lists them.

## [0.1.0] - Unreleased

This is the first version for Julia's General registry. The entries compare it with the
unregistered development versions `0.1.0-DEV`. The old names have no deprecation shims.

### Breaking

- KernelAbstractions 0.10 is required. The GPU extensions require AMDGPU 2.13, CUDA 6.5 or
  Metal 1.12.1. CUDA 6.6 was tested by hand on an NVIDIA T4 (219 passes, no failures) and, with
  earlier code, on an L4. It is not in CI. Metal is not tested (#316, #350, #380).

### Added

- The field compiler under LatticePDE: field programs lowered to KernelAbstractions kernels,
  fused into launches, and stepped by explicit, implicit and steady solvers.
- Linear solvers for the implicit steps: `LatticePCG`, `LatticeGMRES` and `LatticeMultigrid`.
- `Problems.group_batch` and `Problems.advance_batch!`, which step an explicit field group of
  several replicas in shared launches. The replicas can have different parameters and substep
  counts. The batched ensembles of CorePotts use them. The Metal methods are not tested
  on a device (#350).
- `LatticeFieldsMakieExt`, a package extension with the plot `fieldplot`. It loads with a Makie
  backend and replaces the field plots of the package `MakiePotts` (#352).
- `Exec.launch_limit`, the most work items of a launch along one axis on a backend
  (experimental) (#378).
- `Exec.host_launch_weighted!`, a work-stealing host launcher for few uneven heavy items,
  balancing work by weight across threads (#401).
- `Problems.advance!` and `Problems.advance_batch!` take a function `before(slot, t)`, called
  before each explicit substep; `Problems.takes_hook` tells whether a batch accepts it (#407).
- `Problems.eval_aux!` evaluates the aux fields of a `GroupRuntime` or a `GroupBatch` at the
  current values, when it was bound with `end_aux = true` (#407).

### Changed

- On a device, an explicit group with an irregular domain skips the sites outside it from the
  second substep of a window on. The fields are the same bit for bit. A call with a `before` hook
  still visits them, and so does the host.
- `RowOperator` has a trailing field `skew` for biased two-sided face operators (#394).
- On CUDA, the workgroup kernels of the PCG and multigrid solvers (`Schedule._workgroups!`) are
  compiled with every call inlined. A `BackwardEuler` field model at 200² takes `0.736` to
  `0.786` of the time on an NVIDIA T4 (#395).
- On CUDA, the per-site kernels (field steps, clamps, copies, and the site phases of a batch) are
  compiled with every call inlined, so their arguments no longer go through the stack of each work
  item. On an NVIDIA T4, this change alone cut the time of a batch of the Merks models by 77 to
  87 %. Implicit steps with PCG and with multigrid did not change. On this code, all 18 GPU test
  items pass on the T4 (#386, #387).

### Fixed

- The CUDA extension sets a limit for the size of a launch's kernel arguments (#284).
- An implicit solver on 2³¹ − 1 sites or more is an `ArgumentError`. Batched Cartesian fields use
  64-bit site indices where the lattice needs them, and every field kernel does from 2³¹ − 255
  values (sites × components) (#378).
- `Exec.compile_all!` compiles on the GPU that the caller selected, not on the default one (#379).

[0.1.0]: https://github.com/PraneethMerugu/PottsDynamics.jl/releases/tag/LatticeFields-v0.1.0
