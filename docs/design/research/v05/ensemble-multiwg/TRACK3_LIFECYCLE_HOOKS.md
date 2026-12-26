# Batched lifecycle and conversion passes (`EnsembleBatched`)

This note tells how the lifecycle (`@divide`, `@remove`, `@transition`, `@create`) and
`@convert_sites` run for all the replicas of a batch in one launch per stage, and which
functions connect them to `lib/CorePotts/src/ensembles.jl`. The general hooks are in
[TRACK1_HOOKS.md](TRACK1_HOOKS.md). All names are private to CorePotts.

## Design

- One kernel source. Each kernel of `AllocationScan`, `SiteWalk`, `LifecyclePipeline` and
  `ConvertPipeline` takes a last argument `reps`: `nothing` in a solo run, a `_Replicas` in
  a batch.
- Workgroup (or work item) `g` of a batched launch runs group `i` of replica `r`
  (`_replica_of`). A workgroup holds one replica, so the barriers, the workgroup memory and
  the number of tiles are those of a solo run.
- The kernel moves replica 1's arguments to replica r's record (`_replica_args`), takes
  `keys[r]` and `ps[r]`, and runs the solo body. The random draws are thus the solo draws.
- Only the listed replicas have workgroups. There is no mask test in a kernel.

One MCS of the lifecycle has these launches, each for all the listed replicas:

| Stage | Replicas | Host |
|---|---|---|
| count (with `before`) | all that run | |
| probe (`_replica_probe!`) | all that run | one wait, one read of `8R` bytes |
| compaction, walk, fold, cells | those with an event | |
| re-root | those with no event and a dead cluster root | |
| second round (`RemoveTo`) | those with an event in the first round | a second probe |
| `CreateCells` | all that run | |

A solo run on a device also waits once per round, so a batch of R replicas has one wait where
R solo runs have R. `@convert_sites` does not wait and does not read on a device (D-233).
On the host, a loop over the replicas updates each trajectory's launch counts, event-log
bound and warnings. It launches nothing.

## Connection to the batch

These methods are complete. `ensembles.jl` needs no special case for them.

```julia
# init: buffers in the trajectory's record (reads _RUN_ARENA; x itself in a solo run)
_run_record(backend, x, args...)

# lifecycle_pipeline.jl
struct BatchedLifecycle; pipes::_PipelineBatch; end
_batch_lifecycle_kind(::Lifecycle) = :batched
_batch_lifecycle(::Lifecycle, integs, m, kernel) -> BatchedLifecycle | LifecyclePhase
_brun_entry!(B, e::BatchedLifecycle, part::NTuple{2, Int}) -> nothing
_reads_running(::BatchedLifecycle) = true

# convert_pipeline.jl
struct BatchedConvert; pass::ConvertPass; pipes::_PipelineBatch; end
_batch_phase_kind(::ConvertPass) = :batched
_batch_phase(ph::ConvertPass, integs, m, kernel) -> BatchedConvert | ConvertPass
_brun_phase!(B, b::BatchedConvert, part) -> nothing
_reads_running(::BatchedConvert) = true

# pieces.jl
_rs_flood(ctx, r, m) -> ctx                 # replica r's flood scratch (for `_rs_ctx`)
_batch_serial!(B, a) -> nothing             # the serial pass of the phase just launched
```

The default ensemble batches these models with at least 16 trajectories and at most 1024
blocks (`_batch_heavy`, `_auto_limits` in `ensembles.jl`), and keeps `EnsembleThreads()`
otherwise. An explicit `EnsembleBatched()` has no such limits.

`_batch_lifecycle` and `_batch_phase` return the unbatched form when a replica's converted
arguments are not replica 1's moved to its record, or when a launch would have more than
`typemax(Int32)` work items. The pipelines then run one trajectory after another.

The functions that do the work can also be called without an `_EnsembleBatch`:

```julia
_pipeline_batch(pipe, integs, m, kernel) -> _PipelineBatch | nothing
_set_active!(P::_PipelineBatch, on)         # step only the replicas r with on[r]
_brun_lifecycle!(P::_PipelineBatch)
_brun_convert!(P::_PipelineBatch, ph::ConvertPass)
```

## Rules for a change

- `_reads_running` must stay `true` for both types. Their kernels take the replicas from the
  host's list, so the host must know at once that a trajectory ended.
- `_rs_ctx` moves the flood scratch. A caller that also calls `_rs_flood` moves it twice, and
  only a replica with `r >= 2` shows the error.
- A new per-trajectory array of a pipeline must be in `_in_record`. The check at build time
  refuses the batch if it is not.
- Base's `map` over more than 31 entries is not device code. `_replica_slice` uses `ntuple`
  with an inlined body for the launch arguments (33 entries). `_rs(::NamedTuple)` in
  `ensembles.jl` still uses `map`, so a state with more than 31 cell columns is not tested.

## Whole-cell connectivity

The deferred copies of a phase run in one work item per replica after the phase's launch
(`batched_serial_kernel!`), each replica with its own flood scratch and list. A launch
position whose slot is 0 does nothing. Such a model has one launch per phase (`G = 0`).

## Timings on ROCm (gfx1151, 2026-12-26)

Milliseconds per trajectory and MCS, the median of 5 windows of 500 MCS (R = 16) or 200 MCS
(R = 64) after 400 MCS of warm-up, `ab.lock` held exclusively, load average 1.7 to 3.6. All
modes step the same trajectories. For the batch, the range of the windows is in parentheses.

| Model | R | Divisions timed | batch | replica | loop | threads | replica / batch | threads / batch |
|---|---|---|---|---|---|---|---|---|
| OpenVT monolayer, 100², τ = 200 | 16 | 4033 | 0.0268 (0.0165 to 0.0275) | 0.0541 | 0.3683 | 0.0471 | 2.0 | 1.8 |
| Akeeb invasion, 99 × 60 | 16 | 3637 | 0.0347 (0.0343 to 0.0405) | 0.0624 | 0.4756 | 0.0615 | 1.8 | 1.8 |
| `@convert_sites` test model, 128² | 16 | none | 0.0396 (0.0394 to 0.0403) | 0.1498 | 0.2750 | 0.0594 | 3.8 | 1.5 |
| OpenVT monolayer, 100², τ = 200 | 64 | 7925 | 0.0062 (0.0053 to 0.0081) | 0.0405 | 0.2584 | 0.0369 | 6.6 | 6.0 |
| Akeeb invasion, 99 × 60 | 64 | 14428 | 0.0129 (0.0111 to 0.0181) | 0.0470 | 0.4809 | 0.0650 | 3.6 | 5.0 |
| `@convert_sites` test model, 128² | 64 | none | 0.0295 (0.0295 to 0.0302) | 0.1459 | 0.2757 | 0.0468 | 4.9 | 1.6 |

- batch: `_bstep!`. replica: the same batch, with the lifecycle or the pass of each trajectory
  run alone. The ratio of the two is the gain of this work.
- loop: solo integrators, one after another. threads: solo integrators, one task each on 16
  Julia threads, as `EnsembleThreads()` steps them. The time of `init` is not included.
- The OpenVT colony grows while it is timed, so its windows get slower in all modes.
- The conversion model reports no count of conversions here, so the table does not say how
  many events its rounds had.
- Small lattices only. A larger lattice fills the device with one trajectory, so these ratios
  do not apply to it.

Reproduce with `bench_lifecycle.jl` (this directory):
`julia -t 16 --project=benchmark docs/design/research/v05/ensemble-multiwg/bench_lifecycle.jl <openvt|akeeb|convert> <16|64> rocm`.

## Equality with solo runs

Each check compares every state array after every MCS bitwise, and at the end the lifecycle
statistics and the event logs.

- The tests are in `lib/CorePotts/test/ensemble_lifecycle_tests.jl`, on the CPU and on ROCm.
- OpenVT monolayer (100², τ = 30, 150 MCS, 60 divisions) and Akeeb invasion (99 × 60, 400
  MCS, 438 divisions), 4 replicas each on the CPU with one Julia thread: equal. On a device
  these models are not repeatable (D-370), so they have no bitwise check there.
- Known defect of the solo pass, also at `d0e1473d7`: `@convert_sites` with clusters, seed 61,
  replica 3 of the test model gives a first moment that is off by one lattice period. The
  cause is not known. The batch gives the same values as the solo run.
