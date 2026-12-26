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

`_batch_by_default` in `ensembles.jl` is `false` for `Lifecycle` and `ConvertPass`: these
models batch with an explicit `EnsembleBatched()`, and the default ensemble keeps
`EnsembleThreads()`.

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
