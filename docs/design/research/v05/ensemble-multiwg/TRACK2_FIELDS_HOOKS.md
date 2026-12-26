# Field phases of a batched ensemble (`EnsembleBatched`)

Branch `feat/ensemble-batched-fields`, on top of Track 1's `6063558a0`. No ruling exists yet. All names are private or experimental.

## State of the integration

The field phases already run in `EnsembleBatched`, through the hooks of `TRACK1_HOOKS.md`. `ensembles.jl` and `checkerboard.jl` did not change. To integrate, merge this branch: `CorePotts.jl` gets one line, `include("ensemble_fields.jl")` after `ensembles.jl`.

| File | Content |
|---|---|
| `lib/LatticeFields/src/problems/batch.jl` | the batch of R field runtimes |
| `lib/LatticeFields/src/exec.jl` and the ROCm and Metal extensions | `replica_array`, `supports_replicas`, `host_replicas!` |
| `lib/CorePotts/src/fields.jl` | `BatchedFieldCache`, `batched_field_cache`, `batched_field_step!` |
| `lib/CorePotts/src/ensemble_fields.jl` | the hook methods for `FieldPhase` |

## Design

- **A batch is built from the R solo runtimes** that `init` makes. The launches, the derived parameters, the masked values and the substep counts come from them. Nothing is derived a second time.
- **The arena is not a `(grid..., R)` array.** It holds R records of `S` bytes, so a field is contiguous in one replica and strided over the replicas. Each array of a launch has its own byte stride: `S` in an arena, the size of one replica's array in a dense `(grid..., R)` array, and 0 for a shared array. The build compares the pointer of every replica's array with this rule, and refuses the batch when one differs.
- **The body is the solo body.** Work item (i, q) runs site i of replica `order[q]`.
- **Substep counts can differ.** `order` lists the active replicas by decreasing count. Substep j is launched over the replicas with more than j substeps only.
- **Early stop.** An inactive replica is not in `order`, so it costs no work item. A replica that the stop rule ended on the device (`ended[r] >= 0`) does nothing from that MCS, before the host knows it.
- **Parameters.** Equal values stay in the kernel arguments. Different values go once into a device vector. A coefficient that depends on the time or on `step_index(t)`, with different parameters, is derived on the host and copied when it changed.
- **Tables** with equal values are shared. Different values are packed into one array.
- **On the host** the solo runtimes step on the threads, spread by replica.

## Signatures

```julia
# LatticeFields.Problems
group_batch(rts; record = 0, scratch = Int[], device = nothing) -> GroupBatch
advance_batch!(b::GroupBatch, (t0, k), ended = nothing)         -> Int     # device launches
set_active!(b::GroupBatch, active::AbstractVector{Bool})        -> b
bind_batch(group, alg, stores, ps; n, dt, c, backend, options, V) -> GroupBatch
batch_stores(backend, program, R; E = nothing, tables = nothing)  -> (arrays, stores)
struct BatchRefusal <: Exception; msg::String; end

# CorePotts
batched_field_cache(ph::FieldPhase, sts, ps, ctxs, backend; record = 0, device = nothing)
    -> BatchedFieldCache                      # fields `phase` and `batch`
batched_field_step!(c::BatchedFieldCache, mcs, part = (1, 1), ended = nothing) -> Int
```

The methods of the hooks:

```julia
_batch_phase_kind(::FieldPhase)         # :batched for ExplicitEuler and ExplicitMap
_batch_phase(::FieldPhase, integs, m, kernel) -> BatchedFieldCache or _ReplicaFieldPhase
_brun_phase!(B, ::BatchedFieldCache, part)
```

`_brun_phase!` reads `B.running` and `B.observer.ended`. If Track 1 renames either, change `ensemble_fields.jl`.

## Rules for the caller

- The parameters and the state arrays do not change while a batch exists. After a change, make the cache again.
- `ended` has the length R and holds -1 for a replica that runs.
- In a batch, `phase_context` does not start the compile task of the solo kernels. If a replica later steps alone, its kernels compile at its first step.

## What does not batch

Each of these runs once per replica, with a `@debug` message that names the reason:

- an implicit algorithm (`BackwardEuler`, `CrankNicolson`, `BDF2`, `QuasiSteady`): its solver folds over the lattice, and a batch needs one fold per replica;
- a stability bound that reads the time, since the substep count then changes per window;
- parameters with derivative parts (`ParameterTangent`);
- a launch whose arguments do not fit the backend's budget (4096 bytes).

The Metal and CUDA methods are written but not run on a device. CUDA was refused at first only because the method was missing. Both backends batch with an explicit `EnsembleBatched()` only.

## Timing

`fields.jl`, 2026-12-26, Radeon 8060S (gfx1151), `-t 16`, `GPU_MAX_HW_QUEUES=8`, in an exclusive window of `ab.lock`, load 1.1 at the start of the first table. All values are ms per run and MCS, the minimum of 3 windows. The parameters `Dc`, secretion and decay differ per replica ("varied") or are the same ("one set").

- **Batch**: every phase in batched launches.
- **Loop**: the same batch with its field phase once per replica.
- **Field**, **field loop**: the field phase alone.

| Model | R | Parameters | Batch | Loop | Loop / batch | Field | Field loop | Field loop / field |
|---|---|---|---|---|---|---|---|---|
| Merks2006 100² | 16 | one set | 0.0463 | 0.0810 | 1.75 | 0.0081 | 0.0402 | 4.9 |
| Merks2006 100² | 16 | varied | 0.0469 | 0.0809 | 1.73 | 0.0085 | 0.0420 | 5.0 |
| Merks2006 100² | 64 | one set | 0.0183 | 0.0528 | 2.88 | 0.0063 | 0.0423 | 6.7 |
| Merks2006 100² | 64 | varied | 0.0192 | 0.0562 | 2.93 | 0.0063 | 0.0428 | 6.8 |
| Merks2008 202² | 16 | one set | 0.0541 | 0.0829 | 1.53 | 0.0261 | 0.0526 | 2.0 |
| Merks2008 202² | 16 | varied | 0.0612 | 0.0872 | 1.42 | 0.0281 | 0.0545 | 1.9 |
| Merks2008 202² | 64 | one set | 0.0525 | 0.0776 | 1.48 | 0.0306 | 0.0540 | 1.8 |
| Merks2008 202² | 64 | varied | 0.0588 | 0.0845 | 1.44 | 0.0326 | 0.0539 | 1.7 |

One solo run takes 0.500 (Merks2006) and 0.479 (Merks2008). At 202² the field does not gain from more than 16 replicas.

`solve` against `EnsembleThreads()` on ROCm, varied parameters, from two run lengths, 3 alternating repeats (load 1.3 to 4.7, from the run itself):

| Model | R | Batch | Threads | Threads / batch |
|---|---|---|---|---|
| Merks 100², no frame | 16 | 0.0443 | 0.0995 | 2.25 |
| Merks 100², no frame | 64 | 0.0147 | 0.0827 | 5.62 |
| Merks2006 100² | 16 | 0.0321 | 0.0995 | 3.10 |
| Merks2006 100² | 64 | 0.0176 | 0.0804 | 4.56 |
| Merks2008 202² | 16 | 0.0616 | 0.1100 | 1.79 |
| Merks2008 202² | 64 | 0.0561 | 0.0767 | 1.37 |

The batch was faster in every case, so the default ensemble batches explicit fields too, with at least 16 trajectories and at most 1024 blocks. Merks2006 at R = 16 is uncertain: its three batch values were 0.032, 0.047 and 0.048, so the ratio is nearer 2.1. No field model larger than 202² was timed.

A warm batched MCS allocated 0 bytes in every case.

## Equality with solo runs

- A chemotaxis model with a secreted field and no volume term is equal bit for bit (cells and field) on the CPU and ROCm: one parameter set, parameters and substep counts per replica, a masked frame, two passes per MCS, and trajectories that end early.
- The Merks models are compared on evolved states: after 40 MCS, one field step of the batch equals the solo phase bit for bit in 32 of 32 replicas (Merks2006, Merks2008).
- Whole Merks runs do not equal their solo runs:

| Model, 40 MCS, R = 32 | Batch and solo equal | Solo and solo equal | Copies per MCS, batch - solo | Solo - solo |
|---|---|---|---|---|
| Merks2006 100² | 0 | 14 | -0.08 ± 0.47 | 0.04 ± 0.32 |
| Merks2008 202² | 0 | 30 | -0.84 ± 0.47 | 0.12 ± 0.09 |

In lockstep, the field never differed before the cells (0 of 32 replicas), and the runs also differ when the field phase runs once per replica. The difference therefore starts in the batched sweep.

**Open question for Track 1.** Merks2008 is nearly repeatable solo, but no batch run equals its solo run. Launch timing in a volume-coupled sweep (D-370) can explain this, but it is not proven. The copies agree within 1.8 standard errors, which is not an equivalence test. That test is still to do.

## Tests

Final tree (Track 1's `a4b0afca3` merged), 0 failures:

| Items | CPU | ROCm |
|---|---|---|
| CorePotts, batched items (fields, sweep, lifecycle, conversion) | 2690 | 1749 |
| LatticeFields, batched groups | 136 | 106 |
| Device IR scan, 464 kernels: no `double`, no runtime call | | 935 |
| QA: CorePotts whole group; LatticeFields imports and docs | 36; 9 | |

Whole suites, before the last merge and a last change of line breaks in `batch.jl`:

- LatticeFields: `exec`, `problems`, `schedule` and `compile` 1338 on the CPU, `gpu` 219. `solvers` and `ir` were not run.
- LatticePDE: `core` 152,165, `gpu` 180.
- CorePotts: `gpu` 7232, and 3517 in the scan of 1755 kernels. `core` 106,920 passed and 27 failed. The failures were launch counts in three lifecycle and conversion items, which expected `group = 0`. Those items pass on the final tree. `core` as a whole was not run again.
