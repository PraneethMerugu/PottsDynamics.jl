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

CUDA has no `replica_array` method, so it is refused. The Metal method is written but not run.
