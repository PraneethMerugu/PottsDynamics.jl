# Hooks of a batched phase (`EnsembleBatched`)

This note gives the interface that a package or a source file uses to run its own phase, or
the lifecycle, in the batched launches of `EnsembleBatched`. The code is in
`lib/CorePotts/src/ensembles.jl`. All names are private to CorePotts (`CorePotts._name`).
Without any method, a phase runs once per replica on its own arrays: correct, not batched.

## Model

- A batch holds R integrators with the same types. One device arena holds R records of `S`
  bytes. Replica r's array is replica 1's array moved by `(r - 1) * S` bytes.
- `B::_EnsembleBatch` is the batch. `B.integs` are the integrators, `B.running` the replicas
  that still run. A trajectory can end before the others: iterate over `B.running`, never
  over `1:R`.
- A launch has one column per running replica. The device reads the replica of column g from
  `slots[g]`.
- Every random draw uses the replica's own key, so a batched phase draws the same numbers as
  a solo run.

## Allocate in the record

```julia
_run_zeros(backend, T, dims::Dims) -> AbstractArray   # zeroed
_run_copy(backend, x::Array)       -> AbstractArray   # a copy of a host array
```

Use them for every per-trajectory device array that a phase context, a conversion pipeline
or a lifecycle cache allocates during `init`. In a batch they allocate in the trajectory's
record; in a solo run they give a plain array. Three rules:

1. Each trajectory makes the same calls in the same order with the same sizes.
2. `T` is plain data (`isbitstype`).
3. The call runs on the task that calls `init`, or on a task that this task spawned
   (`ScopedValue`). The allocation order must stay fixed, so do not allocate in tasks that
   run in parallel.

`init` runs once more, with plain arrays, to measure the record.

## A phase (Track 2: `FieldPhase`; Track 3: `ConvertPass`)

```julia
_batch_trait(ph) -> _BatchTrait
_batch_phase(ph, ros::_Roster) -> phase
_brun_phase!(B::_EnsembleBatch, ph, part::NTuple{2, Int}) -> nothing
```

- `_batch_trait` reads the type only, before a batch exists. It returns
  `_BatchTrait(ph, kind; cost = 2, polls = kind !== :batched)`:
  - `kind` is `:batched`, `:replica` (once per replica) or `:refuse` (no batch). The default
    ensemble batches a model only when every phase is `:batched`.
  - `cost` is 2 for a heavy phase: the default ensemble then batches the model only within
    narrower limits (`_auto_replicas`). Give `cost = 1` only when timings support the limits of
    a pure sweep.
  - `polls` is for the stop rule (below).
- A phase type without a method is `:replica` and heavy.
- `_batch_phase` runs once, when the batch is built. `ros` is the `_Roster` of the batch: the
  fields `integs`, `backend`, `m` (the slice), `kernel`, `running` (the active replicas, on the
  host), `slots` (the same on the device) and `dev` (the keys and parameters). Return an object
  of your own that holds what the launches need, with its own `_batch_trait`. When these replicas
  cannot batch, return `_ReplicaPhase(ph)`: the batch then runs `ph` once per replica.
- `_brun_phase!` runs the phase for every running replica and counts its launches. `part =
  (j, n)` is pass j of the n passes of a `Repeat`.

`_brun_replicas!(B, ph, part)` is the fallback: `run_phase` once per running replica. It
needs the original phase, so keep that phase in your object if you can fall back at run time.

## The lifecycle (Track 3)

```julia
_batch_trait(lc) -> _BatchTrait
_batch_lifecycle(lc, ros::_Roster) -> entry
_brun_entry!(B::_EnsembleBatch, entry, part::NTuple{2, Int}) -> nothing
```

- `_batch_lifecycle` runs once, when the batch is built. Return `LifecyclePhase()` to run each
  replica's own pipeline, or an entry of your own type with its own `_batch_trait`.
- The lifecycle cache of replica r is `B.integs[r].lcache`.
- A model with a lifecycle never puts several MCS in one launch.
- The launch count of a batch can be lower than a solo run's: up to 1024 blocks its sweep is one
  launch per MCS. `_batch_build(…; group = 0)` gives one launch per phase.

## The serial pass (whole-cell connectivity)

```julia
_batch_serial!(B, a) -> nothing        # pieces.jl: one launch after each phase launch
_rs_flood(ctx, r, m) -> ctx            # pieces.jl: the flood scratch of replica r
```

`_rs_ctx` calls `_rs_flood`, so `_batch_ctx(B)` already gives replica r's scratch. Do not call
it again. Such a model launches once per phase.

## The stop rule and `B.running`

The device ends a replica (its slot becomes 0) before the host drops it from `B.running`. A
launch through `_batch_launch!` reads the slots and skips that replica. Code that takes its
replicas from `B.running` does not see it. Set `polls = true` in the trait of such an entry or
phase type:

```julia
_batch_trait(b::MyBatched) = _BatchTrait(b, :batched; polls = true)
```

The host then reads the result of the stop rule at each sample, one wait. The fallback (once
per replica) does this without a method.

## Launch

```julia
_batch_launch!(B, body, n, args) -> nothing     # body(i, args...) for i in 1:n, each replica
_count_launches!(B, n) -> nothing               # n launches for each running replica
_device_fill!(B, dst, v) -> nothing             # one launch
```

`_batch_launch!` does not synchronize. `body` is a solo launch body: it needs no change. Each
argument reaches it as replica r's:

| Argument | The body receives |
|---|---|
| a device array of replica 1's record, also in a `NamedTuple`, a `Tuple` or a `CPMState` | replica r's array |
| `_batch_st(B)` | the state |
| `_batch_p(B)` | the parameters (`_PerReplica`) |
| `_batch_ctx(B)` | the run context (`_ReplicaCtx`) |
| `_batch_key(B)` | the `RNGKey` |
| `_batch_mcs(B)` | the completed MCS (the same for all) |
| any other value | the value itself, shared |

Three limits:

- A device array that is not in the record must hold the same values for every replica. The
  code cannot see the difference at the launch, so prove it at build time with
  `_batch_sliced` (below).
- Host values that differ between replicas, such as the length of a list read from the
  device, cannot be an argument. Launch the largest length and test the bound in the body, or
  read the length from a device array in the record.
- For a struct of your own that holds record arrays, add
  `@inline _rs(x::MyStruct, r, m::_ArenaSlice) = MyStruct(_rs(x.a, r, m), x.b)`.

Shared launch code can take the batch in place of the backend:
`_run_launch!(launcher, body, n, args)`, `_launcher_backend(launcher)` and
`_device_fill!(launcher, dst, v)` accept both. `_cell_reduce!` in `spatial.jl` is the example.

## Check at build time

```julia
_batch_sliced(get, integs, m, kernel) -> Bool    # the fields of the roster
```

True when the converted value `get(integ)` of every replica is replica 1's, moved, bit for
bit. Call it in `_batch_phase` or `_batch_lifecycle` with a function that returns the launch
arguments of your phase, and return the fallback when it is false. An integrator with a host
array in these arguments also gives false.

## Example

```julia
struct BatchedMyPhase{P, A}
    ph::P
    args::A                      # launch arguments of replica 1
end
_batch_trait(x::Union{MyPhase, BatchedMyPhase}) = _BatchTrait(x, :batched)
function _batch_phase(ph::MyPhase, ros)
    get = ig -> _my_args(ph, ig.state, ig.ctx)
    _batch_sliced(get, ros.integs, ros.m, ros.kernel) || return _ReplicaPhase(ph)
    return BatchedMyPhase(ph, get(first(ros.integs)))
end
function _brun_phase!(B::_EnsembleBatch, b::BatchedMyPhase, part)
    _batch_launch!(B, _my_body!, b.ph.n, (b.args, _batch_p(B), _batch_key(B), _batch_mcs(B)))
    _count_launches!(B, 1)
    return nothing
end
```

## What a track must show

- Each replica of a batch equals its solo run, bitwise where the launch order does not change
  the result. `host_batch` in `lib/CorePotts/test/ensemble_batched_tests.jl` builds a batch on
  the host for this.
- One case ends a replica early (`stop`, or a failed run). The others must not change.
- A warm batched MCS allocates zero bytes. No `Float64` in device code. No `throw` in a body.
- An error of one replica reaches that replica's integrator (`retcode` or a status word), not
  the batch.
