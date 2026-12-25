# Batched ensembles past one workgroup (2026-12-25)

Prototype and measurements on branch `feat/ensemble-batched-multiwg`, from `main` `f4d6823d3`. It extends D-408 (`EnsembleBatched`) to lattices of more than `FUSED_GROUP_MAX = 640` blocks. No ruling exists yet.

## Design

- A lattice that does not fuse launches once per phase. A batch of R replicas does the same with one launch of blocks × R work items (`batched_phase_kernel!`), and one launch re-centers all the cells after the last phase (`batched_recenter_kernel!`). The launch boundary is the barrier.
- The work items are packed: item i is a block of a replica by one unsigned division (`_replica_item`).
- Each replica draws its phase offset in the kernel from its own key (`_drawn_offset`), so it makes the attempts of its solo run.
- The state slices, keys and parameters are those of the fused batch (`_fused_stay_args`). The solo kernels and `CheckerboardCache` do not change.
- Models with the serial pass are still refused.

Two limits come from the measurements below:

- `BATCH_ITEMS_MAX = 2^17` blocks × replicas in one phase launch.
- `BATCH_AUTO_BLOCKS = 3200`: past it, `solve` without an ensemble algorithm keeps `EnsembleThreads()`. An explicit `EnsembleBatched()` still batches.

## Equality with solo runs

| Case | Backend | Equal bitwise |
|---|---|---|
| No volume term, parameters per replica, frozen mask, Graner–Glazier, re-centered moments; 60², 5 replicas, 1 and 4 passes per MCS | CPU (PoCL), 1 thread | all |
| No volume term, 256², 40 MCS | ROCm | 16 of 16 |
| No volume term, 384², 40 MCS | ROCm | 8 of 8 |
| Volume term, region 3, 768², 30 MCS | ROCm | 8 of 8 |
| Volume term, default region, 256², 40 MCS | ROCm | 0 of 32 |

The last case is not repeatable on a device (D-370): two solo runs of one problem also agreed in 0 of 32. Their statistics after 200 MCS (`control.jl`, mean ± standard error over 32 replicas, two sets each):

| Run | Accepted copies per MCS | Energy |
|---|---|---|
| Solo | 5738.0 ± 2.7, 5736.5 ± 2.6 | 554,767 ± 568, 555,209 ± 564 |
| Batch | 5737.1 ± 2.4, 5739.1 ± 3.4 | 555,810 ± 616, 555,645 ± 610 |

This is a check for a gross error, not an equivalence test of the kinetics.

## Timing

Radeon 8060S (gfx1151, 40 compute units), `bench.jl`, `-t 16` (`-t 32` for the CPU column), `GPU_MAX_HW_QUEUES=8`. All values are ms per run and MCS. These are single probe processes, not paired `ab` runs. Other jobs used about 6 to 9 cores (load 5 to 18).

| Lattice (blocks) | Solo | R = 1 | R = 8 | R = 16 | R = 32 | R = 64 | ROCm threads, R = 64 | CPU threads, R = 64 |
|---|---|---|---|---|---|---|---|---|
| GG 128² (256, fused) | 0.2199 | 0.2256 | 0.0289 | 0.0146 | 0.0082 | 0.0054 | 0.0274 | 0.0196 |
| same, `main` | 0.2199 | 0.2254 | 0.0288 | 0.0146 | 0.0082 | 0.0054 | | |
| GG 256² (1024) | 0.3574 | 0.3992 | 0.0597 | 0.0367 | 0.0275 | 0.0239 | 0.0746 | 0.0737 |
| GG 384² (2304) | 0.3667 | 0.3992 | 0.0714 | 0.0553 | 0.0525 | 0.0490 | 0.0862 | 0.1737 |
| Zajac 384² (2304) | 3.529 | 3.605 | 0.659 | 0.514 | 0.403 | 0.411 | 0.601 | 0.296 |

- CPU threads are `SequentialCPM` in Float64 under `EnsembleThreads()`.
- At 384² a batch holds 56 replicas, so R = 64 is an `EnsembleBatched()` solve in batches of 56 and 8. The other batch columns step one batch.
- Zajac is faster on the CPU than in any GPU batch.

Batch against ROCm `EnsembleThreads()` by size (`solve`, load 4 to 14, before the cap of `BATCH_ITEMS_MAX`; the 3D row at load 32):

| Lattice | Blocks | R | Batch | Threads | Threads / batch |
|---|---|---|---|---|---|
| 400² | 2500 | 32 | 0.0514 | 0.0892 | 1.74 |
| 448² | 3136 | 32 | 0.0663 | 0.0853 | 1.29 |
| 512² | 4096 | 32 | 0.0811 | 0.0992 | 1.22 |
| 576² | 5184 | 32 | 0.1155 | 0.1134 | 0.98 |
| 768² | 9216 | 8 | 0.2026 | 0.1402 | 0.69 |
| 1024² | 16384 | 8 | 0.4693 | 0.3172 | 0.68 |
| 128³ | 32768 | 8 | 2.263 | 1.461 | 0.65 |

At load 33, 512² with R = 16 was slower in the batch (0.133 against 0.119), so the ceiling is below 4096 blocks.

- **Too many replicas are slower.** GG 256² at load 24: 0.0373 at R = 128, 0.0412 at 256, 0.0473 at 512. GG 384²: 0.0836 at 64, 0.1008 at 512.
- **Load matters.** The GPU shares memory with the CPU. At load 34, GG 256² at R = 64 took 0.0431 instead of 0.0239. Compare rows of one table only.
- **Why streams win on large lattices is not known.** The batched kernel ran within 5 to 8 % of the solo kernel at equal concurrency. Several blocks per work item did not help. Splitting a batch over 4 queues gained 5 to 20 %, not the whole gap.

## Memory

An explicit batch of 500 trajectories of 128³ (8.2 MiB each) ran in batches of 4. The least free device memory was 0.4 GiB below the start, with no failure.

## Generated code

The generated-code hashes of all PottsModels models, gate cases and link models equal those of `main`. So does the ROCm ISA of the solo `block_kernel!`, `fused_mcs_kernel!` and `recenter_kernel!`, and of the batched `fused_mcs_kernel!` (Graner–Glazier 72² and 256², Zajac 384²).

## Not done

- A paired `ab` run, and a kinetics equivalence test of volume-coupled batches.
- Any device but gfx1151. Both limits can differ there. Metal is written but not run.
- Batches of models with the serial pass.
