# Batched ensembles past one workgroup (2026-12-25, 2026-12-26)

Work on branch `feat/ensemble-batched-multiwg`, from `main` `02c933e86`. It extends D-408 (`EnsembleBatched`, #350). The ruling is D-416. The hooks for other phases are in [TRACK1_HOOKS.md](TRACK1_HOOKS.md), [TRACK2_FIELDS_HOOKS.md](TRACK2_FIELDS_HOOKS.md) and [TRACK3_LIFECYCLE_HOOKS.md](TRACK3_LIFECYCLE_HOOKS.md).

## Design

- **Up to 1024 blocks (256² at the default settings): one workgroup per trajectory** (`batched_mcs_kernel!`), on one queue. Work item i runs the blocks i, i + G, i + 2G, … of a phase, with a workgroup barrier after each phase. One launch runs a whole MCS.
- **Several MCS per launch.** When the MCS order holds only the sweep, a launch runs up to `BATCH_FUSE_MAX = 64` MCS. It stops at the next save, sample or end of any of its trajectories. Each MCS draws what a solo run draws for it, and re-centers the moments at its end, as a solo run does.
- **Larger lattices, and the serial pass: one launch per phase** (`batched_phase_kernel!`) over (blocks, R).
- **Larger lattices run as up to 4 batches at once.** Each has its own arena, queue and Julia task. An AMDGPU buffer belongs to one queue at a time, so an arena cannot be shared. An error in one batch stops the others at their next launch and is thrown as `EnsembleThreads()` throws it.
- **Rounds.** `_batch_plan` splits the trajectories into rounds of equal size, up to one trajectory. A round holds at most 512 trajectories, half of the free device memory, and 2^18 blocks (one workgroup each) or 2^17 blocks (one launch per phase).
- **Active list.** Launch position g runs trajectory `slots[g]`. A trajectory that ends leaves the list, and the others run on.
- **Parameters** that differ are a device vector, read per trajectory.
- **Observables** (`CorePotts.BatchObservable`) fold on the device, and a stop rule ends a trajectory at its own MCS. The host reads the result every 8 samples, before a save and at the end. A model with a lifecycle or a conversion pass reads it at each sample: their kernels do not skip a trajectory that ended on the device.
- **The solo kernels are separate** and hold no batch code. One kernel for both was written and rejected (below).

## Equality with solo runs

| Case | Backend | Result |
|---|---|---|
| No volume term, parameters per trajectory, frozen mask; every launch form; 1 and 4 threads | CPU (PoCL) | bitwise equal |
| Volume term, moments re-centered; every form that runs the blocks in order; 1 thread | CPU (PoCL) | bitwise equal |
| No volume term, 216² and 256², per phase and strided, 1, 7 and 40 MCS per launch | ROCm | bitwise equal |
| Volume term, moments, region 3, 672², the same forms | ROCm | bitwise equal |
| Site, cell, model, copy, history, `CellReduce`, `ContactPhase`, `HistoryFill` phases; observables; stop rule | CPU, ROCm | bitwise equal |
| Volume term, default region, 256² | ROCm | not repeatable, also between two solo runs (D-370) |

For the last case, 96 trajectories of each form with their own seeds (`kin.jl`; mean ± standard error; `:monotonic` commits):

| Form | Accepted per MCS, MCS 20 to 200 | Energy at MCS 200 |
|---|---|---|
| solo | 5652.04 ± 1.66 | 555833.84 ± 313.78 |
| 0:1 | 5651.48 ± 1.62 | 556584.47 ± 309.84 |
| 1024:1 | 5652.53 ± 1.8 | 556210.12 ± 377.29 |
| 1024:16 | 5652.9 ± 1.69 | 556181.6 ± 326.59 |

(`0:1` is per phase, `1024:16` is a workgroup of 1024 and 16 MCS per launch.) The means agree within two standard errors of their difference. This excludes a difference in acceptance larger than about 0.1 %. It is not a full equivalence test of the kinetics.

## Timing

Radeon 8060S (gfx1151, 40 compute units), 16 Julia threads, `GPU_MAX_HW_QUEUES=8`, ms per trajectory and MCS, 2026-12-26. `ab.lock` was held, and no other scoped Julia job ran. `matrix.jl` takes the minimum of 4 windows of 0.2 or 0.25 s that alternate between the two forms in one process.

- **Batch** is the first round that `EnsembleBatched` plans for R trajectories. "4+4+4+4" is four batches at once.
- **ROCm threads** is R solo runs on 16 tasks, as `EnsembleThreads()` runs them.
- **CPU threads** is 64 runs of `SequentialCPM` in Float64 on 32 threads (`cpu.jl`, short runs of 2026-12-25).

### Light models

| Case (blocks) | R | Round | Batch | ROCm threads | Threads / batch | CPU threads |
|---|---|---|---|---|---|---|
| GG 72² (81) | 2 | 2 | 0.0922 | 0.0962 | 1.04 |  |
| GG 72² (81) | 4 | 4 | 0.0467 | 0.0484 | 1.04 |  |
| GG 128² (256) | 2 | 2 | 0.0978 | 0.0989 | 1.01 |  |
| GG 128² (256) | 4 | 4 | 0.0496 | 0.0505 | 1.02 |  |
| GG 128² (256) | 16 | 16 | 0.0124 | 0.0247 | 1.99 |  |
| GG 128² (256) | 64 | 64 | 0.0046 | 0.0188 | 4.08 | 0.0149 |
| GG 256² (1024) | 2 | 2 | 0.1346 | 0.1810 | 1.34 |  |
| GG 256² (1024) | 4 | 4 | 0.0683 | 0.0977 | 1.43 |  |
| GG 256² (1024) | 16 | 16 | 0.0193 | 0.0833 | 4.33 |  |
| GG 256² (1024) | 64 | 64 | 0.0176 | 0.0801 | 4.56 | 0.0609 |
| GG 384² (2304) | 4 | 1+1+1+1 | 0.1164 | 0.1078 | 0.93 |  |
| GG 384² (2304) | 8 | 2+2+2+2 | 0.0743 | 0.0839 | 1.13 |  |
| GG 384² (2304) | 16 | 4+4+4+4 | 0.0484 | 0.0718 | 1.48 |  |
| GG 384² (2304) | 64 | 8+8+8+8 | 0.0346 | 0.0755 | 2.18 | 0.1492 |
| GG 512² (4096) | 4 | 1+1+1+1 | 0.1367 | 0.1260 | 0.92 |  |
| GG 512² (4096) | 8 | 2+2+2+2 | 0.0909 | 0.0963 | 1.06 |  |
| GG 512² (4096) | 16 | 4+4+4+4 | 0.0599 | 0.0889 | 1.48 |  |
| GG 512² (4096) | 64 | 8+8+8+8 | 0.0621 | 0.0908 | 1.46 | 0.2806 |
| GG 768² (9216) | 4 | 1+1+1+1 | 0.1896 | 0.1764 | 0.93 |  |
| GG 768² (9216) | 16 | 2+2+2+2 | 0.1406 | 0.1714 | 1.22 |  |
| GG 768² (9216) | 64 | 3+3+3+4 | 0.1486 | 0.1607 | 1.08 | 1.106 |
| GG 1024² (16384) | 4 | 1+1+1+1 | 0.2356 | 0.2466 | 1.05 |  |
| GG 1024² (16384) | 8 | 2+2+2+2 | 0.2496 | 0.2487 | 1.00 |  |
| GG 1024² (16384) | 16 | 2+2+2+2 | 0.2564 | 0.3579 | 1.40 |  |
| GG 1024² (16384) | 64 | 2+2+2+2 | 0.2640 | 0.3515 | 1.33 | 3.416 |
| GG 128³ (32768) | 4 | 1+1+1+1 | 0.7420 | 0.7331 | 0.99 |  |
| GG 128³ (32768) | 16 | 1+1+1+1 | 0.7478 | 1.3377 | 1.79 |  |
| GG 128³ (32768) | 64 | 1+1+1+1 | 0.7744 | 1.3453 | 1.74 | 13.241 |
| Zajac 384² (2304) | 4 | 1+1+1+1 | 0.9886 | 0.9877 | 1.00 |  |
| Zajac 384² (2304) | 16 | 4+4+4+4 | 0.3228 | 0.4423 | 1.37 |  |
| Zajac 384² (2304) | 64 | 8+8+8+8 | 0.3118 | 0.4481 | 1.44 | 0.2638 |

### Models with fields or lifecycles

| Case (blocks) | R | Round | Batch | ROCm threads | Threads / batch |
|---|---|---|---|---|---|
| OpenVT 100² (lifecycle) (144) | 4 | 4 | 0.0526 | 0.0648 | 1.23 |
| OpenVT 100² (lifecycle) (144) | 16 | 16 | 0.0170 | 0.0226 | 1.33 |
| OpenVT 100² (lifecycle) (144) | 64 | 64 | 0.0049 | 0.0193 | 3.97 |
| OpenVT 256² (1024) | 4 | 4 | 0.0959 | 0.0913 | 0.95 |
| OpenVT 256² (1024) | 16 | 16 | 0.0189 | 0.0736 | 3.90 |
| OpenVT 256² (1024) | 64 | 64 | 0.0099 | 0.0739 | 7.47 |
| OpenVT 512² (4096) | 4 | 1+1+1+1 | 0.1036 | 0.1032 | 1.00 |
| OpenVT 512² (4096) | 16 | 4+4+4+4 | 0.0507 | 0.0759 | 1.50 |
| Akeeb 99 × 60 (lifecycle) (84) | 4 | 4 | 0.1341 | 0.1221 | 0.91 |
| Akeeb 99 × 60 (lifecycle) (84) | 16 | 16 | 0.0348 | 0.0598 | 1.72 |
| Akeeb 99 × 60 (lifecycle) (84) | 64 | 64 | 0.0127 | 0.0607 | 4.79 |
| Merks2006 100² (field) (144) | 4 | 4 | 0.1455 | 0.1284 | 0.88 |
| Merks2006 100² (field) (144) | 16 | 16 | 0.0408 | 0.0955 | 2.34 |
| Merks2006 100² (field) (144) | 64 | 64 | 0.0172 | 0.1274 | 7.39 |
| Merks2006 256² (1024) | 4 | 4 | 0.2290 | 0.1933 | 0.84 |
| Merks2006 256² (1024) | 16 | 16 | 0.0874 | 0.1353 | 1.55 |
| Merks2006 256² (1024) | 64 | 64 | 0.1099 | 0.1397 | 1.27 |
| Merks2006 512² (4096) | 4 | 1+1+1+1 | 0.3608 | 0.3049 | 0.85 |
| Merks2006 512² (4096) | 16 | 4+4+4+4 | 0.4047 | 0.3085 | 0.76 |
| Merks2008 202² (field) (625) | 4 | 4 | 0.1424 | 0.1247 | 0.88 |
| Merks2008 202² (field) (625) | 16 | 16 | 0.0538 | 0.1046 | 1.94 |
| Merks2008 202² (field) (625) | 64 | 64 | 0.0516 | 0.0961 | 1.86 |
| Merks2008 256² (1024) | 4 | 4 | 0.1605 | 0.1708 | 1.06 |
| Merks2008 256² (1024) | 16 | 16 | 0.0708 | 0.1323 | 1.87 |
| Merks2008 256² (1024) | 64 | 64 | 0.0907 | 0.1341 | 1.48 |
| Merks2008 512² (4096) | 4 | 1+1+1+1 | 0.2931 | 0.2418 | 0.83 |
| Merks2008 512² (4096) | 16 | 4+4+4+4 | 0.3289 | 0.2216 | 0.67 |

### What the defaults use

- **At most 1024 blocks, light model:** the batch is faster than or equal to threads from 2 trajectories. So the default batches from 2.
- **More than 1024 blocks, light model:** with 4 trajectories the ratio is 0.92 to 1.05, with 8 it is 1.00 to 1.13, and with 16 or 64 it is 1.08 to 2.18. So the default needs 16.
- **Fields and lifecycles, at most 1024 blocks:** with 4 trajectories the ratio is 0.84 to 1.23, and from 16 it is 1.27 to 7.47. So the default needs 16.
- **Fields at 4096 blocks lose** (0.67 to 0.85). OpenVT gains there (1.50). One limit of 1024 blocks holds for all heavy models. An explicit `EnsembleBatched()` has no such limit.
- **`CellReduce` and `ContactPhase` alone are not timed.** They count as heavy until timings support more.

These limits come from one integrated GPU. A discrete GPU can differ.

### Why rounds and several queues

An earlier form ran all trajectories of a large lattice in one batch on one queue. At R = 64 it was slower than threads from 768² (0.24 against 0.17 ms). Two causes showed in the timings at `afece766f`:

- **Too many blocks at once slow every form, also solo runs.** 16 trajectories of 1024² in threads take 0.37 ms each, but 0.23 to 0.27 ms in rounds of 4 to 8. For 128³ it is 1.40 against 0.73 ms. The mechanism is not known. Memory traffic is a hypothesis that was not tested.
- **One queue waits for all trajectories at each phase.** On 4 queues, 16 trajectories of 512² take 0.062 ms, against 0.095 ms in threads.

A workgroup that strides over more than 1024 blocks was also timed. At R = 16 it was faster on GG 384² (0.040 against 0.048 ms) and slower on GG 512² (0.071 against 0.062), GG 768² (0.176 against 0.145) and Zajac 384² (0.44 against 0.32). It is removed from the launch rule.

### One kernel for solo runs and batches: rejected

A single MCS kernel for both was built and compared by ROCm ISA on the 14 gate cases. It is worse for solo runs, so the kernels stay apart, and the solo kernel has no batch arguments. No timing was made of the rejected form.

| Case | Spilled SGPRs, separate → one | Spilled VGPRs, separate → one |
|---|---|---|
| Zajac 150² | 89 → 120 | 89 → 97 |
| WortelAct 100² | 2 → 16 | 0 → 0 |
| Merks2006 100² | 0 → 11 | 0 → 0 |
| compartments 100² | 46 → 58 | 0 → 0 |
| Merks 100² | 0 → 4 | 0 → 0 |
| Akeeb 99 × 60 | 0 → 3 | 0 → 0 |

The instruction counts rose by 1 to 7 %.

### A parameter sweep

64 points of Graner–Glazier (8 temperatures × 8 volume strengths λ) through `solve(EnsembleProblem)`, minimum of 3 (`sweep.jl`):

| Lattice | GPU batch | ROCm threads | CPU, 32 threads |
|---|---|---|---|
| 128², ms per run and MCS | **0.0056** | 0.0210 | 0.0162 |
| 256², ms per run and MCS | **0.0224** | 0.0745 | 0.0652 |
| 128², whole solve of 2000 MCS | **0.74 s** | 2.64 s | |
| 256², whole solve of 800 MCS | **1.17 s** | 3.78 s | |

### Setup

Building a batch of 64 took 4.5 ms (128²) and 6.2 ms (256²), and ending it 2.6 and 3.5 ms (`setup.jl`, load 13). The first 100 MCS took 29 and 129 ms. So a device-side setup was not built. Zajac 384² takes 3.3 ms per trajectory, as in a solo `init`.

## Field models: batch against solo runs

At the default region, 40 MCS of Merks2008 (202²) differ between a batch and its solo runs in most replicas. This is the order of the work items (D-370), not a defect:

| Check | Equal bitwise |
|---|---|
| CPU, 1 thread, Merks2006 and Merks2008, other field parameters per replica, per phase and in one workgroup, 40 MCS: cells, cell columns, fields | 4 of 4 in each case |
| ROCm, `region = 3`, both models, other field parameters per replica, 60 MCS: cells, fields | 16 of 16 in each case |
| ROCm, `region = 3` and `4`, Merks2008, both launch forms, 40 MCS | 16 of 16 |
| ROCm, default region, batches of one trajectory against solo | 8 of 8 |
| ROCm, default region, 32 replicas: solo against solo | 28 of 32 |
| the same: batch against batch | 4 of 32 |
| the same: batch against solo | 4 of 32 |

A batch does not repeat itself either. A single workgroup alone on the device runs with nearly the same timing each time. Workgroups that run side by side do not. At `region = 3` the copies of a phase are too far apart to read each other's writes, and the difference is gone.

`equiv.jl` tests the default region for a bias: 1000 MCS, three independent arms of 640 (Merks2006) and 1664 (Merks2008) trajectories, two one-sided tests. The margins were set before the first run.

| Model | Quantity | Margin | Batch - solo | 90 % interval | Solo - solo |
|---|---|---|---|---|---|
| Merks2006 100² | accepted | 1 % | +0.06 ± 0.15 % | -0.18 to +0.31 % | +0.01 ± 0.15 % |
| Merks2006 100² | area | 1 % | -0.00 ± 0.01 % | -0.02 to +0.01 % | -0.00 ± 0.01 % |
| Merks2006 100² | field | 1 % | -0.22 ± 0.23 % | -0.59 to +0.15 % | +0.02 ± 0.22 % |
| Merks2006 100² | energy | 1 % | +0.07 ± 0.09 % | -0.07 to +0.22 % | -0.04 ± 0.09 % |
| Merks2006 100² | lacunarity | 2 % | -0.12 ± 0.21 % | -0.47 to +0.23 % | +0.16 ± 0.21 % |
| Merks2008 202² | accepted | 1 % | +0.05 ± 0.05 % | -0.02 to +0.13 % | +0.03 ± 0.05 % |
| Merks2008 202² | area | 1 % | +0.05 ± 0.03 % | -0.00 to +0.10 % | +0.03 ± 0.03 % |
| Merks2008 202² | field | 1 % | -0.28 ± 0.37 % | -0.89 to +0.33 % | -0.10 ± 0.37 % |
| Merks2008 202² | energy | 1 % | -0.11 ± 0.07 % | -0.22 to +0.00 % | -0.09 ± 0.07 % |
| Merks2008 202² | lacunarity | 2 % | -0.03 ± 0.07 % | -0.15 to +0.09 % | -0.03 ± 0.07 % |

All ten differences are inside their margins. A first run of 128 trajectories per arm could not decide the field mean, and measured the area, energy and lacunarity of the wrong cell kind. It was replaced. The energy is that of the volume and contact terms.

## Atomics

ROCm ISA of the sweep kernels, with the default order of Atomix (sequentially consistent, system scope) and with `:monotonic` on the copy commits:

| Kernel | Atomics | L0 invalidations | L1 invalidations | Wait instructions |
|---|---|---|---|---|
| Graner–Glazier, per phase | 3 | 3 → 1 | 3 → 1 | 28 → 24 |
| Graner–Glazier, fused | 3 | 5 → 3 | 3 → 1 | 28 → 24 |
| Zajac 384², per phase | 33 | 33 → 1 | 33 → 1 | 188 → 144 |

**Why it is race-free.** Each add is still atomic, so no count is lost. The workgroup barrier or the launch boundary after a phase makes its writes visible to the next phase. Inside a phase the copies already read live values in no fixed order. The pair store inserts a slot by compare-and-swap on that slot alone, and its readers already loaded with `:monotonic`.

**Effect** (ms per run and MCS, processes in the order A, B, B, A, load 10 to 17):

| Case | Form | Default order (A) | `:monotonic` (B) | Change |
|---|---|---|---|---|
| GG 128² | solo | 0.2204, 0.2201 | 0.1921, 0.1924 | -12.7 % |
| GG 128² | R = 16, per phase | 0.0273, 0.0275 | 0.0260, 0.0261 | -5.1 % |
| GG 128² | R = 16, workgroup 1024 | 0.0167, 0.0166 | 0.0146, 0.0146 | -12.5 % |
| GG 128² | R = 64, per phase | 0.0093, 0.0093 | 0.0086, 0.0086 | -7.7 % |
| GG 128² | R = 64, workgroup 1024 | 0.0099, 0.0099 | 0.0088, 0.0087 | -11.5 % |
| GG 256² | solo | 0.3654, 0.3615 | 0.3438, 0.3410 | -5.8 % |
| GG 256² | R = 16, per phase | 0.0383, 0.0384 | 0.0355, 0.0336 | -9.9 % |
| GG 256² | R = 16, workgroup 1024 | 0.0234, 0.0233 | 0.0199, 0.0206 | -13.1 % |
| GG 256² | R = 64, per phase | 0.0248, 0.0244 | 0.0235, 0.0233 | -4.9 % |
| GG 256² | R = 64, workgroup 1024 | 0.0201, 0.0196 | 0.0188, 0.0189 | -5.2 % |
| Zajac 384² | solo | 3.4091, 3.4445 | 3.0787, 3.0949 | -9.9 % |
| Zajac 384² | R = 16, per phase | 0.5305, 0.5430 | 0.4961, 0.4969 | -7.5 % |
| Zajac 384² | R = 16, workgroup 1024 | 0.4840, 0.5181 | 0.4510, 0.4635 | -8.7 % |
| Zajac 384² | R = 64, per phase | 0.4470, 0.4385 | 0.4332, 0.3856 | -7.5 % |
| Zajac 384² | R = 64, workgroup 1024 | 0.5245, 0.5293 | 0.4923, 0.4512 | -10.5 % |

These timings are of `model.jl`, `geometry.jl` and `contact_pairs.jl`. The commit atomics of `compartments.jl`, `contact_counts.jl`, `euler.jl` and `pieces.jl` were relaxed later, each after the same check: a commutative add that no other work item uses to order its reads. `_euler_add!` (also used by the cold rebuild), the status word and the serial counters keep the default order.

**Paired A/B of single runs** (`~/potts-queue/ab.sh`, all gate cases, `97ff0c382` against `main` `02c933e86`). The numbers are the median of candidate / base over the rounds, with a 95 % bootstrap interval. The ablation compares the branch with the same branch and `main`'s order of the commit atomics.

| ROCm case | Run 1 (8 rounds) | Run 2 (8 rounds) | Ablation: atomics only (4 rounds) |
|---|---|---|---|
| `akeeb_99x60` | 0.722 [0.709, 0.731] | 0.722 [0.711, 0.731] | 0.729 [0.725, 0.730] |
| `compartments_100` | 0.941 [0.937, 0.944] | 0.938 [0.935, 0.939] | 0.936 [0.930, 0.944] |
| `divisions_100` | 0.776 [0.771, 0.778] | 0.780 [0.772, 0.783] | 0.779 [0.776, 0.782] |
| `divisions_logged_100` | 0.774 [0.771, 0.781] | 0.772 [0.760, 0.777] | 0.773 [0.771, 0.777] |
| `events_logged_100` | 0.774 [0.770, 0.778] | 0.771 [0.760, 0.780] | 0.779 [0.775, 0.782] |
| `fortuna_80` | 0.929 [0.911, 0.940] | 0.934 [0.928, 0.955] | 0.920 [0.913, 0.935] |
| `graner_glazier_72` | 0.881 [0.879, 0.882] | 0.880 [0.878, 0.883] | 0.883 [0.879, 0.888] |
| `merks2006_100` | 0.875 [0.865, 0.915] | 0.873 [0.825, 0.916] | 0.896 [0.873, 0.913] |
| `merks2008_202` | 0.922 [0.906, 0.940] | 0.923 [0.914, 0.949] | 0.928 [0.921, 0.937] |
| `merks_100` | 0.873 [0.872, 0.875] | 0.875 [0.874, 0.877] | 0.875 [0.869, 0.876] |
| `openvt_monolayer_100` | 0.932 [0.925, 0.942] | 0.937 [0.932, 0.939] | 0.944 [0.933, 0.953] |
| `openvt_reference_100` | 0.863 [0.855, 0.868] | 0.862 [0.855, 0.870] | 0.866 [0.864, 0.875] |
| `wortel_act_100` | 0.971 [0.970, 0.973] | 0.973 [0.969, 0.976] | 0.971 [0.968, 0.973] |
| `zajac_150` | 0.912 [0.911, 0.912] | 0.911 [0.908, 0.913] | 0.911 [0.910, 0.912] |

Every ROCm case is faster, by 3 to 28 %. The ablation gives the same ratios within 0.025, so the order of the atomics explains the gain, also in the models with divisions. Run 2 and the ablation pass the harness. Run 1 has one disturbed run of 32 (exit 3).

| CPU case | Sequential, run 1 | Sequential, run 2 | Checkerboard, run 1 | Checkerboard, run 2 |
|---|---|---|---|---|
| `akeeb_99x60` | 1.013 [1.013, 1.015] | 1.014 [1.013, 1.015] | 0.995 [0.993, 0.998] | 0.999 [0.991, 1.003] |
| `compartments_100` | 1.000 [0.989, 1.004] | 1.004 [1.002, 1.005] | 0.998 [0.995, 1.000] | 0.999 [0.996, 1.001] |
| `divisions_100` | 1.005 [1.004, 1.007] | 1.007 [1.006, 1.009] | 1.004 [1.002, 1.006] | 1.004 [1.002, 1.006] |
| `divisions_logged_100` | 1.006 [1.003, 1.007] | 1.006 [1.005, 1.008] | 1.003 [1.002, 1.006] | 1.004 [1.002, 1.005] |
| `events_logged_100` | 1.004 [1.003, 1.006] | 1.006 [1.004, 1.007] | 1.004 [1.002, 1.006] | 1.005 [1.004, 1.006] |
| `fortuna_80` | 0.998 [0.996, 1.018] | 0.999 [0.989, 1.021] | 1.000 [0.998, 1.010] | 1.003 [0.991, 1.009] |
| `graner_glazier_72` | 1.006 [1.005, 1.007] | 1.004 [1.003, 1.005] | 0.996 [0.991, 1.003] | 0.998 [0.994, 1.001] |
| `merks2006_100` | 1.003 [1.002, 1.004] | 1.003 [1.003, 1.004] | 0.999 [0.999, 1.000] | 1.000 [0.999, 1.001] |
| `merks2008_202` | 0.999 [0.999, 1.000] | 1.000 [0.999, 1.001] | 1.000 [0.998, 1.000] | 1.000 [0.999, 1.001] |
| `merks_100` | 1.000 [0.998, 1.002] | 1.000 [0.999, 1.002] | 1.000 [0.999, 1.001] | 1.000 [0.998, 1.003] |
| `openvt_monolayer_100` | 0.999 [0.998, 1.000] | 1.000 [0.999, 1.000] | 1.000 [0.998, 1.003] | 0.997 [0.996, 0.998] |
| `openvt_reference_100` | 1.003 [1.002, 1.004] | 1.003 [1.001, 1.004] | 1.001 [0.997, 1.005] | 0.997 [0.994, 1.002] |
| `wortel_act_100` | 0.995 [0.994, 0.995] | 0.995 [0.994, 0.996] | 0.999 [0.997, 1.002] | 0.999 [0.993, 1.001] |
| `zajac_150` | 1.003 [0.999, 1.006] | 0.998 [0.987, 1.000] | 1.002 [0.998, 1.005] | 1.005 [0.996, 1.012] |

No CPU case is near the tolerance of 1.05, but the harness gives no pass on the CPU. Run 1 has two disturbed runs of 64 (exit 3), and run 2 is unreadable (exit 2). Two checkouts of the candidate differ by 4.6 to 4.9 % on `akeeb_99x60` sequential, which narrows the pass margin to 1.004. The 1.014 of that case is inside this difference.

The models with divisions and event logs read 0.3 to 0.7 % slower on the CPU in both runs. Their intervals exclude 1, and their controls differ by about 0.2 % at most. This is a small slowdown or an offset of the checkout. The A/B cannot tell which. The shared lifecycle pipeline is a possible cause, not tested.

**Contact pairs.** `_pair_add!` already groups the links of a copy to one partner into one add per column. Further merging (register-coalesced updates over a stay) was not tried: other work items read the store during a phase.

**Register spills.** The batched Zajac kernel at a workgroup of 1024 spills 130 SGPRs and 99 VGPRs. A kernel with 1587 spilled SGPRs gave wrong values before (PR 316). `test/gpu_ensemble_tests.jl` therefore compares the pair store of this kernel with a rebuild at 288².

## Not done

- The generated site and cell phases that read a `lag` keep a zero-divisor check (`history_slot`), so their kernels have a throw exit. `main` has it in solo runs too. Not changed here.
- Any device but gfx1151. Metal and CUDA are written but not run on a device.
- The cause of the 0.3 to 0.7 % on the CPU in the models with divisions and event logs.
- `EnsembleThreads()` itself slows with 16 large lattices at once (above). Its number of tasks is not changed here.

Scripts: `matrix.jl` (the tables above), `pre.jl` (models), `forms.jl`, `thr.jl`, `cpu.jl`, `sweep.jl`, `setup.jl`, `kin.jl`. Run them from the root with `--project=benchmark` (`kin.jl`: `--project=lib/CorePotts/test`).
