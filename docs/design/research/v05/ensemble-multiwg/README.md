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
- **Observables** (`CorePotts.BatchObservable`) fold on the device, and a stop rule ends a trajectory at its own MCS. The host reads the result every 8 samples, before a save, at `maxiters` and at the end. A model with a lifecycle or a conversion pass reads it at each sample: their kernels do not skip a trajectory that ended on the device.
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

These limits come from one integrated GPU. On an NVIDIA L4 ([CUDA_L4_RESULTS.md](CUDA_L4_RESULTS.md)) field models of 200² and more do not gain over threads. On an NVIDIA T4 ([CUDA_T4_RESULTS.md](CUDA_T4_RESULTS.md)), field models, Zajac 384² and Graner–Glazier 128³ lost. So CUDA has no default batch (D-419). With the inlined kernels of D-424, field models gain on the T4, and the other two still lose. In a scratch build with `_replica_stay_args` inlined, Graner–Glazier gained up to 2^17 blocks at once with one launch per phase. With one workgroup per trajectory, Graner–Glazier and Merks2006 lost at most 5 % at 2^16 blocks. On the T4, Graner–Glazier 256² in that form was the fastest at 2^18 blocks, of 2^16 to 2^18.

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

### Two inlining options from the L4: no effect on ROCm

The L4 run ([CUDA_L4_RESULTS.md](CUDA_L4_RESULTS.md)) proposed two changes. Option 1 is `@inline` on `_replica_stay_args`. Option 2 unrolls the `map` of `_map_entries`.

**The ROCm kernels do not change.** Batches of GG 256² and 512², Zajac 384², OpenVT 100², Akeeb, Merks2006 100² and 256², and Merks2008 202² compile 70 kernels. All 70 have the same instructions in the three builds. They hold no call before the change either: the AMDGPU compiler inlines them without the hint. So the registers and spills are equal in all three:

| Batched kernel | Instructions | VGPRs | SGPRs | Spilled VGPRs | Spilled SGPRs |
|---|---|---|---|---|---|
| GG 256², whole MCS | 942 | 59 | 103 | 0 | 0 |
| GG 512², phase | 883 | 64 | 50 | 0 | 0 |
| Zajac 384², phase | 9879 | 192 | 107 | 111 | 66 |
| Zajac 384², whole MCS (workgroup 1024) | 11926 | 192 | 107 | 99 | 130 |
| OpenVT 100², whole MCS | 2239 | 60 | 107 | 0 | 5 |
| Akeeb, whole MCS | 2486 | 70 | 107 | 0 | 6 |
| Merks2006, whole MCS | 5140 | 86 | 107 | 0 | 13 |
| Merks2008 202², whole MCS | 1076 | 69 | 107 | 0 | 2 |

**The timings agree.** ms per trajectory and MCS, two processes per build in the order A B C C B A, `ab.lock` held, load 1 to 5. Each value is the minimum of 12 windows of a fixed number of MCS. For OpenVT and Akeeb, whose cells grow, it is the lower of the two means over 6 windows. Their first windows hold more work than those of `matrix.jl`, so the values differ from the tables above.

| Case | R | Before | Option 1 | Options 1 + 2 | 1 / before | 1 + 2 / before | Spread of the two runs before |
|---|---|---|---|---|---|---|---|
| GG 128² | 16 | 0.0124 | 0.0124 | 0.0125 | 1.001 | 1.006 | 0.4 % |
| GG 128² | 64 | 0.0046 | 0.0046 | 0.0046 | 0.996 | 0.998 | 0.2 % |
| GG 256² | 4 | 0.0683 | 0.0680 | 0.0683 | 0.995 | 0.999 | 0.2 % |
| GG 256² | 16 | 0.0192 | 0.0192 | 0.0192 | 1.001 | 1.001 | 0.4 % |
| GG 256² | 64 | 0.0173 | 0.0174 | 0.0175 | 1.007 | 1.012 | 0.6 % |
| GG 512² | 16 | 0.0611 | 0.0605 | 0.0612 | 0.991 | 1.002 | 0.5 % |
| GG 512² | 64 | 0.0596 | 0.0604 | 0.0607 | 1.014 | 1.018 | 2.1 % |
| GG 1024² | 16 | 0.2609 | 0.2569 | 0.2598 | 0.985 | 0.996 | 0.7 % |
| Zajac 384² | 16 | 0.3267 | 0.3265 | 0.3278 | 0.999 | 1.003 | 0.1 % |
| Zajac 384² | 64 | 0.3215 | 0.3220 | 0.3233 | 1.002 | 1.006 | 0.5 % |
| OpenVT 100² | 16 | 0.0847 | 0.0854 | 0.0848 | 1.008 | 1.001 | 1.4 % |
| OpenVT 100² | 64 | 0.0053 | 0.0053 | 0.0054 | 0.998 | 1.009 | 1.3 % |
| OpenVT 256² | 16 | 0.0288 | 0.0295 | 0.0295 | 1.024 | 1.024 | 2.8 % |
| OpenVT 256² | 64 | 0.0128 | 0.0128 | 0.0128 | 0.997 | 0.997 | 0.1 % |
| Akeeb 99 × 60 | 16 | 0.0532 | 0.0529 | 0.0523 | 0.996 | 0.984 | 0.1 % |
| Akeeb 99 × 60 | 64 | 0.0148 | 0.0148 | 0.0149 | 0.999 | 1.005 | 0.4 % |
| Merks2006 100² | 16 | 0.0405 | 0.0410 | 0.0408 | 1.012 | 1.008 | 0.5 % |
| Merks2006 100² | 64 | 0.0170 | 0.0171 | 0.0170 | 1.004 | 1.001 | 1.1 % |
| Merks2006 256² | 16 | 0.0862 | 0.0867 | 0.0863 | 1.006 | 1.001 | 0.5 % |
| Merks2006 256² | 64 | 0.1106 | 0.1110 | 0.1105 | 1.003 | 1.000 | 0.2 % |
| Merks2008 202² | 16 | 0.0544 | 0.0540 | 0.0546 | 0.993 | 1.003 | 0.0 % |
| Merks2008 202² | 64 | 0.0508 | 0.0513 | 0.0511 | 1.010 | 1.006 | 3.2 % |

No difference is larger than 2.4 %, and they have both signs. The kernels are the same, so this is noise. Option 1 is taken for its gain on the L4. Option 2 is not: it has no gain here, and it costs 15 % on Zajac on the L4.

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

**Paired A/B of single runs** (`~/potts-queue/ab.sh`, all gate cases, `353f06f2c` against `main` `02c933e86`, 2026-12-26; 8 rounds on ROCm, 16 on the CPU). The numbers are the median of candidate / base over the rounds, with a 95 % bootstrap interval. The ablation (4 rounds) compared the earlier commit `97ff0c382` with the same code and `main`'s order of the commit atomics.

| ROCm case | `353f06f2c` / base | `6515ebd75` / base | Earlier ablation: atomics only |
|---|---|---|---|
| `akeeb_99x60` | 0.718 [0.709, 0.729] | 0.722 [0.714, 0.728] | 0.729 [0.725, 0.730] |
| `compartments_100` | 0.891 [0.884, 0.894] | 0.889 [0.885, 0.894] | 0.936 [0.930, 0.944] |
| `divisions_100` | 0.778 [0.771, 0.784] | 0.780 [0.775, 0.785] | 0.779 [0.776, 0.782] |
| `divisions_logged_100` | 0.775 [0.761, 0.780] | 0.772 [0.768, 0.774] | 0.773 [0.771, 0.777] |
| `events_logged_100` | 0.772 [0.769, 0.779] | 0.772 [0.768, 0.777] | 0.779 [0.775, 0.782] |
| `fortuna_80` | 0.923 [0.906, 0.933] | 0.937 [0.907, 0.948] | 0.920 [0.913, 0.935] |
| `graner_glazier_72` | 0.881 [0.878, 0.884] | 0.881 [0.879, 0.883] | 0.883 [0.879, 0.888] |
| `merks2006_100` | 0.870 [0.825, 0.898] | 0.867 [0.832, 0.874] | 0.896 [0.873, 0.913] |
| `merks2008_202` | 0.923 [0.896, 0.948] | 0.915 [0.901, 0.931] | 0.928 [0.921, 0.937] |
| `merks_100` | 0.874 [0.871, 0.876] | 0.874 [0.872, 0.875] | 0.875 [0.869, 0.876] |
| `openvt_monolayer_100` | 0.932 [0.927, 0.944] | 0.931 [0.929, 0.939] | 0.944 [0.933, 0.953] |
| `openvt_reference_100` | 0.802 [0.796, 0.805] | 0.802 [0.794, 0.805] | 0.866 [0.864, 0.875] |
| `wortel_act_100` | 0.971 [0.969, 0.975] | 0.970 [0.968, 0.974] | 0.971 [0.968, 0.973] |
| `zajac_150` | 0.910 [0.910, 0.911] | 0.911 [0.910, 0.912] | 0.911 [0.910, 0.912] |

Both ROCm A/Bs pass (exit 0). Every case is faster, by 3 to 28 %. The second (2026-12-27, 8 rounds) is of the code with the CUDA fixes and `@inline` on `_replica_stay_args`. The CPU was not timed again with it. The ablation gave the same gains as the A/B of its commit within 0.025, so the order of the atomics explains them. `compartments_100` and `openvt_reference_100` gained about 5 and 7 % more after the atomics of the cluster columns, the contact counts, the Euler counts and the pieces were relaxed. These were not ablated one by one.

| CPU case | Sequential | Checkerboard |
|---|---|---|
| `akeeb_99x60` | 1.048 [1.045, 1.050] | 0.997 [0.995, 1.006] |
| `compartments_100` | 1.001 [0.996, 1.006] | 1.000 [0.999, 1.003] |
| `divisions_100` | 1.006 [1.004, 1.008] | 1.002 [1.001, 1.004] |
| `divisions_logged_100` | 1.006 [1.004, 1.008] | 1.005 [1.003, 1.006] |
| `events_logged_100` | 1.004 [1.002, 1.006] | 1.006 [1.002, 1.007] |
| `fortuna_80` | 0.999 [0.993, 1.004] | 0.996 [0.995, 0.998] |
| `graner_glazier_72` | 1.003 [1.002, 1.005] | 1.001 [0.997, 1.007] |
| `merks2006_100` | 1.005 [1.004, 1.006] | 1.003 [1.002, 1.004] |
| `merks2008_202` | 0.998 [0.997, 0.999] | 0.997 [0.997, 0.999] |
| `merks_100` | 0.998 [0.996, 1.003] | 0.999 [0.998, 1.001] |
| `openvt_monolayer_100` | 0.999 [0.998, 1.000] | 0.999 [0.995, 1.002] |
| `openvt_reference_100` | 0.997 [0.992, 0.999] | 1.000 [0.995, 1.006] |
| `wortel_act_100` | 0.996 [0.995, 0.997] | 0.999 [0.997, 1.002] |
| `zajac_150` | 0.998 [0.981, 1.000] | 0.999 [0.989, 1.010] |

**The CPU A/B gives no verdict** (exit 2, unreadable), as in two earlier attempts. Two checkouts of the same code differ by up to 4.6 % (`akeeb_99x60` sequential), which narrows the pass margin to 1.0043.

- `akeeb_99x60` sequential reads 1.048, but the second checkout of the candidate takes 0.954 of the time of the first, and the second checkout of `main` takes 1.034 of the time of the first. The reading is an effect of the checkout as far as this A/B can tell.
- The models with divisions and event logs read 0.2 to 0.6 % slower, as in both earlier runs (0.3 to 0.7 %). `merks2006_100` sequential reads 0.5 % slower. These are small, but the repeats agree on the division models, so a real slowdown of this size is not excluded. The shared lifecycle pipeline is a possible cause, not tested.
- Every other case is within 0.5 % of `main`.

**Contact pairs.** `_pair_add!` already groups the links of a copy to one partner into one add per column. Further merging (register-coalesced updates over a stay) was not tried: other work items read the store during a phase.

**Register spills.** The batched Zajac kernel at a workgroup of 1024 spills 130 SGPRs and 99 VGPRs. A kernel with 1587 spilled SGPRs gave wrong values before (PR 316). `test/gpu_ensemble_tests.jl` therefore compares the pair store of this kernel with a rebuild at 288², and compares each trajectory with its solo run bit for bit at 672² with `region = 3`.

## Not done

- The generated site and cell phases that read a `lag` keep a zero-divisor check (`history_slot`), so their kernels have a throw exit. `main` has it in solo runs too. Not changed here.
- Metal on a device. CUDA ran on an NVIDIA L4 before the merge ([CUDA_L4_RESULTS.md](CUDA_L4_RESULTS.md)) and on a T4 after it ([CUDA_T4_RESULTS.md](CUDA_T4_RESULTS.md)). The merged code has no L4 timing, and nothing ran on an A100.
- The cause of the 0.2 to 0.7 % on the CPU in the models with divisions and event logs.
- `EnsembleThreads()` itself slows with 16 large lattices at once (above). Its number of tasks is not changed here. D-418 limits it, and the T4 page times the limit.
- Lattices above 128³. One solo run of up to 1024³ is in [LARGE_3D_RESULTS.md](LARGE_3D_RESULTS.md).

Scripts: `matrix.jl` (the tables above), `pre.jl` (models), `forms.jl`, `thr.jl`, `cpu.jl`, `sweep.jl`, `setup.jl`, `kin.jl`, `threadcap.jl` (the task limit, T4 page), `big3d.jl` (the 1024³ page). Run them from the root with `--project=benchmark` (`kin.jl`: `--project=lib/CorePotts/test`).
