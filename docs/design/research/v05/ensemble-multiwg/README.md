# Batched ensembles past one workgroup (2026-12-25, 2026-12-26)

Work on branch `feat/ensemble-batched-multiwg`, from `main` `02c933e86`. It extends D-408 (`EnsembleBatched`, #350). No ruling exists yet. The hooks for other phases are in [TRACK1_HOOKS.md](TRACK1_HOOKS.md), [TRACK2_FIELDS_HOOKS.md](TRACK2_FIELDS_HOOKS.md) and [TRACK3_LIFECYCLE_HOOKS.md](TRACK3_LIFECYCLE_HOOKS.md).

## Design

- **One workgroup per trajectory (`batched_mcs_kernel!`).** Work item i runs the blocks i, i + G, i + 2G, … of a phase, with a workgroup barrier after each phase. So a lattice of any size runs an MCS in one launch.
- **Several MCS per launch.** When the MCS order holds only the sweep, a launch runs up to `BATCH_FUSE_MAX = 64` MCS, and stops at the next save, sample or end. Each MCS draws what a solo run draws for it. The re-centering runs at the end of every MCS (or pass of a `Repeat`), as in a solo run. (The code has no `recenter_every` setting.)
- **One launch per phase (`batched_phase_kernel!`).** With fewer than 16 trajectories on more than 1024 blocks, or with the serial pass, the grid is (blocks, R) and a workgroup holds blocks of one trajectory.
- **Active list.** Launch position g runs trajectory `slots[g]`. A trajectory that ends leaves the list, and the others run on.
- **Parameters** that differ are a device vector, read per trajectory.
- **Observables** (`CorePotts.BatchObservable`) fold on the device, and a stop rule ends a trajectory at its own MCS. The host reads the result every 8 samples, before a save and at the end.

The solo kernels keep their code, except the order of their commit atomics (below).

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

Radeon 8060S (gfx1151, 40 compute units), `GPU_MAX_HW_QUEUES=8`, ms per run and MCS. `ab.lock` was held, and no other scoped Julia job ran. The four launch columns come from `forms.jl` (minimum of 5 interleaved windows, load about 2; the largest window was within 13 % of the smallest, mostly within 3 %). `EnsembleThreads()` stands for R solo runs in 16 tasks (`thr.jl`, load 5 to 7). The CPU column is 64 runs of `SequentialCPM` in Float64 on 32 threads (`cpu.jl`, short runs). Bold: the fastest GPU form of the row.

| Lattice (blocks) | Solo | R | Per phase | Strided, 1 MCS | Strided, 8 to 64 MCS | ROCm threads | CPU threads |
|---|---|---|---|---|---|---|---|
| GG 128² (256) | 0.1964 | 4 | 0.0979 | 0.0516 | **0.0490** | 0.0548 |  |
| GG 128² (256) |  | 16 | 0.0240 | 0.0132 | **0.0126** | 0.0254 |  |
| GG 128² (256) |  | 64 | 0.0082 | 0.0048 | **0.0046** | 0.0196 | 0.0149 |
| GG 256² (1024) | 0.3414 | 4 | 0.0972 | 0.0712 | **0.0688** | 0.0996 |  |
| GG 256² (1024) |  | 16 | 0.0339 | 0.0203 | **0.0194** | 0.0725 |  |
| GG 256² (1024) |  | 64 | 0.0226 | 0.0181 | **0.0173** | 0.0673 | 0.0609 |
| GG 384² (2304) | 0.3490 | 4 | **0.1052** | 0.1405 | 0.1373 | 0.1094 |  |
| GG 384² (2304) |  | 16 | 0.0513 | 0.0411 | **0.0399** | 0.0790 |  |
| GG 384² (2304) |  | 64 | 0.0451 | 0.0348 | **0.0329** | 0.0794 | 0.1492 |
| GG 512² (4096) | 0.3512 | 4 | 0.1295 | 0.2566 | 0.2500 | **0.1278** |  |
| GG 512² (4096) |  | 16 | 0.0878 | 0.0705 | **0.0694** | 0.0940 |  |
| GG 512² (4096) |  | 64 | 0.1237 | 0.0645 | **0.0613** | 0.0853 | 0.2806 |
| GG 768² (9216) | 0.3845 | 4 | 0.2204 | 0.5356 | 0.5309 | **0.1809** |  |
| GG 768² (9216) |  | 16 | 0.1780 | 0.1761 | 0.1736 | **0.1599** |  |
| GG 768² (9216) |  | 64 | 0.3687 | 0.2434 | 0.2404 | **0.1688** | 1.106 |
| GG 1024² (16384) | 0.4593 | 4 | 0.4044 | 0.9430 | 0.9352 | **0.2407** |  |
| GG 1024² (16384) |  | 16 | 0.4919 | 0.4508 | 0.4442 | **0.3426** |  |
| GG 1024² (16384) |  | 64 | 0.5968 | 0.5627 | 0.5653 | **0.3812** | 3.416 |
| GG 128³ (32768) | 1.475 | 4 | 1.130 | 4.203 | 4.080 | **0.7706** |  |
| GG 128³ (32768) |  | 16 | 2.155 | 1.720 | 1.712 | **1.430** |  |
| GG 128³ (32768) |  | 64 | 2.069 | 1.421 | 1.420 | **1.227** | 13.241 |
| Zajac 384² (2304) | 3.248 | 4 | 0.9949 | 1.652 | 1.664 | **0.9798** |  |
| Zajac 384² (2304) |  | 16 | 0.4859 | 0.4316 | **0.4301** | 0.4428 |  |
| Zajac 384² (2304) |  | 64 | **0.3511** | 0.4178 | 0.4154 | 0.5956 | 0.2638 |

For 128², "strided" is the fused workgroup of 256.

- **The strided form wins from 16 trajectories up**, by 1.0 to 2.0 times for Graner–Glazier. The exception is Zajac at R = 64, where one launch per phase takes 16 % less time. With 4 trajectories on more than 1024 blocks it loses, up to 3.7 times.
- **The workgroup must be large.** 256 work items, the first choice, were slower than one launch per phase in most cases. 1024 were 1.5 to 1.6 times as fast as 640 at 256² (R = 16) and 512² (R = 64).
- **Several MCS per launch save 0 to 6 %.** Launch overhead was not the bottleneck.
- **Past 576², runs side by side win.** The reason is not known. A test of cache locality (the strided form) did not remove the gap.
- **More trajectories are not always faster:** at 768² and 1024², 16 beat 64. `BATCH_STRIDE_ITEMS_MAX = 2^18` caps a batch at 64 trajectories of 512² and 16 of 1024².

The defaults follow from this: `BATCH_STRIDE_GROUP = 1024`, `BATCH_STRIDE_REPLICAS = 16`, `BATCH_AUTO_BLOCKS = 3200`, and 5200 with at least 16 trajectories. They are measured on one integrated GPU. A discrete GPU can differ.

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

### The default ensemble of heavier models

`solve` batches a model with a lifecycle, a conversion pass, explicit fields or a cell reduction by default only with at least 16 trajectories and at most 1024 blocks (256²). An explicit `EnsembleBatched()` has no such limits. ROCm threads / batch, from medians (`bench_lifecycle.jl`, `fields.jl`, and the same scripts at 256²; load 1 to 5):

| Model | Lattice | R = 4 | R = 8 | R = 16 | R = 64 |
|---|---|---|---|---|---|
| OpenVT (lifecycle) | 100² | 0.99 | 1.00 | 1.8 | 6.0 |
| OpenVT | 256² | 1.35 | | 3.7 | |
| Akeeb (lifecycle) | 99 × 60 | 0.94 | | 1.8 | 5.0 |
| Conversion test model | 128² | | | 1.5 | 1.6 |
| Conversion test model | 256² | 0.86 | | 2.1 | 1.4 |
| Merks2006 (field) | 100² | 0.85 | | 2.1 | 4.6 |
| Merks2008 (field) | 202² | | | 1.8 | 1.4 |
| Merks2008 | 256² | 1.3 | | 1.8 | 1.3 |

No heavier model was timed past 256². `CellReduce` and `ContactPhase` alone are not timed: they get the narrow limits because every phase type does until its timings support more (`_batch_heavy`).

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

Only `model.jl`, `geometry.jl` and `contact_pairs.jl` changed. `rng.jl`, `compartments.jl`, `contact_counts.jl`, `euler.jl` and `pieces.jl` keep the default order.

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
- A model with several launch forms picks by lattice and trajectory count only. Zajac at R = 64 would gain from one launch per phase.

Scripts: `pre.jl` (models), `forms.jl`, `thr.jl`, `cpu.jl`, `sweep.jl`, `setup.jl`, `kin.jl`. Run them from the root with `--project=benchmark` (`kin.jl`: `--project=lib/CorePotts/test`).
