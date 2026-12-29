# `EnsembleBatched` and capped `EnsembleThreads()` on an NVIDIA T4 (2026-12-27)

This page reports the first run of the merged batch code (D-416, D-418) on an NVIDIA GPU: a Tesla T4 (`sm_75`). The ruling from it is D-419. The earlier L4 run, of older code, is in [CUDA_L4_RESULTS.md](CUDA_L4_RESULTS.md), and the ROCm measurements are in [README.md](README.md).

> **After this run** (D-424, #386): the kernels on CUDA are inlined, and the periodic Zajac model runs on the T4. The section ["Inlined kernels and `:nvvm`"](#inlined-kernels-and-nvvm-386) has the second run. The sections before it are of the older code and are not changed.

**Code.** The timings, the kernel attributes and the selected tests are of commit `fbc75b555`. It differs from `main` at `80135d38e` in one test file only (`test/call_allocs_tests.jl`), so they are timings of the merged source. The full device suites are a separate run, of `80135d38e` (see "Tests").

## Results

1. **The full device suites do not all pass.** LatticeFields, LatticePDE and CorePotts have 0 failures. The root suite of PottsDynamics has 3 failures and 4 errors (see "Tests"). The 4 errors are a crash of `ptxas` 13.5.79: the per-phase kernel of the periodic Zajac model does not compile for the T4. The 1845 selected tests, a smaller run, all pass.
2. **The stack fix works on `sm_75`.** All Graner-Glazier (GG) kernels, solo and batched, per phase and whole MCS, have 0 B of `.local`. The gain in time is still unknown: the code before the fix was not timed on the T4.
3. **2^17 blocks on 4 queues is within 14 % of the best cap.** It is 4 to 5 % slower than the best on GG 512² and 14 % slower on GG 1024². The best cap is 2^15 on both. No cap above 2^15 is a cliff.
4. **The task limit is the best at 128³ and 12 % off at 1024².** At 128³, 4 tasks are as fast as 8. At 1024², 1 task is the fastest of 1, 2, 4 and 8.
5. **Field models and Zajac lose in a batch.** A batch takes 1.5 to 1.9 times as long as threads on Merks2006 100², 5.6 to 5.8 times on Merks2006 256², 6.4 to 6.5 times on Merks2008 202², and 1.7 to 2.3 times on Zajac 384².
6. **GG 128³ batches take 1.5 times as long as threads**, with the same 4 trajectories at once.
7. **GG up to 256², OpenVT and Akeeb gain at R = 64**: 1.6 to 5.6 times. At R = 4, GG does not gain (0.84 to 1.05 on every 2D lattice). GG 512² to 1024² is within 7 % of threads.

**Conclusion:** keep the caps, and keep `_auto_batched_supported(::CUDABackend)` off. The ROCm default rule would select cases that lose here: all three field cases, Zajac 384², GG 1024² and GG 128³ at R >= 16, and GG 256² at R = 4.

## Hardware and software

| | |
|---|---|
| GPU | Tesla T4, `sm_75`, 40 SMs, 15,637,086,208 B, 256-bit bus, 70 W limit |
| L2 | 4,194,304 B (`DEVICE_ATTRIBUTE_L2_CACHE_SIZE`) |
| Clocks | 1590 MHz (SM, maximum), 5001 MHz (memory) |
| Host | 8 vCPU (`nproc`), Xeon 2.00 GHz, 50 GiB RAM, Colab High-RAM |
| Software | Julia 1.13.5, CUDA.jl 6.6.0, GPUCompiler 2.33.1, KernelAbstractions 0.10.9, `ptxas` 13.5.79, driver 580.82.07 |

**The T4 ran at its power limit for most of the matrix.** In busy samples (1 Hz) of the `light` rows, 38 of 63 report the software power cap, and the SM clock ranged from 1095 to 1590 MHz. In the cap and heavy rows it was active in 94 of 115. Memory stayed at 5000 MHz. Small differences between caps can include this effect.

**Drift.** GG 512², R = 16, was timed 4 times over the run: batch 0.1444, 0.1452, 0.1468, 0.1495 ms. The range is 3.5 %, below the 5 % limit that was set before the run.

## Usable cache (`memreuse.jl`, second run)

| Buffer (MB) | 1 | 2 | 4 | 8 | 16 | 32 | 128 | 4095 |
|---|---|---|---|---|---|---|---|---|
| 10^9 reads/s | 31.8 | 31.2 | 27.3 | 4.0 | 2.8 | 2.3 | 2.0 | 1.9 |

The usable L2 is **4 MB**, all of the nominal size. With 2 MB of lines spread over a span, the rate is 84 % at 32 MB and 37 % at 64 MB. The L4 falls between the same two sizes.

The first run read low at 1 and 2 MB, probably because the clock was still rising. Its knee is also 4 MB.

## Kernels (`kernel_attrs.jl`)

| Kernel | Registers | `.local` (B) | Max threads | Blocks per SM at 256 | R = 1, ms per MCS |
|---|---|---|---|---|---|
| GG solo, whole MCS | 59 | **0** | 1024 | 4 | 0.230 (128²), 0.465 (256²) |
| GG solo, phase | 53 | **0** | 512 | 4 | 0.364, 0.377, 0.382 (512²) |
| GG batch, whole MCS | 106 | **0** | 512 | 2 | 0.237, 0.593, 1.950 |
| GG batch, phase | 83 | **0** | 512 | 2 | 0.401, 0.408, 0.416 |
| Zajac 384² solo, whole MCS | 255 | 376 | 256 | 1 | not run |
| Zajac 384² solo, phase | 128 | 904 | 512 | 2 | 7.25 |
| Zajac 384² batch, whole MCS | 255 | 1376 | 256 | 1 | 31.6 |
| Zajac 384² batch, phase | 64 | 1896 | 512 | 4 | 10.08 |

GG registers and stack are the same at 128², 256² and 512². The Merks, OpenVT and Akeeb kernels were not measured: the probe took too long and was stopped.

## Tests

All with `POTTS_GPU=cuda` and multiply-add contraction off, as in the L4 run. CUDA is not in CI.

**Selected items**, commit `fbc75b555`:

| Suite and items | Pass | Fail |
|---|---|---|
| CorePotts: the 3 items of `gpu_ensemble_tests.jl`, with `devices = [1]` and two shards on device 1 | 1711 | 0 |
| LatticeFields: batched groups (gpu), `launch_batched!` | 122 | 0 |
| PottsDynamics: `WideFolds` on the device | 12 | 0 |

Two shards on one GPU do not test two memory spaces.

**Full device suites** of LatticeFields, LatticePDE, CorePotts and PottsDynamics, commit `80135d38e`, T4 with High-RAM:

| Suite | Items | Pass | Fail | Error | Broken |
|---|---|---|---|---|---|
| LatticeFields `gpu` | 18 of 18 | 219 | 0 | 0 | 0 |
| LatticePDE `gpu` | 26 of 26 | 180 | 0 | 0 | 0 |
| CorePotts `gpu` | 64 of 64 | 11,024 | 0 | 0 | 0 |
| PottsDynamics `gpu` (root) | 82 of 82 | 6,460 | **3** | **4** | 4 |

- All 190 device items started. 4 testsets stopped at their error, so their later checks did not run.
- The counts include the device IR scans, which all pass. The scan runs once per lane (3 lanes for CorePotts, 6 for the root) and counts a kernel again in each lane, so the counts do not compare with those of the L4 page.
- `solve(ens, alg; devices)` with `[1]` and with two shards on device 1 passes, and so do the folds at the `Int64` site width.
- 12 lanes ran, 4 at once on the GPU, with 4 Julia threads each.

### The 4 errors: `ptxas` crashes on the periodic Zajac phase kernel

The Zajac items of `test/gpu_ensemble_tests.jl` at 288² (G = 0 and 1024) and at `region = 3` on 672² (G = 0 and 1024) end in an error. `ptxas` 13.5.79 stops with signal 11 on the solo kernel `gpu_block_kernel!`. The 4 saved PTX files are identical. `maxthreads = 512` (`CorePottsCUDAExt.jl`), which avoids such a crash on the L4, is active and does not help here.

The crash repeats on a host without an NVIDIA GPU, with the same `ptxas` and the PTX of the T4. For the other targets, only the `.target` line of that PTX was changed:

| Target | GPU | Result |
|---|---|---|
| `sm_75` | T4 | **crash** |
| `sm_80` | A100 | **crash** |
| `sm_86`, `sm_89` (L4), `sm_90`, `sm_120` | | compiles, 128 registers |
| `sm_75`, `.maxntid` of 256, of 1024 or none | | crash |
| `sm_75`, `-O2` | | crash |
| `sm_75`, `-O1` | | compiles, 128 registers, 832 B of stack |

- **Effect.** This model does not run on a T4 where each phase is a launch, solo or in a batch. It is an error, not a wrong result. At 48², where one launch runs a whole MCS, its item passes. The closed Zajac 384² lattice of the timings below ran per phase.
- **Limits.** CUDA.jl can generate other PTX for another target, so the rows of the other GPUs are hints, not device results.
- **Bisect.** #377 did not introduce it: compiled on a host, the kernel also crashes `ptxas` 13.5 at `114bf15a5`, for both `sm_75` and `sm_80`. Candidate workaround: `codegen = :nvvm`, which compiles with 80 B of stack but is experimental in CUDA 6.6 and has not run on a GPU.

### The 3 failures

| Test | Measured | Reading |
|---|---|---|
| `gpu_interfaces_tests.jl:185`, energy bookkeeping, 36 × 30, default `region` | relative differences 1.26, 2.67 and −1.26 %, limit 1 % | The difference depends on the order of the work items (D-370). The test marks this limit as broken on every backend but CUDA, because it held on the L4. On 256² at `region = 3` the difference is at most 3.1e-7 |
| `lib/PottsModels/test/acceptance/launch_fusion_tests.jl:369`, field with 15 substeps | the wait took 0.086 s, needs more than 0.102 s | The negative control of a timing test. Its busy time was measured with 3 other lanes on the GPU. The check itself, that `step!` does not wait, passes (0.26 ms) |
| the same line, `CopyPhase` | 0.055 s, needs more than 0.102 s | the same |

The `interfaces` item was run again and gave the same three values, so it is repeatable on this T4. The rerun of the launch-fusion item did not finish before the VM was stopped. That the load caused its 2 failures is a hypothesis. The item passed on the L4.

The `PottsModels` suites and `device_coverage.jl` are not part of these suites.

## Batch against threads

ms per trajectory and MCS, minimum of 4 interleaved windows. "Threads" uses 8 Julia threads and the task limit of D-418. "Speedup" is threads / batch, so below 1 the batch is slower.

| Case | R | Round | Batch | Threads | Speedup |
|---|---|---|---|---|---|
| GG 128² | 4 | 4 | 0.0593 | 0.0575 | 0.97 |
| GG 128² | 16 | 16 | 0.0148 | 0.0294 | 1.98 |
| GG 128² | 64 | 64 | 0.0054 | 0.0299 | **5.59** |
| GG 256² | 4 | 4 | 0.1501 | 0.1262 | 0.84 |
| GG 256² | 16 | 16 | 0.0400 | 0.0969 | 2.42 |
| GG 256² | 64 | 64 | 0.0308 | 0.0959 | 3.12 |
| GG 256² | 256 (2^18 blocks) | 256 | 0.0304 | 0.0989 | **3.25** |
| GG 384² | 4 | 4 x 1 | 0.1354 | 0.1281 | 0.95 |
| GG 384² | 16 | 4 x 4 | 0.0767 | 0.0986 | 1.28 |
| GG 384² | 64 | 4 x 8 | 0.0836 | 0.0986 | 1.18 |
| GG 512² | 4 | 4 x 1 | 0.1557 | 0.1467 | 0.94 |
| GG 512² | 16 | 4 x 4 | 0.1452 | 0.1479 | 1.02 |
| GG 512² | 64 | 4 x 8 | 0.1387 | 0.1481 | 1.07 |
| GG 768² | 4 | 4 x 1 | 0.3006 | 0.3142 | 1.05 |
| GG 768² | 16 | 4 x 2 | 0.3305 | 0.3191 | 0.97 |
| GG 768² | 64 | 3+3+3+4 | 0.3358 | 0.3178 | 0.95 |
| GG 1024² | 4 | 4 x 1 | 0.5882 | 0.5691 | 0.97 |
| GG 1024² | 16 | 4 x 2 | 0.5684 | 0.5383 | 0.95 |
| GG 1024² | 64 | 4 x 2 | 0.5692 | 0.5315 | 0.93 |
| GG 128³ | 4 | 4 x 1 | 1.6162 | 1.1081 | **0.69** |
| GG 128³ | 16 | 4 x 1 | 1.6356 | 1.0878 | **0.67** |
| GG 128³ | 64 | 4 x 1 | 1.6464 | 1.0898 | **0.66** |
| Zajac 384² | 4 | 4 x 1 | 3.9645 | 2.2829 | **0.58** |
| Zajac 384² | 16 | 4 x 4 | 3.3511 | 1.5808 | **0.47** |
| Zajac 384² | 64 | 4 x 8 | 3.6628 | 1.5924 | **0.43** |
| OpenVT 100² | 16 | 16 | 0.0448, 0.0599 | 0.0885, 0.0528 | 1.98, 0.88 (not usable) |
| OpenVT 100² | 64 | 64 | 0.0183, 0.0191 | 0.0299, 0.0346 | 1.63, 1.81 |
| OpenVT 256² | 16 | 16 | 0.0403 | 0.1148 | 2.85 |
| OpenVT 256² | 64 | 64 | 0.0668 | 0.1094 | 1.64 |
| Akeeb 99 x 60 | 16 | 16 | 0.0570 | 0.1346 | 2.36 |
| Akeeb 99 x 60 | 64 | 64 | 0.0286 | 0.0734 | 2.57 |
| Merks2006 100² | 16 | 16 | 0.2227 | 0.1191 | **0.53** |
| Merks2006 100² | 64 | 64 | 0.1878 | 0.1222 | **0.65** |
| Merks2006 256² | 16 | 16 | 1.2314, 1.2586 | 0.2124, 0.2152 | **0.17**, 0.17 |
| Merks2006 256² | 64 | 64 | 1.1828 | 0.2112 | **0.18** |
| Merks2008 202² | 16 | 16 | 0.7410 | 0.1150 | **0.16** |
| Merks2008 202² | 64 | 64 | 0.7395 | 0.1130 | **0.15** |

- Two values are two processes. The OpenVT 100² rows at R = 16 disagree in sign, so they support no conclusion.
- Akeeb threads fall from 0.135 to 0.073 ms between R = 16 and 64. Its R = 16 speedup may be too high. It has one run.
- OpenVT 256² batches are slower per trajectory at R = 64 than at 16. It has one run.

**64-point sweep** through `solve(EnsembleProblem)`, minimum of 3:

| Lattice, MCS | Batch | Threads | Speedup | Marginal ms per run and MCS (batch, threads) |
|---|---|---|---|---|
| 128², 2000 | 0.919 s | 3.747 s | **4.1** | 0.0071, 0.0291 |
| 256², 800 | 1.871 s | 4.937 s | **2.6** | 0.0361, 0.0959 |

Accepted copies per MCS agree between batch and threads within 0.8 % at T = 4 and T = 18. This is a check of one trajectory each, not an equivalence test.

## Against the L4

Threads / batch at R = 64. The columns are not the same code, so they do not compare the GPUs:

| Case | T4, merged code | L4, code of 2026-12-26 (`811c02b06`) |
|---|---|---|
| GG 128² | 5.59 | 1.79 |
| GG 256² | 3.12 | 2.46 |
| GG 512² | 1.07 | 0.81 |
| GG 1024² | 0.93 | 2.49 (threads without a limit) |
| GG 128³ | 0.66 | 1.66 (threads without a limit) |
| Zajac 384² | 0.43 | 0.75 |
| OpenVT 256² | 1.64 | 3.60 |
| Akeeb 99 x 60 | 2.57 | 2.22 |
| Merks2006 100² | 0.65 | 2.38 |
| Merks2006 256² | 0.18 | 0.67 |
| Merks2008 202² | 0.15 | 0.65 |

- The L4 batches ran without `@inline` on `_replica_stay_args` and with at most 2^15 blocks at once. The L4 threads ran 12 trajectories at once, without the limit of D-418. So its gains at 1024² and 128³ do not carry over.
- Both GPUs agree on the small GG lattices, OpenVT and Akeeb (gain), and on Zajac and the field models of 200² and more (loss). They disagree on Merks2006 100².
- The merged code was not timed on an L4: Colab had no L4 (HTTP 503 on 2026-12-27).

## Block cap (4 queues)

ms per trajectory and MCS, and the ratio to the best cap of the row.

| Case | 2^14 | 2^15 | 2^16 | **2^17** | 2^18 |
|---|---|---|---|---|---|
| GG 512², R = 32 | 0.1622 (1.19) | **0.1359** | 0.1483 (1.09) | 0.1409 (1.04) | not possible |
| GG 512², R = 64 | 0.1792 (1.31) | **0.1366** | 0.1495 (1.09) | 0.1429 (1.05) | 0.1374 (1.01) |
| GG 1024², R = 16 | 0.5335 (1.06) | **0.5054** | 0.5998 (1.19) | 0.5780 (1.14) | 0.5561 (1.10) |
| GG 256², R = 256, one queue | | | 0.0322 (1.02) | 0.0343 (1.08) | **0.0317** |

- GG 512² at R = 32 is only 2^17 blocks in total, so R = 64 was added for the 2^18 point.
- **No cliff.** A cliff is defined here as a step up of at least 1.25. The largest is 1.19 (1024², 2^15 to 2^16). A cliff at 2^12 to 2^13, predicted from the cache fraction of the L4, did not appear. Caps below 2^14 were not timed.
- The curve is not monotonic: 2^16 is the slowest cap from 2^15 up on both lattices. The cause was not examined. At 1024², 2^15 has 2 active queues and 2^14 has 1, because a queue needs one trajectory.
- The row of GG 256² (one workgroup per trajectory) supports the limit of 2^18: it is the best of the three.

## Task limit of solo runs, R = 16

`threadcap.jl` runs k tasks over 16 prepared integrators. It is the work of `EnsembleThreads()` without `init` and saves, not `solve` itself.

| Tasks | GG 1024² | Ratio | GG 128³ | Ratio |
|---|---|---|---|---|
| 1 | **0.4837** | 1.00 | 1.5481 | 1.39 |
| 2 | 0.5012 | 1.04 | 1.2628 | 1.13 |
| 4 | 0.5657 | 1.17 | **1.1153** (the limit) | 1.00 |
| 8 | 0.5401 (the limit) | 1.12 | 1.1192 | 1.00 |

The two lattices want opposite things: 2^14 blocks at 1024², and 2^17 at 128³. One block limit cannot be best for both. A limit of 2^15 would take 7 % less time at 1024² (2 tasks) and 39 % more at 128³ (1 task), so 2^17 is the better compromise.

## Why some batches lose

**Measured:**
- Merks2006 256² is slow in both launch forms. A batch of 16 takes 1.29 ms with one launch per phase, and 1.67, 1.26 and 1.24 ms with groups of 64, 256 and 512. Changing the launch form does not repair it.
- Merks2006 256² and Merks2008 202² batches take longer per trajectory (1.23 and 0.74 ms) than one solo run alone (0.96 and 0.63 ms).
- The Zajac batch phase kernel has 1896 B of stack, against 904 B for the solo one.

**Hypothesis, not tested:** stack traffic exceeds the L2. For Zajac, 40 SMs x 4 workgroups x 256 threads x 1896 B is 78 MB of resident stack, against 19 MB for the solo kernel. Merks2006 kept 656 B in its batch whole-MCS kernel on the L4 with the same `@inline`; its T4 value is unknown. The 128³ loss is unexplained, and its kernels were not inspected.

## Default rule for CUDA

The rule proposed before the run (R >= 32, at most 1024 blocks, no explicit fields above 144 blocks) **fails on the T4**: it selects Merks2006 100² (144 blocks), which loses at R = 16 and at R = 64. R = 32 was not timed.

A candidate that fits this run is R >= 32, at most 1024 blocks, and no explicit fields. It was fitted to these data, so it needs a test on another GPU before use. D-419 does not adopt it.

## Differences from the committed scripts

- `matrix.jl`: the threads column got the task limit, `min(R, nthreads, _device_tasks(blocks))`.
- The rows after `light` ran in processes that compiled side by side and took turns on the GPU through a lock (`rest.jl`, `rest2.jl`, windows of 0.4 s in place of 0.25 s). Other processes were sometimes compiling on the CPU while a row was timed. This can slow the threads rows of small lattices, and may explain the OpenVT 100² disagreement.
- `CUDA` was added to the test and benchmark projects on the VM. `AMDGPU`, `Metal`, `CairoMakie`, `JET`, `Aqua` and `ExplicitImports` were removed from them. Precompile workloads were off, which changes compile time only.

## Open points

1. (Worked around in #386, see the next section.) The `ptxas` crash on `sm_75`, and probably `sm_80`: #377 did not introduce it (also crashes at `114bf15a5`); candidate workaround `codegen = :nvvm` compiles on a host with 80 B of stack but has not run on a GPU.
2. The launch-fusion item on a quiet T4, and the 1 % limit of the `interfaces` item on CUDA.
3. (Done in #386: 176 to 656 B of stack, 0 to 72 B after it.) Registers and stack of the batched Merks kernels on `sm_75`. This is the largest loss.
4. The 128³ batch against threads.
5. OpenVT 100² at R = 16 on a quiet host.
6. The dip at 2^16.

## Inlined kernels and `:nvvm` (#386)

A second run on a T4, on 2026-12-27, of the three parts of #386 (D-424): **A**, `always_inline = true` for the per-site kernels of LatticeFields; **B**, the same for 32 kernels of CorePotts, with at most 512 threads in the batched whole-MCS kernel ("cap"); **C**, `codegen = :nvvm` for the solo phase kernel below `sm_86`.

**Code.** `main` is `d1a918009`. The combined tree has the CUDA code of #386 on that base. It does not have #385 (frames in a batch), which has not run on CUDA. Same GPU model and software as above, with Julia 1.13.4.

### Results

1. **The stack was the cause of the batch losses of the field models.** A alone removes 77 to 87 % of the time of the Merks batches. With all parts, Merks2008 202² is 11.7 times and Merks2006 256² 8.2 times as fast as `main`, and both now beat threads.
2. **The cap stays.** Without it, Merks2006 256² holds only 384 threads per workgroup, needs 3 passes in place of 2, and takes 12 % longer (0.1621 against 0.1452 ms). In the other batches the two are within about 2 %.
3. **The crash is worked around.** The 4 Zajac testsets that crashed `ptxas` pass, with multiply-add contraction off and on (494 checks each).
4. **No resolved case of the table below is more than 5 % slower than `main`.** Solo runs of a young OpenVT colony are up to 5 % slower with C ("The cost of `:nvvm`"). The `BackwardEuler` cases with PCG and multigrid do not change.
5. **Zajac 384² and GG 128³ batches still lose to threads** (0.71 and 0.73).

### Times

Median ms per trajectory and MCS. The ratio to `main` is in brackets: the geometric mean of the ratios within each visit. 64 trajectories, 16 for Zajac and GG 128³, 8 for the implicit cases.

| Case | Form | `main` | A | A+B cap | A+B uncapped | A+B+C |
|---|---|---|---|---|---|---|
| Merks2006 256² | batch | 1.1987 | 0.2294 (0.19) | 0.1452 (0.12) | 0.1621 (0.14) | 0.1468 (0.12) |
| Merks2006 256² | threads | 0.2109 | 0.2028 (0.97) | 0.2020 (0.96) | 0.2011 (0.96) | 0.2046 (0.97) |
| Merks2008 202² | batch | 0.7478 | 0.0942 (0.13) | 0.0636 (0.09) | 0.0634 (0.09) | 0.0638 (0.09) |
| Merks2008 202² | threads | 0.1284 | 0.1044 (0.81) | 0.1013 (0.80) | 0.0994 (0.78) | 0.1042 (0.81) |
| Merks2006 100² | batch | 0.1908 | 0.0444 (0.23) | 0.0295 (0.15) | 0.0289 (0.15) | 0.0294 (0.15) |
| Merks2006 100² | threads | 0.1236 | 0.1217 (0.98) | 0.1215 (0.98) | 0.1214 (0.97) | 0.1218 (0.97) |
| Zajac 384² | batch | 3.7273 | 3.6829 (0.99) | 1.7089 (0.46) | 1.7005 (0.45) | 1.7119 (0.46) |
| Zajac 384² | threads | 1.6545 | 1.6579 (1.00) | 1.6497 (0.99) | 1.6369 (0.99) | 1.2095 (0.73) |
| OpenVT 256² | batch † | 0.0675 | 0.0671 (0.99) | 0.0171 (0.25) | 0.0170 (0.25) | 0.0175 (0.26) |
| OpenVT 256² | threads | 0.1152 | 0.1161 (0.99) | 0.1160 (0.99) | 0.1188 (1.03) | 0.1190 (1.03) |
| Akeeb 99×60 | batch † | 0.0279 | 0.0278 (1.00) | 0.0112 (0.40) | 0.0111 (0.40) | 0.0114 (0.41) |
| Akeeb 99×60 | threads † (not resolved) | 0.0815 | 0.0825 (1.01) | 0.0800 (0.98) | 0.0859 (1.05) | 0.0919 (1.13) |
| Frequent divisions 128² | batch | 0.7549 | 0.7559 (1.00) | 0.0395 (0.05) | 0.0397 (0.05) | 0.0397 (0.05) |
| Frequent divisions 128² | threads † | 0.0877 | 0.0780 (0.89) | 0.0672 (0.77) | 0.0690 (0.79) | 0.0694 (0.79) |
| GG 128³ | batch | 1.7075 | 1.7065 (1.00) | 1.6037 (0.94) | 1.6104 (0.94) | 1.6104 (0.94) |
| GG 128³ | threads | 1.1681 | 1.1610 (1.00) | 1.1584 (0.99) | 1.1654 (1.00) | 1.1799 (1.01) |
| GG 256² | batch | 0.0337 | 0.0337 (1.00) | 0.0338 (1.00) | 0.0336 (1.00) | 0.0339 (1.01) |
| GG 256² | threads | 0.1039 | 0.1059 (1.02) | 0.1051 (1.01) | 0.1059 (1.01) | 0.1078 (1.05) |
| Merks, implicit, PCG | threads | 1.0131 | 1.0056 (0.99) | 1.0040 (1.02) | 1.0090 (1.02) | 0.9957 (0.99) |
| Merks, implicit, multigrid | threads | 0.9380 | 0.9354 (0.99) | 0.9260 (0.95) | 0.9341 (1.00) | 0.9399 (1.00) |

- † The mean of the 4 fastest windows, because some windows contain compilation or host stalls. By their medians, the OpenVT batch takes 0.0679 ms on `main` and 0.0182 ms with A+B+C, and the Akeeb batch 0.0375 and 0.0127 ms.
- OpenVT 256² with one launch per phase: 0.1338 to 0.0299 ms.
- "Frequent divisions" is a model with growth, division and random removal in every MCS.
- **Akeeb with threads is not resolved.** Two arms that run the same code there differ by more than 10 %.
- Solo with one launch per phase, C changes Zajac 384² from 7.21 to 6.48 ms (10 % faster).
- Each arm had 4 visits per case with 2 windows each, in the order 1 to 5, 5 to 1, 1 to 5, 5 to 1. The software power cap was active in 34 % of the samples, in all arms. In most columns with threads, the noise between arms with the same code is about 3 %.

### The cost of `:nvvm`

The generator was switched every 20 MCS within one solo run, with one launch per phase:

| Case | `:nvvm` / `:nvptx` | The same generator twice |
|---|---|---|
| OpenVT 256², MCS 0 to 1000 (4 seeds) | 1.008, 1.043, 1.049, 1.052 | 0.996 |
| OpenVT 256², MCS 1000 to 3000 | 1.005 to 1.010 | 1.003 |
| OpenVT 256², MCS 3000 to 8000 | 0.996 to 1.000 | 0.998 |
| GG 128³ (2 seeds) | 1.018, 1.022 | 1.000 |
| Merks2006 256² (2 seeds) | 0.979 to 0.983 | 0.999 to 1.001 |

### Solo against batch

Solo runs (`:nvvm`) equal batched runs (`:nvptx`) bit for bit over 10 MCS: 3 of 3 trajectories in each of 6 cases at `region = 3` (Zajac 672² and 288², GG 288²; one launch per phase and whole MCS), with contraction off and on. At the default `region` this was not checked: a run there depends on the order of the work items.

### Tests

| Suite, `gpu` | Items finished | Result |
|---|---|---|
| CorePotts | **66 of 66** | no failures |
| PottsDynamics (root) | **29 of 82** | 3 failed checks, the same as above: `gpu_interfaces_tests.jl:185`, and `launch_fusion_tests.jl:369` twice |
| LatticeFields | 2 of 18 | pass |
| LatticePDE | 1 of 26 | pass |

- The new option tests pass, except one check that was wrong: `cuda_codegen_tests.jl:63` measured the allocations of its own lookup through a global that is not constant (`48 == 16 == 0`). It is fixed in #386 and passes on a host with mock devices. The fixed file has not run on a GPU.
- A warm step with one launch per phase allocates 0 bytes.

### Not covered

- **No L4.** Colab gave none (HTTP 503 on 2026-12-27 and 2026-12-28). So the cap on `sm_89` is not timed. On an L4, an older build with one more loop inlined cost 15 % on Zajac. The gain here does not exclude a loss there.
- **The items that did not finish**: 53 of the root suite, 16 of LatticeFields and 25 of LatticePDE. They and the L4 run are due before the tag of v0.5.0.
- **No A100.** For `sm_80`, the kernel compiles with `:nvvm` (128 registers, 80 B of stack) and crashes `ptxas` with `:nvptx`. Nothing ran on one.

## Raw rows

ms per trajectory and MCS. "G" is the workgroup of a batch with one workgroup per trajectory, and 0 is one launch per phase. "solo" is one trajectory alone.

### Batch against threads

| Case | Blocks | R | Round | G | batch | threads | threads/batch | solo |
|---|---|---|---|---|---|---|---|---|
| gg512 | 4096 | 16 | 4+4+4+4 | 0 | 0.1444 | 0.1478 | 1.02 | 0.3893 |
| gg128 | 256 | 4 | 4 | 256 | 0.0593 | 0.0575 | 0.97 | 0.2254 |
| gg128 | 256 | 16 | 16 | 256 | 0.0148 | 0.0294 | 1.98 | 0.2252 |
| gg128 | 256 | 64 | 64 | 256 | 0.0054 | 0.0299 | 5.59 | 0.2246 |
| gg256 | 1024 | 4 | 4 | 512 | 0.1501 | 0.1262 | 0.84 | 0.3765 |
| gg256 | 1024 | 16 | 16 | 512 | 0.0400 | 0.0969 | 2.42 | 0.3770 |
| gg256 | 1024 | 64 | 64 | 512 | 0.0308 | 0.0959 | 3.12 | 0.3774 |
| gg256 | 1024 | 256 | 256 | 512 | 0.0304 | 0.0989 | 3.25 | 0.3771 |
| gg384 | 2304 | 4 | 1+1+1+1 | 0 | 0.1354 | 0.1281 | 0.95 | 0.3824 |
| gg384 | 2304 | 16 | 4+4+4+4 | 0 | 0.0767 | 0.0986 | 1.28 | 0.3823 |
| gg384 | 2304 | 64 | 8+8+8+8 | 0 | 0.0836 | 0.0986 | 1.18 | 0.3806 |
| gg512 | 4096 | 4 | 1+1+1+1 | 0 | 0.1557 | 0.1467 | 0.94 | 0.3828 |
| gg512 | 4096 | 16 | 4+4+4+4 | 0 | 0.1452 | 0.1479 | 1.02 | 0.3893 |
| gg512 | 4096 | 64 | 8+8+8+8 | 0 | 0.1387 | 0.1481 | 1.07 | 0.3887 |
| gg768 | 9216 | 4 | 1+1+1+1 | 0 | 0.3006 | 0.3142 | 1.05 | 0.4027 |
| gg768 | 9216 | 16 | 2+2+2+2 | 0 | 0.3305 | 0.3191 | 0.97 | 0.4117 |
| gg768 | 9216 | 64 | 3+3+3+4 | 0 | 0.3358 | 0.3178 | 0.95 | 0.4106 |
| gg1024 | 16384 | 4 | 1+1+1+1 | 0 | 0.5882 | 0.5691 | 0.97 | 0.4857 |
| gg1024 | 16384 | 16 | 2+2+2+2 | 0 | 0.5684 | 0.5383 | 0.95 | 0.4824 |
| gg1024 | 16384 | 64 | 2+2+2+2 | 0 | 0.5692 | 0.5315 | 0.93 | 0.4802 |
| gg3d | 32768 | 4 | 1+1+1+1 | 0 | 1.6162 | 1.1081 | 0.69 | 1.6206 |
| gg3d | 32768 | 16 | 1+1+1+1 | 0 | 1.6356 | 1.0878 | 0.67 | 1.5922 |
| gg3d | 32768 | 64 | 1+1+1+1 | 0 | 1.6464 | 1.0898 | 0.66 | 1.5986 |
| gg512 | 4096 | 16 | 4+4+4+4 | 0 | 0.1468 | 0.1515 | 1.03 | 0.3908 |
| zajac384 | 2304 | 4 | 1+1+1+1 | 0 | 3.9645 | 2.2829 | 0.58 | 7.1056 |
| zajac384 | 2304 | 16 | 4+4+4+4 | 0 | 3.3511 | 1.5808 | 0.47 | 7.2353 |
| zajac384 | 2304 | 64 | 8+8+8+8 | 0 | 3.6628 | 1.5924 | 0.43 | 7.2470 |
| openvt100 | 144 | 16 | 16 | 160 | 0.0448 | 0.0885 | 1.98 | 0.1993 |
| openvt100 | 144 | 64 | 64 | 160 | 0.0183 | 0.0299 | 1.63 | 0.2806 |
| openvt256 | 1024 | 16 | 16 | 512 | 0.0403 | 0.1148 | 2.85 | 0.4008 |
| openvt256 | 1024 | 64 | 64 | 512 | 0.0668 | 0.1094 | 1.64 | 0.3706 |
| akeeb | 84 | 16 | 16 | 96 | 0.0570 | 0.1346 | 2.36 | 0.5227 |
| akeeb | 84 | 64 | 64 | 96 | 0.0286 | 0.0734 | 2.57 | 0.5129 |
| merks6_100 | 144 | 16 | 16 | 160 | 0.2227 | 0.1191 | 0.53 | 0.7123 |
| merks6_100 | 144 | 64 | 64 | 160 | 0.1878 | 0.1222 | 0.65 | 0.6936 |
| merks6_256 | 1024 | 16 | 16 | 512 | 1.2314 | 0.2124 | 0.17 | 0.9581 |
| merks6_256 | 1024 | 64 | 64 | 512 | 1.1828 | 0.2112 | 0.18 | 0.9543 |
| merks8_202 | 625 | 16 | 16 | 512 | 0.7410 | 0.1150 | 0.16 | 0.6301 |
| merks8_202 | 625 | 64 | 64 | 512 | 0.7395 | 0.1130 | 0.15 | 0.6256 |
| openvt100 | 144 | 16 | 16 | 160 | 0.0599 | 0.0528 | 0.88 | 0.2227 |
| openvt100 | 144 | 64 | 64 | 160 | 0.0191 | 0.0346 | 1.81 | 0.2838 |
| merks6_256 | 1024 | 16 | 16 | 512 | 1.2586 | 0.2152 | 0.17 | 0.9613 |
| gg512 | 4096 | 16 | 4+4+4+4 | 0 | 0.1495 | 0.1524 | 1.02 | 0.3940 |

### Block cap

| Case | R | Cap | Round | min | max | MB | vs best |
|---|---|---|---|---|---|---|---|
| gg512 | 32 | 2^14 | 1+1+1+1 | 0.1622 | 0.2242 | 4.5 | 1.19 |
| gg512 | 32 | 2^15 | 2+2+2+2 | 0.1359 | 0.1372 | 8.9 | 1.00 |
| gg512 | 32 | 2^16 | 4+4+4+4 | 0.1483 | 0.1505 | 17.8 | 1.09 |
| gg512 | 32 | 2^17 | 8+8+8+8 | 0.1409 | 0.1430 | 35.7 | 1.04 |
| gg1024 | 16 | 2^14 | 1 | 0.5335 | 0.5557 | 4.5 | 1.06 |
| gg1024 | 16 | 2^15 | 1+1 | 0.5054 | 0.5133 | 8.9 | 1.00 |
| gg1024 | 16 | 2^16 | 1+1+1+1 | 0.5998 | 0.6126 | 17.8 | 1.19 |
| gg1024 | 16 | 2^17 | 2+2+2+2 | 0.5780 | 0.5903 | 35.7 | 1.14 |
| gg1024 | 16 | 2^18 | 4+4+4+4 | 0.5561 | 0.5662 | 71.3 | 1.10 |
| gg512 | 64 | 2^14 | 1+1+1+1 | 0.1792 | 0.2196 | 4.5 | 1.31 |
| gg512 | 64 | 2^15 | 2+2+2+2 | 0.1366 | 0.1379 | 8.9 | 1.00 |
| gg512 | 64 | 2^16 | 4+4+4+4 | 0.1495 | 0.1525 | 17.8 | 1.09 |
| gg512 | 64 | 2^17 | 8+8+8+8 | 0.1429 | 0.1458 | 35.7 | 1.05 |
| gg512 | 64 | 2^18 | 16+16+16+16 | 0.1374 | 0.1398 | 71.3 | 1.01 |
| gg256 | 256 | 2^16 | 64 | 0.0322 | 0.0328 | 17.8 | 1.02 |
| gg256 | 256 | 2^17 | 128 | 0.0343 | 0.0350 | 35.7 | 1.08 |
| gg256 | 256 | 2^18 | 256 | 0.0317 | 0.0323 | 71.4 | 1.00 |

### Task limit

| Case | Blocks | Tasks | At once | min | max | vs best |
|---|---|---|---|---|---|---|
| gg1024 | 16384 | 1 | 2^14 | 0.4837 | 0.4915 | 1.00 |
| gg1024 | 16384 | 2 | 2^15 | 0.5012 | 0.5116 | 1.04 |
| gg1024 | 16384 | 4 | 2^16 | 0.5657 | 0.5769 | 1.17 |
| gg1024 | 16384 | 8 | 2^17 | 0.5401 | 0.5500 | 1.12 |
| gg3d | 32768 | 1 | 2^15 | 1.5481 | 1.5746 | 1.39 |
| gg3d | 32768 | 2 | 2^16 | 1.2628 | 1.2821 | 1.13 |
| gg3d | 32768 | 4 | 2^17 | 1.1153 | 1.1341 | 1.00 |
| gg3d | 32768 | 8 | 2^18 | 1.1192 | 1.1354 | 1.00 |
