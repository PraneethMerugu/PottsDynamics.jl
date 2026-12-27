# `EnsembleBatched` on CUDA: an NVIDIA L4 (2026-12-26)

> **After this run** (D-416): `_replica_stay_args` is now `@inline` (the variant `args` below), and `_batch_blocks_max` is removed, so CUDA uses the limits of ROCm (2^18 blocks at once with one workgroup per trajectory, 2^17 with one launch per phase). The variant `all` was not taken: it changes no ROCm kernel, and it costs 15 % on Zajac here. "Committed code" and `base` below are the code of this run, `811c02b06`, branched from `353f06f2c`.
>
> **The merged code has not run on an L4.** Colab had no L4 on 2026-12-27 (HTTP 503). It ran on a T4: see [CUDA_T4_RESULTS.md](CUDA_T4_RESULTS.md) and D-419. The run on this page also predates `c16f452bc`: the device handoff to the tasks of a batch, no fusion of MCS over a `Repeat`, and the wait for the queue after a failure.
>
> **Blocks at once with the inlining** (`args`, a scratch build). With one launch per phase, GG was timed at 2^17 blocks (512² and 1024²), and was 14 to 21 % faster than at 2^15. With one workgroup per trajectory, GG and Merks2006 256² were timed at 2^16 blocks (64 trajectories, below the limit of 2^17 in the table), and lost at most 5 % against 2^15. 2^17 and 2^18 blocks in that form are not timed on the L4. On the T4 they are.

This page reports the first run of the batched ensembles (#350, D-416) on an NVIDIA GPU. The ROCm measurements are in [README.md](README.md).

**Results**

- Every device suite passes on the L4 after the fixes below, with multiply-add contraction off in the tests.
- With contraction off, a batch equals its solo runs bit for bit where the order of the work items cannot change the result.
- `EnsembleBatched()` works on CUDA as an explicit choice. **`_auto_batched_supported(::CUDABackend)` stays off** for the committed code: small batches, 384² to 512² and field models lose to `EnsembleThreads()`.
- **The main cause of the loss is found.** `_replica_stay_args` is not inlined, so each work item receives its arguments through stack memory. In a scratch build, one `@inline` makes GG up to 256² 2.5 to 3.5 times faster and the field models 1.3 to 2.0 times. The slowdown past 2^15 blocks is gone. This is not in the product code, because the same kernels run on ROCm and need an A/B there first.
- One silent error was found that is not about batches: on CUDA, a `deepcopy` of an integrator with a field wrote into the original's field. It is fixed.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA L4 (`sm_89`), 58 streaming multiprocessors (SMs), 23,034 MiB, 192-bit bus, 72 W limit |
| Clocks | 2040 MHz (SM), 6251 MHz (memory) |
| L2 cache | 50,331,648 bytes (48 MiB), `DEVICE_ATTRIBUTE_L2_CACHE_SIZE`. At most 34,603,008 bytes (33 MiB) can hold persisting lines |
| Driver, runtime, compiler | 580.82.07, CUDA 13.5.0, `ptxas` 13.5.79 |
| Host | 12 vCPU (`nproc`), Intel Xeon 2.20 GHz, 52 GB RAM, Google Colab |
| Julia | 1.13.5, CUDA.jl/CUDACore 6.6.0, KernelAbstractions 0.10.9, GPUCompiler 2.33.1 |

The first setup script asked for `DEVICE_ATTRIBUTE_L2_CACHE_SIZE_BYTES`, which does not exist. The value above comes from a later query on the same VM.

## Tests

`POTTS_GPU=cuda`, 4 Julia threads, suites in shards side by side on one GPU. CUDA.jl was added to the test environments on the VM only: no committed `Project.toml` lists it.

| Suite | Pass | Fail | Broken |
|---|---|---|---|
| LatticeFields `gpu` | 219 | 0 | 0 |
| LatticePDE `gpu` | 180 | 0 | 0 |
| CorePotts `gpu` (3 shards) | 7180 | 0 | 0 |
| CorePotts `gpu`, device IR scan | 819 | 0 | 0 |
| PottsDynamics `gpu` (4 shards) | 2775 | 0 | 4 |
| PottsDynamics `gpu`, device IR scan | 901 | 0 | 0 |

LatticeFields and LatticePDE ran before the last fix, which is in CorePotts. They do not load CorePotts. The other rows ran after it. Later edits changed comments only.

**Multiply-add contraction.** CUDA.jl lets `ptxas` join `a * b + c` into one rounding. The host and ROCm round twice. So a device result can differ from the host by a few ulp (at most 5 after 1000 explicit steps), and tests that compare the two bit for bit fail. With the option off they all pass, with 0 differing words. The tests therefore turn it off (`test/shared/cuda_no_fma.jl`). `POTTS_CUDA_FMA=1` keeps the setting of a user's run. With it, the batch tests also pass on the final code: 1816 (CorePotts) and 494 (PottsDynamics).

**Host tests on the VM.** The batch and allocation-scan items of CorePotts `core` pass (12,846). The host field tests (`PottsDynamics_fields`) and the tests of the test runner were not run. CI runs them.

**Not run on CUDA:** `device_coverage.jl` (it needs scans of unsharded suites), and the `PottsModels` suites. CUDA is not in CI.

## The three questions

**1. Does the workgroup limit work under `ptxas`?** Yes, without a CUDA method of `_max_group`. `ptxas` gives registers per thread, and a block has 65,536. The compiled kernel's limit is therefore lower for a larger model, and `_max_group` reads it: G = 768 for Graner-Glazier (GG) 256², 640 for OpenVT 256², 512 for Merks, 256 for Zajac. (These G are from before the inlining. With it, the GG kernel uses 96 registers, so a block holds at most 682 threads, and G will be lower.) There was no `LAUNCH_OUT_OF_RESOURCES`. The lifecycle scans did need a fix (below).

**2. Do four batches at once stay apart?** Yes. They run on four different streams, and the results are correct. They bring no speed on the L4: 1, 2, 4 and 8 queues are within 3 to 6 % at the same number of blocks at once.

**3. Are the kernels free of `Float64`, and does a warm step allocate nothing?**
- No kernel uses `Float64` from our code. Kernels with a `Float32` `sin` or `cos` hold 3 double instructions of NVIDIA's own `libdevice` argument reduction. A kernel with only `sin(::Float32)` has them too. The scan exempts exactly these.
- A warm sweep allocates 0 bytes, solo and batched. Lifecycle steps allocate 16 to 416 bytes and field phases about 3.1 to 3.5 KB. The allocations are inside CUDA.jl's launch path.

## Defects found and fixed

| Defect | Effect | Fix |
|---|---|---|
| A copied field runtime kept its launches (`fields.jl`) | After `deepcopy(integrator)`, the copy's field phase wrote into the original's arrays, and the copy's own field stayed at its old values. No error. CUDA copies a shared array once, so the identity check that starts a new binding passed. AMDGPU copies it at each reference, so the check failed there and the binding was made again | `FieldBinding.copied`: a deep copy on a device binds again. `gpu_tests.jl` covers it |
| Scan blocks of 512 or 384 lanes | Batched lifecycles and conversions threw `ArgumentError`: their kernels hold fewer threads than the solo kernels | `_scan_lanes(::CUDABackend)` is at most 256, which every kernel holds |
| `ptxas` 13.5 crashes (signal 11) on the solo phase kernel of the Zajac model, 288², periodic | No run. A defect of `ptxas`: 13.0.88 compiles the kernel | `maxthreads = 512` for the phase kernels, which limits them to 128 registers. It does not help on a T4 ([CUDA_T4_RESULTS.md](CUDA_T4_RESULTS.md)) |
| Too many blocks at once | Up to 2.3 times the time per trajectory | `_batch_blocks_max(::CUDABackend) = (2^15, 2^15)` (see the diagnosis for the cause) |

## Repeatability and equivalence

At the default region, GG with a volume term is not repeatable on the L4: at 128², 15 of 16 solo runs repeat, and 0 of 16 replicas equal their solo run after 40 MCS. At `region = 3`, or without the volume term, all are equal bit for bit. This is the order of the work items (D-370), as on ROCm.

**With CUDA.jl's default contraction, a batch can also differ from its solo run by rounding.** The two are different kernels, and `ptxas` can contract them differently. Zajac 384² (20-site cells), 40 MCS, 4 replicas, both launch forms:

| Kernels | Region | Contraction | Solo equals solo | Batch equals solo |
|---|---|---|---|---|
| committed | 6 | on (default) | 4 of 4 | **3 of 4**, twice |
| committed | 6 | off | 4 of 4 | 4 of 4 |
| committed | 8 | on | 4 of 4 | 4 of 4 |
| inlined (`all`) | 6 | on | 4 of 4 | 4 of 4 |
| inlined (`all`) | 6 | off | 4 of 4 | 4 of 4 |
| committed | 3 | on | 1 and 2 of 4 | 0 of 4 |

`region = 3` is too narrow for cells of this size, so solo runs do not repeat there either.

GG 256², `kin.jl`, mean ± standard error:

| Quantity | Solo (64 runs) | Batch, G = 768 (32 runs) |
|---|---|---|
| Accepted copies per MCS, MCS 200 to 1000 | 5913.98 ± 3.11 | 5911.70 ± 2.72 |
| Energy at MCS 1000 | 475,114 ± 392 | 474,538 ± 326 |

Both differences are below 1.2 standard errors. This is a check for one model, not an equivalence test as in `equiv.jl`.

## Timing: L4 against Radeon 8060S

ms per trajectory and MCS, the minimum of 4 windows of 0.25 s. L4: 12 Julia threads. Radeon: 16 threads, from README.md. "Ratio" is threads / batch, so above 1 the batch is faster. The rounds in the L4 columns hold at most 2^15 blocks, except where marked.

| Case | R | L4 batch | L4 threads | L4 ratio | Radeon batch | Radeon threads | Radeon ratio |
|---|---|---|---|---|---|---|---|
| GG 128² | 4 | 0.1133 | 0.0449 | 0.40 | 0.0496 | 0.0505 | 1.02 |
| GG 128² | 16 | 0.0278 | 0.0262 | 0.94 | 0.0124 | 0.0247 | 1.99 |
| GG 128² | 64 | 0.0125 | 0.0223 | 1.79 | 0.0046 | 0.0188 | 4.08 |
| GG 256² | 4 | 0.2931 | 0.1554 | 0.53 | 0.0683 | 0.0977 | 1.43 |
| GG 256² | 16 | 0.0744 | 0.1199 | 1.61 | 0.0193 | 0.0833 | 4.33 |
| GG 256² | 64 | 0.0463 | 0.1140 | 2.46 | 0.0176 | 0.0801 | 4.56 |
| GG 384² | 4 | 0.1902 | 0.1520 | 0.80 | 0.1164 | 0.1078 | 0.93 |
| GG 384² | 16 | 0.1229 | 0.1255 | 1.02 | 0.0484 | 0.0718 | 1.48 |
| GG 384² | 64 | 0.1050 | 0.1193 | 1.14 | 0.0346 | 0.0755 | 2.18 |
| GG 512² | 4 | 0.2160 | 0.1856 | 0.86 | 0.1367 | 0.1260 | 0.92 |
| GG 512² | 16 | 0.2018 | 0.1738 | 0.86 | 0.0599 | 0.0889 | 1.48 |
| GG 512² | 64 | 0.2081 | 0.1687 | 0.81 | 0.0621 | 0.0908 | 1.46 |
| GG 768² | 4 | 0.5554 | 0.3854 | 0.69 | 0.1896 | 0.1764 | 0.93 |
| GG 768² | 16 | 0.4313 | 0.8042 | 1.86 | 0.1406 | 0.1714 | 1.22 |
| GG 768² | 64 | 0.4312 | 0.8854 | 2.05 | 0.1486 | 0.1607 | 1.08 |
| GG 1024² | 4 | 0.8454 | 1.4157 | 1.67 | 0.2356 | 0.2466 | 1.05 |
| GG 1024² | 16 | 0.8283 | 1.9553 | 2.36 | 0.2564 | 0.3579 | 1.40 |
| GG 1024² | 64 | 0.8295 | 2.0633 | 2.49 | 0.2640 | 0.3515 | 1.33 |
| GG 128³ | 4 | 3.6036 | 6.4269 | 1.78 | 0.7420 | 0.7331 | 0.99 |
| GG 128³ | 16 | 3.6750 | 6.1684 | 1.68 | 0.7478 | 1.3377 | 1.79 |
| GG 128³ | 64 | 3.6889 | 6.1384 | 1.66 | 0.7744 | 1.3453 | 1.74 |
| Zajac 384² | 4 | 1.5817 | 1.2503 | 0.79 | 0.9886 | 0.9877 | 1.00 |
| Zajac 384² | 16 | 0.8677 | 0.8249 | 0.95 | 0.3228 | 0.4423 | 1.37 |
| Zajac 384² | 64 | 0.9810 | 0.7396 | 0.75 | 0.3118 | 0.4481 | 1.44 |
| OpenVT 100² | 16 | 0.0259 | 0.0286 | 1.11 | 0.0170 | 0.0226 | 1.33 |
| OpenVT 100² | 64 | 0.0103 | 0.0236 | 2.29 | 0.0049 | 0.0193 | 3.97 |
| OpenVT 256² | 16 | 0.0319 | 0.1274 | 3.99 | 0.0189 | 0.0736 | 3.90 |
| OpenVT 256² | 64 | 0.0343 | 0.1233 | 3.60 | 0.0099 | 0.0739 | 7.47 |
| Akeeb 99 × 60 | 16 | 0.0764 | 0.0705 | 0.92 | 0.0348 | 0.0598 | 1.72 |
| Akeeb 99 × 60 | 64 | 0.0257 | 0.0570 | 2.22 | 0.0127 | 0.0607 | 4.79 |
| Merks2006 100² | 16 | 0.1425 | 0.1465 | 1.03 | 0.0408 | 0.0955 | 2.34 |
| Merks2006 100² | 64 | 0.0603 | 0.1434 | 2.38 | 0.0172 | 0.1274 | 7.39 |
| Merks2006 256² | 16 | 0.3583 | 0.2189 | 0.61 | 0.0874 | 0.1353 | 1.55 |
| Merks2006 256² | 64 | 0.3028 | 0.2031 | 0.67 | 0.1099 | 0.1397 | 1.27 |
| Merks2008 202² | 16 | 0.1931 | 0.1154 | 0.60 | 0.0538 | 0.1046 | 1.94 |
| Merks2008 202² | 64 | 0.1676 | 0.1081 | 0.65 | 0.0516 | 0.0961 | 1.86 |

The rows of GG 128², GG 256² at R = 4, OpenVT 100², OpenVT 256² at R = 16, Akeeb and Merks2006 100² are from the run before the limit. Their round is the same with it. OpenVT 256² at R = 64 is slower with the limit: rounds of 64 took 0.0211 ms.

64-point sweep (`sweep.jl`), 256², 800 MCS: batch 2.31 s, threads 5.76 s (2.5 times). Per run and MCS: 0.0443 and 0.1123 ms. On the Radeon: 1.17 and 3.78 s. At 128², 2000 MCS, before the limit (one round either way): 1.59 and 3.25 s.

**Atomics.** On the L4 the default order adds a `fence.sc` and an `atom.acquire`, and `:monotonic` gives `atom.relaxed`. Batch of R = 16, 2^15 blocks at once, processes in the order A B A B:

| Case | Default order | `:monotonic` | Change |
|---|---|---|---|
| GG 256² | 0.0791, 0.0790 | 0.0733, 0.0732 | -7.3 % |
| GG 512² | 0.2200, 0.2192 | 0.2126, 0.2122 | -3.3 % |
| Zajac 384² | 1.1452, 1.1420 | 1.2130, 1.2103 | +6.0 % |

The Zajac case is slower with `:monotonic`. The cause was not examined.

## Diagnosis: why batches are slow on the L4

### Cache and address translation (`memreuse.jl`)

Random 4-byte reads, 10^9 per second, on an idle GPU.

| Buffer (MB) | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 40 | 48 | 64 | 128 | 4095 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rate | 42.2 | 41.8 | 41.3 | 41.0 | 40.9 | 41.0 | 40.9 | 19.9 | 17.3 | 5.6 | 3.6 | 3.2 |

The usable cache is **32 MB**: the largest size with at least 80 % of the best rate. The next size, 40 MB, has 47 %.

The same 2 MB of cache lines, spread over a larger span:

| Span (MB) | 2 | 8 | 32 | 64 | 128 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|---|---|---|
| Rate | 42.3 | 39.8 | 39.3 | 14.8 | 12.2 | 11.2 | 10.4 | 10.3 |

The rate falls to 35 % between 32 and 64 MB although the data fit in the cache. This fits a limit of address translation near 32 MB, but conflicts of cache sets can do the same. The probe does not separate them.

### Bytes or blocks (`region.jl`)

GG 512², one queue, per phase, ms per trajectory and MCS. A trajectory has 1.1 MB in both rows of cases. `region = 2` has 256 sites per block and a quarter of the blocks.

| Trajectories at once | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| MB | 1.1 | 2.2 | 4.5 | 8.9 | 17.8 | 35.7 | 71.3 |
| Default region: blocks | 2^12 | 2^13 | 2^14 | 2^15 | 2^16 | 2^17 | 2^18 |
| Default region: time | 0.616 | 0.368 | 0.269 | **0.213** | 0.479 | 0.475 | 0.488 |
| `region = 2`: blocks | | 2^11 | 2^12 | 2^13 | 2^14 | 2^15 | 2^16 |
| `region = 2`: time | | 0.729 | 0.366 | 0.199 | 0.134 | **0.108** | 0.203 |

**The limit follows the blocks at once, not the bytes.** The time rises between 2^15 and 2^16 blocks in both rows, at 18 MB in one and at 71 MB in the other. At 17.8 and 35 MB, `region = 2` still gains. This also explains why Merks2006 256² is fastest at 38 MB: that is 2^15 blocks.

`region = 8` has 4096 sites per block, not 256: a block is `region × parts` wide, and `parts` is 8 in 2D. It has 64 blocks per lattice, so 64 trajectories are 2^12 blocks. Its time falls from 10.8 to 0.26 ms up to that size, with no rise. A cap of 2^16 would need 1024 trajectories and was not run.

### Registers and stack (`kernel_attrs.jl`)

"Stack" is the local memory per thread. "Blocks per SM" is `active_blocks` at 256 threads. No kernel uses shared memory. R = 1 is ms per MCS of one trajectory in that form. The registers and the stack are the same for GG 128², 256² and 512².

| Kernel | Registers | Stack (B) | Blocks per SM | R = 1, GG 128² | GG 256² | GG 512² |
|---|---|---|---|---|---|---|
| GG solo, whole MCS | 51 | **0** | 4 | 0.178 | 0.344 | |
| GG solo, phase | 48 | 536 | 5 | 0.443 | 0.462 | 0.466 |
| GG batch, whole MCS (G = 768) | 76 | **568** | 3 | 0.777 | 1.151 | 2.469 |
| GG batch, phase | 64 | 568 | 4 | 0.600 | 0.607 | 0.617 |

| Zajac 384² kernel | Registers | Stack (B) | Blocks per SM | R = 1 |
|---|---|---|---|---|
| solo, whole MCS | 255 | 392 | 1 | not run: 2304 blocks, limit 256 |
| solo, phase | 128 | 1424 | 2 | 4.904 |
| batch, whole MCS (G = 256) | 255 | 2544 | 1 | 19.717 |
| batch, phase | 128 | 1760 | 2 | 6.269 |

For one trajectory of GG 128², the batch kernel takes 4.4 times as long as the solo kernel with the same work.

### Root cause: calls that return tuples through the stack

The LLVM IR of the kernels names the stack slots. They are not register spills.

1. **`_replica_stay_args` (`checkerboard.jl`) is a real call in both batch kernels.** It returns a tuple of 15 entries with every sliced device array. For GG that is `%sret_box = alloca [68 x i64]`, 544 of the 568 bytes. For Merks2006 it is `[113 x i64]`, 904 bytes. Each work item writes the tuple to the stack and reads the arrays' pointers and sizes from there. The solo function `_stay_args` is inlined.
2. **`map` in `_map_entries` (`ensembles.jl`) is not inlined for larger states.** Merks2006 has 3 such calls (2 in the phase kernel), which return the sliced cell and site columns through more slots.
3. **`ctx.proposal.offsets[dir]` in `block_attempt!` (`checkerboard.jl`)** reads a tuple of the launch arguments at an index known only at run time. LLVM then keeps the whole argument structure in memory: 536 bytes for GG, 896 for Merks2006. Only the phase kernels show it. The dynamic index is necessary, but it is not the full cause: the whole-MCS kernels have the same index and no such stack. See "The cause of the phase kernels' stack" below.

### The cause of the phase kernels' stack (2026-12-27)

GPUCompiler stores each launch argument in a stack slot, and a dynamic index keeps the slot. After the optimization, `read_byval_in_place!` (GPUCompiler 2.33.1, `src/irgen.jl:868`) removes a slot that is only read, and the kernel reads the parameter in place (`byval`). It does not do so when the whole argument has a use other than `extractvalue` or `store`. The phase kernels had such a use:

1. `_stay_attempts` computed `_udiv(a, b)` and `_urem(a, b)`.
2. LLVM's `DivRemPairs` replaces the remainder with `a - q * b` and freezes the operands.
3. `InstCombine` moves the freeze of the `switches` field up to the whole argument: `freeze {T} %"a::_LaunchArgs"`.

In the solo whole-MCS kernel, the same freeze is on a load of the field, and a freeze does not move above a load.

**The fix:** `_stay_attempts` computes the remainder as `a - q * b`. The integers are the same. `ptx_stack.jl` compiles the kernels for `sm_89` on a host without an NVIDIA GPU, with the same versions as the L4 run of CUDA.jl, GPUCompiler and KernelAbstractions (Julia 1.13.4). The base is `35ae9a0a2`, which has the `@inline` on `_replica_stay_args`. "Stack" is the cumulative stack size that `ptxas` 13.5 reports:

| Kernel | Base: whole-argument freeze, stack | Fixed: whole-argument freeze, stack |
|---|---|---|
| GG 256² solo, phase | yes, 536 B | no, **0 B** |
| GG 256² batch, phase | yes, 600 B | no, **0 B** |
| Zajac 384² solo, phase | yes, 1424 B | no, 912 B |
| Zajac 384² batch, phase | no, 1496 B | no, 1496 B |

The base values of the solo kernels equal those of the L4. In the fixed Zajac solo phase kernel, the PTX declares no stack, so the 912 bytes are register spills of `ptxas`. The Zajac batch phase kernel already read its argument in place. Its 1496 bytes are not only register spills: its PTX still declares a `__local_depot` of 352 bytes: 336 for a tuple that a call returns, and 16 for a closure of `_rs`. Neither is a copy of the argument. Merks2006 was not compiled again.

**The effect on the time on CUDA is not measured.** The fixed kernels ran on a T4 (`sm_75`), where all GG kernels have 0 B of stack. The code before the fix did not run there, so the gain is unknown. The host test "phase kernels on CUDA read their launch arguments in place" (CorePotts) covers the IR.

**ROCm (Radeon 8060S, gfx1151, 2026-12-27).** The fix (`d466cf3eb`) against `main` (`114bf15a5`):

- *Kernels.* The 14 gate cases and Zajac 384², solo and in batches, compile 58 sweep kernels (one phase and whole MCS) and 213 others. No sweep kernel is byte-identical: each has 0 to 4 instructions fewer. In the GG kernels, LLVM joins two XORs of the random draw into one and reorders its multiplications. The VGPRs, SGPRs, spills and private memory are equal in all 58. The 213 others have the same instructions.
- *Tests.* The device items of the batches, GG and the Zajac term pass at 4 threads: 1818 in CorePotts, and 600 in the root suite with the 1 broken test that `main` marks.
- *Time.* The paired A/B of all 14 cases passes (exit 0, 8 rounds, margin 1.035). It shows no gain and no loss. It times solo runs only, no batches.

| Zajac kernel | Instructions, `main` → fix | Spilled VGPRs, both | Spilled SGPRs, both |
|---|---|---|---|
| 150² solo, phase | 9815 → 9812 | 85 | 75 |
| 150² solo, whole MCS | 11592 → 11591 | 89 | 89 |
| 384² batch, phase | 9879 → 9877 | 111 | 66 |
| 384² batch, whole MCS | 11926 → 11922 | 99 | 130 |

Time ratios with 95 % intervals. The controls compare two checkouts of the same code:

| Case | Fix / `main` | Control, `main` | Control, fix |
|---|---|---|---|
| `akeeb_99x60` | 1.003 [1.000, 1.008] | 1.004 [0.998, 1.009] | 1.000 [0.989, 1.012] |
| `compartments_100` | 0.998 [0.995, 1.001] | 0.995 [0.994, 1.003] | 1.000 [0.997, 1.004] |
| `divisions_100` | 1.001 [0.994, 1.007] | 1.002 [0.999, 1.004] | 1.001 [0.995, 1.010] |
| `divisions_logged_100` | 1.001 [0.996, 1.006] | 1.001 [0.990, 1.007] | 1.000 [0.995, 1.002] |
| `events_logged_100` | 0.998 [0.991, 1.003] | 0.998 [0.989, 1.007] | 0.999 [0.995, 1.002] |
| `fortuna_80` | 0.988 [0.972, 1.028] | 0.985 [0.971, 1.000] | 1.000 [0.968, 1.002] |
| `graner_glazier_72` | 1.000 [0.997, 1.002] | 0.999 [0.996, 0.999] | 0.999 [0.998, 1.001] |
| `merks2006_100` | 1.024 [0.961, 1.055] | 1.011 [0.992, 1.061] | 1.000 [0.949, 1.047] |
| `merks2008_202` | 1.009 [0.975, 1.035] | 1.010 [0.997, 1.033] | 1.000 [0.966, 1.015] |
| `merks_100` | 1.002 [1.001, 1.004] | 1.000 [0.997, 1.001] | 0.997 [0.996, 1.004] |
| `openvt_monolayer_100` | 1.002 [0.999, 1.008] | 1.006 [0.999, 1.015] | 1.005 [0.984, 1.015] |
| `openvt_reference_100` | 1.005 [0.998, 1.013] | 1.002 [1.002, 1.008] | 1.001 [0.991, 1.004] |
| `wortel_act_100` | 1.001 [0.998, 1.004] | 0.998 [0.995, 1.003] | 0.999 [0.997, 1.003] |
| `zajac_150` | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.001] | 1.001 [1.000, 1.001] |

The largest control deviation is 1.5 %. `akeeb_99x60` and `merks_100` read 0.3 and 0.2 % slower with intervals that exclude 1 before rounding. Both are less than that deviation. `merks2006_100`, `merks2008_202` and `fortuna_80` have wide intervals, so a change of a few percent in them is not excluded.

### Scratch test of the fixes

`base` is the committed code. `args` adds `@inline` to `_replica_stay_args`. `all` also unrolls the `map` with an inlined `ntuple`. `dir` is `all` with the direction's offset chosen by selects. The variants replaced the methods in a process on the VM. Nothing of this is in the repository.

| Kernel | base | args | all | dir |
|---|---|---|---|---|
| GG batch, whole MCS: registers, stack | 76, 568 B | 96, **0 B** | 96, 0 B | 93, 0 B |
| GG batch, phase | 64, 568 B | 84, 600 B | 84, 600 B | 85, 600 B |
| GG solo, phase | 48, 536 B | 48, 536 B | 48, 536 B | 48, 536 B |
| Merks2006 batch, whole MCS | 100, 2592 B | 128, 656 B | 152, **16 B** | 152, 16 B |
| Merks2006 batch, phase | 90, 1368 B | 108, 408 B | 128, 968 B | 128, 968 B |

ms per trajectory and MCS on an idle GPU, 12 Julia threads, the minimum of 4 windows. The column "Blocks at once" gives the queues and the limit. 64 trajectories of 256² are 2^16 blocks, also under the limit of 2^17.

| Case | R | Blocks at once | base | args | all | base / all |
|---|---|---|---|---|---|---|
| GG 128² | 4 | 1 × 2^15 | 0.1109 | 0.0445 | 0.0444 | 2.50 |
| GG 128² | 64 | 1 × 2^15 | 0.0125 | 0.0036 | 0.0037 | 3.4 |
| GG 256² | 4 | 1 × 2^15 | 0.2922 | 0.1173 | 0.1173 | 2.49 |
| GG 256² | 64 | 1 × 2^15 | 0.0467 | 0.0148 | 0.0147 | 3.18 |
| GG 256² | 64 | 1 × 2^17 | 0.0638 | 0.0145 | 0.0146 | 4.37 |
| GG 512² | 4 | 4 queues, 2^17 | 0.2181 | 0.2130 | 0.2120 | 1.03 |
| GG 512² | 32 | 1 × 2^15 | 0.2175 | 0.2148 | 0.2157 | 1.01 |
| GG 512² | 32 | 4 queues, 2^17 | 0.4787 | 0.1708 | 0.1730 | 2.77 |
| GG 1024² | 16 | 1 × 2^15 | 0.8328 | 0.8051 | 0.8083 | 1.03 |
| GG 1024² | 16 | 4 queues, 2^17 | 1.9010 | 0.6886 | 0.6940 | 2.74 |
| Zajac 384² | 16 | 4 queues, 2^17 | 1.0140 | 0.7141 | 0.8188 | 1.24 |
| Zajac 384² | 64 | 4 queues, 2^17 | 0.7810 | 0.5972 | 0.6906 | 1.13 |
| Merks2006 256² | 4 | 1 × 2^15 | 0.9297 | 0.5814 | 0.5743 | 1.62 |
| Merks2006 256² | 64 | 1 × 2^15 | 0.3175 | 0.2368 | 0.2185 | 1.45 |
| Merks2006 256² | 64 | 1 × 2^17 | 0.5045 | 0.2485 | 0.2263 | 2.23 |
| Merks2008 202² | 4 | 1 × 2^15 | 0.4877 | 0.2397 | 0.2108 | 2.31 |
| Merks2008 202² | 64 | 1 × 2^15 | 0.1727 | 0.1265 | 0.1157 | 1.49 |
| OpenVT 256² | 64 | 1 × 2^17 | 0.0210 | 0.0211 | 0.0077 | 2.7 |

OpenVT varied by a factor of 3 to 9 between windows, because its cells divide during the run. `dir` is within 3 % of `all` in the other cases.

**What this shows**

- `@inline` on `_replica_stay_args` alone gives nearly all of the gain for GG. For Merks2008 and OpenVT, the inlined `map` adds 9 to 12 % and a factor of 2.7. For Zajac, the inlined `map` costs 15 %, so `args` is best there.
- With it, GG and Merks2006 256² lose at most 5 % in one round of 2^16 blocks against 2^15. On four queues, 2^17 blocks are 14 to 21 % faster for GG 512² and 1024².
- Selects for the copy direction do not remove the stack of the phase kernels. The contact neighbors' offsets and the contact matrix `J` are also read at a run-time index and hold the argument structure in memory.

Against `EnsembleThreads()`, `all`, with rounds of at most 2^15 blocks:

| Case | R | Batch | Threads | Ratio, `all` | Ratio, committed code |
|---|---|---|---|---|---|
| GG 128² | 4 | 0.0444 | 0.0454 | 1.02 | 0.40 |
| GG 256² | 4 | 0.1171 | 0.1441 | 1.23 | 0.53 |
| GG 256² | 16 | 0.0296 | 0.1183 | 4.00 | 1.61 |
| GG 512² | 4 | 0.2110 | 0.1844 | 0.87 | 0.86 |
| Merks2006 256² | 16 | 0.2524 | 0.2206 | 0.87 | 0.61 |
| Merks2006 256² | 64 | 0.2098 | 0.2064 | 0.98 | 0.67 |
| Merks2008 202² | 16 | 0.1228 | 0.1160 | 0.95 | 0.60 |

**Correctness of the scratch build.** At `region = 3`, 40 MCS, batches with `all` and with `dir` equal their solo runs bit for bit for GG 256² and Merks2006 256² (4 of 4 replicas, both launch forms). Zajac is in the table of the section on repeatability. The test suites were not run on the scratch build.

## Recommendations

**`_auto_batched_supported(::CUDABackend)`: keep it off now.** The suites pass, also with the flag on (`EnsembleBatched` tests of CorePotts, 4863 passes, before the last fixes). The timings do not support it: under the ROCm rule (2 trajectories up to 256²), the batch takes 1.9 to 2.5 times as long as threads at R = 4.

**Fixes, in order:**

1. **Add `@inline` to `_replica_stay_args`.** One word. It gives the gain of the `args` column for GG, Merks and Zajac. The code rules allow `@inline` on leaf primitives only, so this needs an exception. The function makes no loop and no real call after inlining.
2. **Replace the `map` in `_map_entries` with the inlined `ntuple` that it already has for more than 31 entries.** A small change that also removes a branch. It helps Merks2008 and OpenVT and costs 15 % on Zajac, so decide it with the ROCm numbers.
3. **Compute the remainder of `_stay_attempts` as `a - q * b`.** Done on 2026-12-27. It removes the copy of the launch argument from the stack of the phase kernels (see "The cause of the phase kernels' stack"). The gain in time is unknown until a run on an NVIDIA GPU. On ROCm, the registers and spills are equal and the paired A/B passes. This replaces the first proposal, to copy the tables that are read at a run-time index (offsets, `J`) into a local value: such a value is itself a stack slot.
4. **Pass the slice offset and move each array where it is read,** instead of a tuple of moved arrays. A large change of `block_stay!` and the trackers. Not advised while option 1 works.

Before a merge, options 1 and 2 need the ROCm suites, the spill counts of the Zajac kernels and an A/B. The solo kernels do not call either function. Option 3 also changes the solo kernels. It has passed these checks on ROCm.

**Constants of `_batch_plan`:**

- *Committed code:* 2^15 blocks at once in both launch forms, 4 queues. This is measured on one L4.
- *After the inlining:* measure again and expect to remove the CUDA limit. GG 512² and 1024² are then best with 2^17 blocks on four queues, the ROCm constants. The default rule can then be tried again: GG 128² and 256² no longer lose at R = 4. The Merks models still lose or draw at R = 16 to 64 (0.87 to 0.98), so CUDA needs a rule of its own for field models.
- *A formula from the hardware is not supported.* The number of SMs or compute units is refuted as the scale: 58 SMs were best at 2^15 and 40 compute units at 2^17. The L4 holds about 58 × 4 × 256 = 59,392 threads of the GG phase kernel at once (`active_blocks`), which lies between 2^15 and 2^16. That agrees with the limit, but the limit is gone with the inlining, so the thread count alone does not cause it.
- *Queues:* keep 4. The number hardly matters on the L4.

## Open points

- Whether the stack's size, its traffic or the calls cause the slowdown past 2^15 blocks. The `args` phase kernel of GG 512² still has a stack of 600 bytes and shows no slowdown, so the size alone does not explain it.
- The effect of the inlining on ROCm. More inlining can raise register pressure: the Zajac batch kernel already spills there.
- Zajac with `:monotonic` atomics (+6 %).
- The `ptxas` crash is not reported to NVIDIA.
- One L4 only. The host was a shared VM.

## Scripts

Run from the root with `POTTS_GPU=cuda` and `--project=benchmark`, with CUDA.jl added to that environment: `matrix.jl`, `sweep.jl`, `memreuse.jl`, `region.jl`, `kernel_attrs.jl` and `cuda_groups.jl`. `kin.jl` uses `--project=lib/CorePotts/test`. `ptx_stack.jl` needs no GPU, and its header describes its environment.
