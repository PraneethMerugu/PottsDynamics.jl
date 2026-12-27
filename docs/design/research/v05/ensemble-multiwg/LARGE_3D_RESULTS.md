# A 1024³ tissue on one GPU, and the scaling from 128³ (2026-12-27)

One run of `CheckerboardCPM` on 1024³ sites with 11,059,200 cells takes 0.81 s per MCS on a Radeon 8060S. Two runs agree within 0.1 %. This is the first run of the repository at this size (D-419).

**Every timing on this page is from the Radeon 8060S (`gfx1151`, ROCm).** No A100 was available (see "A100: not run"), and no lattice above 128³ was timed on an NVIDIA GPU.

## Setup

| | |
|---|---|
| Code | `fbc75b555`, the source of `main` at `80135d38e` except for one test file |
| Model | Graner-Glazier: `volume` and `contact` (26 neighbors), Metropolis, T = 10, V₀ = 80, λ = 1, copies from 6 neighbors, periodic, `Float32` |
| Start | a tiling of 4 × 4 × 5 site cells of two kinds, with a medium margin of 1/32 of the lattice per side |
| Checkerboard | default `region` and `parts`: 64 phases, 256³ = 16,777,216 blocks at 1024³ |
| GPU | Radeon 8060S, integrated in an AMD Ryzen AI Max+ 395, with 64 GiB of memory set aside |
| Script | `big3d.jl`. Its header lists the arguments of each run |
| Software | Julia 1.13.4, AMDGPU.jl 2.13.1, 8 threads, `HSA_OVERRIDE_GFX_VERSION` unset |
| Timing | 2 MCS of warm-up, then 4 windows of 5 MCS (256³: 4 of 20; 128³: 2 of 3), with the GPU synchronized at each end of a window; then 5 single MCS |

No other process used more than 20 % of a core before or after the first 1024³ run.

## 1024³

| 1,073,741,824 sites, 11,059,200 cells | Run 1 | Run 2 |
|---|---|---|
| ms/MCS, mean of 20 MCS | 809.7 | 809.0 |
| ms/MCS, fastest and slowest window | 788.5, 828.7 | 786.2, 828.3 |
| Site attempts per second (10⁹) | 1.326 | 1.327 |
| Accepted copies per MCS (all committed) | 80.08 M | 80.08 M |
| Tissue array, problem, `init` (s) | 1.0, 4.7, 3.1 | 1.1, 4.7, 3.2 |
| First MCS, with compilation (s) | 1.8 | 1.8 |
| Peak host memory of the process, with the checks | 18.5 GiB | 14.7 GiB |
| GPU memory in use, whole device (0.92 GiB before) | 5.28 GiB | 5.28 GiB |

Before the checks, the host peak was 14.2 GiB.

**Checks after 27 MCS, on the host copy:**

| Check | Run 1 | Run 2 |
|---|---|---|
| All cell numbers in range | yes | yes |
| Tracked volumes equal a full recount | yes | yes |
| Empty cells | 0 | 0 |
| Smallest and largest volume | 43, 106 | 41, 106 |
| Energy, recounted in `Int64` and `Float64` | 4.22384e10 | 4.22384e10 |

## Scaling

The same script and settings, one run per lattice below 1024³:

| Lattice | Cells | MCS timed | ms/MCS | 10⁹ site attempts/s | Accepted copies per MCS |
|---|---|---|---|---|---|
| 128³ | 21,600 | 6 | 2.51 | 0.83 | 0.154 M |
| 256³ | 172,800 | 80 | 29.1 | 0.58 | 1.26 M |
| 512³ | 1,382,400 | 20 | 120.8 | 1.11 | 10.2 M |
| 1024³ | 11,059,200 | 20 | 809.3 (2 runs) | 1.33 | 80.1 M |

The 128³ row has only 6 MCS, and a CPU test suite was running at that time.

## Limits of these numbers

- **The index width of 2³¹ sites is not tested here.** 1024³ is 2³⁰ sites, so the run uses `Int32` site indices. The 64-bit site folds of D-417 and its refusals still have no run at full size.
- The time per MCS rises within a run: at 1024³ from 760 ms (MCS 2) to 851 ms (MCS 27), equally in both runs. Changing cell shapes and GPU temperature are both possible. Neither was tested.
- The rate is not monotonic in size, and 256³ is the slowest. The cause was not examined.
- 27 MCS from a tiling is not an equilibrated tissue. This shows speed and correct bookkeeping, not biology.
- The model has no lifecycle, field or contact-pair store, so their overflow paths are not tested at this size.
- One seed and one PC.

## `total_energy` of a `Float32` problem is wrong on large lattices

`total_energy` of a `Float32` problem differs from an independent recount in `Int64` and `Float64` of the same state:

| Lattice | `total_energy`, `Float32` | Recount | Error |
|---|---|---|---|
| 64³, state after 13 MCS | 1.227142e7 | 1.2170633e7 | +0.8 % |
| 128³, first state | 8.069267e7 | 8.7240163e7 | −7.5 % |
| 128³, state after 13 MCS | 8.005075e7 | 8.6819925e7 | −7.8 % |
| 256³, state after 87 MCS | 1.3421773e8 | 6.3726145e8 | **−79 %** |

For the first state, a `Float64` problem gives 8.7240163e7, equal to the recount. 1024³ and 512³ were not compared.

**Likely cause: rounding in the running sum.** The generated host function adds all terms into one variable of the problem's scalar type (`_total_energy_expr`, `src/codegen.jl`). The value at 256³ is 2²⁷. There, `Float32` numbers are 16 apart, so adding a term below 8 changes nothing. The sum was not traced term by term.

The sweep uses energy differences, not this function, so the runs above are not affected. To get the energy of a large state, build a `Float64` problem for it. The function is not changed here.

## A100: not run

Colab gave no A100 on 2026-12-27. All completed requests with a free GPU slot returned HTTP 503, with High-RAM (12:46 to 12:57 and 13:48 to 13:51 EST) and with standard RAM (14:19 to 14:21 EST). This fits missing capacity, but Colab does not state the cause. Requests between 12:57 and 13:04 were refused because another session held the slot.

So these items have no result: the 1024³ run on CUDA, and the CUDA tests and timings on `sm_80`.
