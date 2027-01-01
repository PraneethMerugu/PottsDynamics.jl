# Benchmarks of the paper

These scripts make the data and the drawings of Figures 4 and 5 and of Supplementary Figures S1 to S4. They time PottsDynamics against itself only. No other framework is timed (D-154).

```sh
# the check of the code: tiny sizes, on the CPU, some minutes
julia benchmark/paper/run_all.jl --backend cpu --smoke --out /tmp/paper-smoke

# a device; the machine should have nothing else to do
julia benchmark/paper/run_all.jl --backend rocm --require-gpu --out results-rocm
julia benchmark/paper/run_all.jl --backend cpu --out results-cpu

# the figures from several devices
julia benchmark/paper/08_plot_paper_figures.jl results-rocm results-t4 results-cpu --out figures
```

A run does not replace the results of a module that has finished in its result directory. It stops with an error, unless you pass `--overwrite`.

### On the shared ROCm host

A smoke run starts as `timeout -s KILL <secs> ~/potts-queue/julia-scoped.sh <file> <options>`. That script holds `ab.lock` shared, so other scoped jobs run at the same time. **A measurement needs the lock exclusively**, as `ab.sh` takes it. It then starts when the scoped jobs have ended, and new ones wait:

```sh
flock -x ~/potts-queue/ab.lock \
    systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 \
    timeout -s KILL <secs> \
    julia --startup-file=no benchmark/paper/run_all.jl --backend rocm --require-gpu --out <dir>
```

Do not put `julia-scoped.sh` inside this command: it would wait for the lock that the command holds, for ever. Other jobs and pushes to `main` wait for the whole run, so agree on the time first.

## Modules

| Script | Figure | What it measures |
|---|---|---|
| `01_single_run_scaling.jl` | 4A, S4 | one run against the lattice in 2D and 3D; `skip_interior` on the CPU |
| `02_ensemble_batched.jl` | 4B, S4 | `EnsembleBatched` for 1 to 512 trajectories, `EnsembleThreads` on the CPU (4B) and on 8 against 4 hardware queues, several devices (S4) |
| `03_model_zoo_atlas.jl` | 4C, S1 | each published model at its published size: time, memory, projected full run |
| `04_subcellular_and_pde_solvers.jl` | S2 | field steppers, dynamics in each cell, one ODE per site |
| `05_streaming_io_and_checkpoints.jl` | S3 | frames, tables and checkpoints during a run |
| `06_compiler_ablation_and_remake.jl` | 4D, S4 | launch optimizations and parameter scans (4D); first run, number types and the options of the CUDA compiler (S4) |
| `07_concurrency_pareto_and_kinetics.jl` | 5A to 5C | relaxation against `parts` and `region`; the race of a stiff cell; connectivity |
| `08_plot_paper_figures.jl` | all | PDF and SVG from saved results, without a GPU |

S4 shows the CUDA options and the several devices only when a result has them.

`run_all.jl` runs module 06 last and in two passes: the parameter scan with many threads, then the other panels, with one thread on the CPU. The panel `ttfx` is the last of all, because the clock of an AMD GPU falls when another GPU process ends (D-291).

The header of each script describes its panels. `--help` lists the options. `--cases <regex>` and `--panels <a,b>` run a part of a module.

`Heldring2022` (Model 16) joins modules 02 and 03 when PottsModels has it. Until then its row says `not_available`.

## The environment

The packages come from an overlay project outside the checkout: `--env-dir`, else `POTTS_BENCH_ENV_DIR`, else a directory in the first depot. [`GPUEnv.jl`](GPUEnv.jl) makes it on first use, from this checkout's packages by path and the versions of the checkout's `Manifest.toml` where they fit. It never writes a `Project.toml` or `Manifest.toml` of the checkout, and compares them before and after.

There is one overlay per backend (`cpu`, `rocm`, `cuda`, `metal`), for modules 01 to 07, and one named `plot`, for module 08. `plot` holds CairoMakie and nothing of this checkout; the others do not have it. With `--no-plots`, `run_all.jl` does not prepare `plot`. Use that on a machine without a display stack or with few CPUs, such as a Colab VM, and draw the figures elsewhere from its result directory.

- `--backend` is `cpu`, `rocm`, `cuda`, `metal` or `auto`. With `--require-gpu` a run without a working GPU stops with an error. A run with a GPU backend never continues on the CPU, with or without the flag.
- PottsDynamics and PottsModels load before the GPU package (D-409).
- A ROCm run sets `GPU_MAX_HW_QUEUES` to 8 (D-407). `--hw-queues <n>` sets another count, whatever the shell exports. Without that option, a run stops when the shell exports a count other than 8.
- Module 08 and `--smoke` with `--backend cpu` do not load a GPU package.

## Results

A run writes into `--out`, or into `results/<machine>_<gpu>_<sha>/`, which git ignores:

- `<module>.csv`: one row per measurement, with the same columns in every module.
- `<module>_blocks.csv`: every timed block.
- `metadata.toml`: a table per module with the commit at the start of the run, a dirty flag, the versions, the device, the seeds and the options.

`backend` and `device` of a row are where its algorithm ran. SequentialCPM runs on the CPU, so in a GPU run its rows name the CPU.

A row's `status` says what it is:

| Status | Meaning |
|---|---|
| `ok` | measured |
| `projected` | computed from measured rows, never measured |
| `oom_skip` | needs more memory than there is, so it did not run |
| `unsupported` | the backend cannot run it |
| `not_available` | the model, the device or the number does not exist here |
| `failed`, `error` | the run failed; the module's exit code is 1 |

The columns `ms_per_mcs…` hold the median, the quartiles and the range over the timed blocks. A run has at least 5 blocks (default 7) after its warm-up, and each block ends when the device is idle. A parameter scan of N points is repeated as often as there are blocks, for each N. `ttfx` starts 5 processes. A smoke run has 2 blocks and is no measurement.

**All blocks of a row are in one process**, so its quartiles are the spread within that process. They leave out the difference between processes, which is about 1 % on the CPU (D-291), and between machines. Do not read them as a confidence interval of a speedup.

## How to read the numbers

- **`gattempts_per_s`** counts the copy attempts that one MCS stands for, also where `skip_interior` does not make them.
- **`vram_bytes_per_site`** is the size of the arrays that a run holds. It does not count the compiled code and the allocator's pool. `peak_device_bytes` in module 03 does.
- **`peak_device_bytes`** is the fall of the device's free memory during a case, in the steps in which the package's pool takes memory (2 MB or more; often 32 MB on CUDA). A fall of zero or less is no measurement. That row is `not_available` with the value `NaN`, and Figure S1 names the model below its panels.
- **`roofline_pct_peak_bw` is a model, not a measurement.** It is the bandwidth that the attempts would need if each read its whole neighborhood from memory, over the vendor's peak. Caches make the real traffic smaller. Cell arrays and fields make it larger.
- **An ensemble's `ms_per_mcs`** is for all trajectories together. The time of a 1-MCS `solve` is subtracted, and has a row of its own (`ensemble_setup_s`). `ensemble_setup_share` is its share of the whole block: the larger it is, the less exact is the difference.
- **`full_run_h`** multiplies the speed at the start of a run by the length of a full run. A growing model becomes slower later. The column `basis` says what the length is: `paper`, `reproduction` (our run), `pilot` or `example` (from the model's documentation, which can be shorter than the paper's).
- **`warm_step_bytes`** is an upper bound: `@allocated` counts the Julia heap of the whole process, and the row has the least of 50 calls. It does not count what a driver or the device allocates.
- **Synthetic starts.** `Tissue3D`, `Vesicles`, the colonies of the OpenVT models and the test models of modules 04, 06 and 07 are not published models. The large tissue has 11,059,200 cells on 1024³ sites.
- **Relaxation (5A)** saves every MCS. A run that does not reach half of its elongation has no half time: it is left out, and the row's note and the figure say how many.
- **Kinetics.** The unit of replication is a run. Intervals are 95 % percentile bootstrap intervals over runs. The panels `relaxation`, `race` and `global` have `--seeds` runs per arm, and `control` has 32 pairs. `seq2`, `SequentialCPM` on other seeds, shows what the method calls a difference when there is none.
- **`split` and `claims`** ([`race_variants.jl`](race_variants.jl)) are research prototypes. They are not in CorePotts, and cover only models without a phase beside the sweep, on lattices of at most 640 blocks.

## Test

`julia --project=benchmark benchmark/test/paper_suite_tests.jl` tests the environment, the statistics and the files, then runs the smoke suite and the figures. CI leaves the smoke part out unless `POTTS_PAPER_SMOKE=1`. `POTTS_PAPER_RESULTS=<dir>` also draws the figures of an earlier run, into a temporary directory.
