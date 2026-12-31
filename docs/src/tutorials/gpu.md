# [Running on a GPU](@id tutorial-gpu)

The same model runs on a GPU without changes. First install the package for your GPU, once:

```julia
using Pkg; Pkg.add("AMDGPU")                              # Apple GPU: Pkg.add("Metal")
```

!!! note "Avoid compiling twice"
    If you add a GPU package after PottsDynamics, Pkg can change the version of `KernelAbstractions`.
    Julia then compiles PottsDynamics again, once. `AMDGPU` also downloads the ROCm libraries, which
    are large. For a new project, install everything together:
    `Pkg.add(["PottsDynamics", "PottsModels", "CairoMakie", "AMDGPU"])`, or `"Metal"` for `"AMDGPU"`.

Build the problem in single precision, and solve it with `CheckerboardCPM` on a GPU backend:

```julia
using PottsDynamics, PottsModels
using AMDGPU                                              # Apple GPU: using Metal

σ0, kinds0 = graner_glazier_state(16)                     # a 1152 × 1152 lattice
@named gg = GranerGlazier(; lattice = size(σ0))
prob = PottsProblem(gg, [ownership => σ0, kind => kinds0], (0, 1600); seed = 1, T = Float32)
sol = solve(prob, CheckerboardCPM(); backend = ROCBackend(), saveat = 100)   # Apple: MetalBackend()
```

- **`T = Float32`** builds the state and the generated code in single precision. Apple GPUs have no
  double precision, and other GPUs are much faster in single precision.
- **`CheckerboardCPM()`** makes copy attempts in parallel. `SequentialCPM` makes one after another
  and runs only on the CPU.
- **`backend`** comes from the GPU package. Load that package after PottsDynamics and PottsModels:
  on AMD GPUs, the first problem then compiles less.

Everything else works as on the CPU. The state stays on the GPU during the run, and each saved state
comes back to the host. So `sol[:volume]`, `pottsplot(sol)` and your own analysis need no change.

| GPU | Package | Backend | Status |
|:---|:---|:---|:---|
| AMD (ROCm) | [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl) | `ROCBackend()` | tested in CI |
| Apple (Metal) | [Metal.jl](https://github.com/JuliaGPU/Metal.jl) | `MetalBackend()` | supported, not tested in CI |
| NVIDIA (CUDA) | [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) | `CUDABackend()` | tested by hand on a T4 and an L4, not in CI; needs CUDA.jl 6.6 |

!!! details "What was tested on NVIDIA GPUs"
    - **Tesla T4**, 27 December 2026, before the CUDA kernels were changed: the GPU tests of
      CorePotts, LatticeFields and LatticePDE passed. Those of PottsDynamics gave 6460 passes,
      3 failures and 4 errors.
        - The 4 errors were one compiler crash. NVIDIA's `ptxas` 13.5 stops on the test model of
          elongated cells with an `interfaces` term on **periodic** lattices of 288 × 288 and
          672 × 672 sites. The change below fixes it.
        - One failure is an energy check of the `interfaces` term on a 36 × 30 lattice at the default
          `region`: 1.3 to 2.7 % off, with a limit of 1 %. The check with
          `CheckerboardCPM(; region = 3)`, on 256 × 256, passed.
        - Two failures are in a timing test that shared the GPU with other tests. It was not repeated
          on a quiet GPU.
    - **Tesla T4**, 28 December 2026, with the changed kernels: all 68 GPU test items of CorePotts
      (7,599 checks), all 18 of LatticeFields, all 26 of LatticePDE, and all 82 of PottsDynamics
      passed (with the single `interfaces` default-`region` check below `sm_86` marked broken).
    - **L4**, 26 December 2026, with an earlier version of the batch code: the same groups of tests
      passed. The current code did not run on an L4.
    - No other NVIDIA GPU was tested, and no run used two or more GPUs.

    The tests turn off CUDA.jl's contraction of `a * b + c` into one rounding. With the default
    setting, a result can differ from the CPU in its last digits.

!!! details "The code generator on older NVIDIA GPUs (T4, A100)"
    On NVIDIA GPUs older than `sm_86`, such as the T4 (`sm_75`) and the A100 (`sm_80`), `ptxas` 13.5
    crashes on the kernel of the model above. So with a CUDA compiler of 13.5 or later, CorePotts
    compiles all kernels of the checkerboard sweep there with NVIDIA's libNVVM (`codegen = :nvvm`),
    for single runs and for batches. One generator for all of them keeps a batch equal to its single
    runs, bit for bit, at `region = 3`. **CUDA.jl 6.6 calls this option experimental.** It ran on a
    T4. For the A100 it was only compiled. On `sm_86` and newer GPUs, CUDA.jl's default compiles
    these kernels.

    Your own choice always wins. To turn libNVVM off, set the preference of CUDACore to `"nvptx"`,
    then restart Julia:

    ```julia
    using CUDA, Preferences
    set_preferences!(CUDA.CUDACore, "codegen" => "nvptx"; force = true)
    ```

    With `"nvptx"`, the model above crashes the compiler again on these GPUs. With `"nvvm"`, CUDA.jl
    compiles every kernel with libNVVM, on every NVIDIA GPU. To return to the automatic choice, run
    `delete_preferences!(CUDA.CUDACore, "codegen"; force = true)`.

## Try it without a GPU

Leave out `backend`, and the same algorithm runs on the CPU. This page did so to make the video:

```@example gpu
using PottsDynamics, PottsModels, CairoMakie
CairoMakie.activate!(type = "png") # hide

σ0, kinds0 = graner_glazier_state(2)                      # four copies of the 64-cell aggregate
@named gg = GranerGlazier(; lattice = size(σ0))
prob = PottsProblem(gg, [ownership => σ0, kind => kinds0], (0, 1600); seed = 1, T = Float32)
sol = solve(prob, CheckerboardCPM(); saveat = 25)
fig, ax, plt = pottsplot(sol; index = 1, figure = (; size = (420, 420)))
record(fig, "gpu_checkerboard.mp4", eachindex(sol.t); framerate = 12) do i
    plt.index = i
end
nothing # hide
```

```@raw html
<video src="../gpu_checkerboard.mp4" controls autoplay loop muted playsinline width="420"></video>
```

`CheckerboardCPM` cuts the lattice into blocks and works in all of them at once, at sites far enough
apart not to interact. It samples the same model, with kinetics close to those of `SequentialCPM`
([Kinetics](@ref manual-algorithms-checkerboard-time)). Use one algorithm throughout a study.

!!! warning "The same seed does not repeat a GPU run"
    On a GPU, or on more than one CPU thread, the outcome depends on the timing of the parallel
    work. Report statistics over replicates, not one run.

## [Run many replicates at once](@id gpu-many-replicates)

One run of a small lattice leaves most of a GPU idle. An ensemble fills it:

```julia
ens = solve(EnsembleProblem(prob), CheckerboardCPM(); backend = ROCBackend(),
    trajectories = 64, saveat = 100)
```

On ROCm, `solve` packs the replicates into batches when it can. For 160 replicates
on a 72 × 72 lattice, the batch was 12.6 times as fast as the same runs side by side, and 2.4 times as
fast as all threads of the CPU ([timings of December 2026](@ref performance-ensembles)).

!!! details "Advanced: batches, threads and AMD queues"
    **What batches by itself.** On ROCm, `solve` uses `EnsembleBatched()` when all of these hold:

    - there are at least 2 replicates of a lattice of at most 1024 blocks (256 × 256 sites with the
      default settings), or at least 16 of a larger one, up to 1448 × 1448 or 128 × 128 × 128 sites;
    - a model with explicit fields or lifecycle rules has at least 16 replicates and at most 1024
      blocks. Implicit fields and host phases do not batch by default;
    - there is no `callback`, except a [`FrameWritingCallback`](@ref manual-callbacks), also with a
      `region`;
    - `prob_func` changes only the seed and the parameter values.

    At most 512 replicates run at once, fewer on a large lattice, and more run in consecutive
    rounds. Past 1024 blocks, a round is up to four batches side by side, so start Julia with at
    least 4 threads. Every other ensemble runs with `EnsembleThreads()`: several runs at once, each on its own
    GPU queue. There are at most as many as Julia has threads, at most 16, and fewer on a large
    lattice (8 at 1024 × 1024, 1 at 256 × 256 × 256 with the default settings). On an AMD Radeon
    8060S, more at once took longer per run. NVIDIA GPUs have the same limits. On a Tesla T4 they
    were the best choice at 128 × 128 × 128, and 12 % slower than one run at a time at 1024 × 1024.

    **Choosing yourself.** Pass `EnsembleBatched()` ([experimental](@ref experimental-api)),
    `EnsembleThreads()` or `EnsembleSerial()` after the algorithm. `EnsembleBatched()` also takes
    fewer replicates, larger lattices and models with implicit fields, but then it can be slower than
    `EnsembleThreads()`. Field-heavy models with many explicit field substeps per MCS can also run
    faster with `EnsembleThreads()` or `EnsembleBatched(; batch_size = ...)` than with the default
    round size. An implicit or `QuasiSteady` field is solved once per replicate, one after
    another, and a message says so once per session. If the ensemble cannot batch, `EnsembleBatched()`
    throws an error that names the reason. On CUDA the batch is always your choice. On a Tesla T4 it
    was faster for 64 replicates of models of up to 256 × 256 sites, also with fields. It was slower
    for elongated cells at 384 × 384 and for a 128³ lattice
    ([timings](@ref performance-ensembles)). On Metal it is written but not tested. The docstring of
    [`EnsembleBatched`](@ref) has the full rules.

    **Numbers from a batch.** An explicit batch can compute a number per replicate on the GPU, such as
    the count of living cells, and end each replicate by its own rule. See
    [`CorePotts.BatchObservable`](@ref) and the keywords `observe`, `every` and `stop` of
    `EnsembleBatched`. `sol.observables` is a table that
    [`table_reduction`](@ref scans-tables) can write to disk during a large ensemble. For it, set
    `batch_size` to a multiple of the replicates in one round.

    **Several GPUs (experimental).** The keyword `devices` splits the replicates over the GPUs with
    these numbers, counted from 1:

    ```julia
    ens = solve(EnsembleProblem(prob), CheckerboardCPM(); backend = CUDABackend(),
        trajectories = 256, devices = 1:4)
    ```

    Result `i` is still replicate `i`, with the same random stream as on one GPU. Two rules apply:

    - `prob_func`, `output_func` and `rng_func` must be thread-safe, also with `EnsembleBatched()`,
      because the GPUs call them at the same time;
    - the arrays of the problem must be ordinary host arrays, since a GPU array belongs to one GPU.

    Start Julia with at least 4 threads per GPU. `devices` is [experimental](@ref experimental-api).
    It is tested with a mock backend of two devices and with one AMD GPU, but not yet on two or more
    physical GPUs. Compare a short run with the same run on one GPU first.

    **AMD queues.** Set `GPU_MAX_HW_QUEUES=8` before Julia starts:
    `GPU_MAX_HW_QUEUES=8 julia -t 16`. By default, HIP puts all queues of a process on 4 hardware
    queues. Set from Julia after `using AMDGPU`, the variable has no effect.

## Make it fast

- **Use a large lattice or many replicates.** On a small lattice, one run is often faster on the CPU
  ([timings](@ref performance)). Time your own model before you choose.
- **Save sparingly.** Each saved state is a transfer to the host. Save only the times you need, or
  reduce each run with the `output_func` of the ensemble.
- **Use fixed-step ODE solvers.** Fields, cell ODEs, divisions, links and components all run on the
  GPU. An `Adaptive` ODE solver runs on the host and transfers the state once per MCS.
