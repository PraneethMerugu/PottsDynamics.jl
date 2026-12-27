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
| NVIDIA (CUDA) | [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) | `CUDABackend()` | tested once on an L4, not in CI |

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
    - there is no `callback`;
    - `prob_func` changes only the seed and the parameter values.

    At most 512 replicates run at once, fewer on a large lattice, and more run in consecutive
    rounds. Past 1024 blocks, a round is up to four batches side by side, so start Julia with at
    least 4 threads. Every other ensemble runs with `EnsembleThreads()`: several runs at once, each on its own
    GPU queue. There are at most as many as Julia has threads, at most 16, and fewer on a large
    lattice (8 at 1024 × 1024, 1 at 256 × 256 × 256 with the default settings). On an AMD Radeon
    8060S, more at once took longer per run. Other GPUs have the same limits, not measured yet.

    **Choosing yourself.** Pass `EnsembleBatched()` ([experimental](@ref experimental-api)),
    `EnsembleThreads()` or `EnsembleSerial()` after the algorithm. `EnsembleBatched()` also takes
    fewer replicates, larger lattices and models with implicit fields, but then it can be slower than
    `EnsembleThreads()`. If it cannot batch, it throws an error that names the reason. On CUDA the batch
    is always your choice: it was tested on one NVIDIA L4, and models with fields can run faster there
    with `EnsembleThreads()`. On Metal it is written but not tested. The docstring of
    [`EnsembleBatched`](@ref) has the full rules.

    **Numbers from a batch.** An explicit batch can compute a number per replicate on the GPU, such as
    the count of living cells, and end each replicate by its own rule. See
    [`CorePotts.BatchObservable`](@ref) and the keywords `observe`, `every` and `stop` of
    `EnsembleBatched`.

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
