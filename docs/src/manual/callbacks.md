# [Callbacks](@id manual-callbacks)

Callbacks run your own code during a solve, as in SciML. A `DiscreteCallback(condition,
affect!)` checks `condition(u, t, integrator)` after every MCS and, when it is true, calls
`affect!(integrator)`. Inside `affect!` use the integrator's setters:

- `integrator.ps[:λ] = v` changes a parameter from the next MCS;
- `integrator[:x] = v` writes a declared variable;
- `terminate!(integrator)` stops the run;
- after writing `integrator.u` directly (for example cell kinds), call
  `derivative_discontinuity!(integrator, true)` so that frozen sites are recomputed.

`CallbackSet(cb₁, cb₂)` combines callbacks; pass them with `solve(…; callback = …)`.

A callback that fires saves the state, as in SciML. With the default `save_positions =
(true, true)`, each firing adds two saved states at that MCS: one before `affect!` and one
after it. A `saveat` time at which a callback fires is saved once, before the affect. A
callback that only records or changes a parameter usually needs no saves of its own: pass
`save_positions = (false, false)`, so the solution holds only the `saveat` states. This
matters on large lattices, where each saved state is a copy of the lattice.

```@example callbacks
using PottsDynamics
using PottsDynamics.Layouts

@potts_model Quench begin
    @kinds medium cell
    @parameters T = 15.0
    @variables tagged(cell) = 0.0
    @lattice Lattice((30, 30); neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        contacts => 8.0 * (kind != neighbor_kind)
    end
    @sweep Metropolis(; temperature = T)
end

@named quench = Quench()
op = layout(Tiling((5, 5); region = (6:25, 6:25), spacing = 1, kinds = [:cell]), quench)
prob = PottsProblem(quench, op, (0, 200); seed = 1)

cool = DiscreteCallback((u, t, integ) -> t == 50, integ -> (integ.ps[:T] = 1.0))
tag = DiscreteCallback((u, t, integ) -> t == 60, integ -> (integ[:tagged] = 1.0))
stop = DiscreteCallback((u, t, integ) -> t == 120, terminate!)
sol = solve(prob, SequentialCPM(); callback = CallbackSet(cool, tag, stop), saveat = 40)
sol.t, sol.retcode, sol[:tagged][end][1]
```

The run stopped at MCS 120 with return code `Terminated`. The `condition` sees `t` (the
MCS just completed) and `u`, a view of the state; keep conditions cheap, since they run
after every MCS.

## [End a run from the model](@id manual-terminate)

A stop condition that belongs to the model can be written in the model with `@terminate`
(experimental). It needs no callback, and it runs on the device and in a batched ensemble:

```@example callbacks
@potts_model Clearance begin
    @kinds medium cell
    @parameters left = 3.0
    @lattice Lattice((30, 30); neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 0.0, strength = 1.0)
        contacts => 8.0 * (kind != neighbor_kind)
    end
    @terminate when = count(true for c in cells(cell)) <= left
    @sweep Metropolis(; temperature = 10.0)
end

@named clearance = Clearance()
op = layout(Tiling((5, 5); region = (6:25, 6:25), spacing = 1, kinds = [:cell]), clearance)
stopped = solve(PottsProblem(clearance, op, (0, 200); seed = 1), SequentialCPM())
stopped.t[end], stopped.retcode
```

- The condition is one Boolean expression of model variables, parameters, `mcs` and folds over
  the cells. `mcs` is the number of completed MCS. A condition with a random draw, a lag,
  `Pre(…)` or a contact read (`neighbors`, `common_surface_area`, `contact_point`) is refused.
  For a draw, a lag or a contact read, write the value to a model variable in `@after_mcs` and
  test that.
- The run ends at the MCS boundary where the condition is first true, after the callbacks and
  saves of that MCS, with return code `Terminated`. The final state is saved.
- The condition is first tested after the first MCS. A run whose initial state meets it
  therefore still runs one MCS (or `check_every` MCS).
- A run that fails in the same MCS ends with the code of the failure, such as `Failure` for a
  cell with too many neighbors, not with `Terminated`.
- `@terminate when = cond, check_every = 10` tests the condition every 10 MCS. Each test reads
  one flag back from the device, so a larger `check_every` can make a GPU run faster.
- A model can have more than one `@terminate`, and `@extend` keeps those of the base model. The
  run ends when one of them is true. In a batch, each trajectory ends at its own MCS.

## Write frames to disk

`FrameWritingCallback` writes states to disk while the run continues. Use it for long or
large runs whose saved states do not fit in memory:

```julia
using JLD2   # loads the file writer

cb = FrameWritingCallback(FrameFile("run_frames"); saveat = 10)
solve(prob, SequentialCPM(); callback = cb, save_everystep = false)

frames = PottsFrames("run_frames"; prob)
frames.t            # the MCS of each frame: [0, 10, 20, …]
frames(50)          # the state at MCS 50
frames[end]         # the last frame
close(frames)
```

The callback does not change what the solution saves. Pass `save_everystep = false` or
`saveat` to the solve, so that the states are on disk only. `PottsFrames` reads one frame at
a time, when you index it. `pottsplot(frames; index = i)` draws one frame, so a
[video](@ref manual-plotting-videos) of the run also reads one frame at a time.

Put `FrameWritingCallback` first in a `CallbackSet`, so that it writes the state before
other callbacks change it. A `FrameFile` holds one run. A second run with the same callback
is refused, and so is a second `FrameFile` at a path that is being written. In an
ensemble, make the callback in `prob_func`, with a path for each trajectory:

```julia
frames_of(prob, ctx) = remake(prob; callback =
    FrameWritingCallback(FrameFile("run_$(ctx.sim_id)"); saveat = 100))
ens = EnsembleProblem(prob; prob_func = frames_of)
```

The same code works with every ensemble algorithm and with `devices`. It is the only
callback that [`EnsembleBatched`](@ref) accepts. A batch copies the frames of all its
trajectories together into two shared host buffers, each about as large as all their states
together. If the host memory is short, give `solve` a smaller `batch_size`, or write fewer
arrays with `save_idxs` or fewer sites with `region` (below). Each `FrameFile` keeps one file open during its run, so a batch of
512 trajectories holds about 512 open files, and `N` devices about `N × 512`: check the limit
of your system (`ulimit -n`).

To write only some of the sites, give `region`: one index, range or `:` per lattice axis.
Only these sites are copied from the device and written:

```julia
FrameWritingCallback(FrameFile("plane"); saveat = 10, region = (:, :, 256))
FrameWritingCallback(FrameFile("coarse"); saveat = 100, region = (1:4:512, 1:4:512, 1:4:512))
```

`region` cuts `ownership`, the site arrays and their history. Cell arrays are written whole.
Such a frame is an excerpt and cannot restart a run. A step larger than 1 can skip thin
cells, so do not measure volumes or contacts on it. Read these frames without `prob`: the
plots refuse frames whose size is not that of the problem's lattice.

`region` works with every ensemble algorithm. In a batch, the shared host buffers then hold only
the regions, and each trajectory can have its own. A batch copies the arrays of a region one by
one, so for hundreds of trajectories also select the arrays that you need, for example
`save_idxs = [:ownership]`.

The frames do not record their `region`. Record it yourself (the number of the plane, or the
first site and the step of each axis), above all if you open the frames in an external
viewer: it takes the sites of a frame for neighbors. This holds for `ZarrFrames` (below) too:
the scale in its metadata stays 1, and the axes that remain are named `x`, `y` and `z` in order.
`VTKFrames` takes the `spacing` and `origin` of the region as keywords.

`FrameFile` writes a directory of segment files and closes a segment every `checkpoint`
frames (default 10). If the process is killed (out of memory, a GPU reset, `SIGKILL`), the
closed segments stay readable. The run then loses at most `checkpoint` + 2 frames: the
segment that was open or closing, and the frames in the buffers. `PottsFrames` skips an unreadable last segment with a
warning. An operating system crash can also lose data that was not yet on the disk.

### Write Zarr for other programs

`ZarrFrames` (experimental) writes the same frames as a Zarr group: compressed arrays that
Python, image viewers and other programs can read. Use it to share a run, or to read parts
of large 3D frames:

```julia
using ZarrCore, ZarrZstd   # or: using Zarr

cb = FrameWritingCallback(ZarrFrames("run.zarr"); saveat = 10)
solve(prob, SequentialCPM(); callback = cb, save_everystep = false)

frames = PottsFrames("run.zarr"; prob)     # reads and plots as before
σ = zopen("run.zarr")["ownership"]         # the axes are (x, y, t), or (x, y, z, t) in 3D
σ[1:50, 1:50, 3]                           # reads only the chunks that hold these sites
```

The group follows OME-Zarr 0.5, with the ownership array as a label image. A killed run
keeps every committed frame, and `PottsFrames` reads up to the last one. A large frame is
split into chunks (`chunks`), which all threads of Julia compress. `FrameFile` stores the
exact Julia types of any state and stays the default choice for your own runs.

### Write images for ParaView and Fiji

`VTKFrames` and `TiffFrames` (experimental) write each frame as images with one value per site:
`ownership`, the site arrays, and the cell arrays that you name in `cells` (by default `kind`),
with the value of each site's owner.

```julia
using WriteVTK
cb = FrameWritingCallback(VTKFrames("run_vtk"; cells = [:kind, :volume]); saveat = 10)
# open run_vtk/frames.pvd in ParaView: its time is the MCS

using TiffImages
cb = FrameWritingCallback(TiffFrames("run_tiff"); saveat = 10)
# open the folder run_tiff/ownership in Fiji with File › Import › Image Sequence
```

| Writer | Holds | Read back |
|:---|:---|:---|
| `FrameFile` | the whole state, in its Julia types | `PottsFrames` |
| `ZarrFrames` | every array of numbers | `PottsFrames`, Python, OME-Zarr readers |
| `VTKFrames` | one value per site | ParaView; `PottsFrames` gives only the times |
| `TiffFrames` | one value per site | `PottsFrames` (`ownership` and site arrays), Fiji |

- **What is missing.** Site arrays on another grid (coarse fields) are left out with a warning.
  Model arrays, the history and the other cell arrays are left out without one. Such frames
  cannot restart a run. To keep the whole state too, put two callbacks in a `CallbackSet`.
- **Cell numbers in TIFF.** `TiffFrames` writes them as 16-bit numbers and stops with an error
  above 65535. A run with room for more cells warns at its start. Then pass `labels = Int32`.
- **`y` in TIFF.** Image programs draw `y` downward, so an image is the plot of the state upside
  down. `permutedims` turns a loaded image into an array `[x, y]`, as `PottsFrames` does.
- **One directory per format.** Every built-in writer refuses a directory that holds the frames of
  another one. A new run of `VTKFrames` or `TiffFrames` at the path of an earlier run removes only
  that run's files.
- **Killed runs.** Both keep every frame that `frames.csv` in the directory lists, with its MCS.

!!! details "How the writer works"
    At each frame time the callback starts a copy of the state into one of two reused host
    buffers. The buffers are pinned on ROCm and, for arrays of 64 KiB or more, on CUDA.
    They are not pinned on Metal. The GPU package decides whether the solve waits for the
    copy. A writer task writes the buffers to disk, so the solve waits for the disk only
    when both buffers are still in use. Start Julia with 2 or more threads (`julia -t 2`),
    so that the writer task runs beside the solve. On a 2016² lattice on ROCm, frames every
    10 MCS cost about 7 % of the run time over 20000 MCS (31.5 GiB written), and memory
    stays flat.

    A write error stops the run at the next frame or at the end of the solve, as a
    `FrameWriteError`. After a normal finish, an error or an interrupt, the last segment
    is closed, and the directory holds every frame written before the stop. If you drive
    the integrator by hand, the frames are complete after `solve!(integ)`; to stop early,
    call `terminate!(integ)` and then `solve!(integ)`. `save_idxs = [:ownership]` writes
    only the ownership array.

    To write another format, subtype `AbstractFrameWriter` and add methods for
    `open_frames!`, `write_frame!` and `close`. To read it with `PottsFrames`, add
    `frame_times` and `read_frame`.
