# [Choosing an algorithm](@id manual-algorithms)

`solve(prob, alg)` runs a model with one of these algorithms:

| Algorithm | Runs on | Use it for |
|:---|:---|:---|
| `SequentialCPM()` | CPU | the reference: the classic CPM, one copy attempt after another |
| `SequentialCPM(; skip_interior = true)` | CPU | the same results in distribution, faster when most of the lattice is medium or cell interior |
| `CheckerboardCPM()` | CPU and GPU | GPUs and large lattices: many copy attempts at once, with [close kinetics](@ref manual-algorithms-checkerboard-time) |

They sample the same model: the same energy, constraints, acceptance law and proposal neighborhood.
Here each one runs a few cells on an open lattice:

```@example boundary
using PottsDynamics
using PottsDynamics.Layouts

@potts_model Dilute begin
    @kinds medium cell
    @lattice Lattice((60, 60); neighborhood = Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        contacts => 8.0 * (kind != neighbor_kind)
    end
    @sweep Metropolis(; temperature = 8.0)
end
@named dilute = Dilute()
op = layout(Tiling((5, 5); region = (21:40, 21:40), spacing = 5, kinds = [:cell]), dilute)
prob = PottsProblem(dilute, op, (0, 20); seed = 1)

runs = (
    sequential = solve(prob, SequentialCPM(); save_everystep = false),
    skipping = solve(prob, SequentialCPM(; skip_interior = true); save_everystep = false),
    checkerboard = solve(prob, CheckerboardCPM(); save_everystep = false),
)
map(sol -> (attempts = sol.stats.attempts, accepted = sol.stats.accepted), runs)
```

Compare the accepted counts, which are random. [Performance](@ref performance) has timings.

Each algorithm takes two keywords. `proposal` and `acceptance` replace the model's proposal
neighborhood and acceptance law for one solve ([Proposal laws](@ref manual-algorithms-proposal-laws)).

## Skipping the interior: `skip_interior = true`

Most attempts on an open lattice change nothing: the target and all its neighbors belong to the same
cell or to the medium. With `skip_interior = true`, `SequentialCPM` draws only from the **boundary
sites**, the mobile sites with a mobile proposal neighbor of another owner. It draws the number of
skipped attempts from its exact law.

- **Time means the same.** One MCS is still one attempt per mobile site, and
  `sol.stats.attempts` counts the skipped ones. Drives, equations, updates and lifecycle rules see
  the same clock.
- **The results are equal in distribution, not bit for bit.** One seed gives a different run
  with each setting, with the same statistics. Each setting repeats its own run from its seed. A run continued from a checkpoint is also equal in distribution.
- **When it helps.** Use it for a colony that grows from one cell, or a few cells on a large lattice. The
  fewer boundary sites, the larger the speed-up: [2.8 and 4.4 times](@ref performance-skip-interior) in
  two timings. A study defined on `SequentialCPM()` can switch
  to it and keep its targets.

## [How `CheckerboardCPM` works](@id manual-algorithms-checkerboard)

The lattice is cut into blocks, and each block into sub-regions. A **phase** activates the same
sub-region in every block. One work item per block makes its attempts there, one after another, and
commits each accepted copy at once. The active sub-regions are far enough apart that their copies
never read or write each other's sites:

![The block layout: 3 × 3 blocks, each of 3 × 3 sub-regions 2 sites wide; the active sub-region is the same in every block](../assets/checkerboard-layout.svg)

Each MCS draws `parts^d` phases at random, so every site is a target once per MCS on average. This is
the scheme of Sultan et al. (arXiv 2312.09317).

| Keyword | Default | Meaning |
|:---|:---|:---|
| `parts` | 8 in 2D, 4 in 3D (64 phases per MCS); more for a model with a wide read | sub-regions per block along each axis; more parts put fewer copies in flight at once |
| `region` | 1 | the side of a sub-region, in sites |
| `switches` | 1 | phases per sub-region per MCS; each makes 1/`switches` of the sub-region's attempts |

The spacing between active sub-regions is `(parts - 1) · region`. By default it covers everything that
a copy reads and writes around its target: in energies, drives, constraints, `@on_copy` updates and
the temperature. Where 8 or 4 `parts` are too few for that distance, the default takes more `parts`
and keeps `region = 1`, because a wider `region` slows the kinetics.

**On a small lattice, a wide read leaves no parallelism.** When the distance is at least half the
longest axis, the whole lattice is one block, and its attempts run one after another. On the CPU,
`SequentialCPM()` is then the better choice.

!!! details "What sets the default `parts`"
    - The spacing must be at least the distance that a copy reads and writes. The defaults 8 and 4
      cover a distance of up to 7 sites in 2D and 3 in 3D. For a larger distance, `parts` is the
      smallest even number above it. A contact radius of 8 in 2D gives `parts = 10`.
    - A sweep split by `repeat(n, …)` in `@schedule` (see [the order of one MCS](@ref manual-schedule))
      raises `parts` further, until `n` divides the phases of the MCS (`parts^d · switches`, times the
      model's `attempts`). At a distance of 8 in 2D, `repeat(3, …)` gives `parts = 12`, and 10 with
      `switches = 3`.
    - An MCS has fewer than 2^16 phases, with `switches` and the model's `attempts` counted. Where the
      larger `parts` would reach that limit, `parts` stays at 8 or 4 and `region` grows instead. The
      kinetics are then slower than those of `SequentialCPM`: in our droplet test with `region = 2`,
      relaxation took 19 % longer in 2D and 25 % longer in 3D. At this limit `region` is much wider (37
      in 2D), which we have not measured.
    - `region = 1` is exact where `parts` divides the axis. Otherwise some sub-regions are one site
      wider. On a lattice only two or three times as long as `parts`, that can be a large share of
      them, and we have not measured the kinetics there.
    - An explicit `parts` alone gives the smallest `region` that covers the distance. An explicit
      `region` alone keeps 8 or 4 `parts`, and `init` throws an error if they do not cover it.
    - An `@on_copy` neighbor write (`(x[n] ~ … for n in R(target))`, see
      [Updates](@ref manual-updates)) adds the radius of `R`. The spacing then covers the read plus
      the write distance, and at least twice the write distance.
    - A `contacts(r)` fold widens the spacing wherever the fold is read, because every copy updates
      its counts.
    - The window of a windowed `Global` connectivity rule counts.
    - A neighborhood that is read only between sweeps does not count: division and link rules,
      `@before_mcs` and `@after_mcs` updates, cell ODEs, `@observed` quantities.

!!! details "How a phase runs on a GPU and on CPU threads"
    - **No locks.** Two copies of one phase can change the same cell. Its volume and other totals
      change by atomic adds and stay exact, and each copy reads them as they are at that moment.
      The same holds for the other cells a copy depends on, such as link partners.
    - **Whole-cell searches.** A copy whose decision needs one (a `Global` connectivity rule without
      a window, or `pieces` where the local test cannot decide) waits until its phase ends. One work
      item then decides these copies in turn.
    - **One launch per MCS.** On a GPU, a lattice of at most 640 blocks that fits in one workgroup
      runs all phases of an MCS in one kernel. Larger lattices launch once per phase, and so do
      models with whole-cell searches.
    - **Small lattices.** With fewer than 256 blocks, a phase leaves the GPU mostly idle, and
      PottsDynamics warns once.
    - **CPU threads.** Each phase is split into groups of 256 blocks over the Julia threads, and waits
      for the slowest one. Start Julia with fewer threads than free CPUs.

## [Kinetics of `CheckerboardCPM`](@id manual-algorithms-checkerboard-time)

**With the default `parts`, the kinetics match those of `SequentialCPM` in our checks, with one
exception.** An Act cell with weak activity (λ_act = 100) moves up to 6 % faster, and
about 1 % faster at λ_act = 300.

The checks cover foam coarsening, cell sorting, the relaxation of a compressed chain, a growing
monolayer, Akeeb invasion at three parameter points, a 3D epithelial sheet and the persistence of an Act cell.
They are statistical comparisons, and match means within their resolution. If your model differs from
these, compare the two algorithms on your own measurement.

- **Fewer `parts` are faster and less close.** They put more copies in flight at once. Copies of the
  same cell then more often read its totals from before each other's commit.
- **No side is favored on an evenly divided axis.** On the CPU, the blocks of a phase run
  one after another on each thread, and the first ones act on a cell's totals before the
  others. PottsDynamics draws the direction of this order along each axis for each phase,
  so the order does not push a growing or crawling cell to one side.
- **An unevenly divided axis can push a cell.** An axis whose length is not a multiple of
  `parts · region` (usually 8 sites in 2D and 4 in 3D) has sub-regions of two widths. A
  growing cell that lies across the border between them can drift along that axis, on the
  CPU and on a GPU. If direction matters in your model, choose lengths that are multiples,
  or use `SequentialCPM`.
- **One thread repeats a run.** On one Julia thread, the same seed gives the same run on the same
  machine. With more threads, or on a GPU, the outcome depends on the timing of the work items.
- **The energy account can be slightly off.** `stats.accepted_energy_change` is exact on the CPU with
  one Julia thread or with at most 256 blocks. Otherwise it can differ a little from the change of the
  energy.

## [Proposal laws and the Hastings correction](@id manual-algorithms-proposal-laws)

The proposal law draws the source of a copy at a target site `t`:

| Law | The source of a copy at `t` |
|:---|:---|
| a neighborhood, such as `VonNeumann(1)` (the default) | a uniformly drawn neighbor of `t` in the neighborhood; a neighbor in the cell of `t`, a frozen one or one off the lattice ends the attempt |
| `UnlikeNeighbor(VonNeumann(1))` | a uniformly drawn neighbor of `t` in another cell, mobile and on the lattice; with none, the attempt ends |

Set the law in the model, `@neighborhoods proposal = UnlikeNeighbor(Moore(1))`, or for one
solve, `SequentialCPM(; proposal = UnlikeNeighbor(Moore(1)))`. An attempt that ends still
counts, so one MCS is `attempts · N` attempts under both laws. Under `UnlikeNeighbor`, fewer
attempts end, so more copies are proposed per MCS and the kinetics per MCS are faster.

Neither law is symmetric: the probability to propose a copy differs from the probability
to propose its reverse. So `Metropolis` and `Barker` do not sample the Boltzmann law
exactly. `MetropolisHastings()` corrects this. It accepts a copy with probability
``\min(1, R\, e^{-(\Delta H - \varepsilon)/T})``, where ``R`` is the probability to propose
the reverse copy divided by the probability to propose the copy. At the target, let ``m``
be its mobile proposal neighbors on the lattice, ``n_a`` those in its old cell and ``n_b``
those in the new one:

- the uniform law: ``R = n_a / n_b``;
- `UnlikeNeighbor`: ``R = n_a (m - n_a) / (n_b (m - n_b))``.

When ``n_a = 0``, the reverse copy cannot be proposed, so ``R = 0`` and the copy is refused.
A cell therefore never loses a site that has no proposal neighbor in the same cell, such
as its last site.

The correction is an algorithm choice: `SequentialCPM(; acceptance = MetropolisHastings())`
or `CheckerboardCPM(; acceptance = MetropolisHastings())`, on every backend and with
`skip_interior = true`. Each phase of `CheckerboardCPM` keeps the Boltzmann law, so the
checkerboard samples it too. Use the correction when equilibrium statistics matter. For a
reproduction, keep the law of the paper: published CPM models use uncorrected Metropolis,
and their kinetics are defined by it.

The size of the bias depends on the model. On a 3 × 3 lattice with three cells, where each site is a
neighbor of every other, the law of plain Metropolis is 0.33 (uniform law) and 0.20
(`UnlikeNeighbor`) from the Boltzmann law in total variation. The corrected runs match it.

```@example laws
using PottsDynamics
using PottsDynamics.Layouts

@potts_model Unlike begin
    @kinds medium cell
    @lattice Lattice((40, 40); neighborhood = Moore(1))
    @neighborhoods proposal = UnlikeNeighbor(Moore(1))
    @energy begin
        Volume(cell; target = 25.0, strength = 1.0)
        contacts => 6.0 * (kind != neighbor_kind)
    end
    @sweep Metropolis(; temperature = 8.0, attempts = 2)
end
@named unlike = Unlike()
prob = PottsProblem(
    unlike, layout(Tiling((5, 5); region = (11:30, 11:30), kinds = [:cell]), unlike),
    (0, 20)
)
sol = solve(prob, SequentialCPM(; acceptance = MetropolisHastings()); save_everystep = false)
sol.stats.attempts == 20 * 2 * 40^2     # 2 attempts per site in each of 20 MCS
```

## Limits

- `SequentialCPM` runs on the CPU only, with or without `skip_interior`. Another `backend` is an
  `ArgumentError`.
- `CheckerboardCPM` has no `skip_interior`: an attempt at an interior site already ends after two
  reads.
- `skip_interior = true` checks the whole state once per MCS for writes from outside the sweep. On a
  nearly empty lattice this is a visible part of the cost.
- A `region` that is too small for the model is an error.

## Lattices of 2³¹ sites and more

Site indices are 64-bit where the lattice needs it, from about 1291³ sites. Smaller lattices keep
their 32-bit indices and their speed. The index arithmetic is tested up to 2048³ sites. No complete
run at 1024³ sites or more has been made yet.

These limits stay, and each is an `ArgumentError` when the problem or the run is built:

- An implicit field solver takes at most 2³¹ − 2 sites. Use `ExplicitEuler` on a larger lattice.
- On ROCm, a site update or another phase with one work item per site takes at most 2³² − 1024
  sites (1625³ fits). The copy sweep has no such limit.
- A cell or a cluster has at most 2³¹ − 1 sites in the initial state. A cell that grows past this
  number during a run is not detected.

A site index stored in a variable has the variable's number type. `Float32`, the default on a
device, holds site indices exactly only up to 2²⁴ (256³ sites). To read a value at a picked site,
write `x[argmax(…)]` in one expression, or build the problem with `T = Float64`.

Memory is the practical limit. The cell numbers of 2048³ sites take 34.4 GB, and each `Float32`
field takes the same again.
