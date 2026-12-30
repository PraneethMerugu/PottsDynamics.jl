# Superseded: `uniform-2026-12-29`

This record is not evidence for the current model. Its runs drew the new cell ID of an attempt
uniformly from all neighbors. The paper draws from the unlike neighbors only (p. 3886). A review
found this on 2026-12-29, and the runs were repeated.

- **Protocol and runner:** `scripts/protocol.jl`, `run.jl` and `onset.jl` at commit `daa5f6ce7`,
  the commit of the runs.
- **Analysis:** `scripts/analyze.jl` at commit `2a395e070`. It was changed after the runs: a `kind`
  column, the order of the columns, and the machine entry of the provenance. The values are the
  same. The hash in `provenance.toml` is that of the changed file.
- **Model source:** changed after the runs, in commit `2c251d3ba`, to remove a boxed capture that
  JET reported. The old and the new source gave the same final state bit for bit in four runs of
  20 MCS on 40³ sites, all on the CPU with one thread: `SequentialCPM` in Float64 and
  `CheckerboardCPM` in Float32, each with the defaults and with `α = 2`, `θ = 0.9`. This was not
  checked on the ROCm device that made the record.
- **Parameters:** `ε = 0.3`, chosen from three founders under the uniform draw.
- **Result:** printed parameters 8 of 23 rows pass and 15 fail.

The uniform draw is still available for one solve, as
`CheckerboardCPM(; proposal = NeighborOrder(1))`.
