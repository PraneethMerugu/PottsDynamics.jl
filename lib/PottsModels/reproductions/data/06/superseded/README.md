# Superseded: `uniform-2026-12-29`

This record is not evidence for the current model. Its runs drew the new cell ID of an attempt
uniformly from all neighbors. The paper draws from the unlike neighbors only (p. 3886). A review
found this on 2026-12-29, and the runs were repeated.

- **Protocol and runner:** `scripts/protocol.jl`, `run.jl` and `onset.jl` at commit `daa5f6ce7`,
  the commit of the runs.
- **Analysis:** `scripts/analyze.jl` at commit `2a395e070`. It was changed after the runs: a `kind`
  column, the order of the columns, and the machine entry of the provenance. The values are the
  same. `[scripts_sha256]` in `provenance.toml` has the hash of the changed file, which made the
  tables.
- **Model source:** changed after the runs, in commit `2c251d3ba`, to remove a boxed capture that
  JET reported. The old and the new source gave the same final state bit for bit in four runs of
  20 MCS on 40³ sites, all on the CPU with one thread: `SequentialCPM` in Float64 and
  `CheckerboardCPM` in Float32, each with the defaults and with `α = 2`, `θ = 0.9`. This was not
  checked on the ROCm device that made the record.
- **Hashes:** the rows `scripts/...` and `src/jiang.jl` of `[sha256]` were added on 2026-12-30, after
  the runs. They are the hashes of the files at `daa5f6ce7`, from the git history. For
  `analyze.jl` this is the version before the change above. `onset.jl` is still the same. The
  others have changed since: the second protocol replaced `protocol.jl`, `run.jl` and
  `analyze.jl`, and `src/jiang.jl` got the unlike draw and new values of `T_m` and `γ`.
- **Parameters:** `ε = 0.3`, chosen from three founders under the uniform draw.
- **Result:** printed parameters 8 of 23 rows pass and 15 fail.

The uniform draw is still available for one solve, as
`CheckerboardCPM(; proposal = NeighborOrder(1))`.
