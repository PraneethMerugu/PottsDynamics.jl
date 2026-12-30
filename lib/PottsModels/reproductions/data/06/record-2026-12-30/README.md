# `record-2026-12-30`

The current record of Model 06, made at commit `6d3909d7f`. The page
`reproductions/06_jiang2005.jl` reports it.

## Correction to `scripts/protocol.jl`

The head of the protocol lists what was known before the runs. It misreports two results of a
reviewer. The file is not edited, because its hash is part of this record.

- **The run with `ε = 0.5`** drew the copies from all neighbors. The protocol says that it used
  the unlike draw.
- **The volume check against the birth volume** (fewer cells at rest early on) was also tested
  with the draw from all neighbors. The protocol does not say so for this result alone.

Both were known before these runs, so the runs are still not blind. The error changes no arm,
target, tolerance or value.

## Hashes

On 2026-12-30, after the runs, the rows `scripts/...` and `src/jiang.jl` were added to `[sha256]`
in `provenance.toml`. They are the hashes of these files at `6d3909d7f`, from the git history.
`[scripts_sha256]` was written by `analyze.jl` and has the same hashes of the scripts.
