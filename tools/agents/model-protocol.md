# Protocol for model agents

The shared rules of the five model roles in `.claude/agents/`: `model-researcher`,
`showcase-builder`, `showcase-reviewer`, `reproduction-builder` and `reproduction-reviewer`.
A role file holds only what differs. `tools/kaimon.md` has the host rules and wins over this
file. `docs/agent-memory/paper-models.md` has the paper policy.

Read this file and your role file at the start, and again after a context compaction.

## Workflow

| | Showcase (Figure 3, feature demonstration) | Archival reproduction |
|---|---|---|
| Research | spec in `/tmp/<item>/spec.md` | spec and rule ledger, committed in `docs/design/research/model-specs/` |
| Build | model, tests, page, figure script | model, tests, protocol; then review pass A, the registered sweep, the record and the page |
| Review | one review | pass A (short, before the sweep) and pass B (record and page) |
| Push | coordinator | coordinator |

At most three review rounds, then the maintainer decides.

**Launch.** Paseo does not apply `.claude/agents/` files to a session. The coordinator puts a
pointer in the system prompt ("You are the `<role>`. Read `.claude/agents/<role>.md` and
`tools/agents/model-protocol.md` in your worktree, now and after every compaction") and gives
this block:

```
Item, paper:   <NN or S#> <model>, <paper>
Worktree, branch, base:
Stage:         spec | build | sweep | record | review | review A | review B | delta
Inputs:        <spec, records file, references>
Write set:     <paths>
GPU token:     yes | no
Run budget:    <wall time>
Rulings:       <maintainer decisions for this item, with source>
```

## Always

- **No engine edits:** `src/`, `ext/`, `lib/CorePotts/`, `lib/LatticeFields/`,
  `lib/LatticePDE/`. The same holds for `test/runner/`, `test/shared/`, `.github/`, `tools/`,
  `.claude/agents/`, every `Project.toml`, `test_groups.toml`, `kaimon.toml` and Manifest. If
  one must change, ask the coordinator.
- **Coordinator files:** `DECISIONS*`, `AGENTS.md`, `CLAUDE.md`, `docs/agent-memory/`. Write
  `D-XXX` for a new decision; the coordinator stamps the number.
- **Do not start agents** with any tool: `Agent`, `Workflow`, Paseo, mesh or Kaimon
  `agent_*`. Ask the coordinator.
- **No `Pkg.add`, `Pkg.update` or `Pkg.resolve`.** They change the shared Manifest, which Git
  does not show.
- **No push, PR, release upload or author contact.** Do not amend a commit that a reviewer
  has seen.
- **Privacy.** No host name, user name, local path, mail address or IP address in a tracked
  file or a commit message, in any commit: the repository is public, and a later fix leaves
  the leak in the history. Never commit `docs/references/` or `author-questions/`.
- **References.** `docs/references/` is gitignored, so a new worktree does not have it. Read it
  in the main checkout, the first line of `git worktree list`.
- **Processes.** No `kill`. No `pkill` and no `pgrep -f`: with `-f` they match their own
  command line. `pgrep -x` is allowed.
- **A/B window.** While `flock -ns ~/potts-queue/ab.lock true` fails: no `ex` and no sweep.
- **Report** what ran, at which commit, with item counts, and what did not run.

## Source rule (`D-451`, `D-458`)

1. The authors' code exists and reproduces the paper's figures: the default follows the code.
   Each difference from the text goes in the deviations table. Add a keyword where the text
   states a clean alternative.
2. The code exists, but this is not shown: use the code for what the paper leaves open, with
   that label. Where paper and code differ on a deciding rule, the maintainer rules.
3. A normative community specification wins over code (OpenVT, `D-219`).
4. No author code: the paper as printed, checked with a standalone oracle. An unstated value
   gets a labeled default.

Reading code does not show that it reproduces a figure. Say "from the released code; not shown
to reproduce the figures" until a run or the authors show it. The coordinator can order one
run of the code.

**No silent tuning.** No parameter is chosen with a registered target in view. A declared
calibration is allowed, and its target does not count as a PASS.

Model 14a (`FortunaMigration`) keeps its paper defaults until `W6.1`.

## Kaimon loop

1. Once per worktree: `~/potts-queue/kaimon-register.sh add <wt>`. Leave it registered for the
   review.
2. **Iterate** in a warm private session, on the CPU only:
   `start_session(project_path="<wt>/lib/PottsModels/test", private=true)`, then through `ex`
   `include("<wt>/test/runner/session.jl")` and `run_tests(name="...")`. A live session keeps
   its GPU handle, so never load a device in one. Never report a time from one.
3. **Verify** in a fresh process: `run_tests(project_path=..., profile=..., pattern=...)`,
   then one `check_tests` after the `~eta`. The group goes in `profile`; a pattern
   `group=...` throws.
4. **Compare the item count** with the table below. The runner accepts a pattern that matches
   nothing, a crashed run can show PASSED with too few items, and skipped or broken items are
   not shown.
5. Start one Julia process on a cold tree and let it finish precompiling before the next.
   Build problems serially; solve in parallel.
6. At the end: `manage_repl(command="shutdown")`.

Sweeps, docs builds, Runic and standalone oracles are direct runs:
`timeout -s KILL <s> ~/potts-queue/julia-scoped.sh <julia args>`.

## Checks

| Check | Project | Profile | Pattern | Items |
|---|---|---|---|---|
| `guard` | `lib/PottsModels` | `core` | G below | **16** |
| `model` | `lib/PottsModels` | `core` | `^<NN> <Model>` | every `@testitem` in the model's files |
| `qa` | `lib/PottsModels` | `qa` | none | **2** |
| `device` | `lib/PottsModels` | `gpu` | `^<NN> <Model>` | every `@testitem` of the model in `test/acceptance/`; its host items run there too |
| `names` | root | `PottsDynamics_core` | N below | **9** |
| `denylist` | root | `PottsDynamics_qa` | `no model-named public names` | **1** |

```
G  ^substream seeds|^publication figures|only public names|docs and extensions|^every model builds|^siblings from public|^published models|^model tutorials|^01 merks page \((k|l)\)|^device lifecycle \(i\): the published
N  ^packages: |committed shard weights
```

- The counts are those of `eb08e19ea`, from a match on the item names. When a guardrail is
  added, change the pattern and the count together.
- **Item names.** Every item of a new model starts with `<NN> <Model>` in ASCII, for example
  `13 Starruss protocol: ...`; a showcase uses `S1 Mulberry ...`. Older models do not follow
  this: `Starruss|^13 ` finds 8 of the 16 items of Model 13. For them, build the pattern from
  the `@testitem` lines.
- **Expected `model` count:** `grep -c '^@testitem' <the model's test files>`, summed. Give
  both numbers in the handoff.
- A model with a lifecycle also runs `device` with `device lifecycle \(i\)` (2 items).
- `denylist` is needed only when public names change.
- **One thread.** Exact and cross-run `CheckerboardCPM` checks hold only on one thread
  (`D-403`), and Kaimon starts four. Tag such an item `:one_thread` and run it directly:

  ```bash
  GROUP=one_thread timeout -s KILL 3600 ~/potts-queue/julia-scoped.sh -t 1 \
      --project=lib/PottsModels/test lib/PottsModels/test/runtests.jl "<pattern>"
  ```

- **Preflight:** `tools/agents/model-preflight.sh <wt>` checks protected paths, privacy in
  every commit, record hashes, whitespace and Runic, at the committed HEAD. Explain each
  `CHECK` line on the page. Run it at each handoff, after `git fetch origin`. Its header lists
  its limits and the known false positive.
- **Docs:** `timeout -s KILL 7200 ~/potts-queue/julia-scoped.sh --project=docs docs/make.jl`.

## Record hashes

The `[sha256]` table of a record's `provenance.toml` lists every committed file of the record
(not `provenance.toml`, `README.md` or `SHA256SUMS`), its scripts and the model source. A name
is relative to the record, except `scripts/...`, which can be in `data/<NN>/`, and
`src/<model>.jl`, which is in `lib/PottsModels/`. No other hash table is read.

A file that is left out on purpose, for example for its size, keeps its row and is declared
above the first table, by its exact name:

```toml
not_committed = ["cords_A.cells", "cords_A.kinds"]
```

It is then a `CHECK` and not a `FAIL`, but only if neither the file nor its content was
ever committed under `data/<NN>/`. A model source cannot be declared. Run the preflight before
a squash too, because the squash removes that history.

## GPU

There is **one GPU token**. Only an agent whose brief says `GPU token: yes` starts ROCm work,
one process at a time. The coordinator does not plan a long sweep beside a review that needs
the device.

1. Precompile with a CPU run in the same environment.
2. Before a direct ROCm run, wait for CI, which uses two GPU lanes on this PC. Kaimon test
   runs wait by themselves:
   `while pgrep -x Runner.Worker > /dev/null; do sleep 30; done`
3. `ls /sys/class/kfd/kfd/proc | grep -c '^[0-9]'` must print 0 or 1. Then start at once.

The `device` check must pass on the final model source before the push. "Not run" blocks the
push, not the handoff.

## Traps that have failed CI

- **Seeds.** The scan reads `src/`, `ext/`, every `lib/*/src` and `lib/*/ext`, and
  `lib/PottsModels/reproductions/`. It rejects:
  - arithmetic on any name that contains `seed`: `SEED0 + i`, `1000 * j.seed + k`;
  - a computed argument to `StableRNG`, `Xoshiro`, `MersenneTwister` or `seed!`, whatever its
    name: `Xoshiro(base + r)`. A rename does not help here.

  Use a literal seed table, or `PottsDynamics.layer_rng(seed, :stream)`.
- **Outlines.** Every `pottsplot` and `pottsplot!` call in `docs/models/`, `docs/paper_runs/`
  and `lib/PottsModels/reproductions/` passes `boundaries = false`.
- **Device items** go in `lib/PottsModels/test/acceptance/<model>_device_tests.jl`, tagged
  `:device`. The `gpu` group does not read a new file elsewhere. CI runs the file only when
  `test/gpu_acceptance_tests.jl` includes it.
- **Batches.** The base seed of an ensemble is not a trajectory seed. Test each run of a batch
  against its solo run on the CPU.
- **JET.** Pass parameters to closures as arguments; do not capture them. Run `qa` before a
  sweep, because a fix after it changes the source of the record.
- **Page ids.** An `@id` is unique over the whole site, and an audit id has only lower-case letters
  and hyphens: `audit-bauer-matrix`, not `audit-bauer2009`.
- **Record tests.** Do not compare recomputed numbers with a record as text: sums and logarithms
  differ in the last digit between CPU types. Compare names exactly and numbers with
  `rtol = 1.0e-12`; `julia -C haswell` shows the difference on this PC.
- **Exit codes.** `echo "$(date) $?"` prints the code of `date`. Write `rc=$?` on its own line.

## Wiring of a new model

- **Package:** constructor, `*_dims`, `*_state` and docstrings in `PottsModels.jl`; its
  `CHANGELOG.md`.
- **Tests:** `SIBLINGS` or `SIBLING_FILES`; `published_models_tests.jl`; `shard_weights.toml`;
  `device_lifecycle_tests.jl` with a lifecycle; `test/names_tests.jl` if names change;
  `test/gpu_acceptance_tests.jl` for the device file; `test/device_ir_tests.jl` for a new
  kernel shape.
- **Docs:** `docs/make.jl` (`PAPER_PAGES`), `docs/models/render.jl`, the gallery
  `docs/src/models/index.md` with its count, `docs/src/experimental.md` for experimental
  names, `docs/status/models.toml`, `docs/design/ROADMAP.md`.
- **Reproduction page:** also `REPRODUCTION_PAGES` in `docs/make.jl`, and `SHOWCASE` in
  `01_merks_page_tests.jl`.

`docs/src/status.md` is generated by `docs/status/render.jl` in the docs build and is not in
Git. Its counts come from the `verdicts*.tsv` files, so use the columns and the control and
"(all rows)" rules in the header of `render.jl`.

## Engine defect

Stop the affected work and report a minimal example. Do not work around it in the model. The
coordinator opens a separate engine PR with `potts-implementer`, merges it, and merges `main`
into the model branch. Then the affected rules are reviewed again. If a record exists, repeat
a few registered seeds before you keep it.

## When to stop, when to go on

- **Stop:** a wrong or missing paper; a blocking ledger row; an engine defect; a sweep over
  budget; a rule found wrong after the sweep. A FULL tier always needs a maintainer ruling.
- **Go on:** a wrong formula in a brief or spec with a clear derivation. Correct it, report it
  and continue. An open author question never blocks a model (`D-155`).

## Reviewers

- Work in the builder's worktree while the builder is idle. First check that
  `git rev-parse HEAD` is the commit you were given and that `git status --short` is empty.
  If not, stop.
- Change no file in the worktree. Write only under `/tmp/review-<item>-<short sha>/`. Try a
  mutation in a `git archive` copy there, never in place.
- **Paper first.** Write your own list of rules from the source before you open the ledger,
  the model or the brief. An oracle tests the code, not the reading: two codes can share one
  misreading.
- **Severity:**
  - **Must-Fix:** a wrong result, rule or claim; a disclosure whose absence changes the
    reading; a failing check; a broken record; a privacy leak.
  - **Should-Fix:** incomplete provenance or disclosure, a weak test, wiring.
  - **Nit:** the rest, at most five.
- **Finding:** `file:line`, the evidence, the smallest fix. A science choice goes to the
  maintainer as a question.
- **Verdict:** APPROVE, APPROVE WITH NITS or CHANGES REQUIRED, at a commit. Add the checks you
  ran with counts, what you did not check, and that HEAD and status are unchanged. If you were
  wrong in an earlier round, say so. A delta review covers only the fixes and what they touch.

## Coordinator checklist

**Around a review:** run the preflight, and compare `git rev-parse HEAD` and
`git status --short` before and after.

**Before a push,** on the exact commit to push:

- [ ] review approved, no open Must-Fix
- [ ] `origin/main` merged; model branches merge one after another
- [ ] `D-XXX` stamped in every file that has it
- [ ] `tools/agents/model-preflight.sh --coordinator <wt>`, before and after any squash; squash
      if it reports a leak. Each remaining protected path is approved and named in the PR
- [ ] `guard`, `names`, `model`, `qa` and `device` pass. If the merge changed engine
      files, repeat a few registered seeds
- [ ] no A/B is running

A later commit repeats the checks. After the merge: `kaimon-register.sh remove <wt>`. Copy
`docs/design/research/author-questions/` into the main checkout, without overwriting a file
there: `git worktree remove` deletes ignored files silently. Then remove the worktree.
