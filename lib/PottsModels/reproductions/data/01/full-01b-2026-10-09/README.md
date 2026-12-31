# Reproduction 01b (Merks et al. 2008, digitised figures): FULL record, 2026-10-09

The frozen FULL tier of `lib/PottsModels/test/reproductions/01_merks_01b.jl` (D-202, sha256 `62b60427…`), run by `lib/PottsModels/reproductions/data/01/run_full_01b.jl` (sha256 `12dcf0a7…`) at commit 784e1548 (clean tree) on the PC (D-157). The targets are 133 points digitised from 01b Figs 5, 7–10 and 12, Fig 13's Σ ΔH, and 16 shape rows; the digitised files are in `lib/PottsModels/test/reproductions/data/01b/`. The frozen test's record tier recomputes every row from `sweeps.tsv` and `series.tsv`. Shipped as provisional under D-154.

## Correction, 2026-12-30: two runs were wrong

Two of the 1330 runs had wrong generated code. Their serial reruns replace them. **No verdict changes.**

The runner built each problem on its own thread. In the versions used here, problems that are built at the same time can get wrong code, with no error (issue #419).

| Run | What was wrong | C, first record | C, corrected |
|---|---|---|---|
| `F12_ER50_s370012` | A term of the field equation. The likely one is the decay, which loses its factor c: the field then builds up and the cells stay compact | 0.891 at 5000 MCS | 0.388 |
| `F10_CI128_4.5_s351006` | Milder: the bound that sets the number of field substeps. 15 is a minimum here, and at D = 4.5 the solver's stability bound asks for 16. The wrong bound gives 15 | 0.909 at 5000 MCS | 0.936 |

- **Evidence.** For each run, the serial reruns agree with each other and not with the first record. Problems built at the same time, with the same seed, reproduce the first record: for the first run, 19 of 264 builds give its values at MCS 150 and one of these, run on, equals it at all 99 later saves; for the second run, 929 of 2400 builds give the first record exactly at both saves.
- **Wrong term.** It is inferred from the kinds of wrong code that such builds give. The code of the two original runs was not kept.
- **What was compared.** All 1330 runs were compared with serial reruns, at every save of the record: the 1030 sweep jobs at N and N + 100, and the 300 series runs at all 103 saves up to 5100 MCS. The other 1328 are identical to the last digit. The reruns used commit 784e1548, Julia 1.12.6 and the Manifest of the record.
- **What changed.** 100 rows of `series.tsv` (150 to 5100 MCS), one row of `sweeps.tsv` and 14 lines of `verdicts.tsv`. `corrections.tsv` keeps every first value beside the corrected one. `job_walls.tsv` still has the times of the first runs.

| Row | Check | First record | Corrected | Rule | Result |
|---|---|---|---|---|---|
| F10.CI128 | point 4.5 | 0.9017 | 0.9043 | \|C − 0.908\| ≤ 0.03 | PASS |
| F12.ER50 | point 250.0 | 0.9378 | 0.9377 | \|C − 0.939\| ≤ 0.03 | PASS |
| F12.ER50 | point 500.0 | 0.863 | 0.8619 | \|C − 0.862\| ≤ 0.03 | PASS |
| F12.ER50 | point 750.0 | 0.7291 | 0.727 | \|C − 0.718\| ≤ 0.03 | PASS |
| F12.ER50 | point 1000.0 | 0.6098 | 0.6065 | \|C − 0.601\| ≤ 0.03 | PASS |
| F12.ER50 | point 1500.0 | 0.5262 | 0.5221 | \|C − 0.517\| ≤ 0.03 | PASS |
| F12.ER50 | point 2000.0 | 0.4907 | 0.4862 | \|C − 0.483\| ≤ 0.025 | PASS |
| F12.ER50 | point 3000.0 | 0.4467 | 0.4419 | \|C − 0.443\| ≤ 0.025 | PASS |
| F12.ER50 | point 4000.0 | 0.4198 | 0.4147 | \|C − 0.416\| ≤ 0.025 | PASS |
| F12.ER50 | point 5000.0 | 0.3978 | 0.3928 | \|C − 0.397\| ≤ 0.025 | PASS |
| F10.size | mean C_CI128 − C_CI1024 at D = 4, 4.5, 5 | 0.2502 | 0.2511 | in [0.197, 0.287] | PASS |
| F12.rate.ER50 | C(5000) − C(2500) | -0.06751 | -0.06807 | -0.063 ± 0.025 | PASS |
| F13.sign | signs of ΣΔH at 5000 | -3.291, -4.024, 1.246 | -3.22, -4.024, 1.246 | −, −, + | PASS |
| F13.mag.ER50 | ΣΔH(5000) / paper | 1.028 | 1.006 | in [0.316, 3.16] | PASS |

## Provenance

- Commit 784e15488dc76745bac46506002fc159e671f7ef; Julia 1.12.6; 24 threads, one job per thread.
- Machine: AMD Ryzen AI Max+ 395 w/ Radeon 8060S (x86_64, Linux), CPU.
- `SequentialCPM()`, `field_solver = ExplicitEuler(substeps = 15)`.
- One launch at 2026-10-09T12:51; jobs finished 13:03–17:34 (about 4.7 h). Job walls sum to 407 083 s (113 thread-hours; longest job 759 s), in `job_walls.tsv`.
- Jobs: 1330. There are 1030 sweep jobs (Figs 5, 7–10; n = 10 per point; C at N and N + 100). There are 300 series jobs (Figs 12–13; 100 per arm; C and Σ ΔH every 50 MCS to 5100). Seeds are pre-registered in the frozen test and listed per job.

## Files

- `sweeps.tsv`, `series.tsv`: the record, in the frozen test's schema.
- `corrections.tsv`: the first and the corrected values of the two runs replaced on 2026-12-30 (`NA`: `sweeps.tsv` has no ΔH column).
- `verdicts.tsv`: every point, row and negative control as the runner judged it (169 lines).
- `job_walls.tsv`: wall time per job.
- `provenance.toml`: commit, test and runner sha256, machine, threads, seeds, job counts.
- `deviations.tsv`: one line per FAIL (D-154): id, row, check, target, ours, paper, suspected cause and author-question status. It was added after the run. The frozen test marks a listed failing row `@test_broken`, and page 01's deviations table reads the cause and status from it.

The per-job files and the launch log stay on the PC.

## Tally

- **Rows: 27 of 29 pass.** The 29 rows are 13 curve rows and 16 shape rows.
- **Negative controls: 7 of 7 fail, as required.**
- **Points: 126 of 133 pass.** The 7 misses are six in F7.noCI and F8.CI at χcM = 0. The F8.CI miss is inside that curve's allowance, so F8.CI passes (1 of 8 points outside).

The two failing rows have one cause (details in `deviations.tsv`):

- **F7.noCI** (6 of 10 points outside) and **F7.gap** (0.616 against [0.49, 0.60]).
  - Our no-CI plateau in Fig 7 is about 0.92, against the paper's about 0.83.
  - However, the paper's own Figs 8 and 9 give 0.921 and 0.920 for no CI at the same default point (J_cc = 40, χcM = 500, s = 0). Fig 7 gives 0.829 there.
  - Ours is 0.918–0.923 in all three sweeps. So we match Figs 8 and 9 and miss Fig 7: the paper is inconsistent with itself at that point.
  - Our CI arm matches Fig 7 (0 of 9 points outside). F7.gap fails only because the no-CI arm is high.
  - The N + 100 clock (I6) does not change this.
  - Under review. Not yet on the open question list.

Every other figure passes. That covers Fig 5 and its midpoint, Figs 8–10 and their shape rows, Fig 12's three arms with order and rates, and Fig 13's sign, order and magnitudes. Fig 13's ratios to the paper are 1.01, 1.00 and 1.05.

The inferred set-ups I1–I7 (D-202) remain provisional defaults. Each is a row of page 01's deviations table.

## Reproducing

From the checkout root, at commit 784e1548 or any commit with the same frozen test:

```sh
julia --project=lib/PottsModels/test lib/PottsModels/reproductions/data/01/run_full_01b.jl \
    --out <dir outside reproductions/data/01> --threads 24
```

The runner is resumable. When every job is done, it writes `<dir>/full-01b-<date>/`. To check a committed record, run the frozen test. Its record tier reads the single `reproductions/data/01/full-01b-*` directory with no environment variable:

```sh
julia --project=lib/PottsModels/test lib/PottsModels/test/reproductions/01_merks_01b.jl
```

Each job is single-threaded, and its seed fixes both its start and its solver.
