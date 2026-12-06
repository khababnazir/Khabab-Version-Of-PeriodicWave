# 18 electrons, 27 sites — gradient test: SlaterNet eps = 10 continued from iteration 33,545

**Question.** The training energy of SlaterNet eps = 10 (`../training/slaternet_18e_eps10`)
rises after iteration 33,545, and its frozen-weight energy at 33,545 is 0.123 meV per electron
lower than at the end (`../README.md`). The authors' gradient (`--gradient real`) leaves out the
term 2 < Im d  d phase/d theta > of the exact energy gradient. Does the left-out term cause the
rise?

**Setup.**
- Two branches of `../training/slaternet_18e_eps10` (which is only read), both started from its
  `checkpoint_033545.npz` with `learn/stage08_own_code/branch_run.py make`. The whole saved state
  is restored: weights, KFAC state, walkers, random key, step width and iteration counter.
- Only the gradient differs: each branch's `settings.json` is the original's with `"gradient"`
  changed. `real` ran on GPU 1 (as the original), `full` on GPU 0; 4096 walkers each.
- Both ran to iteration 76,070, the original's first checkpoint after the rise. Each was then
  compared with the original row by row and evaluated with frozen weights as the Table I runs
  (`evaluate_weights.py`, 5,000 steps × 4,096 walkers, burn-in 200, seed 0). Both branches were
  also evaluated a second time with burn-in 2,000 and seed 1.

Started with `bash learn/stage08_own_code/launch_gradient_test.sh` on 2026-11-02 09:19 (server
time), code commit fff7d51.

## Restoration check (`restore_check/`)

`bash learn/stage08_own_code/launch_gradient_test.sh check` (2026-11-02 09:16): 20 iterations of
each branch (33,545–33,564), then `branch_run.py compare` against the original's rows:

| branch | rows identical to the original | difference in row 33,545 |
|---|---|---|
| real (GPU 1) | 20 of 20, every column, bit for bit | none |
| full (GPU 0) | 0 of 20 | only `fisher_step_sq`: 10,165.5 against 9,871.2 |

A restart restores the whole state. Row 33,545 is recorded before the first update, so with the
full gradient only `fisher_step_sq` (which depends on the gradient) differs there. In the 20
iterations the largest energy difference between the full branch and the original is
0.254 code units (0.048 meV per electron).

## Folders

| Folder | Contents |
|---|---|
| `restore_check/` | the two 20-iteration branches of the check, and their logs |
| `training/` | the two branches: `settings.json`, `branch.json` (where the branch came from), `train_stats.csv`, checkpoints, `starts.log`; and `logs/` (`gpuN.log`: progress, comparison with the original, evaluations; GPU and system records every 10 s) |
| `evaluation/` | frozen-weight evaluations, named `<run>_at_<iterations>` (and `..._burnin2000_seed1` for the second evaluation). They were renamed on 2026-11-03; the `run` and `checkpoint` recorded in their `summary.json` are unchanged. |
| `results/`, `figures/` | tables and `gradient_test.png`, made by `learn/stage08_own_code/analysis/18_electrons_27_sites/gradient_test_results.py` |

In each `train_stats.csv` the rows before 33,545 are copied from the original; the branch's own
rows follow, and their `seconds` column counts from the branch's start.

## Results

Both branches finished with exit code 0 and no restarts on 2026-11-02 (real at 11:52, full at
11:59 server time); their evaluations finished at 12:10 and 12:18, the second evaluations at
12:45. Energies in meV per electron; blocking errors of the last digits in brackets.

**1. The real branch repeats the original exactly.** All 42,525 rows of its `train_stats.csv`
from 33,545 to 76,069 equal the original's in every column, and its `checkpoint_076070.npz` is
identical to the original's (`results/comparison.json`). It is a replay of the same computation.

**2. Training**: mean of the 2,000 iterations before each of the original's checkpoints
(`results/training_at_original_checkpoints.csv`; every 1,000 iterations in
`results/training_windows.csv`).

| original's checkpoint | original = real branch | full branch | full − original |
|---|---|---|---|
| 42,076 | −31.2768(11) | −31.2896(9) | −0.013 |
| 50,580 | −31.2535(8) | −31.2918(10) | −0.038 |
| 59,089 | −31.2044(10) | −31.2928(9) | −0.088 |
| 67,579 | −31.1706(13) | −31.2940(9) | −0.123 |
| 76,070 | −31.1693(10) | −31.2949(7) | −0.126 |

From the first 2,000 iterations after the branch point to the last 2,000 before 76,070, the
original (and the real branch) rises by 0.1143, from −31.2836(10) to −31.1693(10). The full
branch falls by 0.0086, from −31.2863(11) to −31.2949(7).

**3. Frozen weights**, 5,000 steps × 4,096 walkers each (`results/frozen_energies.csv`):

| weights | burn-in 200, seed 0 | burn-in 2,000, seed 1 |
|---|---|---|
| original, iteration 33,545 (the branch point) | −31.2667(6) | not run |
| real branch, 76,070 | −31.1529(7) | −31.1528(5) |
| full branch, 76,070 | −31.2782(6) | −31.2785(6) |
| original, 150,000 (its end) | −31.1442(6) | not run |

- Full minus real at 76,070: −0.1253(9) in the first evaluations, −0.1257(8) in the second.
- The full branch at 76,070 is 0.0115(8) below the original at the branch point.
- In every evaluation the two halves agree within two errors. The largest difference is in the
  full branch's first evaluation (second half higher by 0.0023(12), 1.9 errors). The second
  evaluations agree with the first within 0.0003.
- Each frozen energy lies above the training mean just before its checkpoint: by 0.016 (real)
  and 0.017 (full).

**Conclusion.** With the authors' gradient the energy rises (the real branch repeats the
original); with the full gradient it does not, and keeps falling slowly.

**Limits.**
- After the first update the two branches also differ in their random path (walkers and
  parameters move differently). With one branch per gradient, the effect of the gradient cannot
  be separated from that of the random path. A real-gradient branch with a different random key
  was not run.
- Only SlaterNet eps = 10 was tested this way.
- The Table I values in `../results/` use the authors' gradient and are unchanged.

## The full branch continued to 150,000 (2026-11-03)

`bash learn/stage08_own_code/launch_gradient_test.sh extend` (code commit 4062d4d) continued the
full branch from its `checkpoint_076070.npz` to 150,000 on GPU 0 (00:24–04:40 server time, exit
code 0), followed by its frozen-weight evaluation (04:40–04:58; 5,000 steps × 4,096 walkers,
burn-in 200, seed 0) in `evaluation/slaternet_18e_eps10_from033545_full_at_150000/`. The real
branch was not continued, since it repeats the original, which reaches 150,000.

| at iteration 150,000 | original (real gradient) | full branch | full − original |
|---|---|---|---|
| training, iterations 148,000–149,999 | −31.1599(10) | −31.3007(8) | −0.141 |
| frozen weights | −31.1442(6) | −31.2838(5) | −0.1396(8) |

- From 76,070 to 150,000 the full branch kept falling slowly: in training from −31.2949(7) to
  −31.3007(8) (−0.0058), with frozen weights from −31.2782(6) to −31.2838(5) (−0.0056). Over the
  same iterations the original's training mean rose by another 0.0094. From checkpoint 84,554 on,
  the gap at every original checkpoint is −0.13 to −0.15
  (`results/training_at_original_checkpoints.csv`).
- The two halves of the evaluation agree: +0.0007(11) (0.6 errors).
- The frozen energy lies 0.017 above the training mean just before the checkpoint.
- The full branch ends 0.066 above the paper's SlaterNet (−31.35(2)) and 0.041 above BP-ED
  (−31.32443); our SlaterNet with the authors' gradient ends 0.206 above the paper.
