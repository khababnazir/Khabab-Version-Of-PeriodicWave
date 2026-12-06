# 6 electrons, 9 sites — evaluation with frozen weights

One folder per run, written by `learn/stage08_own_code/analysis/evaluate_weights.py` (started
for all four by `launch_evaluation.sh`), plus `logs/`. The final weights (iteration 200,000) are
held fixed; only the 1024 walkers move: 200 burn-in steps, then 10,000 steps of 30 Metropolis
moves each, with the step width fixed at its final training value. This is the same evaluation
as for the reference run (`runs/archive/stage08_authors_code/evaluation/`), done with our code.

## In each run folder

| File | Contents |
|---|---|
| `energies.csv` | One row per evaluation step (10,000). Batch means over the 1024 walkers, whole system, code units (× 3.375559 / 6 = meV per electron): `energy` and its parts `kinetic`, `moire`, `coulomb`; `variance` of the local energy; `pmove`, the fraction of moves accepted; `S_kappa`, the structure factor at κ for that step; `occupation_0` … `occupation_8`, the mean number of electrons nearest each site. |
| `observables.npz` | Sums over all steps and walkers, used for the figures: `density` and `pairs` (90 × 90 bins over the supercell), `pair_distances` (150 bins up to 1.5 a_M), `patterns` (filling patterns of the 9 sites), `occupation`, `occupation_products`, `rho_q`, `rho_q_squared` (126 wave vectors), `steps_done`. |
| `summary.json` | Network, eps and gradient, the checkpoint used and its md5 checksum, the settings, the sanity check against the end of training, and timing. |

Each of the three files records its number of steps; `plot_weights.py` refuses a folder in which
they disagree.

## logs/

- `gpu0.log`: start, end and exit code of each evaluation and what it printed. The four
  evaluations ran on 2026-10-29 from 06:51 to 07:34. The entries of 2026-11-02 are restarts
  that ended at once, because the evaluations were already done.
- `gpu_monitor_2026-10-29.csv`: `nvidia-smi` every 10 s for both GPUs during the 2026-10-29
  queue: temperature, power, clock, fan, and the reason the clock is lowered (`0x20` = software
  thermal slowdown, `0x01` = idle).
- `gpu_usage_2026-10-29.csv`: the same with utilization and memory, from 07:22 to 08:12.
- `gpu0_monitor_<date>_<time>.csv`, `gpu0_system_<date>_<time>.csv`: GPU and CPU/memory records
  written by `launch_evaluation.sh` for the 2026-11-02 restarts.
