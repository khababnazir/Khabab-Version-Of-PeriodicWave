# evaluation — the trained networks with frozen weights

One folder per run, written by `learn/archive/stage08_authors_code/analysis/evaluate_weights.py`
(started for all four runs by `launch_evaluation.sh`), plus `logs/`. The weights are
fixed at the final checkpoint (`qmcjax_ckpt_199999.npz`); only the 1024 walkers
move: 200 burn-in steps, then 10,000 evaluation steps, each of 30 Metropolis moves
per walker. Each run folder has a `README.md` with its own numbers.

## Files in a run folder

| File | Contents |
|---|---|
| `energies.csv` | One row per evaluation step (10,000). Batch means over the 1024 walkers, in code units (× 3.375559 / 6 = meV per electron): `energy` and its parts `kinetic`, `moire`, `coulomb`; `variance` (batch variance of the local energy); `pmove` (fraction of moves accepted); `S_kappa` (structure factor at κ for that step); `occupation_0` … `occupation_8` (mean number of electrons nearest each site). |
| `observables.npz` | Sums over all steps and walkers: `density` and `pairs` (90 × 90 histograms over the supercell), `pair_distances` (150 bins up to 1.5 a_M), `patterns` (counts of site-filling patterns), `occupation`, `occupation_products` (per site and per pair of sites), `rho_q`, `rho_q_squared` (126 wave vectors), `steps_done`. |
| `summary.json` | Settings, the checkpoint and its md5 checksum, the sanity check, timing. Its `run` entry is the old path `runs/stage08/<run>`. |

All three files record the number of steps they contain; `plot_weights.py` refuses a
folder where they disagree.

**Sanity check.** Before the long run, the mean energy of the first 200 evaluation
steps is compared with the mean of the last 2000 training iterations. The run stops
if they differ by more than 0.05 code units (total energy). All four passed.
