# runs/archive/stage08_authors_code

Data of the four runs made with the authors' released code (PeriodicWave) for the
paper's Fig. 5 system: 6 spin-polarised electrons in a 3 × 3 moiré supercell
(9 sites), at ε = 10 and ε = 5. The same runs redone with our own code are in
`runs/stage08/` (code in `learn/stage08_own_code/`).

The code that produced this folder is in `learn/archive/stage08_authors_code/`
(training) and `learn/archive/stage08_authors_code/analysis/` (evaluation, tables, figures).

| Folder | Contents | Made by |
|---|---|---|
| `training/` | The four training runs: energy at every iteration, checkpoints, configuration, launcher logs. | `launch_fig5.sh` → `run_moire.py` |
| `evaluation/` | The four final networks evaluated with frozen weights: energies per step and the histograms behind the figures. | `analysis/launch_evaluation.sh` → `evaluate_weights.py` |
| `results/` | The main numbers: `energies_meV_per_electron.csv` and `electron_structure.csv`. | `analysis/plot_weights.py` |
| `figures/` | Six figures. | `analysis/analyse_runs.py` (figure 1), `analysis/plot_weights.py` (figures 2–6) |

Each folder has its own `README.md`.

## The four runs

| Run | Network | ε | Training (UTC, 26 Oct 2026) |
|---|---|---|---|
| `psiformer_eps10` | self-attention | 10 | 02:14 – 13:46, GPU 1 |
| `slaternet_eps10` | SlaterNet | 10 | 13:46 – 22:56, GPU 1 |
| `psiformer_eps5` | self-attention | 5 | 02:14 – 13:45, GPU 0 |
| `slaternet_eps5` | SlaterNet | 5 | 13:45 – 22:56, GPU 0 |

"psiformer" is the authors' name for their self-attention network (`CustomPsiformer`).
All four use the authors' released configuration: 200,000 iterations, batch 1024, KFAC.

## Main results (meV per electron)

| Run | Frozen-weight energy | Paper Fig. 5 (read by eye, ±0.05) |
|---|---|---|
| `psiformer_eps10` | -32.2754 ± 0.0001 | -32.3 |
| `slaternet_eps10` | -31.6159 ± 0.0011 | -31.6 |
| `psiformer_eps5` | -59.5319 ± 0.0002 | -59.5 |
| `slaternet_eps5` | -57.9196 ± 0.0015 | -57.9 |

All four agree with Fig. 5 within the ±0.05 meV reading accuracy.

## Old paths

The runs were first written to `runs/stage08/<run>`, then moved to
`runs/stage08/training/<run>`, and finally to this folder. Files written before
the moves (`config.json`, `overrides.json`, `summary.json`, parts of the logs)
still show the old paths.
