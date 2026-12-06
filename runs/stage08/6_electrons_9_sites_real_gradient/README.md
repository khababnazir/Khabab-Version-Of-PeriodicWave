# runs/stage08/6_electrons_9_sites_real_gradient — the paper's Fig. 5 with our code

The four runs of the paper's Fig. 5 (6 electrons on 9 sites; SlaterNet and the self-attention
network at eps = 10 and 5), trained with our code (`learn/stage08_own_code/`) and the authors'
gradient convention (`--gradient real`). They are compared with the run of the authors' code in
`runs/archive/stage08_authors_code/` (the "reference run").

| Folder | Contents | Made by |
|---|---|---|
| `training/` | The four training runs: energy at every iteration, checkpoints, logs. | `learn/stage08_own_code/launch_fig5.sh` → `train_moire.py` |
| `evaluation/` | The four final wave functions evaluated with frozen weights. | `analysis/launch_evaluation.sh 0 6_electrons_9_sites_real_gradient` → `analysis/evaluate_weights.py` |
| `results/` | Result tables, and ours against the reference run. | `analysis/6_electrons_9_sites/plot_weights.py` |
| `figures/` | Figures 1–7. | `analysis/6_electrons_9_sites/analyse_runs.py` (1), `plot_weights.py` (2–7) |

`analysis/` means `learn/stage08_own_code/analysis/`. Each folder has its own `README.md`.

The folder was named `6_electrons_9_sites/` until 2026-11-03, and before 2026-11-02 the four run
folders were directly in `runs/stage08/`; the `run` paths in the evaluations' `summary.json`
files show the old location.
