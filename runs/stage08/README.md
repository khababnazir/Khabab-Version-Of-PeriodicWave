# runs/stage08 — Stage 8 runs with our own code

Runs of the paper's 6-electron (9 sites) and 18-electron (27 sites) systems, trained with our
code (`learn/stage08_own_code/`). One folder per system and setting.

Gradient convention:

- `_real_gradient`: the authors' convention. Their local kinetic energy returns only its real
  part (`external/PeriodicWave/periodicwave/pbc/hamiltonian.py`, line 234), so the gradient term
  2 < Im d  d phase/d theta > is always zero. This is the reproduction of the paper.
- `_full_gradient`: the same runs with that term kept (`train_moire.py --gradient full`).
  Not in the paper.

| Folder | System | Gradient | Paper | Analysis scripts |
|---|---|---|---|---|
| `6_electrons_9_sites_real_gradient/` | 6 electrons, 9 sites | real | Fig. 5 | `learn/stage08_own_code/analysis/6_electrons_9_sites/` |
| `18_electrons_27_sites_real_gradient/` | 18 electrons, 27 sites | real | Table I, Fig. 6 | `learn/stage08_own_code/analysis/18_electrons_27_sites/` |
| `18_electrons_27_sites_full_gradient/` | 18 electrons, 27 sites | full | Table I, Fig. 6 | the same, with `--gradient full` |
| `18_electrons_27_sites_eps3_real_gradient/` | 18 electrons, 27 sites, eps = 3 | real | not in the paper | the same; `eps3_results.py`, `checkpoint_structure.py` |
| `18_electrons_27_sites_paper_network_real_gradient/` | 18 electrons, 27 sites, eps = 5, the attention network as printed in the paper (`--network-form paper`) | real | Fig. 6 | the same; `results/paper_network_results.py` in the folder |
| `18_electrons_27_sites_eps3_released_seeds/` | 18 electrons, 27 sites, eps = 3, the authors' released settings, seeds 42 and 43 | real | not in the paper | `checkpoint_structure.py` |

Most folders hold `training/` (settings, energy of every iteration, checkpoints, logs),
`evaluation/` (the final weights evaluated with frozen weights), `results/` (tables),
`figures/`, and a `README.md` with the results. Run folders are named
`<network>_<electrons>e_eps<eps>`, e.g. `slaternet_18e_eps5`.

Older names: the two `_real_gradient` folders were `6_electrons_9_sites/` and
`18_electrons_27_sites/` until 2026-11-03, and run folders were named like `slaternet_eps5`
until 2026-11-02. Logs, `summary.json` and `branch.json` files written before these dates still
show the old names.

Runs with the authors' code:

- 6 electrons: `runs/archive/stage08_authors_code/`.
- 18 electrons: `authors_exact_code_runs/`. The two folders
  `18_electrons_27_sites_authors_code/` and `18_electrons_27_sites_authors_code_table2/` were
  moved there on 2026-11-16; each old folder keeps only a `MOVED.md`.
