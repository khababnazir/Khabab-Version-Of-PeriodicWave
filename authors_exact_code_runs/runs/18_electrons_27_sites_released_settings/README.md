# 18_electrons_27_sites_released_settings

The authors' code (`external/PeriodicWave`, commit `6525d2f3eec53f085b55d485e1bff45d61ef1782`, no
file changed), run with their unchanged script and its released settings: 18 electrons on 27 sites,
self-attention network (`CustomPsiformer`), eps = 5 and eps = 10. Random seed: their default, from
the clock. Overview of all authors'-code runs: `../../README.md`.

Until 2026-11-16 this folder was `runs/stage08/18_electrons_27_sites_authors_code/`.

## How it was started

`how_this_was_started.sh` runs

    python external/PeriodicWave/periodicwave/configs/run_2deg_triangular_potential.py 18_0 27 0.35 0.2 8.031 15 45 CustomPsiformer   # eps = 5
    python external/PeriodicWave/periodicwave/configs/run_2deg_triangular_potential.py 18_0 27 0.35 0.1 8.031 15 45 CustomPsiformer   # eps = 10

Usage: `bash how_this_was_started.sh GPU [0.1 | 0.2]` (without the second argument: eps = 5, then
eps = 10).

Settings, as recorded in each `config.json`: 1024 walkers, 200,000 iterations, learning rate
0.1 / (1 + t/20,000), 4 attention layers, 4 heads, 2 perceptrons per layer, attention dimension 16,
MLP width 64, GELU and layer norm, 4 determinants, local-energy clipping 5, KFAC norm constraint and
damping 1e-3, 30 Metropolis steps per iteration.

## Files

- `results/2deg-CoulombMoire/CustomPsiformer/el18_0_N27_V4.44370908_45.0_U10.62347336/`: eps = 5
- `results/2deg-CoulombMoire/CustomPsiformer/el18_0_N27_V4.44370908_45.0_U5.31173668/`: eps = 10
  (the last number in the folder name is the interaction strength in code units)
- In each: `config.json`, `train_stats.csv` (columns step, energy, ewmean, ewvar, pmove, locstd;
  `energy` is the total energy in code units, x 3.375559 / 18 gives meV per electron),
  `qmcjax_ckpt_<step>.npz` (checkpoints: weights and the 1024 walkers), `device_info.log`.
- `analysis/`: `summary.csv`, `checkpoint_structure_eps5.csv`, `checkpoint_structure_eps10.csv`,
  `checkpoint_structure.png`, written by
  `learn/stage08_own_code/analysis/18_electrons_27_sites/authors_code_results.py`.
- `evaluation/<parameters>/`: frozen-weight evaluation of the final checkpoint (`energies.csv`,
  `summary.json`), made by `../../code/evaluate_authors_weights.py`.
- `logs/`: training log and GPU and CPU/memory monitor files.
- `lost_gpu_2026-11-10/`, `lost_gpu_2026-11-11/`: partial output of earlier starts that ended with a
  GPU failure (CUDA errors in `logs/gpu1.log`) before the first checkpoint. The eps = 5 starts reached
  steps 1,406 and 727; the eps = 10 folder of 2026-11-10 holds only `config.json` and
  `device_info.log`. Not used.
- `stopped_2026-11-12/`: an eps = 10 start that was stopped after 3 seconds (`config.json` and
  `device_info.log` only). Not used.

Both used runs finished all 200,000 iterations with no non-finite energy: eps = 5 ended
2026-11-12 01:34, eps = 10 ran from 2026-11-13 19:43 to 2026-11-14 17:16 (`logs/gpu1.log`).
In log lines written before 2026-11-12 01:36, "ended with exit code 0" also appears for runs that
crashed; use the last step in `train_stats.csv` to see whether a run finished.

## Results

Training energy = mean over the last 40,000 iterations, meV per electron (`analysis/summary.csv`).
S(kappa) and sublattice shares from the walkers in the checkpoints of the last 20 %.

| | eps = 5 | eps = 10 |
|---|---|---|
| training energy | -59.1187(1) | -32.0606(1) |
| paper, Table I | -59.127(9) | -32.070(7) |
| difference | +0.008 (0.9 paper error bars) | +0.009 (1.3 paper error bars) |
| frozen-weight energy | -59.1015(2) | -32.0487(1) |
| S(kappa), last 20 % (honeycomb: 4.5) | 0.729 (9,216 walkers) | 0.738 (10,240 walkers) |
| S(kappa), all checkpoints | 0.64 to 0.75 (43 checkpoints) | 0.70 to 0.76 (44 checkpoints) |
| sublattice shares (honeycomb: 0, 1/2, 1/2) | 0.334, 0.332, 0.334 | 0.334, 0.333, 0.333 |

Frozen-weight energies from `../../results/frozen_energies.csv`.

![S(kappa) and sublattice shares at every checkpoint](analysis/checkpoint_structure.png)

- The training energies agree with Table I within about one paper error bar.
- No honeycomb at any checkpoint, at either eps.
- One run per eps, one random start each. The same system with the Table II settings is in
  `../18_electrons_27_sites_table2_settings/`; both are compared in `../../README.md`.
