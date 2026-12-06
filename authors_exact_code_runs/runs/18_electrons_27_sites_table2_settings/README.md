# 18_electrons_27_sites_table2_settings

The authors' code (`external/PeriodicWave`, commit `6525d2f3eec53f085b55d485e1bff45d61ef1782`, no
file changed), run with the paper's Table II settings instead of their script's released settings:
18 electrons on 27 sites, self-attention network (`CustomPsiformer`), eps = 5 and eps = 10. Random
seed: their default, from the clock. Overview of all authors'-code runs: `../../README.md`.

Until 2026-11-16 this folder was `runs/stage08/18_electrons_27_sites_authors_code_table2/`.

## What is changed

`run_2deg_triangular_potential_table2.py` is a copy of their
`periodicwave/configs/run_2deg_triangular_potential.py` with seven lines changed (`changes.diff`):

| line | their script | this copy |
|---|---|---|
| 148 | `cfg.batch_size = 1024` | `4096` |
| 153 | `cfg.optim.iterations = 200000` | `150000` |
| 154 | `cfg.optim.lr.rate = 0.1` | `10.0` |
| 155 | `cfg.optim.lr.delay = 20000` | `100000` |
| 178 | `cfg.network.CustomPsiformer.num_layers = 4` | `3` |
| 179 | `cfg.network.CustomPsiformer.num_heads = 4` | `6` |
| 183 | `cfg.network.CustomPsiformer.num_perceptrons_per_layer = 2` | `1` |

The `config.json` files written by the authors' code confirm that these seven entries are the only
differences from the released-settings runs at the same eps
(`../18_electrons_27_sites_released_settings/`). The network form is left as their script sets it
(GELU activation, layer norm).

## How it was started

`how_this_was_started.sh` runs

    python run_2deg_triangular_potential_table2.py 18_0 27 0.35 <1/eps> 8.031 15 45 CustomPsiformer

Usage: `bash how_this_was_started.sh GPU [0.1 | 0.2]` (default 0.1, i.e. eps = 10).

## Files

- `results/2deg-CoulombMoire/CustomPsiformer/el18_0_N27_V4.44370908_45.0_U10.62347336/`: eps = 5
- `results/2deg-CoulombMoire/CustomPsiformer/el18_0_N27_V4.44370908_45.0_U5.31173668/`: eps = 10
- In each: `config.json`, `train_stats.csv` (`energy` x 3.375559 / 18 = meV per electron),
  `qmcjax_ckpt_<step>.npz` checkpoints, `device_info.log`.
- `analysis/`: `summary.csv`, `checkpoint_structure_eps5.csv`, `checkpoint_structure_eps10.csv`,
  `checkpoint_structure.png`, written by
  `learn/stage08_own_code/analysis/18_electrons_27_sites/authors_code_results.py`.
- `evaluation/<parameters>/`: frozen-weight evaluation of the final checkpoint, made by
  `../../code/evaluate_authors_weights.py`.
- `logs/`: training logs and GPU and CPU/memory monitor files.
- `lost_gpu_2026-11-11/`: a first eps = 10 start that stopped at step 701 with a CUDA error
  (`logs/gpu0.log`), before the first checkpoint. Not used.

Both used runs finished all 150,000 iterations with no non-finite energy: eps = 10 ran from
2026-11-11 03:57 to 2026-11-12 19:27 (`logs/gpu0.log`), eps = 5 from 2026-11-12 01:36 to
2026-11-13 19:43 (`logs/gpu1.log`). In log lines written before 2026-11-12 01:36, "ended with exit
code 0" also appears for runs that crashed; use the last step in `train_stats.csv`.

## Results

Training energy = mean over the last 30,000 iterations, meV per electron (`analysis/summary.csv`).
S(kappa) and sublattice shares from the walkers in the checkpoints of the last 20 %.

| | eps = 5 | eps = 10 |
|---|---|---|
| training energy | -59.0920(1) | -32.0471(1) |
| paper, Table I | -59.127(9) | -32.070(7) |
| difference | +0.035 (3.9 paper error bars) | +0.023 (3.3 paper error bars) |
| frozen-weight energy | -59.0773(2) | -32.0345(1) |
| our code, Table II settings: training / frozen | -59.0933(1) / -59.0758(2) | -32.0472(1) / -32.0354(2) |
| S(kappa), last 20 % (honeycomb: 4.5) | 0.722 (73,728 walkers) | 0.731 (65,536 walkers) |
| S(kappa), all checkpoints | 0.60 to 0.73 (85 checkpoints) | 0.71 to 0.85 (79 checkpoints) |
| sublattice shares (honeycomb: 0, 1/2, 1/2) | 0.334, 0.334, 0.332 | 0.334, 0.333, 0.333 |

Frozen-weight energies and our-code values from `../../results/frozen_energies.csv`.

![S(kappa) and sublattice shares at every checkpoint](analysis/checkpoint_structure.png)

- With the Table II settings the authors' code gives the same energy as our code with the same
  settings (training averages within 0.002 meV per electron, frozen energies within 0.002).
- Both are 3 to 4 paper error bars above Table I. The released settings
  (`../18_electrons_27_sites_released_settings/`) come within about one error bar.
- No honeycomb at any checkpoint, at either eps.
- One run per eps, one random start each.
