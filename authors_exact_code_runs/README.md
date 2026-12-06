# authors_exact_code_runs

Runs of the authors' released code for the paper's 18-electron, 27-site system, and their analysis.
The code is `external/PeriodicWave` (a submodule) at commit `6525d2f3eec53f085b55d485e1bff45d61ef1782`,
with no file changed.

## How the runs were made

- Training is done only by the authors' code. Each run is started with their script
  `periodicwave/configs/run_2deg_triangular_potential.py`, or a copy of it with a few lines changed
  (the run folder's `changes.diff` lists them).
- Arguments: `18_0 27 <m*/m_e> <1/eps> <a_M in nm> <V in meV> <phi in degrees> <network>`, here
  `18_0 27 0.35 <1/eps> 8.031 15 45 CustomPsiformer` (or `SlaterNet`).
- `how_this_was_started.sh` in each run folder is everything around the training: it makes one GPU
  visible, writes the output to `logs/`, runs a GPU monitor and a CPU/memory monitor (every 10 s),
  and checks that the GPU can start a program.
- Unless stated otherwise the random seed is the authors' default, taken from the clock
  (`train.py` lines 368-372), so a rerun gives different numbers.

## Released settings and Table II settings

| setting | released (their script) | Table II |
|---|---|---|
| walkers | 1024 | 4096 |
| iterations | 200,000 | 150,000 |
| learning rate | 0.1 / (1 + t/20,000) | 10 / (1 + t/100,000) |
| attention layers | 4 | 3 |
| attention heads | 4 | 6 |
| perceptrons per layer | 2 | 1 |

All other entries of the `config.json` files are the same for both (for example 4 determinants,
local-energy clipping 5, KFAC norm constraint and damping 1e-3, 30 Metropolis steps per iteration,
GELU and layer norm, attention dimension 16, MLP width 64). The Table II runs use a copy of their
script with seven lines changed (`runs/18_electrons_27_sites_table2_settings/changes.diff`).
`code/settings_analysis.py` checks, in the `config.json` files written by the authors' code, that
the two settings differ only in these seven values and that eps = 5 and 10 differ only in the
interaction strength (and output folder). The authors' README says the script's defaults are set to
reproduce the paper's Fig. 5.

## Contents

    code/
      settings_analysis.py            compares the four eps = 5 and 10 runs -> results/settings_comparison.csv, figures/settings_comparison.png
      evaluate_authors_weights.py     evaluates a run's final weights, held fixed (needs a GPU)
      test_evaluate_authors_weights.py   tests for the evaluator
      launch_evaluation.sh, evaluation_results.py                     frozen-weight evaluation, eps = 5 and 10
      launch_evaluation_eps3.sh, eps3_evaluation_results.py, eps3_checkpoint_structure.py   eps = 3
      launch_evaluation_seed42.sh, seed42_evaluation_results.py       eps = 3, seed 42
    results/      settings_comparison.csv, frozen_energies.csv, frozen_structure.csv, frozen_site_pattern.csv
    figures/      settings_comparison.png, frozen_density_pair_correlation.png
    logs/         logs and monitor files of the frozen-weight evaluations
    runs/
      18_electrons_27_sites_released_settings/       their script unchanged; eps = 5 and 10
      18_electrons_27_sites_table2_settings/         their script with the Table II values; eps = 5 and 10
      18_electrons_27_sites_eps3_released_settings/  their script unchanged; eps = 3; self-attention and SlaterNet
      18_electrons_27_sites_eps3_seed42/             eps = 3, self-attention, fixed seed 42
    archive/eps3_seed42_honeycomb_field/             eps = 3, seed 42, with an extra field for the first 20,000 iterations

Each run folder has a README, `how_this_was_started.sh`, `logs/`, and the authors' output in
`results/2deg-CoulombMoire/<network>/<parameters>/`: `config.json`, `train_stats.csv` (one row per
iteration) and `qmcjax_ckpt_<step>.npz` checkpoints (weights and walkers).

## Results at eps = 5 and 10: training averages

Energy = mean over the last 20 % of the iterations (40,000 rows for released, 30,000 for Table II),
in meV per electron, with a blocking error. Numbers from `results/settings_comparison.csv`.

| settings | eps | energy | paper, Table I | difference | in paper error bars | S(kappa), last 20 % | S(kappa), all checkpoints | checkpoints |
|---|---|---|---|---|---|---|---|---|
| released | 5 | -59.1187(1) | -59.127(9) | +0.008 | 0.9 | 0.729 | 0.64 to 0.75 | 43 |
| released | 10 | -32.0606(1) | -32.070(7) | +0.009 | 1.3 | 0.738 | 0.70 to 0.76 | 44 |
| Table II | 5 | -59.0920(1) | -59.127(9) | +0.035 | 3.9 | 0.722 | 0.60 to 0.73 | 85 |
| Table II | 10 | -32.0471(1) | -32.070(7) | +0.023 | 3.3 | 0.731 | 0.71 to 0.85 | 79 |

A perfect honeycomb crystal gives S(kappa) = 4.5 and sublattice shares 0, 1/2, 1/2. All four runs
have sublattice shares of 0.33 each.

![settings comparison](figures/settings_comparison.png)

## Results at eps = 5 and 10: final weights frozen

`code/evaluate_authors_weights.py` evaluates each run's final weights with the authors' network,
sampler and local energy, 20,480,000 configurations per run. It rebuilds the configuration by running
the script the run was started with and requires it to equal the run's `config.json`. Every
evaluation passed its check against the end of training (`summary.json` in each `evaluation/`
folder). The "our code" rows are our own implementation with the Table II settings
(`runs/stage08/18_electrons_27_sites_real_gradient/`). Numbers from `results/frozen_energies.csv`
and `results/frozen_structure.csv`.

| run | eps | frozen | training average | paper, Table I | frozen - paper | S(kappa) | site occupations |
|---|---|---|---|---|---|---|---|
| authors' code, released | 5 | -59.1015(2) | -59.1187(1) | -59.127(9) | +0.026 | 0.725 | 0.53 to 0.72 |
| authors' code, Table II | 5 | -59.0773(2) | -59.0920(1) | -59.127(9) | +0.050 | 0.725 | 0.53 to 0.73 |
| authors' code, released | 10 | -32.0487(1) | -32.0606(1) | -32.070(7) | +0.021 | 0.733 | 0.54 to 0.74 |
| authors' code, Table II | 10 | -32.0345(1) | -32.0471(1) | -32.070(7) | +0.036 | 0.731 | 0.53 to 0.73 |
| our code, Table II | 5 | -59.0758(2) | -59.0933(1) | -59.127(9) | +0.051 | 0.726 | 0.53 to 0.73 |
| our code, Table II | 10 | -32.0354(2) | -32.0472(1) | -32.070(7) | +0.035 | 0.732 | 0.54 to 0.72 |

![density and pair correlation, frozen weights](figures/frozen_density_pair_correlation.png)

## Findings at eps = 5 and 10

- With the released settings the training averages are within 0.9 (eps = 5) and 1.3 (eps = 10)
  paper error bars of Table I. With the Table II settings they are 3.9 and 3.3 error bars above.
- With the same (Table II) settings, the authors' code and our code give the same frozen energy:
  within 0.002 meV per electron at eps = 5 and 0.001 at eps = 10.
- The frozen energy is 0.012 to 0.018 meV per electron above the training average in all six runs.
  Compared by frozen energy, the released-settings runs are 2.8 (eps = 5) and 3.0 (eps = 10) paper
  error bars above Table I.
- No honeycomb in any of the four runs, at any of the 251 checkpoints. With frozen weights:
  S(kappa) 0.73, sublattice shares 0.33 each, site pattern at the honeycomb wave vectors +-kappa
  below 0.005 (a perfect honeycomb gives 9). Site occupations range from 0.53 to 0.74 instead of the
  uniform 18/27 = 0.667.
- One run per case, each with its own random start.

## Results at eps = 3

- `runs/18_electrons_27_sites_eps3_released_settings/`: released settings, clock seed. Neither the
  self-attention network nor SlaterNet forms a honeycomb. Frozen energies -95.9339(2) and
  -94.2526(11) meV per electron.
- `runs/18_electrons_27_sites_eps3_seed42/`: the same with seed 42. The self-attention network forms
  a honeycomb (one sublattice holds 3.6 % of the electrons, S(kappa) 2.65). Its frozen energy,
  -96.1305(2) meV per electron, is 0.197 below the clock-seed run.

## Rerunning the analysis

From `code/`, CPU only:

    python settings_analysis.py            # writes results/settings_comparison.csv and figures/settings_comparison.png
    python settings_analysis.py --refresh  # first reruns learn/stage08_own_code/analysis/18_electrons_27_sites/authors_code_results.py on both run folders

Each run folder's `analysis/` is written by
`learn/stage08_own_code/analysis/18_electrons_27_sites/authors_code_results.py`, which only reads
the files the authors' code wrote. The frozen-weight evaluation of one run (one GPU):

    python evaluate_authors_weights.py ../runs/18_electrons_27_sites_released_settings --inverse-eps 0.2

Options: `--inverse-eps 0.2 | 0.1 | 1/3` (required), `--network CustomPsiformer | SlaterNet`,
`--steps`, `--burn-in`, `--out`, `--seed`, `--overwrite`.

## Old paths

The first two run folders were moved here on 2026-11-16 with `git mv`. Each old folder now holds
only a `MOVED.md`. Commands in older notes use the old paths.

| old | new |
|---|---|
| `runs/stage08/18_electrons_27_sites_authors_code/` | `runs/18_electrons_27_sites_released_settings/` |
| `runs/stage08/18_electrons_27_sites_authors_code_table2/` | `runs/18_electrons_27_sites_table2_settings/` |

## Related

`runs/archive/stage08_authors_code/` holds earlier runs of the authors' code for 6 electrons on
9 sites (the paper's Fig. 5). `learn/stage08_own_code/test_networks.py` reads them.
