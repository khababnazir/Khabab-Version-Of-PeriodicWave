# 18_electrons_27_sites_eps3_released_settings

The authors' code (`external/PeriodicWave`, commit `6525d2f3eec53f085b55d485e1bff45d61ef1782`, no
file changed), run with their unchanged script and its released settings for 18 electrons on 27
sites at **eps = 3**, with two networks: the self-attention network (`CustomPsiformer`) and
`SlaterNet`. Random seed: their default, from the clock. The paper has no eps = 3 result.

## How it was started

`how_this_was_started.sh GPU NETWORK` runs

    python external/PeriodicWave/periodicwave/configs/run_2deg_triangular_potential.py 18_0 27 0.35 0.3333333333333333 8.031 15 45 CustomPsiformer
    python external/PeriodicWave/periodicwave/configs/run_2deg_triangular_potential.py 18_0 27 0.35 0.3333333333333333 8.031 15 45 SlaterNet

`0.3333333333333333` is 1/eps = 1/3. The interaction strength in code units is 17.70578894
(10.62347336 at eps = 5, 5.31173668 at eps = 10).

Settings, as recorded in `config.json`:

| | self-attention | SlaterNet |
|---|---|---|
| walkers | 1024 | 1024 |
| iterations | 200,000 | 200,000 |
| learning rate | 0.1 / (1 + t/20,000) | 0.1 / (1 + t/20,000) |
| network | 4 layers, 4 heads, 2 perceptrons per layer, layer norm | 4 layers, 2 perceptrons per layer, layer norm |
| determinants | 4 | 1 |

Both runs started 2026-11-17 02:09 and finished all 200,000 iterations (SlaterNet 13:16, self-attention
23:23 the same day; `logs/gpu1.log`, `logs/gpu0.log`) with no non-finite energy.

## Files

- `results/2deg-CoulombMoire/CustomPsiformer/el18_0_N27_V4.44370908_45.0_U17.70578894/` and
  `results/2deg-CoulombMoire/SlaterNet/el18_0_N27_V4.44370908_45.0_U17.70578894/`: `config.json`,
  `train_stats.csv` (`energy` x 3.375559 / 18 = meV per electron), `qmcjax_ckpt_<step>.npz`
  checkpoints (weights and walkers), `device_info.log`.
- `analysis/`: `summary.csv`, `checkpoint_structure_CustomPsiformer.csv`,
  `checkpoint_structure_SlaterNet.csv`, written by `../../code/eps3_checkpoint_structure.py`.
- `evaluation/el18_.../` (self-attention) and `evaluation/SlaterNet_el18_.../`: frozen-weight
  evaluations (`../../code/launch_evaluation_eps3.sh`, `../../code/evaluate_authors_weights.py
  --inverse-eps 1/3 --network ...`).
- `results/frozen_energies.csv`, `results/frozen_structure.csv`, `results/frozen_site_pattern.csv`,
  `figures/frozen_density_pair_correlation.png`: written by `../../code/eps3_evaluation_results.py`.
- `logs/`: training logs and GPU and CPU/memory monitor files.

## Results: training

Training energy = mean over the last 40,000 iterations with a blocking error; structure from the
walkers in the checkpoints (`analysis/`).

| | self-attention | SlaterNet |
|---|---|---|
| energy, meV per electron | -95.9563(2) | -94.2734(8) |
| S(kappa), last 20 % (honeycomb: 4.5) | 0.680 (9,216 walkers) | 0.553 (6,144 walkers) |
| S(kappa), all checkpoints | 0.59 to 0.71 (43 checkpoints) | 0.53 to 0.57 (23 checkpoints) |
| sublattice shares (honeycomb: 0, 1/2, 1/2) | 0.329, 0.331, 0.340 | 0.348, 0.346, 0.306 |

## Results: final weights frozen

20,480,000 configurations per run; both evaluations passed the check against the end of training.
The third column is our own code's self-attention run at eps = 3 with the Table II settings
(`runs/stage08/18_electrons_27_sites_eps3_real_gradient/`). Numbers from `results/`.

| eps = 3, frozen weights | authors' code, self-attention | authors' code, SlaterNet | our code, self-attention |
|---|---|---|---|
| energy, meV per electron | -95.9339(2) | -94.2526(11) | -95.8838(2) |
| training average (last 20 %) | -95.9563(2) | -94.2734(8) | -95.9056(2) |
| S(kappa) (honeycomb: 4.5) | 0.666 | 0.551 | 0.631 |
| sublattice shares (honeycomb: 0, 1/2, 1/2) | 0.325, 0.332, 0.344 | 0.352, 0.342, 0.306 | 0.329, 0.343, 0.328 |
| site occupations, lowest to highest (uniform: 0.667) | 0.51 to 0.79 | 0.25 to 0.98 | 0.43 to 0.87 |
| site pattern, sum over the 27 wave vectors | 0.26 | 3.58 | 0.88 |
| ... at +-kappa (honeycomb: 9) | 0.01 | 0.06 | 0.01 |
| ... at the six wave vectors with \|q\| = 2.418 | 0.09 | 2.40 (1.18 at each of +-(0, 1/3)) | 0.22 |

![eps = 3, final weights frozen](figures/frozen_density_pair_correlation.png)

- No honeycomb in any of the three runs.
- SlaterNet forms a stripe pattern: rows of nearly full sites (up to 0.98) and, one row in three,
  nearly empty sites (down to 0.25). Its site pattern sits almost entirely at one pair of wave
  vectors, +-(0, 1/3) in units of the moire reciprocal vectors. It is 1.68 meV per electron above
  the self-attention network.
- The authors' self-attention run (released settings) is 0.050 meV per electron below our code's
  run (Table II settings), with less uneven site occupations.
- Frozen energies are 0.021 to 0.022 meV per electron above the training averages in all three.
- One run per network. The same self-attention run from seed 42 found a honeycomb with a lower
  energy: `../18_electrons_27_sites_eps3_seed42/`.
