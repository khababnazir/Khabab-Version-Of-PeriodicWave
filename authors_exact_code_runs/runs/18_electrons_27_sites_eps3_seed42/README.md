# 18_electrons_27_sites_eps3_seed42

One run of the authors' code (`external/PeriodicWave`, commit
`6525d2f3eec53f085b55d485e1bff45d61ef1782`, no file changed) with their released settings: 18
electrons on 27 sites, eps = 3, self-attention network (`CustomPsiformer`), with a **fixed random
seed, 42**. Everything else is as in the first eps = 3 run
(`../18_electrons_27_sites_eps3_released_settings/`, clock seed): the two `config.json` files differ
only in `debug.deterministic` (False -> True).

A second run from the same seed, with an extra field during the first 20,000 iterations, is in
`../../archive/eps3_seed42_honeycomb_field/`.

## What is changed

- `run_2deg_triangular_potential_seed42.py`: their script with one line added,
  `cfg.debug.deterministic = True` (`changes.diff`). With it, their `train.py` uses seed 42 instead
  of a seed from the clock (`train.py` lines 368-372).
- `check_honeycomb.py`: measures S(kappa) and the three sublattice shares of the walkers in one
  checkpoint.

## How it was started

    bash how_this_was_started.sh GPU

It runs `run_2deg_triangular_potential_seed42.py 18_0 27 0.35 0.3333333333333333 8.031 15 45 CustomPsiformer`
inside `ordinary/`. The run used an earlier version of this script (`bash how_this_was_started.sh 1
ordinary`, kept in `../../archive/eps3_seed42_honeycomb_field/run_folder_before_the_move/`); the
current version runs the same command.

The run went from 2026-11-19 05:15 to 2026-11-20 03:10 (`logs/gpu1.log`): 200,000 iterations,
44 checkpoints, no non-finite energy.

## Files

- `ordinary/results/2deg-CoulombMoire/CustomPsiformer/el18_0_N27_V4.44370908_45.0_U17.70578894/`:
  `config.json`, `train_stats.csv`, `qmcjax_ckpt_<step>.npz` checkpoints, `device_info.log`.
- `ordinary/evaluation/el18_0_N27_V4.44370908_45.0_U17.70578894/`: frozen-weight evaluation of the
  final checkpoint (`../../code/launch_evaluation_seed42.sh`, `../../code/evaluate_authors_weights.py`,
  20,480,000 configurations; it passed the check against the end of training).
- `results/frozen_energies.csv`, `frozen_structure.csv`, `frozen_site_pattern.csv`,
  `checkpoint_structure.csv`, `figures/frozen_density_pair_correlation.png`: written by
  `../../code/seed42_evaluation_results.py`.
- `logs/`: training log and GPU and CPU/memory monitor files.

## Results

| eps = 3, self-attention, authors' code, released settings | seed 42 | first run (clock seed) |
|---|---|---|
| frozen energy (meV per electron) | **-96.1305(2)** | -95.9339(2) |
| training, last 20 % (iterations 160,000 to 199,999) | -96.1437(1) | -95.9563(2) |
| frozen, seed 42 minus first run | **-0.1967(3)** | |
| S(kappa) (connected part); perfect honeycomb 4.5 | 2.649 (0.461) | 0.666 (0.663) |
| sublattice shares 0 / 1 / 2 | 0.482 / 0.482 / **0.036** | 0.325 / 0.332 / 0.344 |
| site occupations, lowest to highest | 0.067 to 0.967 | 0.513 to 0.788 |
| site pattern at +-kappa (sum over all 27 wave vectors) | 7.149 (7.149) | 0.010 (0.261) |
| kinetic / moire / Coulomb (meV per electron) | 26.335 / -29.337 / -93.129 | 22.867 / -25.911 / -92.890 |
| frozen minus training | +0.013 | +0.022 |

![seed 42, frozen weights](figures/frozen_density_pair_correlation.png)

At every checkpoint (`results/checkpoint_structure.csv`, 1024 walkers each), from the first
(iteration 4,709) to the last, the walkers form a honeycomb with sublattice 2 nearly empty:
share 0.031 to 0.040, S(kappa) 2.60 to 2.72, in all 44 checkpoints.

- With the same code and settings, the two random starts end in different states: seed 42 in the
  honeycomb Wigner crystal, the clock-seed run in an even, liquid-like state.
- The honeycomb's frozen energy is 0.197 meV per electron below the clock-seed run, about 750
  combined error bars.
- The two halves of the seed-42 evaluation differ by 2.2 combined error bars
  (`results/frozen_energies.csv`, column `halves_apart_in_errors`).
- Of the two self-attention runs of the authors' code at eps = 3 without a field, one found the
  honeycomb. Our own code at eps = 3 with the released settings and two seeds (42 and 43) is in
  `runs/stage08/18_electrons_27_sites_eps3_released_seeds/`.
