# run_folder_before_the_move

Files of `runs/18_electrons_27_sites_eps3_seed42/` that covered two runs before 2026-11-23, when the
field run was moved to this archive: `how_this_was_started.sh`, `changes.diff`, `results/` and
`figures/`. The ordinary run is now documented in `../../../runs/18_electrons_27_sites_eps3_seed42/`,
the field run in `../README.md`. Paths below are relative to this folder.

## The two runs

Both use the authors' code (`external/PeriodicWave`, commit
`6525d2f3eec53f085b55d485e1bff45d61ef1782`, no file changed), released settings, 18 electrons on 27
sites, eps = 3, self-attention network, fixed seed 42. Both start from the same weights and walkers
(iteration 0: the same pmove, 0.16832682, in both `train_stats.csv` files).

| | field run (GPU 0) | ordinary run (GPU 1) |
|---|---|---|
| iterations 0 to 19,999 | the authors' Hamiltonian plus the honeycomb field | the authors' Hamiltonian |
| iterations 20,000 to 199,999 | the authors' Hamiltonian, continued from the checkpoint at 19,999 | the authors' Hamiltonian |
| afterwards | final weights frozen, evaluated without the field | the same |

`how_this_was_started.sh GPU ordinary|field` started them (2026-11-19 05:15). Output:
`../../../runs/18_electrons_27_sites_eps3_seed42/ordinary/` and `../honeycomb_field/phase1_field_on/`,
`../honeycomb_field/phase2_field_off/`.

## What is changed (changes.diff)

- `../../../runs/18_electrons_27_sites_eps3_seed42/run_2deg_triangular_potential_seed42.py`: their script plus `cfg.debug.deterministic = True`, so
  their `train.py` uses seed 42 instead of a seed from the clock. Used by the ordinary run and by
  phase 2 of the field run.
- `../run_2deg_triangular_potential_seed42_field.py`: the same plus three lines: the local energy is
  `honeycomb_field.local_energy`, the field strength is 0.5, and `cfg.optim.iterations = 20000`.
- `../honeycomb_field.py`: the authors' local energy plus
  E_field = lambda * sum_i sum_j cos(kappa_j . r_i), which raises sublattice 0 by
  4.5 lambda = 7.6 meV (lambda = 0.5 code units). Tested in `../test_honeycomb_field.py` (6 tests).

## Results

Frozen-weight evaluation, 20,480,000 configurations per run, field off; both passed the check
against the end of training. Numbers from `results/frozen_energies.csv` and
`results/frozen_structure.csv`.

| eps = 3, self-attention, released settings | seed 42, ordinary | seed 42, field until 20,000 | first run (clock seed) |
|---|---|---|---|
| frozen energy (meV per electron) | **-96.1305(2)** | **-96.1335(1)** | -95.9339(2) |
| training, last 20 % (160,000 to 199,999) | -96.1437(1) | -96.1434(1) | -95.9563(2) |
| frozen minus first run | **-0.1967(3)** | **-0.1996(3)** | |
| S(kappa) (connected part); perfect honeycomb 4.5 | 2.649 (0.461) | 2.628 (0.465) | 0.666 (0.663) |
| sublattice shares 0 / 1 / 2 | 0.482 / 0.482 / **0.036** | **0.037** / 0.481 / 0.482 | 0.325 / 0.332 / 0.344 |
| site occupations, lowest to highest | 0.067 to 0.967 | 0.073 to 0.965 | 0.513 to 0.788 |
| site pattern at +-kappa (sum over all 27 wave vectors) | 7.149 (7.149) | 7.092 (7.092) | 0.010 (0.261) |
| kinetic / moire / Coulomb (meV per electron) | 26.335 / -29.337 / -93.129 | 25.994 / -29.069 / -93.058 | 22.867 / -25.911 / -92.890 |
| frozen minus training | +0.013 | +0.010 | +0.022 |

![seed 42, frozen weights](figures/frozen_density_pair_correlation.png)

Checkpoints (`results/checkpoint_structure.csv`, 1024 walkers each):
- ordinary run: honeycomb with sublattice 2 nearly empty at all 44 checkpoints, from iteration 4,709
  on (share 0.031 to 0.040, S(kappa) 2.60 to 2.72);
- field run: sublattice 0 share 0.026 to 0.028 in phase 1 (5 checkpoints; 0.027 and S(kappa) 2.75 at
  19,999, `../honeycomb_field/phase1_check.csv`), 0.027 to 0.039 in phase 2 (39 checkpoints).

- The ordinary run formed the honeycomb without any field.
- The field run's honeycomb survived 180,000 iterations without the field. The two runs end in the
  same honeycomb shifted by one site (a different empty sublattice); their frozen energies differ by
  0.0029(2) meV per electron.
- Both are 0.197 to 0.200 meV per electron below the clock-seed run.
