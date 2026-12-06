# archive/eps3_seed42_honeycomb_field

A run of the authors' code at eps = 3 (released settings, self-attention, seed 42) with an extra
field during the first 20,000 iterations. Moved here on 2026-11-23 from
`../../runs/18_electrons_27_sites_eps3_seed42/`. The scripts here still expect their old location
(for example `run_2deg_triangular_potential_seed42.py` next to them), so they do not run from this
folder.

## What was run

1. Iterations 0 to 19,999: the authors' Hamiltonian plus a field
   E_field = lambda * sum_i sum_j cos(kappa_j . r_i), lambda = 0.5 code units (`honeycomb_field.py`).
   kappa_j are the three corners of the moire Brillouin zone. The field raises the sites of one
   sublattice (sublattice 0) by 4.5 lambda = 7.6 meV relative to the other two.
2. From the checkpoint at iteration 19,999: iterations 20,000 to 199,999 with the plain seed-42
   script (`../../runs/18_electrons_27_sites_eps3_seed42/run_2deg_triangular_potential_seed42.py`,
   no field).
3. The final weights frozen and evaluated without the field (20,480,000 configurations).

The phase-1 `config.json` differs from the seed-42 run's only in `optim.iterations` (20000),
`system.make_local_energy_fn` (`honeycomb_field.local_energy`) and `honeycomb_field_strength`
(0.5). The phase-2 `config.json` equals the seed-42 run's. While the field is on, the energies in
phase 1's `train_stats.csv` include the field term.

## Result

- At iteration 19,999 sublattice 0 held 2.7 % of the electrons (`honeycomb_field/phase1_check.csv`).
  With the field off it stayed between 2.7 % and 3.9 % at every checkpoint to the end.
- Frozen energy -96.1335(1) meV per electron, S(kappa) 2.63, sublattice shares 0.037 / 0.481 / 0.482.
- The same seed without any field (`../../runs/18_electrons_27_sites_eps3_seed42/`) formed a
  honeycomb by itself, with sublattice 2 empty, frozen energy -96.1305(2). The two frozen energies
  differ by 0.0029(2) meV per electron.

## Contents

| here | location before the move |
|---|---|
| `honeycomb_field/` (`phase1_field_on/`, `phase2_field_off/` with its `evaluation/`, `phase1_check.csv`) | `runs/18_electrons_27_sites_eps3_seed42/honeycomb_field/` |
| `honeycomb_field.py`, `test_honeycomb_field.py`, `run_2deg_triangular_potential_seed42_field.py` | `runs/18_electrons_27_sites_eps3_seed42/` |
| `run_folder_before_the_move/` (README.md, how_this_was_started.sh, changes.diff, results/, figures/) | the files of `runs/18_electrons_27_sites_eps3_seed42/` that covered both runs, as they were |
| `logs/gpu0*` | `runs/18_electrons_27_sites_eps3_seed42/logs/` (training of this run) |
| `logs/evaluation_seed42_gpu0*` | `authors_exact_code_runs/logs/` (its frozen-weight evaluation) |
