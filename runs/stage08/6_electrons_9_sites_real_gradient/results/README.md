# 6 electrons, 9 sites — results tables

Three tables, one row per run, written by
`learn/stage08_own_code/analysis/6_electrons_9_sites/plot_weights.py`. Energies are in meV per
electron unless noted. Errors are one standard error from a blocking analysis. Every table has
the columns `electrons` (6) and `sites` (9).

## energies_meV_per_electron.csv

| Column | Meaning |
|---|---|
| `run`, `network`, `eps` | the run folder in `../training/`, the network, the dielectric constant |
| `E_training_last20pct`, `_error` | mean energy over the last 20 % of training (iterations 160,000–199,999) |
| `training_drift`, `_error` | mean of the first half of that window minus the second half; positive = still falling |
| `E_frozen_weights`, `_error` | energy of the final weights, frozen, over 10,000 steps × 1024 walkers |
| `E_fig5_read_by_eye` | the paper's Fig. 5 value, read off the plot |
| `kinetic`, `moire`, `coulomb` | the three parts of the frozen-weight energy; they add up to `E_frozen_weights` |
| `sigma_local_energy_meV` | standard deviation of the local energy over the walkers, meV, whole system (zero for an exact eigenstate) |
| `pmove` | fraction of proposed moves accepted |
| `evaluation_steps`, `configurations` | amount sampled (configurations = steps × 1024) |
| `steps_per_second` | evaluation speed, compilation included |

## electron_structure.csv

Where the electrons are, from the same 10,240,000 configurations per run. Each electron is
assigned to its nearest site.

| Column | Meaning |
|---|---|
| `P_honeycomb` | fraction of configurations that are one of the three honeycomb patterns |
| `P_largest_honeycomb` | the most frequent of the three |
| `P_honeycomb_if_random` | `P_honeycomb` if the one-electron-per-site arrangements were random (3 of 84) |
| `P_two_nearest_one_site` | fraction of configurations with two electrons nearest the same site |
| `g_site_neighbours`, `g_site_sqrt3` | ⟨n_k n_l⟩ / (⟨n_k⟩⟨n_l⟩) for site pairs at distance 1 and √3. An equal mixture of the three honeycombs gives 0.75 and 1.5; random filling gives 0.94 and 0.94. |
| `occupation_min`, `occupation_max` | least and most filled site (2/3 each if even) |
| `S_kappa` | structure factor ⟨\|ρ_q\|²⟩ / N at the corner κ of the moiré Brillouin zone, averaged over its 6 copies; 1.5 for electrons fixed on a honeycomb |
| `S_kappa_connected` | the same without the static part \|⟨ρ_q⟩\|² / N |
| `S_kappa_first_half`, `_second_half` | `S_kappa` over each half of the evaluation |

## own_vs_authors.csv

Our runs against the reference run of the authors' code (its numbers from
`runs/archive/stage08_authors_code/results/`). `_ours` and `_authors` are the same quantity from
the two codes; `_difference` is ours minus the authors', with the two errors combined.

| Column | Meaning |
|---|---|
| `E_frozen_…` | frozen-weight energies |
| `E_training_…` | last-20 % training means |
| `sigma_local_energy_meV_…` | spread of the local energy (meV, whole system) |
| `S_kappa_…`, `P_honeycomb_…`, `occupation_min_…`, `occupation_max_…` | as in `electron_structure.csv` |
