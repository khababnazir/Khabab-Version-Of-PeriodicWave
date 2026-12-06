# results — the main numbers

Two tables, one row per run, written by
`learn/archive/stage08_authors_code/analysis/plot_weights.py`. Errors are one standard error from
a blocking analysis.

## energies_meV_per_electron.csv

Energies in meV per electron unless noted.

| Column | Meaning |
|---|---|
| `run`, `network`, `eps` | run folder in `../training/`, network, dielectric constant ε |
| `E_training_last20pct`, `_error` | mean energy over the last 20 % of training (iterations 160,000–199,999) |
| `training_drift`, `_error` | mean of the first half of that window minus the second half (positive = still falling) |
| `E_frozen_weights`, `_error` | energy of the final weights, frozen, over 10,000 steps × 1024 walkers |
| `E_fig5_read_by_eye` | the paper's Fig. 5 value read off the plot (about ±0.05) |
| `kinetic`, `moire`, `coulomb` | the three parts of the frozen-weight energy; they add up to `E_frozen_weights` |
| `sigma_local_energy_meV` | standard deviation of the local energy over the walkers, in meV for the whole system (zero for an exact eigenstate) |
| `pmove` | fraction of proposed moves accepted |
| `evaluation_steps`, `configurations` | amount sampled (configurations = steps × 1024) |
| `steps_per_second` | evaluation speed |

## electron_structure.csv

From the same 10,240,000 configurations per run. Each electron is assigned to its
nearest site.

| Column | Meaning |
|---|---|
| `P_honeycomb` | fraction of configurations that are one of the three honeycomb arrangements |
| `P_largest_honeycomb` | the most frequent of the three |
| `P_honeycomb_if_random` | `P_honeycomb` if the one-electron-per-site arrangements were random (3 of 84) |
| `P_two_nearest_one_site` | fraction with two electrons nearest the same site |
| `g_site_neighbours`, `g_site_sqrt3` | ⟨n_k n_l⟩ / (⟨n_k⟩⟨n_l⟩) for site pairs at distance 1 and √3. An equal mixture of the three honeycombs gives 0.75 and 1.5; random filling gives 0.94 and 0.94. |
| `occupation_min`, `occupation_max` | least and most filled site (2/3 if uniform) |
| `S_kappa` | S(q) = ⟨\|ρ_q\|²⟩ / N at the Brillouin-zone corner κ, averaged over its 6 copies. A honeycomb with electrons exactly on the sites gives 1.5. |
| `S_kappa_connected` | the same without the static part \|⟨ρ_q⟩\|² / N |
| `S_kappa_first_half`, `_second_half` | `S_kappa` over each half of the evaluation |
