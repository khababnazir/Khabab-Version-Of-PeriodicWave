# Reproduction of Geier, Nazaryan, Zaklama & Fu, Phys. Rev. B 112, 045119 (2025)

*Self-attention neural network for solving correlated electron problems in solids*, DOI 10.1103/qxc3-bkc7.

The system is spin-polarised electrons in the triangular moiré potential of WSe₂/WS₂ at filling 2/3
(6 electrons on 9 sites, 18 electrons on 27 sites), solved by variational Monte Carlo with two
neural-network wave functions: the self-attention network and SlaterNet (no attention).

The repository has two parts:

- `learn/`: a reimplementation of the method, written stage by stage.
- Runs of the authors' released code, PeriodicWave (`external/PeriodicWave`, a git submodule pinned at
  commit `6525d2f`, not modified).

All energies below are in meV per electron.

## What is where

| Path | Contents |
|---|---|
| `docs/` | `reproduction_map.md` (the paper and the released code compared), `code_map.md` (which code does what), `learning_path.md` (the stages) |
| `learn/` | the reimplementation: `stage01_mlp`, `stage03_slater`, `stage04_mcmc`, `stage05_attention`, `stage06_natural_gradient`, `stage07_ewald`, `stage08_own_code` (training program `train_moire.py` and the analysis); `archive/stage08_authors_code/` (the driver used for the 6-electron runs of the authors' code) |
| `runs/` | data of the reimplementation's runs: `stage06/`, `stage08/` (6 electrons / 9 sites and 18 electrons / 27 sites); `archive/stage08_authors_code/` (authors' code, 6 electrons / 9 sites) |
| `authors_exact_code_runs/` | the authors' code, 18 electrons / 27 sites: ε = 5 and 10 with their released settings and with the paper's Table II settings; ε = 3; frozen-weight evaluations |
| `eps3_seed_screen/` | ε = 3: many 5,000-iteration starts of both codes (how often does a start reach the honeycomb crystal?), and two 200,000-iteration runs from seed 36 |
| `paradox_solution_twisted_boundaries/` | the reimplementation at ε = 5 with a twisted boundary condition |
| `talk_figures/` | `results_figures.py` (see below) |
| `results/stage06_full/` | a second run of the Stage 6 full-gradient training (seed 0); same final energy as `runs/stage06/full` |
| `figures/` | `stage06_training.png` |
| `notes/` | one file per stage; only `stage07.md` has content |
| `progress/` | dated working logs |
| `env/` | `setup_env.sh`, `requirements-gpu.txt` (pinned input), `freeze-actual.txt` (what was installed) |

The data folders have their own `README.md` files with commands and full results.

## Main results

### Table I: 18 electrons on 27 sites, self-attention network

"Training" is the mean energy over the last 20 % of training iterations. "Frozen" is the final weights
evaluated on 20,480,000 configurations. Sources: `authors_exact_code_runs/results/settings_comparison.csv`
and `authors_exact_code_runs/results/frozen_energies.csv`.

| Code | Settings | ε | Training | Frozen | Paper, Table I |
|---|---|---|---|---|---|
| authors' | released | 5 | −59.1187(1) | −59.1015(2) | −59.127(9) |
| authors' | Table II | 5 | −59.0920(1) | −59.0773(2) | −59.127(9) |
| reimplementation | Table II | 5 | −59.0933(1) | −59.0758(2) | −59.127(9) |
| authors' | released | 10 | −32.0606(1) | −32.0487(1) | −32.070(7) |
| authors' | Table II | 10 | −32.0471(1) | −32.0345(1) | −32.070(7) |
| reimplementation | Table II | 10 | −32.0472(1) | −32.0354(2) | −32.070(7) |

- With the same (Table II) settings, the two codes give the same frozen energy to within 0.002 meV.
- With the released settings, the authors' training averages lie 0.008 (ε = 5) and 0.009 (ε = 10) above
  Table I, within about one paper error bar. With the Table II settings they lie 0.035 and 0.023 above.
- Frozen energies lie 0.012 to 0.018 above the training averages in every run.
- None of these runs shows the honeycomb crystal of the paper's Fig. 6 at ε = 5: S(κ) is 0.72 to 0.74 and
  each of the three sublattices holds 0.33 of the electrons.

SlaterNet, reimplementation, Table II settings, frozen
(`runs/stage08/18_electrons_27_sites_real_gradient/results/table1.csv`): −57.8780(7) at ε = 5 and
−31.1442(6) at ε = 10, against Table I's −58.01(3) and −31.35(2). With the full gradient (imaginary part of
the local energy kept; `runs/stage08/18_electrons_27_sites_full_gradient/`): −58.0743(8) and −31.3491(6).

### Fig. 5: 6 electrons on 9 sites, reimplementation, released settings

Source: `runs/stage08/6_electrons_9_sites_real_gradient/results/energies_meV_per_electron.csv`.

| Network | ε | Frozen | Fig. 5, read by eye |
|---|---|---|---|
| self-attention | 5 | −59.5326(2) | −59.5 |
| SlaterNet | 5 | −57.894(2) | −57.9 |
| self-attention | 10 | −32.2776(1) | −32.3 |
| SlaterNet | 10 | −31.624(1) | −31.6 |

### ε = 3 (not in the paper)

- Authors' code, released settings: the run with seed 42 ended in the honeycomb crystal; the first
  (clock-seeded) run did not. Frozen energies −96.1305(2) and −95.9339(2): the honeycomb is 0.197 lower
  (`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/results/frozen_energies.csv`).
- Seed screen, 5,000 iterations per start (`eps3_seed_screen/results/screen.csv`; a start counts as a
  honeycomb when its emptiest sublattice holds less than 15 % of the electrons): authors' code 0 of 20
  seeds; reimplementation 1 of 36 (seed 36); reimplementation started from the authors' seed-42 initial
  weights 2 of 8.
- Reimplementation, seed 36, trained to 200,000 iterations, frozen: −96.1361(2) (self-attention) and
  −94.5399(10) (SlaterNet). Authors' code, frozen: −96.1305(2) (self-attention, seed 42) and −94.2526(11)
  (SlaterNet).

### Twisted boundary condition (ε = 5)

With twist (1/3, 1/3) the reimplementation reaches no honeycomb either: S(κ) = 0.631, against 0.722 for
the periodic run (`paradox_solution_twisted_boundaries/results/energies.csv`).

## Talk figures

`talk_figures/results_figures.py` draws the talk's results figures for ε = 3 from frozen evaluations and
training data already in the repository; it trains and evaluates nothing. It writes `training_curve.png`,
`ground_state_reimplementation.png` and `ground_state_authors_code.png` to `talk_figures/figures/`. Run it
from the repository root (CPU; needs numpy, pandas, matplotlib, pyblock):

    python talk_figures/results_figures.py

## Environment

`bash env/setup_env.sh` builds `.venv` with `uv` on Python 3.13 from `env/requirements-gpu.txt` (the pinned
list from the PeriodicWave README), installs `external/PeriodicWave`, and writes `env/freeze-actual.txt`.
The recorded build (`runs/setup_env.log`): Python 3.13.15, jax 0.8.0, two RTX 3090 GPUs.

Git tags: `stage-00`, `stage-01`, `stage-03` to `stage-06`, `9sites-own-code`.
