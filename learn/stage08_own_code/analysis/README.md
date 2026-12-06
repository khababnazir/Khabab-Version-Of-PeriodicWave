# Stage 8 analysis (our code) — everything after training

Two systems were trained with our code. Each has a folder of analysis scripts here and a data
folder in `runs/stage08/`:

| System | Paper | Scripts | Data: `training/`, `evaluation/`, `figures/`, `results/` |
|---|---|---|---|
| 6 electrons on 9 sites | Fig. 5 | `6_electrons_9_sites/` | `runs/stage08/6_electrons_9_sites_real_gradient/` |
| 18 electrons on 27 sites | Table I, Fig. 6 | `18_electrons_27_sites/` | `runs/stage08/18_electrons_27_sites_real_gradient/` and the other `18_electrons_27_sites_*` folders |

The files directly in this folder are shared by both systems. Nothing here changes a training run.

## Shared (this folder)

| File | What it is for | Writes |
|---|---|---|
| `evaluate_weights.py` | Evaluates one trained network with its weights frozen at the final checkpoint (or `--checkpoint N`). Rebuilds the network from the run's `settings.json`. Measures the energy (kinetic, moiré and Coulomb parts) and, on the same samples, the observables of `observables.py`. Default `--steps`: 10,000 at 6 electrons, 5,000 at 18 (with 4096 walkers, 20,480,000 configurations). Other options: `--burn-in`, `--seed`, `--out`. Takes the GPU lock that training also uses. | `evaluation/<run>/` beside the run's `training/` folder |
| `observables.py` | Turns sampled electron positions into the density, the pair correlation, site occupations, filling patterns (9 sites only) and the structure factor S(q). | — |
| `launch_evaluation.sh` | `bash launch_evaluation.sh GPU SYSTEM [RUN[@N] ...]`: evaluates runs of one system one after the other on one GPU; `RUN@N` evaluates checkpoint N. A finished evaluation is not repeated. | `runs/stage08/SYSTEM/evaluation/logs/` |
| `test_evaluate_weights.py` | Tests of `evaluate_weights.py` at 6 and 18 electrons: the energy split, reading the checkpoint's own weights, consistent output files, the sanity check, the network rebuilt from `settings.json`. | — |
| `test_observables.py` | Tests of `observables.py` in the 9- and 27-site cells: site positions, minimum image, honeycomb patterns, normalisations, S(q) of a perfect honeycomb. | — |

`evaluate_weights.py` is rewritten with our code (network, local energy and Metropolis moves from
`train_moire.py`). The other files are adapted from the analysis of the authors'-code run in
`learn/archive/stage08_authors_code/analysis/`, which has files of the same names.

## 6 electrons on 9 sites (`6_electrons_9_sites/`) — Fig. 5

| File | What it is for | Writes (in `runs/stage08/6_electrons_9_sites_real_gradient/`) |
|---|---|---|
| `analyse_runs.py` | Training energy in meV per electron, the last 20 % averaged with a blocking error bar, a drift check, and the training curves against the paper's Fig. 5. | `figures/1_training_curves_vs_fig5.png` |
| `plot_weights.py` | Figures 2–7 and the result tables from the frozen-weight evaluations, including the comparison with the authors'-code reference run (`own_vs_authors.csv`, figure 7). | `figures/2_…` to `figures/7_…`, `results/*.csv` |
| `check_translation_symmetry.py` | Checks whether a trained network keeps the moiré lattice's translation symmetry. CPU; prints only. | — |

## 18 electrons on 27 sites (`18_electrons_27_sites/`) — Table I and Fig. 6

Paths in the last column are relative to `runs/stage08/`.

| File | What it is for | Writes |
|---|---|---|
| `table1_results.py` | Frozen-weight and training energies against the paper's Table I, correlation energy, S(κ) and sublattice occupations, and the paper's Fig. 6 for both networks. `--gradient full` for the full-gradient runs. | `results/table1.csv`, `structure.csv`, `correlation_energy.csv`, `figures/1_…` to `figures/4_…` of the chosen folder |
| `compare_gradients.py` | Table I with `--gradient real` against `--gradient full`. Run after both `table1_results.py` runs. | `18_electrons_27_sites_full_gradient/results/real_vs_full.csv`, `correlation_real_vs_full.csv`, `figures/5_real_vs_full.png` |
| `gradient_test_results.py` | The gradient test (SlaterNet ε = 10 continued from iteration 33,545 with each gradient) against the original run, row by row and with frozen weights. | `18_electrons_27_sites_real_gradient/gradient_test/results/*.csv`, `comparison.json`, `gradient_test/figures/gradient_test.png` |
| `checkpoint_structure.py` | S(κ), sublattice shares and related measures at every training checkpoint of the runs given. CPU; reads only complete checkpoints. | `results/checkpoint_structure_<run>.csv` beside each run, `figures/checkpoint_structure.png` in the first run's folder |
| `eps3_results.py` | The attention network at ε = 3 against ε = 5 and 10: energies, S(κ), sublattices, density away from the sites, static density modulation, site pattern, and Fig. 6 with a third column. | `18_electrons_27_sites_eps3_real_gradient/results/energies.csv`, `structure.csv`, `off_site.csv`, `density_modulation.csv`, `site_pattern.csv`, `figures/1_…`, `figures/2_…` |
| `shell_structure.py` | One-electron shells on the 27 (or 9) allowed momenta, how 18 (or 6) electrons fill them, and how much of the measured site pattern lies on the wave vectors between members of the open shell. CPU. | `18_electrons_27_sites_eps3_real_gradient/results/shell_structure.csv` |
| `momentum_sectors.py` | Weights of a trained wave function on the 27 total crystal momenta, from Ψ(X + R)/Ψ(X) over the 27 lattice translations, for six runs. CPU. | `18_electrons_27_sites_eps3_real_gradient/results/momentum_sectors.csv` |
| `authors_code_results.py` | For runs made with the authors' own code: training energy of the last 20 % against Table I, and S(κ) and sublattice shares at each of their checkpoints. Takes the reference folders as arguments. Tests: `test_authors_code_results.py`. | `<reference folder>/analysis/summary.csv`, `checkpoint_structure_eps*.csv`, `checkpoint_structure.png` (the reference folders are now in `authors_exact_code_runs/runs/`) |

## How to run

From this folder (`learn/stage08_own_code/analysis`):

```bash
export PATH="$HOME/.local/bin:$PATH"                  # for uv
../../../.venv/bin/python test_observables.py         # CPU
../../../.venv/bin/python test_evaluate_weights.py    # CPU

# 6 electrons, 9 sites (one GPU)
bash launch_evaluation.sh 0 6_electrons_9_sites_real_gradient
cd 6_electrons_9_sites
uv run --no-project --with matplotlib --with pandas --with pyblock python analyse_runs.py
uv run --no-project --python ../../../../.venv/bin/python --with matplotlib python plot_weights.py
../../../../.venv/bin/python check_translation_symmetry.py
cd ..

# 18 electrons, 27 sites (one queue per GPU)
bash launch_evaluation.sh 0 18_electrons_27_sites_real_gradient attention_18e_eps5 slaternet_18e_eps5
bash launch_evaluation.sh 1 18_electrons_27_sites_real_gradient attention_18e_eps10 slaternet_18e_eps10 slaternet_18e_eps10@33545
cd 18_electrons_27_sites
UV="uv run --no-project --python ../../../../.venv/bin/python --with matplotlib --with pyblock"
$UV python table1_results.py
$UV python table1_results.py --gradient full
$UV python compare_gradients.py
$UV python gradient_test_results.py
$UV python eps3_results.py
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= $UV python checkpoint_structure.py RUN [RUN ...]
```

The project environment has no matplotlib; `uv run --no-project ... --with matplotlib` adds it for
one command without changing the environment.
