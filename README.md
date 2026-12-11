# Neural Quantum States for Interacting Electrons in a Moiré Material

**Presenter:** Khabab Nazir
**Course:** Machine Learning for Physics Research, final project

This project reimplements the method of M. Geier, K. Nazaryan, T. Zaklama and L. Fu,
*Self-attention neural network for solving correlated electron problems in solids*,
Phys. Rev. B 112, 045119 (2025), [doi:10.1103/qxc3-bkc7](https://doi.org/10.1103/qxc3-bkc7),
and compares it with the authors' released code, PeriodicWave.

The system is 18 spin-polarised electrons on 27 sites of the triangular moiré potential of WSe₂/WS₂
(filling 2/3) at dielectric constant ε = 3. Two neural-network wave functions are trained by
variational Monte Carlo: the self-attention network and SlaterNet (no attention).

## Main results

Energy per electron (meV) of the final networks. Each value is the average over 20,480,000 electron
configurations (20,000 steps × 1,024 walkers), sampled with the weights fixed. The number in brackets
is the error of the last digits.

| Network | Reimplementation (seed 36) | Authors' code |
|---|---|---|
| Self-attention | −96.1361(2) | −96.1305(2) |
| SlaterNet | −94.5399(10) | −94.2526(11) |

The figures of the presentation are made by `talk_figures/results_figures.py`:

- `training_curve.png`: the energy at every training iteration of the reimplementation
- `ground_state_reimplementation.png`: electron density and pair correlation, reimplementation
- `ground_state_authors_code.png`: the same for the authors' code

## Repository layout

| Path | Contents |
|---|---|
| `learn/` | the reimplementation; the training program is `learn/stage08_own_code/train_moire.py`, the evaluation of trained weights `learn/stage08_own_code/analysis/evaluate_weights.py` |
| `train_seed36.sh` | trains the two networks again with seed 36 (see below) |
| `eps3_seed_screen/long/` | the two seed-36 runs of the presentation: `ours_seed_36/` (self-attention) and `slaternet_seed_36/`, each with `settings.json`, `train_stats.csv` and checkpoints; `evaluation/` holds the evaluations of their final weights |
| `authors_exact_code_runs/` | runs of the authors' code used for comparison |
| `external/PeriodicWave/` | the authors' code (git submodule, commit `6525d2f`, not modified) |
| `talk_figures/results_figures.py` | draws the result figures of the presentation and prints the table above |
| `env/` | environment setup |
| `archive/` | material not used in the presentation |

## Environment

**Training (GPU).** Linux and an NVIDIA GPU with CUDA 12; our runs used an NVIDIA GeForce RTX 3090.
Python 3.13 with jax 0.8.0 (CUDA 12), kfac-jax (commit `55111a1`), folx (commit `d05c107`),
numpy 2.3.4, pandas 2.3.3, scipy 1.16.2 and pyblock 0.6. The full pinned list is
`env/requirements-gpu.txt`. `bash env/setup_env.sh` builds this environment in `.venv/` with `uv`;
the script expects the repository at `~/moire-nnvmc`.

**Table and figures only (CPU).** Python 3 with numpy, pandas, matplotlib, pyblock and jax.
Tested on CPU with Python 3.13, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, pyblock 0.6 and jax 0.8.0.

## How to reproduce

### 1. Get the code and data (about 2.4 GB)

    git clone --recurse-submodules https://github.com/khababnazir/Khabab-Version-Of-PeriodicWave.git ~/moire-nnvmc
    cd ~/moire-nnvmc

### 2. The table and the figures from the saved runs (CPU, under a minute)

    python -m pip install numpy pandas matplotlib pyblock jax
    python talk_figures/results_figures.py

The script reads the saved evaluations and training data; it trains nothing. It writes the three
figures to `talk_figures/figures/` and prints:

    reimplementation attention final-weight energy -96.1361 +- 0.0002 meV per electron
    reimplementation slaternet final-weight energy -94.5399 +- 0.0010 meV per electron
    authors          attention final-weight energy -96.1305 +- 0.0002 meV per electron
    authors          slaternet final-weight energy -94.2526 +- 0.0011 meV per electron
    colour scales: density 0 to 5.74 per a_M^2, g(dr) 0 to 3.30

### 3. Train the two networks again (GPU)

    bash env/setup_env.sh
    bash train_seed36.sh attention
    bash train_seed36.sh slaternet

- **Seed 36 is fixed inside `train_seed36.sh`** and cannot be changed from the command line. Both runs
  in the presentation used seed 36. All other settings are those of the presentation's runs
  (`eps3_seed_screen/long/*/settings.json`).
- Each command trains for 200,000 iterations, evaluates the final weights (20,000 steps × 1,024
  walkers) and prints the final energy in meV per electron. Output: `reproduce/`.
- Training time on one RTX 3090: about 13 hours for the self-attention network and 3.3 hours for
  SlaterNet, plus the evaluation.
- The presentation's self-attention run was trained in two parts: iterations 0 to 5,000, then
  continued to 200,000 from the saved checkpoint. A checkpoint stores the weights, the optimiser state,
  the walkers, the step width and the random key, so `train_seed36.sh` runs the same training in one go.
- The seed matters at ε = 3: with these settings, seed 36 was the only one of seeds 1 to 36 whose
  self-attention network formed the honeycomb pattern within 5,000 iterations
  (`eps3_seed_screen/results/screen.csv`).
