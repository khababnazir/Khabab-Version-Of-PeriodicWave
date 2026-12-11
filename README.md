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

| Network | Reimplementation | Authors' code |
|---|---|---|
| Self-attention | −96.1361(2) | −96.1305(2) |
| SlaterNet | −94.5399(10) | −94.2526(11) |

The figures of the presentation: the electron density and pair correlation of both networks, for the
reimplementation and for the authors' code, and the energy at every training iteration of the
reimplementation.

## How these results were obtained

Four training runs, each on one NVIDIA GeForce RTX 3090: ε = 3, 18 electrons on 27 sites, the
authors' released settings, 1,024 walkers, 200,000 iterations.

| Run | Program | Seed | Saved in |
|---|---|---|---|
| reimplementation, self-attention | `learn/stage08_own_code/train_moire.py --network attention` | 36 | `eps3_seed_screen/long/ours_seed_36/` |
| reimplementation, SlaterNet | `learn/stage08_own_code/train_moire.py --network slaternet` | 36 | `eps3_seed_screen/long/slaternet_seed_36/` |
| authors' code, self-attention | their script with the seed fixed to 42 (`run_2deg_triangular_potential_seed42.py`, one line added: `changes.diff`) | 42 | `authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/ordinary/` |
| authors' code, SlaterNet | their script, unchanged | from the clock | `authors_exact_code_runs/runs/18_electrons_27_sites_eps3_released_settings/` |

- The reimplementation runs used the options `--eps 3 --electrons 18 --settings released
  --laplacian folx --determinants slogdet --gradient real --seed 36 --iterations 200000`.
  The self-attention run was trained in two parts: iterations 0 to 5,000, then continued to 200,000
  from the saved checkpoint.
- The authors' scripts were run with the arguments `18_0 27 0.35 0.3333333333333333 8.031 15 45`
  followed by `CustomPsiformer` (self-attention) or `SlaterNet`.
- The final weights of every run were then evaluated: weights fixed, 20,000 steps × 1,024 walkers.
  Programs: `learn/stage08_own_code/analysis/evaluate_weights.py` (reimplementation) and
  `authors_exact_code_runs/code/evaluate_authors_weights.py` (authors' code; it uses their wave
  function, sampler and local energy).
- The figures and the table were drawn from these evaluations and from the training data by
  `talk_figures/results_figures.py`.

## Environment

**Training and evaluation (GPU).** Linux and an NVIDIA GPU with CUDA 12; our runs used an NVIDIA
GeForce RTX 3090. Python 3.13 with jax 0.8.0 (CUDA 12), kfac-jax (commit `55111a1`), folx (commit
`d05c107`), numpy 2.3.4, pandas 2.3.3, scipy 1.16.2 and pyblock 0.6; the full pinned list is
`env/requirements-gpu.txt`. `bash env/setup_env.sh` builds this environment in `.venv/` with `uv`,
installs the authors' code from `external/PeriodicWave`, and adds matplotlib for the figures. The
script expects the repository at `~/moire-nnvmc`.

**Figures and table only (CPU).** Python 3 with numpy, pandas, matplotlib, pyblock and jax. Tested on
CPU with Python 3.13, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, pyblock 0.6 and jax 0.8.0.

## How to reproduce

### 1. Get the code and data (about 2.4 GB)

    git clone --recurse-submodules https://github.com/khababnazir/Khabab-Version-Of-PeriodicWave.git ~/moire-nnvmc
    cd ~/moire-nnvmc

For the GPU steps (B and C below), build the environment once and use it:

    bash env/setup_env.sh
    source .venv/bin/activate

### 2. Three ways to reproduce

All three end with the same figure script, `reproduce/make_figures.py`. It writes the table
(`final_energies.csv`, also printed) and the figures `ground_state_reimplementation.png`,
`ground_state_authors_code.png`, `training_curve_reimplementation.png` and
`training_curve_authors_code.png` to `reproduce/figures/<presentation|saved_weights|new>/`.
Each run can also be reproduced on its own: when only one network of a code is there, its density,
pair correlation and training curve are drawn alone, in files named after the network
(for example `ground_state_reimplementation_slaternet.png`).

**A. From the evaluations used in the presentation (CPU, under a minute)**

    python -m pip install numpy pandas matplotlib pyblock jax      # not needed inside .venv
    python reproduce/make_figures.py presentation

This draws the presentation's figures from the saved evaluations and prints the table:

    reimplementation attention final energy -96.1361 +- 0.0002 meV per electron
    reimplementation slaternet final energy -94.5399 +- 0.0010 meV per electron
    authors          attention final energy -96.1305 +- 0.0002 meV per electron
    authors          slaternet final energy -94.2526 +- 0.0011 meV per electron

**B. Evaluate the presentation's saved final weights on your GPU (no training)**

    bash reproduce/evaluate_saved.sh reimplementation attention
    bash reproduce/evaluate_saved.sh reimplementation slaternet
    bash reproduce/evaluate_saved.sh authors attention
    bash reproduce/evaluate_saved.sh authors slaternet
    python reproduce/make_figures.py saved_weights

The final weights of all four runs are in the repository. Each command repeats the evaluation of
one network on your machine. On one RTX 3090 the four evaluations took 70, 19, 76 and 19 minutes.

**C. Train all four networks again on your GPU**

    bash reproduce/train.sh reimplementation attention
    bash reproduce/train.sh reimplementation slaternet
    bash reproduce/train.sh authors attention
    bash reproduce/train.sh authors slaternet
    python reproduce/make_figures.py new

Each command trains one network from the start with the seed and settings of the presentation's
run, then evaluates its final weights. The seeds are fixed inside `reproduce/train.sh`: 36 for both
reimplementation runs, 42 for the authors' self-attention run; the authors' SlaterNet run takes its
seed from the clock, as in the presentation. Training on one RTX 3090 took about 13 hours and
3.3 hours (reimplementation: self-attention, SlaterNet) and about 22 hours and 11 hours (authors'
code), plus the evaluation. Output: `reproduce/runs/` and `reproduce/evaluations/new/`. The four
commands are independent; with several GPUs they can run at the same time, one per GPU
(`GPU=1 bash reproduce/train.sh ...`). `make_figures.py` draws whatever has finished and lists
what is missing. For example, to reproduce only the reimplementation's SlaterNet run (about
3.5 hours on one RTX 3090):

    bash reproduce/train.sh reimplementation slaternet
    python reproduce/make_figures.py new
    # -> reproduce/figures/new/: final_energies.csv, ground_state_reimplementation_slaternet.png,
    #    training_curve_reimplementation_slaternet.png

A run on a different GPU model may not follow ours exactly: the same seed gives the same starting
weights and walkers, but the arithmetic can be rounded slightly differently, and such differences
can grow during 200,000 iterations.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce/` | `train.sh`, `evaluate_saved.sh`, `make_figures.py` (see above) |
| `learn/` | the reimplementation; training program `learn/stage08_own_code/train_moire.py`, evaluation `learn/stage08_own_code/analysis/evaluate_weights.py` |
| `eps3_seed_screen/long/` | the two reimplementation runs of the presentation (`settings.json`, `train_stats.csv`, checkpoints) and their evaluations (`evaluation/`) |
| `authors_exact_code_runs/` | the authors' code runs of the presentation (`runs/`) and the program that evaluates them (`code/`) |
| `external/PeriodicWave/` | the authors' code (git submodule, commit `6525d2f`, not modified) |
| `talk_figures/results_figures.py` | the script that drew the presentation's figures |
| `env/` | environment setup |
| `archive/` | material not used in the presentation |
