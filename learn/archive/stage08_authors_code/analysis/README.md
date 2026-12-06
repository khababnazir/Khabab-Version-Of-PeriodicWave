# Stage 8 analysis (authors' code, archived) — everything after training

These files read the four trained runs in `runs/archive/stage08_authors_code/training/` and write to
`runs/archive/stage08_authors_code/evaluation/`, `figures/` and `results/`. Nothing here changes a
training run.

## Files, in the order they are used

| File | What it is for | Writes |
|---|---|---|
| `analyse_runs.py` | Reads the energy of every training iteration (`train_stats.csv`), converts it to meV per electron, averages the last 20 % with a blocking error bar, checks for drift, and plots the training curves against the paper's Fig. 5. | `figures/1_training_curves_vs_fig5.png` |
| `evaluate_weights.py` | Evaluates one trained network with its weights frozen at the final checkpoint: 10,000 steps × 1024 walkers (default `--steps`), with the authors' network, sampler and local energy; the rebuilt configuration must equal the run's `config.json`. Takes the GPU lock that training also uses. Measures the energy (kinetic, moiré and Coulomb parts) and, on the same samples, the observables of `observables.py`. | `evaluation/<run>/` |
| `launch_evaluation.sh` | Runs `evaluate_weights.py` for the four networks, one queue per GPU (GPU 0: ε = 5, GPU 1: ε = 10); a queue stops if its GPU is busy. A finished evaluation is not repeated. The four evaluations took about 11 minutes on two GPUs. | `evaluation/logs/` |
| `observables.py` | Turns sampled electron positions into the density, the pair correlation, the site-filling patterns and the structure factor S(q), and normalises them. | — |
| `plot_weights.py` | Figures 2–6 and the two result tables from the evaluations. Stops if an evaluation's output files disagree on the number of steps. | `figures/2_…` to `figures/6_…`, `results/*.csv` |
| `check_translation_symmetry.py` | Checks whether a trained network keeps the translation symmetry of the moiré lattice: it moves every electron by a lattice vector and prints the change of log\|Ψ\|. CPU; prints only. The result is discussed in `runs/archive/stage08_authors_code/figures/README.md`. | — |
| `test_observables.py` | Five tests of `observables.py`: the sites are the potential minima, minimum-image distances are the shortest, the three honeycombs are the three lowest-Coulomb arrangements, uncorrelated electrons give flat maps and S(q) = 1, and a perfect honeycomb gives the S(q) worked out by hand. | — |

## How to run

From this folder (`learn/archive/stage08_authors_code/analysis`):

```bash
export PATH="$HOME/.local/bin:$PATH"            # for uv
JAX_PLATFORMS=cpu ../../../../.venv/bin/python test_observables.py

uv run --no-project --with matplotlib --with pandas --with pyblock python analyse_runs.py
bash launch_evaluation.sh                                         # two GPUs
uv run --no-project --python ../../../../.venv/bin/python --with matplotlib python plot_weights.py
../../../../.venv/bin/python check_translation_symmetry.py                # CPU
```

The project environment has no matplotlib; `uv run --no-project ... --with matplotlib` adds it for
one command without changing the environment.

## Reading order

1. `observables.py` — what is measured.
2. `evaluate_weights.py` — how the authors' code is used with frozen weights.
3. `plot_weights.py` — the normalisations and the figures.
4. `runs/archive/stage08_authors_code/figures/README.md` — what each figure shows.
