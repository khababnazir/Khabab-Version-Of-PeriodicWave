# Stage 8 — the paper's Fig. 5 and Table I with our own code

Stage 8 trains the self-attention network and SlaterNet with the code of Stages 3–7, for two
systems:

| System | Paper | Data (weights, evaluations, figures, tables) | Analysis scripts |
|---|---|---|---|
| 6 electrons on 9 sites | Fig. 5 | `runs/stage08/6_electrons_9_sites_real_gradient/` | `analysis/6_electrons_9_sites/` |
| 18 electrons on 27 sites | Table I, Fig. 6 | `runs/stage08/18_electrons_27_sites_real_gradient/` (and the other `18_electrons_27_sites_*` folders) | `analysis/18_electrons_27_sites/` |

The training program (`train_moire.py`) and the frozen-weight evaluation
(`analysis/evaluate_weights.py`) serve both systems. They use:

| Part | Our code |
|---|---|
| wave functions | `learn/stage03_slater/slaternet.py`, `learn/stage05_attention/psiformer.py` |
| sampling | `learn/stage04_mcmc/metropolis.py` |
| kinetic energy and moiré potential | `learn/stage04_mcmc/local_energy.py` |
| Coulomb energy | `learn/stage07_ewald/ewald.py` |
| energy gradient | `learn/stage06_natural_gradient/gradient.py` |
| optimiser | KFAC from the `kfac-jax` library |

Main options of `train_moire.py`:

- `--settings released` (default): the settings of the authors' released code. The 6-electron runs
  use them, so they can be compared with the reference run made with the authors' code
  (`learn/archive/stage08_authors_code/`, data in `runs/archive/stage08_authors_code/`).
- `--settings table2`: the paper's Table II (4096 walkers, 150,000 iterations, learning rate
  10 / (1 + t/100000), 3 layers, 6 heads, 1 perceptron per layer). Used for the Table I runs.
- `--laplacian folx --determinants slogdet`: the faster kinetic energy and determinant sum used for
  18 electrons (see `archive/learn/stage08_own_code/speed_study/`). Defaults: `hessian`, `det`.
- `--gradient real` (default) leaves out the imaginary part of the local energy, as the authors'
  code does; `--gradient full` keeps it.
- `--network-form paper`: the attention network as the paper prints it (Stage 5) instead of the
  released form.
- `--eps` (3, 5 or 10), `--electrons` (6 or 18), `--seed`, `--iterations`, `--out`.

A run continues from its newest checkpoint when started again.

## Results

Energies are in meV per electron, from frozen-weight evaluations of the final checkpoint.

**6 electrons, 9 sites (Fig. 5).** Four runs of 200,000 iterations (`launch_fig5.sh`). Our
energies agree with the authors'-code reference run within 0.026 meV per electron
(`runs/stage08/6_electrons_9_sites_real_gradient/results/own_vs_authors.csv`):

| Run | Ours | Authors' code |
|---|---|---|
| attention, ε = 10 | −32.2776(1) | −32.2754(1) |
| SlaterNet, ε = 10 | −31.624(1) | −31.616(1) |
| attention, ε = 5 | −59.5326(2) | −59.5319(2) |
| SlaterNet, ε = 5 | −57.894(2) | −57.920(1) |

No run shows a honeycomb (S(κ) 0.64–0.72 in ours and in the reference run). `attention_6e_eps5`
stopped at iteration 190,863 when GPU 1 dropped off the PCIe bus; it was continued from
`checkpoint_174540.npz` on GPU 0 (see that folder's `training/README.md`).

**18 electrons, 27 sites (Table I).** Table II settings, seed 0, folx + slogdet
(`launch_table1.sh` and `launch_table1.sh full`). From `results/table1.csv` of
`runs/stage08/18_electrons_27_sites_real_gradient/` and `runs/stage08/18_electrons_27_sites_full_gradient/`:

| Run | Paper, Table I | Ours, `--gradient real` | Ours, `--gradient full` |
|---|---|---|---|
| attention, ε = 10 | −32.070(7) | −32.0354(2) | −32.0407(2) |
| SlaterNet, ε = 10 | −31.35(2) | −31.1442(6) | −31.3491(6) |
| attention, ε = 5 | −59.127(9) | −59.0758(2) | −59.0878(2) |
| SlaterNet, ε = 5 | −58.01(3) | −57.8780(7) | −58.0743(8) |

The attention networks have S(κ) = 0.72–0.73 at ε = 5 and 10: no honeycomb, unlike the paper's
Fig. 6 (a perfect honeycomb gives 4.5).

**Gradient test** (`branch_run.py`, `launch_gradient_test.sh`; data in
`runs/stage08/18_electrons_27_sites_real_gradient/gradient_test/`). SlaterNet at ε = 10, continued
from checkpoint 33,545 of the original run with each gradient. The `real` branch repeats the
original exactly (42,525 identical rows of `train_stats.csv`). The `full` branch does not show the
original's rise in energy: at 76,070 iterations it is 0.125 meV per electron below the `real`
branch, and at 150,000 it ends at −31.2838(5), 0.140 below the original's end.

**ε = 3** (not in the paper; `launch_table1.sh eps3`, data in
`runs/stage08/18_electrons_27_sites_eps3_real_gradient/`). Attention network, `--gradient real`,
Table II settings. No honeycomb: S(κ) = 0.63. The site occupations are more uneven than at
ε = 5 (0.43–0.87 against 0.53–0.73), and the static density modulation summed over wave vectors
is 3.41 against 0.34 at ε = 5.

**The paper's printed network** (`--network-form paper`, `launch_table1.sh paper5`, data in
`runs/stage08/18_electrons_27_sites_paper_network_real_gradient/`). ε = 5, `--gradient real`,
150,000 iterations: −59.0385(2) against −59.0758(2) for the released form; S(κ) = 0.717, no
honeycomb. The paper gives no initial weights, so this run uses Stage 5's (0.1 × normal); the
comparison therefore changes the network form and the initial weights together.

**Open shell** (`analysis/18_electrons_27_sites/shell_structure.py` and `momentum_sectors.py`;
results in `runs/stage08/18_electrons_27_sites_eps3_real_gradient/results/`). Without interaction,
18 electrons on the 27 allowed momenta fill shells of 1, 6 and 6 levels and put the last 5
electrons into a shell of 6 equal levels. The trained attention networks at ε = 10 and 5 hold
96–98 % of their weight on the six total momenta of that shell (ε = 3: 54 %; SlaterNet at ε = 5:
16 %). 98–99 % of the measured site pattern lies on the wave vectors between members of that
shell, which are 18 of the 26 non-zero wave vectors (69 %).

The 18-electron runs made with the authors' own code are in `authors_exact_code_runs/` (see its
`README.md`).

## Files in this folder

| File | What it is for |
|---|---|
| `train_moire.py` | Trains one network at one ε with our code: Metropolis moves, local energy, clipped gradient, KFAC step. |
| `launch_fig5.sh` | 6 electrons, 9 sites: the four runs, one queue per GPU (GPU 0: ε = 10, GPU 1: ε = 5; SlaterNet first, then the attention network). Data in `runs/stage08/6_electrons_9_sites_real_gradient/training/`. |
| `launch_table1.sh` | 18 electrons, 27 sites, Table II settings, one queue per GPU (GPU 0: ε = 5, GPU 1: ε = 10; attention network first, then SlaterNet). No argument: the four runs with `--gradient real`. `test`: a 2,000-iteration learning-rate check. `full`: the four runs with `--gradient full`. `eps3`: the attention network at ε = 3 on GPU 0. `paper5 [ITERATIONS]`: the paper's printed network at ε = 5 on GPU 0. |
| `launch_gradient_test.sh` | The gradient test: SlaterNet ε = 10 from checkpoint 33,545 with `--gradient real` (GPU 1) and `--gradient full` (GPU 0), then comparison with the original and frozen-weight evaluation. `check` runs 20 iterations of each first. |
| `branch_run.py` | `make`: a new training folder from one checkpoint of an existing run, with another gradient option. `compare`: compares two runs row by row. The original folder is only read. |
| `watch_run.py` | Watchdog for one training run: one line every `--every` seconds (default 1800) into `<system>/training/logs/watch.log`, with ALERT lines (non-finite numbers, stalls, GPU at 88 °C or more). Only reads. |
| `system_monitor.py` | CPU and memory of the machine and of one job, to a CSV. Started by every launcher next to an `nvidia-smi` log of the GPU. |
| `test_networks.py` | Our networks with the released settings against the authors' networks: settings, parameters, initial distribution, function and derivatives with trained weights, local energy, and the layers seen by kfac-jax. |
| `test_train_moire.py` | The settings equal the reference run's; KFAC receives Stage 6's gradient; one complete update equals one of the authors' code; restarts and branches continue exactly; damaged checkpoints are not counted as finished. |
| `archive/learn/stage08_own_code/speed_study/` (moved) | Why 18 electrons were slow with the Stage 3/4 defaults, and the fix. |
| `analysis/` | Everything after training. See `analysis/README.md`. |

## Run

From this folder, with the project's environment:

```bash
../../.venv/bin/python test_networks.py       # CPU
../../.venv/bin/python test_train_moire.py    # CPU

# one 6-electron run:
CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python train_moire.py --network slaternet --eps 10 \
    --out ../../runs/stage08/6_electrons_9_sites_real_gradient/training/slaternet_6e_eps10

# 18 electrons (Table I), from the repository root, both GPUs:
bash learn/stage08_own_code/launch_table1.sh test    # learning-rate check
bash learn/stage08_own_code/launch_table1.sh         # the four runs
```
