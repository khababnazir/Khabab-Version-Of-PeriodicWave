# Code map: which code does what, and where it came from

## Two codebases

| Location | Whose | Job |
|---|---|---|
| `learn/` | this repository | the reimplementation, one stage per folder (Stages 1–8) |
| `external/PeriodicWave` | the authors (Geier & Nazaryan), a fork of DeepMind's FermiNet | the released code; run unchanged in `authors_exact_code_runs/` and `runs/archive/stage08_authors_code/` |

The submodule is pinned at commit `6525d2f3eec53f085b55d485e1bff45d61ef1782`.

## PeriodicWave compared with FermiNet

The Python files under `periodicwave/` were compared file by file with `ferminet/` in
`google-deepmind/ferminet` at commit `c4312c3` (2026-05-21). That is a later FermiNet than the one
PeriodicWave was forked from, so some of the differences are FermiNet's own later changes.

Count: 7 files identical, 15 modified, 7 new; 51 FermiNet files (including its tests) are not in PeriodicWave.

| PeriodicWave file | vs FermiNet | What it does | Stage |
|---|---|---|---|
| `network_blocks.py` | identical | linear layers, `slogdet`, `logdet_matmul` (sum over determinants) | 3 |
| `networks.py` | modified, much shorter | input features, orbitals, network assembly | 3 |
| `SlaterNet.py` | new | per-electron residual MLP, no attention | 3 |
| `pbc/feature_layer.py` | modified | periodic sin/cos input features, Eq. (7) | 1 |
| `pbc/lattices.py` | new | supercells: C₆-symmetric for 3, 12, 21, 27 sites, a diagonal supercell otherwise | 3, 7 |
| `CustomPsiformer.py` | new (FermiNet's `psiformer.py` is not included) | the self-attention network | 5 |
| `mcmc.py` | modified | Metropolis–Hastings walkers | 4 |
| `hamiltonian.py` | modified | kinetic energy | 4 |
| `pbc/hamiltonian.py` | modified | 2D Ewald Coulomb sum, moiré potential, local energy; the folx path returns only the real part of the local energy (line 234) | 4, 6, 7 |
| `loss.py` | modified | energy and gradient estimator, local-energy clipping | 4, 6 |
| `curvature_tags_and_blocks.py` | modified (2 lines removed) | registers layers with KFAC | 6 |
| `train.py` | modified | optimisation loop | 6, 8 |
| `base_config.py` | modified | default settings | 8 |
| `configs/run_2deg.py`, `configs/run_2deg_triangular_potential.py` | new | entry points for the 2D electron gas and the moiré system | 8 |
| `jastrows.py` | modified | optional electron–electron Jastrow; the moiré config sets `jastrow = "NONE"` | — |
| `envelopes.py` | modified | adds `make_null_envelope`, used by the moiré config | — |
| `checkpoint.py`, `main.py`, `constants.py`, `utils/*` | identical or modified | I/O, logging, helpers | — |

FermiNet files not in PeriodicWave include the molecular configs, `pretrain.py`, the pseudopotential and
Gaussian-basis code, `density.py`, `observables.py`, `psiformer.py` and `pbc/envelopes.py`.

## Where `learn/` differs from PeriodicWave

1. **Spin input.** `CustomPsiformer.py` (line 338) appends each electron's spin to its input features. For
   spin-polarised electrons this is a constant. The paper-form networks in `learn/` use the four periodic
   features only; the released-form networks (Stage 8) include the spin input, as the authors' code does.
2. **Residual block.** PeriodicWave's block allows several perceptrons per layer, optional layer norm, and
   TANH, ELU or GELU. The paper's form (Eq. 9) is one perceptron, no layer norm, tanh.
   `learn/stage05_attention/psiformer.py` implements the paper's form and, in a separate section, the
   released form used by Stage 8 (`train_moire.py --network-form released|paper`).
