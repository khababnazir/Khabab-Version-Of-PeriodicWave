# runs/stage08/18_electrons_27_sites_full_gradient — Table I with the full gradient

The four runs of the paper's Table I (18 electrons on 27 sites, eps = 5 and 10, self-attention
network and SlaterNet) repeated with one change from `../18_electrons_27_sites_real_gradient/`:
`--gradient full`. This is not part of the reproduction: the paper's numbers, and ours in the
real-gradient folder, use the authors' gradient.

**What differs.** With d = E_loc − <E_loc>, the exact energy gradient is
2 < Re d  d log|Psi|/d theta  +  Im d  d phase/d theta >. The authors' local kinetic energy
returns only its real part (`external/PeriodicWave/periodicwave/pbc/hamiltonian.py`, line 234),
so the second term is always zero in their code. These runs keep it.

**Why.** In `../18_electrons_27_sites_real_gradient/gradient_test/`, SlaterNet eps = 10 continued
from iteration 33,545 with the full gradient did not show the energy rise of the original run.

**What stays the same**: seed 0, the paper's Table II settings (4096 walkers, 150,000
iterations, learning rate 10 / (1 + t/100000), KFAC norm constraint 1e-3, damping 1e-3,
clipping 5), the released networks (SlaterNet with one determinant; attention network with 3
layers, 6 heads, 1 perceptron, 4 determinants), folx + slogdet. Each run's `settings.json`
records this, with `"gradient": "full"`. Run names are the same as in the real-gradient folder.

Started 2026-11-03 05:23:54 (server time) with `bash learn/stage08_own_code/launch_table1.sh full`.
Each run was evaluated with frozen weights right after it.

| GPU | queue (one after the other) |
|---|---|
| 0 | `attention_18e_eps5`, then `slaternet_18e_eps5` |
| 1 | `attention_18e_eps10`, then `slaternet_18e_eps10` |

Folders: `training/` (runs and `logs/`), `evaluation/` (frozen weights: 5,000 steps × 4,096
walkers, burn-in 200, seed 0), `results/` and `figures/`. Tables and figures 1–4 are made by
`table1_results.py --gradient full`, figure 5 and the `real_vs_full` tables by
`compare_gradients.py`, the `checkpoint_structure` files by `checkpoint_structure.py` (all in
`learn/stage08_own_code/analysis/18_electrons_27_sites/`).

## Results

All four runs finished with exit code 0 and no restarts (server time, `training/logs/`):
attention eps = 10 on 2026-11-04 at 20:57 (39.6 h), attention eps = 5 at 22:34 (41.2 h),
SlaterNet eps = 10 on 2026-11-05 at 07:09 (8.9 h), SlaterNet eps = 5 at 09:11 (9.3 h). Energies in meV per electron; blocking errors in brackets.

**Frozen weights at 150,000** (`results/real_vs_full.csv`):

| run | authors' gradient | full gradient | full − authors' | paper Table I | full − paper |
|---|---|---|---|---|---|
| attention eps = 10 | −32.0354(2) | −32.0407(2) | −0.0053(2) | −32.070(7) | +0.029 |
| attention eps = 5 | −59.0758(2) | −59.0878(2) | −0.0120(3) | −59.127(9) | +0.039 |
| SlaterNet eps = 10 | −31.1442(6) | −31.3491(6) | −0.2049(9) | −31.35(2) | +0.001 |
| SlaterNet eps = 5 | −57.8780(7) | −58.0743(8) | −0.1963(11) | −58.01(3) | −0.064 |

Training, last 20 %: −32.0540, −59.1033, −31.3665, −58.0939 with the full gradient (−32.0472,
−59.0933, −31.1567, −57.8940 with the authors'). BP-ED (paper): −31.32443 (eps = 10), −57.80848
(eps = 5).

**Correlation energy**, E(attention) − E(SlaterNet), frozen weights
(`results/correlation_real_vs_full.csv`):

| eps | authors' gradient | full gradient | paper |
|---|---|---|---|
| 10 | −0.891(1) | −0.692(1) | −0.72 |
| 5 | −1.198(1) | −1.014(1) | −1.117 |

**Settled.** In every evaluation the two halves agree within two errors, except the first
evaluation of attention eps = 10 (second half higher by 0.0008(3), 2.3 errors). Its second
evaluation, with burn-in 2,000 and seed 1 (`evaluation/attention_18e_eps10_burnin2000_seed1/`,
started by `evaluation/logs/second_eval_attention_eps10.sh`), gives the same energy,
−32.0407(2), with halves 1.2 errors apart.

**Where the electrons are** (`results/structure.csv`, figures 2–4):

- Attention network: S(κ) 0.73 (eps = 10) and 0.72 (eps = 5), sublattices 1/3 each, site
  occupations 0.55–0.75, as with the authors' gradient.
- SlaterNet: S(κ) 0.68 (eps = 10) and 0.66 (eps = 5), against 0.66 and 0.60 with the authors'
  gradient; sublattices 0.32 / 0.38 / 0.31 and 0.30 / 0.40 / 0.31; site occupations 0.23–0.94
  and 0.15–0.97.
- No honeycomb in either network (a perfect one gives S(κ) = 4.5 and sublattices 0, 1/2, 1/2).
- At every training checkpoint of the attention network S(κ) stays between 0.616 and 0.755
  (eps = 5, 83 checkpoints) and between 0.644 and 0.746 (eps = 10, 80 checkpoints)
  (`results/checkpoint_structure_*.csv`, `figures/checkpoint_structure.png`).

**Summary.**
- The full gradient lowers every energy: by 0.005 and 0.012 for the attention network, by 0.20
  at both eps for SlaterNet.
- SlaterNet with the full gradient does not rise during training (figure 5). It ends level with
  the paper's SlaterNet at eps = 10 (+0.001; the paper's error is 0.02) and 0.064 below it at
  eps = 5 (2.1 of the paper's error bars).
- The attention network stays 0.029 and 0.039 above the paper (about 4 of the paper's error
  bars) with either gradient convention.
- The correlation energy at eps = 10 changes from −0.89 to −0.69 (paper −0.72). At eps = 5 it
  changes from −1.20 to −1.01 (paper −1.12).

**Limits.**
- One seed per run. The gradient-test branch (started from the authors'-gradient state at
  33,545) ended at −31.2838(5), 0.065 above this run of SlaterNet eps = 10 with the full
  gradient from the start.
- The 9-site runs of Fig. 5 were not repeated with the full gradient.
