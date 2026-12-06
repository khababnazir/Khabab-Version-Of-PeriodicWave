# runs/stage08/18_electrons_27_sites_real_gradient — the paper's Table I and Fig. 6 with our code

18 electrons on 27 sites, eps = 10 and 5, SlaterNet and the self-attention network, trained with
our code and the authors' gradient convention (`--gradient real`). The same four runs with the
full gradient are in `../18_electrons_27_sites_full_gradient/`.

Folders: `training/` (the four runs), `lr_test/` (learning-rate test), `gradient_test/`
(SlaterNet eps = 10 continued from iteration 33,545 with each gradient convention),
`evaluation/` (frozen-weight evaluations), `results/` (tables), `figures/`. Scripts:
`learn/stage08_own_code/` (training) and `learn/stage08_own_code/analysis/18_electrons_27_sites/`.

## Runs

Started 2026-10-30 12:16 (server time) with `bash learn/stage08_own_code/launch_table1.sh`
(code commit b6eb8f8); all four finished on 2026-11-01 with no restarts and all values finite.
Training time: attention 43.4 h (eps = 5) and 41.2 h (eps = 10), SlaterNet 9.1 h (eps = 5) and
8.8 h (eps = 10).

| GPU | queue (one after the other) |
|---|---|
| 0 | `attention_18e_eps5`, then `slaternet_18e_eps5` |
| 1 | `attention_18e_eps10`, then `slaternet_18e_eps10` |

Every run uses `train_moire.py --electrons 18 --settings table2 --laplacian folx --determinants slogdet`,
the paper's Table II: 4096 walkers, 150,000 iterations, learning rate 10 / (1 + t/100000),
attention network with 3 layers, 6 heads and 1 perceptron per layer, 4 determinants, clipping 5,
KFAC norm constraint 1e-3, damping 1e-3, seed 0. SlaterNet keeps the released sizes and uses one
determinant. Both networks are the authors' released form (GELU and layer norm after each
residual block); the form printed in the paper (tanh, no layer norm) is tested in
`../18_electrons_27_sites_paper_network_real_gradient/`.

## Learning-rate test (`lr_test/`)

2,000 iterations each, attention network, eps = 5, the same start (seed 0), learning rate
10 / (1 + t/100000) (Table II) against 0.1 / (1 + t/100000) (released code):

| | eta0 = 10 | eta0 = 0.1 |
|---|---|---|
| energy (meV per electron), iterations 0–99 | −40.82 | −40.86 |
| energy, iterations 1900–1999 | −58.09 | −58.29 |
| acceptance, last 100 iterations | 0.53 | 0.52 |
| iterations whose step was set by the KFAC norm constraint | 100 % | 100 % |
| eta² gᵀF⁻¹g, mean of the last 100 iterations (the cap is 1e-3) | 1.8e5 | 18.5 |

When the norm constraint sets the step, the step does not depend on the learning rate. Both runs
start at −28.2218 meV per electron and differ by 0.20 meV per electron after 2,000 iterations.

## Results

Frozen-weight evaluation of the final weights, and of SlaterNet eps = 10 at iteration 33,545,
with `learn/stage08_own_code/analysis/evaluate_weights.py` (5,000 steps × 4,096 walkers, code
commit 0fdef8f). Tables and figures from `table1_results.py`. Energies in meV per electron;
errors from blocking.

| run | frozen weights | training, last 20 % | paper Table I | frozen − paper | training − paper |
|---|---|---|---|---|---|
| attention eps = 10 | −32.0354(2) | −32.0472(1) | −32.070(7) | +0.035 | +0.023 |
| SlaterNet eps = 10 | −31.1442(6) | −31.1567(3) | −31.35(2) | +0.206 | +0.193 |
| attention eps = 5 | −59.0758(2) | −59.0933(1) | −59.127(9) | +0.051 | +0.034 |
| SlaterNet eps = 5 | −57.8780(7) | −57.8940(3) | −58.01(3) | +0.132 | +0.116 |
| SlaterNet eps = 10, iteration 33,545 | −31.2667(6) | −31.2815(6) | −31.35(2) | +0.083 | +0.069 |

- BP-ED (paper): −31.32443 (eps = 10), −57.80848 (eps = 5). Our attention network is 0.71 and
  1.27 meV below it; our SlaterNet is 0.18 above it at eps = 10 and 0.07 below it at eps = 5.
- Correlation energy E(attention) − E(SlaterNet), frozen weights: −0.891 (eps = 10) and −1.198
  (eps = 5); paper −0.72 and −1.117.
- The frozen-weight energy is 0.012–0.018 meV above the training mean in every run. The two
  estimates belong to different wave functions.
- The paper's error bars are close to the spread of a single step's batch-mean energy with
  4,096 walkers (`results/table1.csv`, column `per_step_spread`: 0.0084, 0.0226, 0.0106, 0.0325,
  against the paper's 0.007, 0.02, 0.009, 0.03). The paper does not say which steps it averaged,
  so both of our estimates are listed.
- SlaterNet eps = 10: the training energy rises after iteration 33,545, from −31.2836 (mean of
  iterations 33,545–35,544) to −31.1693 (74,070–76,069). The frozen-weight energy shows the same
  rise: at iteration 33,545 it is 0.123 meV lower than at the end. `gradient_test/` continues
  this run from 33,545 with each gradient convention.
- Every step of all four runs was set by the KFAC norm constraint (smallest eta² gᵀF⁻¹g: 609,
  against the cap 1e-3), so the learning-rate schedule never changed a step.

How settled the frozen-weight evaluations are: mean energy over evaluation steps 0–99, 100–999,
1000–2999 and 3000–4999, and the second half minus the first (2500–4999 minus 0–2499); blocking
errors in brackets.

| run | 0–99 | 100–999 | 1000–2999 | 3000–4999 | second − first half |
|---|---|---|---|---|---|
| attention eps = 10 | −32.0355(10) | −32.0349(3) | −32.0355(2) | −32.0354(3) | −0.0002(3) |
| attention eps = 5 | −59.0731(14) | −59.0754(4) | −59.0758(3) | −59.0762(3) | −0.0011(4) |
| SlaterNet eps = 10 | −31.1407(28) | −31.1426(12) | −31.1442(9) | −31.1450(10) | −0.0007(12) |
| SlaterNet eps = 10, iteration 33,545 | −31.2672(21) | −31.2676(10) | −31.2653(9) | −31.2676(9) | −0.0002(12) |
| SlaterNet eps = 5 | −57.8770(39) | −57.8774(17) | −57.8769(15) | −57.8794(12) | −0.0034(15) |

Two evaluations drift down by more than two errors: attention eps = 5 (halves 2.6 errors apart)
and SlaterNet eps = 5 (2.3). In the other three the halves are within 1.5 errors. These drifts
(at most 0.0034) are small against the differences to the paper (0.035–0.206).

Where the electrons are (`results/structure.csv`, figures 2–4):

- Attention network, both eps: site occupations 0.53–0.73 (2/3 for an even filling), the three
  sublattices 1/3 each, S(κ) = 0.73. No honeycomb (electrons fixed on a perfect honeycomb give
  S(κ) = 4.5), also at eps = 5, where the paper's Fig. 6(b) shows one.
- SlaterNet, both eps: site occupations from 0.27–0.29 up to 0.91–0.97, sublattices 0.31–0.35,
  S(κ) = 0.60–0.66. Not a honeycomb either.
- S(κ) over the first and second half of every evaluation agrees to within 0.001.

## To look again (from ~/moire-nnvmc)

```bash
cat runs/stage08/18_electrons_27_sites_real_gradient/results/table1.csv
tail -n 3 runs/stage08/18_electrons_27_sites_real_gradient/evaluation/logs/gpu0.log runs/stage08/18_electrons_27_sites_real_gradient/evaluation/logs/gpu1.log
```
