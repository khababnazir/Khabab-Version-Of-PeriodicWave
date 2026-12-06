# 6 electrons, 9 sites — figures

System: 6 spin-polarised electrons in a 3 × 3 moiré supercell (9 sites, filling 2/3), eps = 10
and 5. Energies in meV per electron. Figure 1 is made by
`learn/stage08_own_code/analysis/6_electrons_9_sites/analyse_runs.py` from `../training/`;
figures 2–7 by `plot_weights.py` from `../evaluation/` (final weights frozen, 10,000 steps × 1024
walkers = 10,240,000 configurations per run). All numbers below are from the tables in
`../results/`. The same figures for the reference run of the authors' code are in
`runs/archive/stage08_authors_code/figures/`.

## 1_training_curves_vs_fig5.png — energy during training

Energy per electron during training, with the paper's Fig. 5 values read by eye. Mean of the last
20 %: −32.2775(1) and −31.6258(6) at eps = 10, −59.5328(1) and −57.9120(9) at eps = 5
(self-attention, SlaterNet). The difference between the two networks is −0.652(1) meV at
eps = 10 and −1.621(1) meV at eps = 5.

## 2_frozen_weight_energies.png — frozen-weight energies

**(a)** Each run's energy minus its Fig. 5 value, for the training mean and the frozen final
weights. Frozen minus training: −0.0001 and +0.0001 meV for self-attention (eps = 10, 5),
+0.0017 and +0.0181 meV for SlaterNet. The two estimates belong to different wave functions (the
final one, and the average over the last 40,000 updates), so they need not agree within errors.

**(b)** Blocking analysis of the frozen-weight energies. Standard errors: 0.12 and 0.17 µeV for
self-attention, 1.0 and 1.6 µeV for SlaterNet.

## 3_electron_density.png — electron density

The sites are filled unevenly instead of 2/3 each. Smallest to largest site occupation:
0.57–0.74 (self-attention, eps = 10), 0.48–0.84 (self-attention, eps = 5), 0.25–0.81
(SlaterNet, eps = 10), 0.23–0.94 (SlaterNet, eps = 5). The reference run's self-attention
networks: 0.23–0.78 and 0.24–0.80.

## 4_pair_correlation.png — pair correlation

Pair-correlation maps g(Δr) and the radial g(r) for the four runs.

## 5_site_filling_and_structure_factor.png — is there a crystal?

**(a)** Honeycomb patterns occur in 1.3 %, 1.7 % and 1.2 % of the configurations for
self-attention eps = 10, eps = 5 and SlaterNet eps = 5, less often than for a random
arrangement (2.9–3.1 %). SlaterNet eps = 10 has 3.3 % (random: 2.7 %), almost all in one
honeycomb (3.2 %); the reference run's SlaterNet eps = 10 had 1.1 %. Two electrons nearest one
site: 14–24 % of the configurations.

**(b)** The structure factor S(q). At κ it is 0.64–0.72 in all four runs, below 1 (electrons
fixed on a honeycomb give 1.5).

No run forms a honeycomb at 9 sites.

## 6_site_occupation_during_evaluation.png — is the pattern stationary?

Site occupations step by step through the evaluation. S(κ) over the first and second half of
the evaluation differs by at most 0.0003 in every run (`../results/electron_structure.csv`).

## 7_ours_vs_authors.png — our code against the authors' code

**(a)** Our energy minus the reference run's, for the frozen weights and the training means.
Frozen: −0.0022(2), −0.0082(15), −0.0007(3) and +0.0257(22) meV for self-attention eps = 10,
SlaterNet eps = 10, self-attention eps = 5 and SlaterNet eps = 5. All differences, frozen and
training, are below 0.032 meV. The two codes started from different random numbers, so their
final wave functions differ. Spread of the local energy for self-attention: ours 2.28 and
3.16 meV, the reference run's 2.31 and 3.50 meV.

**(b)** S(κ), ours / reference: 0.671 / 0.672, 0.725 / 0.703, 0.644 / 0.643, 0.648 / 0.650.

Our evaluations ran at about 10.7 steps/s (self-attention) and 32 steps/s (SlaterNet), half the
speed of the reference evaluations (21.4–21.6 and 63.0–63.8 steps/s). During our evaluations GPU 0 was in
thermal slowdown in 194 of its 219 busy samples (mean 83.8 °C, maximum 90 °C;
`../evaluation/logs/gpu_monitor_2026-10-29.csv`).
