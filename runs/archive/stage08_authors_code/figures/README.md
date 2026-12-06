# figures

System: 6 spin-polarised electrons in a 3 × 3 moiré supercell (9 sites), ε = 10
and ε = 5. Energies are in meV per electron. "Self-attention" is the paper's
network; "SlaterNet" is a single Slater determinant of learned orbitals.

Figure 1 is made by `learn/archive/stage08_authors_code/analysis/analyse_runs.py` from
`../training/`. Figures 2–6 are made by `plot_weights.py` from `../evaluation/`
(final weights frozen, 10,000 steps × 1024 walkers = 10,240,000 configurations per
run). The numbers quoted below are in `../results/`.

## 1_training_curves_vs_fig5.png — energy during training

E/N at every training iteration, smoothed over 1000 iterations; left ε = 10,
right ε = 5. Dashed lines: the paper's Fig. 5 values, read by eye (about ±0.05 meV).
Both networks level off at the dashed lines. Self-attention ends below SlaterNet by
1.6 meV at ε = 5 and 0.7 meV at ε = 10.

## 2_frozen_weight_energies.png — frozen-weight energies and error bars

**(a)** Each run's energy minus the Fig. 5 value. Open circles: mean over the last
20 % of training (iterations 160,000–199,999). Filled circles: final weights,
frozen. Grey band: ±0.05 meV. All eight points lie inside the band. The two
estimates of one run differ by more than their error bars because they belong to
different weights (the final set vs. an average over 40,000 changing sets). The
largest difference is for SlaterNet ε = 10 (0.021 meV); for self-attention the
frozen value is 0.0006–0.0013 meV higher than the training mean.

**(b)** Standard error of the frozen-weight mean against block length (blocking
analysis). The circle marks the block length used. The curve is flat for
self-attention (successive steps are practically uncorrelated) and rises for
SlaterNet (steps are correlated). SlaterNet's error bars are 8–9 times larger; its
local-energy spread is 16.9–25.3 meV against 2.3–3.5 meV for self-attention.

## 3_electron_density.png — electron density

n(r) in the supercell, in electrons per a_M², from 61 million electron positions per
run, same colour scale in all panels. The paper's Fig. 6(a, b) shows the same
quantity for 27 sites. The density peaks on the 9 moiré sites, but the sites are
filled unevenly: occupations range from 0.23 to 0.94 instead of 2/3. SlaterNet at
ε = 5 is the most uneven (0.25–0.94) and shows density reaching from three sites
towards one point between them (the "Y" shape).

## 4_pair_correlation.png — pair correlation

Left: g(Δr), the density of the other electrons seen from one electron at the
centre (+), normalised to uniform independent electrons (white = 1). Right: the
angular average g(r) up to 1.5 a_M (half the supercell). The paper's Fig. 6(c, d)
shows the same quantity for 27 sites. All runs show a correlation hole at the centre and peaks
at the site spacing. The self-attention hole is slightly wider than SlaterNet's.
SlaterNet at ε = 5 is not sixfold symmetric (two strong spots).

## 5_site_filling_and_structure_factor.png — test for a honeycomb crystal

**(a)** Each electron is assigned to its nearest site. Each configuration is then one
of the three honeycombs (6 of 9 sites filled), another one-electron-per-site
arrangement, or one with two electrons nearest the same site. Black tick: the
honeycomb fraction if one-per-site arrangements were random (3 of 84). Honeycombs
occur in 1.1–1.6 % of configurations, less often than at random (2.7–3.1 %). Two
electrons nearest one site occur in 14–25 % of configurations.

**(b)** Structure factor S(q) = ⟨|ρ_q|²⟩ / N at all 126 supercell wave vectors up to
2g, where g is the moiré reciprocal lattice vector. A honeycomb crystal with
electrons exactly on the sites gives S(κ) = 1.5. Measured: S(κ) = 0.64–0.70 in all
four runs, so neither network forms a honeycomb at 9 sites. The peak at g
(1.51–1.65) comes from the moiré lattice. One SlaterNet ε = 5 pair of points at
|q| = 4.84 a_M⁻¹ reaches S = 1.33, of which 0.57 is static (|⟨ρ_q⟩|² / N): a fixed
density modulation in one direction.

## 6_site_occupation_during_evaluation.png — is the spatial pattern stationary?

Occupation of each of the 9 sites during the evaluation, moving average over
100 steps; dashed line 2/3 (uniform filling). All lines stay flat over the 10,000
steps, and S(κ) of the first and second half of the evaluation differ by at most
0.0002. The uneven filling in figure 3 does not change during sampling.
