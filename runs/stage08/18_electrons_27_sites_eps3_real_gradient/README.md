# runs/stage08/18_electrons_27_sites_eps3_real_gradient — the attention network at eps = 3

**Not in the paper.** The paper's Fig. 6(b) shows a honeycomb crystal at eps = 5. Our attention
network shows none: in the frozen-weight evaluations S(κ) is 0.726 at eps = 5 and 0.732 at
eps = 10 with the authors' gradient, 0.722 and 0.730 with the full gradient. This run asks
whether the network forms the honeycomb at eps = 3, where the Coulomb repulsion is stronger.
There is no paper value and no BP-ED value at eps = 3.

**Setup.** One run, `attention_18e_eps3`, identical to `attention_18e_eps5` in
`../18_electrons_27_sites_real_gradient/` except for eps: seed 0, the authors' gradient
(`--gradient real`), Table II (4096 walkers, 150,000 iterations, learning rate
10 / (1 + t/100000), KFAC norm constraint 1e-3, damping 1e-3, clipping 5), the released network
with 3 layers, 6 heads, 1 perceptron, 4 determinants, folx + slogdet. `settings.json` records it.
Started 2026-11-06 06:01:36 (server time) on GPU 0 with
`bash learn/stage08_own_code/launch_table1.sh eps3` (code commit 7b557b3).

Folders: `training/` (the run and `logs/`), `evaluation/` (frozen weights), `results/`,
`figures/`. Tables and figures 1–2 are made by `eps3_results.py`, the `checkpoint_structure`
files by `checkpoint_structure.py`, the `shell_structure` and `momentum_sectors` tables by
`shell_structure.py` and `momentum_sectors.py` (all in
`learn/stage08_own_code/analysis/18_electrons_27_sites/`). The eps = 5 and 10 runs compared with
are the authors'-gradient runs in `../18_electrons_27_sites_real_gradient/`.

## Results

The run ended on 2026-11-07 at 18:14:37 (exit code 0, 36.2 hours, 73 checkpoints), its
frozen-weight evaluation at 19:22:35 (exit code 0, 1.1 hours; 5,000 steps × 4,096 walkers,
burn-in 200, seed 0; sanity check passed).

**Energy** (meV per electron, `results/energies.csv`): frozen weights −95.8838(2), training last
20 % −95.9056. Kinetic 22.81, moiré −25.80, Coulomb −92.89. The two halves of the evaluation
agree (0.05 errors apart).

**No honeycomb** (`results/structure.csv`):

| eps | S(κ) | connected part | share on the three sublattices | site occupation |
|---|---|---|---|---|
| 10 | 0.732 | 0.732 | 0.331 / 0.334 / 0.335 | 0.54–0.72 |
| 5 | 0.726 | 0.726 | 0.334 / 0.333 / 0.333 | 0.53–0.73 |
| 3 | 0.631 | 0.629 | 0.329 / 0.343 / 0.328 | 0.43–0.87 |

S(κ) is lower at eps = 3, not higher (electrons fixed on a perfect honeycomb give 4.5). Over the 73
training checkpoints it stays between 0.58 and 0.64 (0.58 at the first, 0.63 at the last)
(`results/checkpoint_structure_attention_18e_eps3.csv`, `figures/checkpoint_structure.png`).
During the evaluation the three sublattices stay at about 1/3 each (figure 2).

**The density is uneven.** Site occupations range from 0.43 to 0.87. The static density
modulation |<ρ_q>|² / N, summed over all wave vectors except the moiré reciprocal lattice, is
3.41 at eps = 3, against 0.31 at eps = 10 and 0.34 at eps = 5 (`results/density_modulation.csv`).
Its largest parts are 0.14 each at m = ±(7/9, −5/9) and ±(2/9, 5/9), then 0.12 at ±(2/3, −2/3)
(q = m1 b1 + m2 b2); at κ it is 0.002. The first two differ by (1, 0), a moiré reciprocal
vector, so on the sites they are the same modulation.

The 27 mean site occupations, Fourier-transformed at their 27 wave vectors
(`results/site_pattern.csv`), give a total pattern of 0.875 at eps = 3 (0.093 at eps = 5,
0.105 at eps = 10). At eps = 3, 58.5 % of it lies at |q| = 2.793 / a_M (= (2/3) |κ|), 25 % at
|q| = 2.418 / a_M, 15 % at |q| = 3.694 / a_M, and 0.9 % at κ. So at eps = 3 the network breaks the
translation symmetry of the moiré lattice, but not into the honeycomb pattern.

**The electrons stay near their sites** (`results/off_site.csv`). At all three eps, 0.26 of the
density lies more than 0.35 a_M from the nearest site, and about 0.06 within 0.15 a_M of the
centres of the "down" triangles (the shallower minima of the moiré potential).

## Momentum structure

**One electron, no interaction** (`results/shell_structure.csv`). A cell of 27 sites allows 27
crystal momenta. The lowest band of one electron in the moiré potential (band width 14.2 meV)
has these energies on them:

| shell, \|k\| (1/a_M) | momenta | energy (meV) | filled by 18 electrons |
|---|---|---|---|
| 0 | 1 | −11.99 | 1 |
| 1.396 | 6 | −9.39 | 6 |
| 2.418 | 6 | −4.71 | 6 |
| 2.793 | 6 | −2.58 | 5 of 6 (open shell) |
| 3.694 | 6 | 0.17 | 0 |
| 4.189 (κ) | 2 | 2.24 | 0 |

Without interaction the 18-electron ground state is six-fold degenerate (one state per momentum
of the open shell left empty). A coherent superposition of these states has an uneven density
only at the differences k_i − k_j of shell members: |q| = 2.418, 2.793 and 3.694. In this picture
no site can be filled more than 19/27 = 0.704; our largest site occupations are 0.723
(eps = 10), 0.732 (eps = 5) and 0.868 (eps = 3).

Share of each site pattern on those three shells (`results/site_pattern.csv`):

| eps | pattern | on the three shells | at 1.396 | at κ |
|---|---|---|---|---|
| 10 | 0.105 | 98.8 % | 0.8 % | 0.5 % |
| 5 | 0.093 | 98.1 % | 1.9 % | 0.0 % |
| 3 | 0.875 | 99.0 % | 0.2 % | 0.9 % |

(The three shells hold 18 of the 26 non-zero wave vectors.)

**Trained wave functions** (`results/momentum_sectors.csv`). The Hamiltonian is invariant under
moving all electrons by a lattice vector, so every wave function is a sum of parts with
definite total momentum K, with weights w_K that add up to 1. Measured on the 4,096 walkers of
the newest checkpoint of each run (errors in brackets):

| run | weight on the six momenta of the 2.793 shell | each of the six | largest weights elsewhere |
|---|---|---|---|
| attention eps = 10 (released network, authors' gradient) | 0.984(10) | 0.14–0.19 | 0.005 (1.396, 2.418) |
| attention eps = 5 (released, authors' gradient) | 0.963(8) | 0.15–0.18 | 0.013 (3.694) |
| attention eps = 5 (released, full gradient) | 0.983(13) | 0.14–0.19 | 0.007 |
| attention eps = 5 (paper network, checkpoint 86,034) | 0.970(9) | 0.10–0.20 | 0.015 (2.418) |
| attention eps = 3 | 0.541(7) | 0.06–0.11 | 0.173 (3.694), 0.145 (2.418), 0.085 (1.396) |
| SlaterNet eps = 5 (released, authors' gradient) | 0.159(1) | 0.005–0.070 | 0.332 (3.694), 0.261 (2.418) |

- At eps = 10 and 5 the attention networks hold 96–98 % of their weight on the six total momenta
  of the open shell, spread over all six; a coherent sum over several of these momenta gives
  their uneven densities.
- No two momenta of the 2.793 shell differ by κ, so a wave function with all its weight in that
  shell cannot show a honeycomb in its density.
- At eps = 3 (46 % of the weight outside the shell) and for SlaterNet (spread over all shells)
  the open-shell picture does not describe the wave function.
- One checkpoint and 4,096 walkers per run, one seed per run.

For 6 electrons on 9 sites the 2.418 shell is open (5 of 6), and its differences lie at 2.418 and
at κ.
