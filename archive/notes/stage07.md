# Stage 07 notes

Stage 7 adds the electron-electron Coulomb repulsion under periodic boundary
conditions (2D Ewald summation, paper Appendix A, Eqs. A2-A12).

Code: `learn/stage07_ewald/`

- `ewald.py`: Ewald sum, neutralising background, Madelung constant xi_M, and
  the interaction strength U.
- `interacting_energy.py`: energy of the Stage 6 SlaterNet for the full
  Hamiltonian, Eq. (1).
- `test_stage07.py`: five checks of the Coulomb energy.

## Implementation

- The 1/r interaction is split with erfc/erf into a short-range part summed
  in real space and a smooth part summed over reciprocal vectors G, with
  G = 0 left out. The background constant of Eq. (A8) is subtracted from the
  potential of every charge.
- Defaults follow the authors' `pbc/hamiltonian.py`: `gamma_factor = 2.8` and
  5 shells of images in each sum.
- `coulomb_energy` sums each distinct pair a < b once and adds the self-image
  term N xi_M / 2. Both terms are multiplied by U.
- U = (a_M / a_0)(m*/m_e) / eps. With m* = 0.35 m_e and a_M = 8.031 nm this
  gives U = 10.623473362 at eps = 5 and 5.311736681 at eps = 10, the same
  values as the authors' `convert_moire_scales()`.
- The Metropolis walkers are never folded back into the supercell, so
  `wrap_into_supercell` shifts every pair separation into the cell before the
  image sum.

## Checks

`test_stage07.py` (run with `python test_stage07.py`; test 4 needs the
authors' `periodicwave` package importable). Agreement values below were
recomputed with the same inputs as the tests.

| Test | Result |
|---|---|
| Energy independent of the splitting parameter (gamma_factor 1.6 to 5.0, 16 shells) | relative spread 6.6e-16 |
| Default 5 shells vs 16 shells | relative difference 2.2e-16 |
| Perfect Wigner crystals vs published energies per particle: -1.106102587 / r_s (triangular), -1.100244420 / r_s (square) | relative error 2.6e-10 (9 electrons on all sites; 3 electrons on a sqrt3 x sqrt3 sublattice), 4.3e-10 (square, 4 electrons) |
| U and energy vs the authors' `make_2DCoulomb_potential` at U = 10.623473 (3 random configurations of 6 electrons) | relative difference at most 8.1e-16 |
| Each electron shifted by supercell vectors of up to 9 cells | relative change 1.7e-14 |

The published crystal energies are from Bonsall and Maradudin, Phys. Rev. B
15, 1959 (1977); the 9-digit values are from arXiv:2103.01622. This check
does not use the authors' code and does not depend on the splitting
parameter.

The splitting-parameter test only catches errors that change how a term
depends on eta. Factors that contain no eta (the factors of 1/2 in Eq. A11,
the value of U) are covered by the Wigner-crystal test and the comparison
with the authors' code.

Gradient: `jax.grad` of `coulomb_energy` is finite and agrees with central
finite differences to 9.3e-9. The authors' potential also evaluates each
electron paired with itself, so its `jax.grad` with respect to positions is
NaN. VMC does not differentiate the potential, so this does not affect their
results.

## Results

### `ewald.py` demo (9-site supercell)

- Area 7.794229 a_M^2, eta = 0.498538 a_M.
- Madelung constant xi_M = -1.4044742120 / a_M.
- 9 electrons on all 9 sites: E/N x r_s = -1.1061025867 (published
  -1.106102587).
- Filling 2/3 with electrons fixed on the moire sites, eps = 5: all 84 ways
  of placing 6 electrons on 9 sites. The lowest Coulomb energy,
  -59.582 meV per electron, belongs to exactly the 3 honeycomb arrangements
  (the 3 empty sites form one sqrt3 x sqrt3 sublattice). The next arrangement
  is 2.597 meV per electron higher; the highest is -55.686 meV per electron.
  This is a classical problem restricted to the sites (Coulomb energy only, no
  kinetic energy, no relaxation off the sites), not the quantum ground state.

### `interacting_energy.py` (6 electrons, 9 sites)

Wave function: the Stage 6 SlaterNet (`runs/stage06/full`, 1 determinant,
2 layers of width 32), optimised without the Coulomb term. 1024 walkers,
20 rounds of 30 Metropolis steps. Error bars treat the 20 rounds as
independent.

| eps | U | <H>/N (meV) | Paper Fig. 5 SlaterNet (meV) | Paper Fig. 5 self-attention (meV) |
|---|---|---|---|---|
| 5 | 10.623473 | -57.105 +- 0.047 | -57.9 | -59.5 |
| 10 | 5.311737 | -31.512 +- 0.023 | -31.6 | -32.3 |

The Fig. 5 values are read off the plot by eye (about +- 0.05 meV). Fig. 5 is
the same system (3 x 3 supercell, 6 electrons). Our determinant lies above the
paper's Coulomb-optimised SlaterNet at both eps. This is a numerical
comparison, not a variational bound: both are single-determinant Monte Carlo
estimates, and neither bounds the other.

Table I is for 27 sites (18 electrons) and is not a valid comparison for a
9-site energy, because the energy per electron depends on system size. For
example, Table I's SlaterNet at eps = 10 (-31.35 meV, recorded in
`docs/reproduction_map.md`) lies above our 9-site value.

Table I's caption gives no unit. Its values are energies per electron in
meV: Fig. 5 plots the same comparison with the axis label "E/N (meV)".
