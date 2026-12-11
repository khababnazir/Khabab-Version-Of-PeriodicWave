# Reproduction map: Geier, Nazaryan, Zaklama & Fu, Phys. Rev. B 112, 045119 (2025)

*Self-attention neural network for solving correlated electron problems in solids*. DOI 10.1103/qxc3-bkc7.

Part A summarises the paper. Part B compares it with the authors' released code,
`external/PeriodicWave` (github.com/mg607/PeriodicWave, commit `6525d2f`). Results of the runs are in the
top-level `README.md`.

# Part A: the paper

## 1. Claims

1. A self-attention neural-network wave function, optimised by variational Monte Carlo, reaches lower
   ground-state energies than band-projected exact diagonalisation (BP-ED) for a moiré heterobilayer, also
   when BP-ED includes five bands.
2. The number of parameters needed for a converged energy follows N*_par ≈ (400 ± 49) × N^(2.01 ± 0.05)
   in the electron number N (Eq. 32).
3. The density and pair correlation from the same ansatz show the change from a Fermi liquid to a
   generalised Wigner crystal as the dielectric constant ε is lowered.

## 2. Model

Spin-polarised electrons in a triangular moiré potential, periodic supercell:

- H = Σ_i [−½∇²_i + V(r_i)] + ½ Σ_{i≠j} 1/|r_i − r_j|, with V(r) = −2V₀ Σ_{j=1..3} cos(g_j·r + φ).
- WSe₂/WS₂ parameters: m* = 0.35 m_e, V₀ = 15 meV, φ = π/4, a_M = 8.031 nm. Filling ν = 1 is
  n = 1.785 × 10¹² cm⁻²; hBN gives ε ≈ 5.
- Paper units: a*_B = ε (m_e/m*) a₀ and Ha* = (1/ε²)(m*/m_e) Ha.
- Filling ν = 2/3. Neural-network results for 9, 12, 27 and 36 sites (6, 8, 18, 24 electrons), at ε = 10
  and ε = 5. BP-ED also on 21 sites (Appendix E).
- The Coulomb sum under periodic boundary conditions is done by 2D Ewald summation with a neutralising
  background, including the Madelung term N ξ_M/2 (Appendix A, following Fraser *et al.*).

## 3. Ansatz

- Periodic input features: (sin G₁·r, sin G₂·r, cos G₁·r, cos G₂·r), with G_i·L_j = 2π δ_ij (Eq. 7).
- Linear embedding, then residual layers h^{l+1} = h^l + tanh(W h^l + b) (Eqs. 9, 13), with multi-head
  self-attention between them (Eqs. 15–20).
- Complex orbitals; the wave function is a sum of N_det determinants of the correlated orbitals.
- No envelope, no Jastrow factor, no Hartree-Fock pretraining: the wave function starts from random
  weights. Appendix B: a one-parameter cusp Jastrow increased the GPU time per step by about 10–20 %.
- SlaterNet is the same network without attention; it is the Hartree-Fock reference for the correlation
  energy.

## 4. Optimisation

Metropolis–Hastings sampling of |Ψ|². Natural-gradient descent with KFAC, which "operates only on the
absolute magnitude of the wave function" (p. 6), so the metric is the Fisher information matrix.

Table II (default settings):

| Group | Parameter | Value |
|---|---|---|
| Architecture | layers / heads per layer / attention dimension / perceptron dimension | 3 / 6 / 16 / 64 |
| | perceptrons per layer / determinants | 1 / 4 |
| Training | iterations | 1.5 × 10⁵ |
| | learning rate | η₀ (1 + t/t₀)⁻¹, η₀ = 10, t₀ = 1 × 10⁵ |
| | local-energy clipping ρ | 5.0 |
| MCMC | batch size | 4096 |
| KFAC | norm constraint / damping | 1 × 10⁻³ / 1 × 10⁻³ |

The paper calls η₀ = 10 unusually high but optimal for the 2D systems it tried, and reports that lowering
the KFAC damping sometimes lowered the energy but often corrupted the runs.

## 5. Numbers to compare with

Table I (27 sites, ν = 2/3, 18 electrons, meV per electron):

| ε | Self-attention NN | SlaterNet | BP-ED (1 band) |
|---|---|---|---|
| 10 | −32.070(7) | −31.35(2) | −31.32443 |
| 5 | −59.127(9) | −58.01(3) | −57.80848 |

Table I gives no unit. It is the comparison that Fig. 5 plots with the axis label "E/N (meV)" (Figs. 3 and 9
use the same label), so the values are meV per electron.

Other results: the correlation energy is about 2 % of the total (Fig. 5, 9 sites); the parameter scaling law
(Fig. 4); density and pair-correlation maps at ε = 10 and 5 (Fig. 6); in BP-ED, a first-order
metal–insulator transition at ε⁻¹ ≈ 0.11, with the ⟨H₀⟩ discontinuity growing from 0.61 to 0.87 meV between
21 and 27 sites (Fig. 12).

## 6. Data and software

- No data are deposited; the paper says they are available from the authors on request.
- The paper's code is based on DeepMind's FermiNet and uses the Forward Laplacian implementation
  github.com/y1xiaoc/fwdlap.
- Compute: subMIT at MIT Physics and MIT SuperCloud.

## 7. Parameter count

Appendix C: N_par = 2 d_dim d_L + L (2 N_heads d_Attn d_L + 2 N_heads d_AttnValues d_L + d_L(d_L + 1))
+ 2 d_L N_el N_det.

For the Table II network (L = 3, N_heads = 6, d_Attn = d_AttnValues = 16, d_L = 64, N_det = 4, d_dim = 2):
89,536 parameters at N = 6 and 95,680 at N = 18. `learn/stage05_attention/test_psiformer.py` checks that the
reimplemented network has the Appendix C count. The scaling law gives 400 × 18^2.01 ≈ 1.33 × 10⁵ at N = 18.

# Part B: the released code

## 8. Entry points

| Script | Purpose |
|---|---|
| `periodicwave/configs/run_2deg.py` | 2D electron gas (install test) |
| `periodicwave/configs/run_2deg_triangular_potential.py` | the moiré system; the PeriodicWave README says its defaults reproduce Fig. 5 |
| `evaluate-energies.py`, `evaluate-density.py` | plotting and analysis scripts |

`run_2deg_triangular_potential.py` takes positional arguments: `nspins` (e.g. `18_0`), number of sites,
m*/m_e, 1/ε, a_M [nm], V₀ [meV], φ [deg], network type (`CustomPsiformer` or `SlaterNet`). Without
arguments it uses 6 electrons on 9 sites. Output goes to
`results/2deg-CoulombMoire/{network}/el{n}_{m}_N{sites}_V..._U.../`.

## 9. What the code specifies that the paper does not

1. **Value dimension:** `value_dim = 16`, equal to `attn_dim`.
2. **Ewald parameters** (`pbc/hamiltonian.py`): `gamma_factor = 2.8`, γ = (2.8/√A)², `truncation_limit = 5`
   (an 11 × 11 grid of lattice vectors, sorted by length).
3. **MCMC** (moiré config): `burn_in = 300`, `steps = 30` per iteration, `init_width = 1.0`,
   `move_width = 0.2`, `move_width_updater = 'adaptive'`.
4. **Supercells** (`pbc/lattices.py`): C₆-symmetric supercells for 3, 12, 21 and 27 sites; for other site
   counts a diagonal supercell from the two largest divisors. Lattice vectors in units of a_M:

| Sites | M | L₁ | L₂ | Area (a_M²) |
|---|---|---|---|---|
| 3 | [[1,1],[2,−1]] | (0, 1.7321) | (1.5, −0.866) | 2.5981 |
| 9 | [[3,0],[0,3]] | (3, 0) | (−1.5, 2.5981) | 7.7942 |
| 12 | [[2,2],[4,−2]] | (0, 3.4641) | (3, −1.7321) | 10.3923 |
| 21 | [[1,4],[5,−1]] | (−1.5, 4.3301) | (4.5, −0.866) | 18.1865 |
| 27 | [[3,3],[6,−3]] | (0, 5.1962) | (4.5, −2.5981) | 23.3827 |
| 36 | [[6,0],[0,6]] | (6, 0) | (−3, 5.1962) | 31.1769 |

5. **Units:** the code measures length in a_M and energy in ħ²/(m* a_M²) = 3.375559 meV. The integrated
   Hamiltonian is −½Σ∇² − 2V Σ_i Σ_n cos(g_n·r_i + φ) + ½U Σ_{i≠j} 1/|r_i − r_j| with V = 4.443709 and
   U ∝ 1/ε: U = 10.623473 at ε = 5 and 5.311737 at ε = 10.
6. **Moiré vectors:** the code's g_j point at 90°, 330° and 210°; the paper writes 0°, 120°, 240°. With the
   code's lattice orientation only the code's vectors give a potential with the lattice period
   (`learn/stage04_mcmc/local_energy.py`; `test_stage04.py` checks the potential against the authors').

## 10. Differences between the paper and the released moiré config

| Item | Paper (Table II) | Released config |
|---|---|---|
| learning rate | 10 / (1 + t/10⁵) | 0.1 / (1 + t/2 × 10⁴) |
| iterations | 1.5 × 10⁵ | 2 × 10⁵ |
| batch size | 4096 | 1024 |
| layers / heads / perceptrons per layer | 3 / 6 / 1 | 4 / 4 / 2 |
| activation, normalisation | tanh, none | GELU, layer norm |

`base_config.py` has a third default, `rate = 0.05`, `delay = 1 × 10⁴`. With the Appendix C formula
extended to two perceptrons per layer, the released network has 102,144 parameters at N = 6 and 108,288 at
N = 18 (spin input not counted).

Settings that match the paper: matmul precision float32, kinetic energy by folx, `jastrow = "NONE"`, null
envelope, complex wave function, `clip_local_energy = 5.0`, KFAC damping and norm constraint 1 × 10⁻³.

Both settings were run with the authors' code; see `authors_exact_code_runs/README.md`.

1. **Attention normalisation.** Eq. (18) is a softmax times the constant 1/√d_AttnValues, with query j
   compared against key i. The code uses `jax.nn.dot_product_attention(q, k, v)`, a softmax of q_i·k_j/√d_k.
   The differences are absorbed by relabelling or rescaling learned weights (swap W_q and W_k, scale W_q by
   √d_k, scale W_o by 1/√d_v), so both describe the same family of wave functions.
   `test_psiformer.py` (`test_equals_the_authors_attention_after_rescaling`) checks this.
2. **The local energy keeps only its real part.** The moiré config uses the folx kinetic path
   (`run_2deg_triangular_potential.py` line 137), and that path returns `jnp.real` of the local energy
   (`pbc/hamiltonian.py` line 234). The gradient term 2⟨Im E_loc · ∂φ/∂θ⟩ is then lost. The energy estimate
   is not affected, since it averages Re E_loc.
   - One-electron grid check (`learn/stage06_natural_gradient/check_phase_gradient.py`, output in
     `runs/stage06_phase_check.log`): for a complex wave function the real-part-only gradient is off by a
     relative 0.687, the full gradient agrees with the exact one to 1.6 × 10⁻¹⁴; for a real wave function all
     forms agree to 1.7 × 10⁻¹⁴.
   - Training test (6 electrons, 9 sites, moiré potential, no Coulomb, 2,624-parameter SlaterNet,
     3,000 iterations; `runs/stage06/*/summary.json`), energy above the exact value in meV:
     full gradient +0.018 ± 0.023 (seed 0) and +0.036 ± 0.025 (seed 1); real part only +3.087 ± 0.033 and
     +1.124 ± 0.023.
   - 18 electrons, 27 sites, Table II settings, frozen energies with the full gradient against the real part
     only (`runs/stage08/18_electrons_27_sites_*_gradient/results/table1.csv`): self-attention lower by 0.012
     (ε = 5) and 0.005 (ε = 10) meV per electron; SlaterNet lower by 0.196 and 0.205.
3. **Ewald sum, minor points.** The reciprocal-space sum uses `jnp.cos` instead of a complex phase (valid
   because the G set contains both +G and −G), and `madelung_recip` contains a dead term `- 0*(...)`; the
   background is subtracted as −½N²φ_S,q→0 instead.

## 11. Independent check of the Ewald sum

`learn/stage07_ewald/ewald.py` implements Appendix A; `test_stage07.py` has 5 tests (details in
`archive/notes/stage07.md`):

- the energy does not depend on the Ewald splitting parameter (gamma_factor 1.6 to 5.0; measured relative
  spread 6.6 × 10⁻¹⁶);
- perfect Wigner crystals give the published classical energies, −1.106102587/r_s (triangular) and
  −1.100244420/r_s (square) per particle (Bonsall and Maradudin, Phys. Rev. B 15, 1959 (1977)), to 4.3 × 10⁻¹⁰;
- U equals the authors' value (10.623473362 at ε = 5, 5.311736681 at ε = 10), and at that U the energy equals
  the authors' Coulomb potential to the test tolerance of 10⁻¹² relative.

The authors' Coulomb potential includes each electron paired with itself (an infinite entry that is then
overwritten), so its gradient with respect to positions is NaN. VMC does not differentiate the potential,
so this does not affect their runs.

BP-ED is not part of the authors' code and is not implemented in this repository.
