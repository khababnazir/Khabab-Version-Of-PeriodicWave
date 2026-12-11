# Learning path: from a basic neural network to reproducing Geier *et al.*, PRB 112, 045119 (2025)

Each stage builds one piece of the method in `learn/`, next to the paper section and the part of the
authors' code (`external/PeriodicWave/periodicwave/`) it corresponds to, and ends with a checkpoint question.

## Stage 0: the map

The parts of the method and how they connect (paper Fig. 2). No code.

**Checkpoint:** why can minimising ⟨H⟩ over any family of trial functions never give an energy below the
true ground-state energy?

## Stage 1: the one-electron orbital network

Periodic features, Eq. (7); residual tanh layers, Eqs. (8)–(9); complex output, Eq. (10).

Code: `learn/stage01_mlp/orbital_forward.py`, tests `test_periodicity.py`.

**Checkpoint:** in Eq. (9), h^{l+1} = h^l + tanh(W h^l + b), what does the `h^l +` do, and what breaks
without it?

## Stage 2: JAX

`grad`, `jit`, `vmap`, and parameters passed explicitly. Read: `network_blocks.py`. Stage 2 has no folder of
its own; its material is used from Stage 3 on.

**Checkpoint:** why does this codebase never store parameters in objects (`self.W = ...`)?

## Stage 3: the many-electron wave function (SlaterNet)

Antisymmetry from a determinant; sums of determinants; working with log|Ψ| and the phase. Paper
Sec. III A–B. Read: `SlaterNet.py`.

Code: `learn/stage03_slater/slaternet.py`, tests `test_slaternet.py`, `nan_injection_check.py`.

**Checkpoint:** the projection vectors need not be orthogonal (after Eq. 14). Why not?

## Stage 4: Monte Carlo

Metropolis–Hastings sampling of |Ψ|²; the local energy E_loc = Ψ⁻¹HΨ and its zero variance in an
eigenstate. Paper Sec. IV A. Read: `mcmc.py`, `hamiltonian.py`.

Code: `learn/stage04_mcmc/metropolis.py`, `local_energy.py`, `estimate_energy.py`, tests `test_stage04.py`.

**Checkpoint:** why does it not matter that Ψ is unnormalised?

## Stage 5: attention

Keys, queries and values; permutation equivariance; Eq. (18) compared with the code's
`dot_product_attention`. Paper Sec. III C, Eqs. (15)–(23). Read: `CustomPsiformer.py`.

Code: `learn/stage05_attention/psiformer.py`, tests `test_psiformer.py`.

**Checkpoint:** Eq. (21) says the correlated orbital is symmetric in the other electrons' coordinates. Why
is the wave function still antisymmetric?

## Stage 6: optimisation

The energy gradient for a complex wave function; the quantum geometric tensor; the natural gradient;
KFAC as an approximation to it. Paper Sec. IV B. Read: `loss.py`, `curvature_tags_and_blocks.py`.

Code: `learn/stage06_natural_gradient/` (`gradient.py`, `exact_noninteracting.py`,
`check_phase_gradient.py`, `train.py`, `plot_training.py`, tests `test_stage06.py`). Runs: `runs/stage06/`.

**Checkpoint:** the paper's KFAC acts only on |Ψ| and neglects the phase. What does that leave out?

## Stage 7: the Coulomb interaction

Periodic boundary conditions; 2D Ewald summation; the Madelung term; units. Paper Appendix A. Read:
`pbc/hamiltonian.py`, `pbc/lattices.py`.

Code: `learn/stage07_ewald/ewald.py`, `interacting_energy.py`, tests `test_stage07.py`. Notes:
`archive/notes/stage07.md`.

**Checkpoint:** why does the neutralising background enter as −½N²·φ_S,q→0 and not with a factor N?

## Stage 8: training runs with the reimplementation

The paper's Fig. 5 (6 electrons, 9 sites) and Table I and Fig. 6 (18 electrons, 27 sites), self-attention
network and SlaterNet, ε = 5 and 10.

Code: `learn/stage08_own_code/` (`train_moire.py`, `analysis/`). Data: `runs/stage08/`.

**Checkpoint:** read your own learning curve and say whether it converged.

## Stage 9: band-projected exact diagonalisation (BP-ED)

The authors' code does not include BP-ED. This repository does not contain a BP-ED implementation.

## Stage 10: larger systems

27 sites / 18 electrons for Table I is done in Stage 8. The paper's parameter sweep (Figs. 3–4) is not
reproduced here.
