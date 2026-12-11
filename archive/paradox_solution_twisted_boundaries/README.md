# Twisted boundary conditions: does closing the shell change the trained state?

Everything for this experiment is in this folder. Nothing in `learn/` was changed: the two files that
needed changes were copied here, and `CHANGES.diff` shows every changed line.

## Background

The paper's Fig. 6 shows a honeycomb crystal at ε = 5 (18 electrons on 27 sites, two of every three
sites filled). None of our runs shows it, and neither do the runs with the authors' own code
(`authors_exact_code_runs/`).

With periodic boundary conditions, 18 non-interacting electrons in the 27-site supercell do not
have a unique ground state: the last 5 electrons go into a shell of 6 equal levels, an open shell
(`learn/stage08_own_code/analysis/18_electrons_27_sites/shell_structure.py`). At ε = 5 and 10 the
trained attention networks hold 96–98 % of their weight on the six total momenta of that shell.

## What is tested

A twisted boundary condition multiplies the wave function by a phase when one electron goes once
around the supercell along L1 or L2:

    Psi(..., r_j + L_i, ...) = exp(2 pi i T_i) Psi(..., r_j, ...)        (periodic: T_1 = T_2 = 0)

This shifts every allowed one-electron momentum from k to k + k_twist, with
k_twist = T_1 G_1 + T_2 G_2. With T = (1/3, 1/3) the 18 lowest levels form shells of 3, 3, 6 and 6,
separated from the 19th level by a gap of 1.126 meV (`code/twist_shells.py`,
`results/one_electron_levels.csv`). The question is whether the same network, trained the same way,
behaves differently when the non-interacting shell is closed.

In the code the twist multiplies the network's periodic wave function by
exp(i k_twist · (r_1 + ... + r_N)). Only the phase changes: the sampling uses |Ψ|² and is not
affected; the kinetic energy is. A twisted wave function cannot be real, so the run uses
`--gradient full` (imaginary part of the local energy kept), and its baseline is the periodic
full-gradient run.

The gap of 1.1 meV is small compared with the Coulomb repulsion between neighbouring sites
(about 36 meV at ε = 5).

## What is in this folder

    README.md              this file
    CHANGES.diff           every changed line of the two copied files, against learn/ at commit b6f773f
    code/
      train_moire.py       copy of learn/stage08_own_code/train_moire.py with the option --twist T1 T2
      evaluate_weights.py  copy of learn/stage08_own_code/analysis/evaluate_weights.py; only its
                           import path changed, so that it uses the train_moire.py above
      twist_shells.py      the one-electron levels with and without a twist (numpy only)
      test_twist.py        tests of the twist (below)
      twist_mutants.py     plants 12 mistakes, one at a time, and runs the tests on each
      twist_results.py     the results (uses learn's analysis functions, unchanged)
      launch_twisted.sh    starts the run
    results/one_electron_levels.csv                                                written by twist_shells.py
    results/energies.csv, structure.csv, site_pattern.csv, momentum_weights.csv    written by twist_results.py
    figures/1_density_pair_correlation.png, 2_training_energy.png                  written by twist_results.py
    runs/18_electrons_27_sites_twist_one_third_full_gradient/
      training/attention_18e_eps5/      settings.json, train_stats.csv, checkpoints, starts.log
      training/logs/                    gpu0.log, GPU and CPU/memory monitors (every 10 s), watch.log
      evaluation/attention_18e_eps5/    frozen final weights: energies.csv, observables.npz, summary.json

Used unchanged from `learn/` (not copied): Stages 3–7, `observables.py`, `system_monitor.py`,
`watch_run.py`.

`CHANGES.diff` in words. `train_moire.py`: two settings (`twist_1`, `twist_2`, default 0), two
functions (`twist_vector`, `add_twist`), lines in `make_problem` that apply the twist when it is not
zero, the command-line option, and one line so that folders made by the original code count as
periodic. `evaluate_weights.py`: the import-path lines.

## The run

    cd paradox_solution_twisted_boundaries/code
    bash launch_twisted.sh            # GPU 0: training, then the frozen-weight evaluation
    bash launch_twisted.sh watch      # the watchdog, once train_stats.csv exists

which runs

    train_moire.py --electrons 18 --settings table2 --laplacian folx --determinants slogdet \
        --network attention --eps 5 --gradient full --twist 1/3 1/3

This is the paper's Table II (4096 walkers, 150,000 iterations, learning rate 10 / (1 + t/100000),
3 layers, 6 heads), the released network form, seed 0. Everything except the twist is the same as in
the baseline `runs/stage08/18_electrons_27_sites_full_gradient/training/attention_18e_eps5`.

Training ran from 2026-11-14 05:56 to 2026-11-15 15:52 (34 hours, 0.81 s per iteration) on GPU 0.
The frozen-weight evaluation used 5,000 steps × 4,096 walkers (20,480,000 configurations) and passed
its sanity check.

## Tests

`test_twist.py` (18 tests, CPU) checks:

- k_twist · L_i = 2π T_i;
- moving any one electron by L_1 or L_2 leaves |Ψ| unchanged and multiplies Ψ by exp(2π i T_i), for
  the attention network at 6 and 18 electrons, SlaterNet, and several twists;
- without a twist the copy gives the same log Ψ, local energy, checkpoint and `train_stats.csv` as
  the original;
- a determinant of twisted plane waves has kinetic energy ½ Σ |k_j + k_twist|² at every
  configuration, through both of Stage 4's routes;
- on the network, twisted minus periodic local energy equals
  ½ N |k|² + k · Σ ∇(phase) − i k · Σ ∇ log|Ψ|, and log|Ψ| is unchanged;
- the launcher's command line stores the twist; another twist in the same folder is refused; the
  evaluation copy uses this folder's trainer;
- `twist_shells.py` agrees with `shell_structure.py`.

`twist_mutants.py` plants 12 mistakes in a copy of `code/` (for example the sign of the phase, the
twist on one electron only, G_1 and G_2 swapped, the launcher without `--twist` or with
`--gradient real`) and runs the tests on each.

## Results

Made by `code/twist_results.py` with the same functions and settings for both runs. ε = 5, full
gradient, frozen final weights; energies in meV per electron.

| | periodic (baseline) | twist (1/3, 1/3) |
|---|---|---|
| energy | −59.0878(2) | −59.0224(2) |
| kinetic / moiré / Coulomb | 21.307 / −25.695 / −54.700 | 21.519 / −25.860 / −54.681 |
| training energy, mean of the last 20 % | −59.1033(1) | −59.0427(1) |
| S(κ) (a perfect honeycomb gives 4.5) | 0.722 | 0.631 |
| sublattice shares (a honeycomb gives 0, ½, ½) | 0.334, 0.328, 0.338 | 0.324, 0.346, 0.330 |
| site occupations, smallest to largest (even: 0.667) | 0.554 to 0.749 | 0.412 to 0.825 |
| site pattern, summed over its wave vectors | 0.121 | 0.732 |
| ... of which at ±κ | 0.003 | 0.013 |
| ... of which at the six wave vectors with \|q\| = 3.694 | 0.013 | 0.691 |
| weight at total momentum K = 0 | 0.000(1) | 0.218(5) |
| weight on the six momenta with \|K\| = 2.793 (the periodic open shell) | 0.983(13) | 0.019(2) |
| weight on the six momenta with \|K\| = 3.694 | 0.007(1) | 0.622(9) |
| weight on the six momenta with \|K\| = 2.418 | 0.003(1) | 0.113(4) |

![density and pair correlation](figures/1_density_pair_correlation.png)

![training energy](figures/2_training_energy.png)

What the numbers show:

1. **No honeycomb.** S(κ) is lower with the twist (0.63) than without (0.72), and the site pattern
   at ±κ stays small (0.013).
2. **The state does not follow the closed shell.** A state built on the closed shell alone would have
   all its weight at K = 0 and even site occupations. The trained state has 22 % of its weight at
   K = 0, and its site occupations are more uneven than in the periodic run (0.41–0.83 against
   0.55–0.75).
3. **The weight moved to other momenta.** In the closed-shell levels, moving one electron from the
   highest filled level (6 levels at −2.124 meV) to the lowest empty one (3 levels at −0.998 meV)
   costs 1.126 meV for the whole system. These excitations have total momenta with |K| = 1.396,
   2.418 or 3.694. The trained state has 76 % of its weight on those momenta (62 % at |K| = 3.694).
   Its uneven site pattern lies at the six wave vectors with |q| = 3.694, the differences between
   K = 0 and those six momenta.
4. **Energies.** The twisted energy is 0.065 meV per electron above the periodic one; without
   interaction the twist alone raises the energy by 0.047 meV per electron (−6.0338 against
   −6.0809). The two runs have different boundary conditions, and the twisted energy cannot be
   compared with the paper's Table I, which is periodic.
5. **Training had not fully stopped.** Over the last 50,000 iterations both training energies fell
   by about 0.006 meV per electron (twisted 0.007, periodic 0.006).

The Hamiltonian does not mix different total momenta, so a state spread over several momenta has the
weighted average of their energies. This run alone cannot tell whether several momenta have nearly
the same lowest energy or whether training had not finished choosing one. It is one run with one seed.
