# runs/stage08/18_electrons_27_sites_paper_network_real_gradient — the paper's printed attention network at eps = 5

**What differs.** The attention network as printed in the paper (`train_moire.py --network-form
paper`; Stage 5's network in `learn/stage05_attention/psiformer.py`): tanh residual blocks and no
layer norm, where the authors' released network, used in every other Stage 8 run, has GELU and
layer norm. The two networks also have different weight initialisations (Stage 5 uses
0.1 × normal; the released network follows the authors' code). So the comparison with
`../18_electrons_27_sites_real_gradient/training/attention_18e_eps5` compares two
implementations, initial weights included; it does not isolate tanh against GELU.

**Why.** The paper's Fig. 6(b) shows a honeycomb crystal at eps = 5; our released network shows
none (S(κ) = 0.726).

**What stays the same**: eps = 5, seed 0, the authors' gradient (`--gradient real`), Table II
(4096 walkers, 150,000 iterations, learning rate 10 / (1 + t/100000), KFAC norm constraint 1e-3,
damping 1e-3, clipping 5), 3 layers, 6 heads, 1 perceptron, 4 determinants, folx + slogdet.
`settings.json` records it, with `"network_form": "paper"`.

## Run history (GPU 0, server time; `training/logs/gpu0.log`)

1. 2026-11-08 06:44–08:17: `bash learn/stage08_own_code/launch_table1.sh paper5 5000`, the first
   5,000 iterations (exit code 0).
2. 2026-11-09 01:09: `launch_table1.sh paper5 150000` continued from `checkpoint_005000.npz`. It
   stopped on 2026-11-10 after iteration 102,000 (the last progress line in `gpu0.log`, which
   has no exit line for this start; the last `watch.log` line before the stop is 06:14 UTC at
   iteration 101,420).
3. 2026-11-12 19:27: continued from `checkpoint_101146.npz`, started by
   `resume_when_gpu0_is_free.sh` (in this folder), which waited for the GPU 0 lock (its output is
   in `training/logs/waiting_for_gpu0.log`). Training ended on 2026-11-13 at 09:30 (exit code 0),
   the frozen-weight evaluation at 10:52 (exit code 0).

`training/logs/watch.log` is the output of `learn/stage08_own_code/watch_run.py`, which logged
the run's progress every 30 minutes.

`train_stats.csv` has all 150,000 rows, in order, with no non-finite values.

## Early training

S(κ) and sublattice shares at the checkpoints of the first 30,000 iterations
(`results/checkpoint_structure_attention_18e_eps5.csv`, `figures/checkpoint_structure.png`):

| iteration | S(κ) | connected part | sublattice shares | walkers with an emptiest sublattice of ≤ 3 electrons |
|---|---|---|---|---|
| 1,626 | 0.699 | 0.570 | 0.263 / 0.361 / 0.376 | 14 % |
| 3,273 | 0.806 | 0.527 | 0.226 / 0.386 / 0.388 | 27 % |
| 4,922 | 0.940 | 0.551 | 0.207 / 0.398 / 0.395 | 45 % |
| 5,000 | 0.951 | 0.550 | 0.205 / 0.403 / 0.392 | 45 % |
| 29,814 | 0.703 | 0.626 | 0.278 / 0.364 / 0.358 | 17 % |

In the first 5,000 iterations one sublattice emptied and S(κ) rose to 0.95, mostly in its static
part; by iteration 29,814 this had faded. At the released run's checkpoints 1,627, 3,283 and
4,933, S(κ) was 0.791, 0.635 and 0.619.

## Results

Frozen-weight evaluation of the final weights: 5,000 steps × 4,096 walkers = 20,480,000
configurations. Numbers from `results/paper_network_results.py` (it calls the functions of
`table1_results.py` and `eps3_results.py`); files `results/energies.csv`,
`results/structure.csv`, `results/site_pattern.csv`.

| eps = 5, authors' gradient, Table II | paper's printed network (this run) | released network (`../18_electrons_27_sites_real_gradient`) | paper, Table I |
|---|---|---|---|
| energy, frozen weights, meV per electron | −59.0385(2) | −59.0758(2) | −59.127(9) |
| energy, mean of the last 20 % of training | −59.0540(2) | −59.0933(1) | |
| S(κ) (a honeycomb gives 4.5) | 0.717 | 0.726 | |
| sublattice shares | 0.328, 0.330, 0.342 | 0.334, 0.333, 0.333 | |
| site occupations, smallest to largest | 0.43 to 0.76 | 0.53 to 0.73 | |
| site pattern, summed over its wave vectors | 0.174 | 0.093 | |

- No honeycomb: the network as printed in the paper does not form the crystal either.
- Its energy is 0.037 meV per electron above the released network's and 0.089 above the paper's.
- The two halves of its evaluation agree (0.9 combined errors apart).
- One seed.
