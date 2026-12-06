# runs/stage08/18_electrons_27_sites_eps3_released_seeds — our code at eps = 3 with the released settings

Two runs of `learn/stage08_own_code/train_moire.py` at eps = 3 with the authors' released
settings, the settings used for the authors'-code runs in `authors_exact_code_runs/`. With these
settings the authors' code formed a honeycomb at eps = 3 from its seed 42, but not from its first
run (`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/` and
`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_released_settings/`). These runs check
whether our code does too.

**Settings** (from each `settings.json`): 18 electrons on 27 sites, eps = 3, the self-attention
network in its released form (4 layers, 4 heads, 2 perceptrons, 4 determinants), 1024 walkers,
200,000 iterations planned, learning rate 0.1 / (1 + t/20000), 30 Metropolis steps per
iteration, burn-in 300, the authors' gradient (`--gradient real`), folx + slogdet.

| GPU | seed | training |
|---|---|---|
| 0 | 42 | `training/attention_18e_eps3_seed42/` |
| 1 | 43 | `training/attention_18e_eps3_seed43/` |

A seed only names a stream of random numbers. Our code draws its initial weights, walkers and
moves in its own way, so our seed 42 does not reproduce the start of the authors' seed 42.

## How it was started

```bash
cd ~/moire-nnvmc/runs/stage08/18_electrons_27_sites_eps3_released_seeds
mkdir -p training/logs
setsid nohup bash how_this_was_started.sh 0 42 >> training/logs/gpu0.log 2>&1 < /dev/null &
setsid nohup bash how_this_was_started.sh 1 43 >> training/logs/gpu1.log 2>&1 < /dev/null &
```

`how_this_was_started.sh` runs the training and, only if it ends with exit code 0, a
frozen-weight evaluation (`evaluate_weights.py --steps 20000`). GPU and CPU/memory records every
10 s are in `training/logs/`.

## What happened

Both runs started on 2026-11-23 at 04:19:55 and were stopped by hand at 05:39:57 (exit code 143),
seed 42 after 19,747 iterations and seed 43 after 18,633, so there is no frozen-weight
evaluation. Speed: about 0.24 s per iteration (seed 42, GPU 0) and 0.25 s (seed 43, GPU 1).
All values in `train_stats.csv` are finite.

S(κ) and sublattice shares from the walkers saved in the checkpoints
(`results/checkpoint_structure_*.csv`, made by
`learn/stage08_own_code/analysis/18_electrons_27_sites/checkpoint_structure.py`;
`figures/checkpoint_structure.png`):

| run | checkpoint | S(κ) | sublattice shares |
|---|---|---|---|
| seed 42 | 7,254 | 0.600 | 0.334 / 0.333 / 0.333 |
| seed 42 | 14,853 | 0.603 | 0.324 / 0.325 / 0.351 |
| seed 43 | 6,843 | 0.590 | 0.332 / 0.332 / 0.336 |
| seed 43 | 14,014 | 0.592 | 0.327 / 0.339 / 0.335 |

Neither run shows a honeycomb (electrons fixed on a perfect one give S(κ) = 4.5 and shares
0 / 1/2 / 1/2). For comparison, the authors' code with seed 42 already had S(κ) = 2.69 and
shares 0.484 / 0.484 / 0.032 at its first checkpoint (4,709); its first run had S(κ) = 0.65 and
shares 0.306 / 0.306 / 0.388 at 4,759
(`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/results/checkpoint_structure.csv`,
`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_released_settings/analysis/checkpoint_structure_CustomPsiformer.csv`).

Training energy, mean over iterations 16,500–17,499: −95.8464 meV per electron (seed 42) and
−95.8363 (seed 43). Our earlier eps = 3 run with the Table II settings and seed 0
(`../18_electrons_27_sites_eps3_real_gradient/`) has a frozen-weight energy of −95.8838(2) and no
honeycomb.

A screen of many short starts of both codes is in `eps3_seed_screen/` at the top of the
repository.
