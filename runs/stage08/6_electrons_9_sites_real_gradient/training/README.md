# 6 electrons, 9 sites — training

| Run | Network | eps | GPU |
|---|---|---|---|
| `slaternet_6e_eps10` | SlaterNet | 10 | 0, first |
| `attention_6e_eps10` | self-attention | 10 | 0, second |
| `slaternet_6e_eps5` | SlaterNet | 5 | 1, first |
| `attention_6e_eps5` | self-attention | 5 | 1, second; finished on GPU 0 (see below) |

All four: 6 electrons, 9 sites, 200,000 iterations, 1024 walkers, learning rate
0.1 / (1 + t/20000), seed 0, the authors' gradient convention (`--gradient real`). The full
settings are in each `settings.json`. Started with `learn/stage08_own_code/launch_fig5.sh`.

## In each run folder

| File | Contents |
|---|---|
| `settings.json` | What the run is; checked on every restart. |
| `train_stats.csv` | One row per iteration: `step`, `energy` (mean Re E_loc over the walkers, whole system, code units), `variance`, `energy_imag` (mean Im E_loc), `pmove` (fraction of Metropolis moves accepted), `step_width`, `seconds` since the start. |
| `checkpoint_NNNNNN.npz` | Everything needed to continue after NNNNNN iterations; written every 30 minutes and at the end. |
| `starts.log` | One line per start, with the JAX and kfac-jax versions. |

`energy` is for the whole system in code units: multiply by 3.375559 / 6 to get meV per electron.

`logs/`: what each GPU queue printed, and a GPU record (see `logs/README.md`).

## Training energies

Mean over the last 20 % of training (iterations 160,000–199,999), meV per electron, blocking
error in brackets. The reference run is averaged the same way.

| Run | Ours | Reference | Ours − reference | Fig. 5 (read by eye) |
|---|---|---|---|---|
| `slaternet_6e_eps10` | −31.6258(6) | −31.5948(16) | −0.0310(17) | −31.6 |
| `slaternet_6e_eps5` | −57.9120(9) | −57.9244(10) | +0.0123(14) | −57.9 |
| `attention_6e_eps10` | −32.2775(1) | −32.2759(1) | −0.0016(1) | −32.3 |
| `attention_6e_eps5` | −59.5328(1) | −59.5332(1) | +0.0004(1) | −59.5 |

The frozen-weight energies are in `../results/` and `../figures/README.md`.

## Interruption of `attention_6e_eps5`

- 2026-10-28 16:00: the run on GPU 1 failed with `CUDA_ERROR_LAUNCH_FAILED` after iteration
  190,000 (last progress line) and ended with exit code 134 (`logs/gpu1.log`).
- 2026-10-29 00:17: a restart found no working GPU, fell back to the CPU and was stopped by
  hand. `train_stats.csv` was cut back to 174,540 rows, the newest checkpoint, so the
  iterations after 174,540 of the first attempt are not kept.
- 2026-10-29 05:41: after a reboot the run continued from `checkpoint_174540.npz` on GPU 0 and
  finished at 06:24:58 (`logs/gpu0.log`).
- The restart left no visible mark. Mean energy before and after iteration 174,540
  (160,000–174,539 and 174,540–199,999): ours −59.5325 and −59.5329; the reference run, split
  at the same iteration and never interrupted, −59.5328 and −59.5334. Both fall by a similar
  amount.
