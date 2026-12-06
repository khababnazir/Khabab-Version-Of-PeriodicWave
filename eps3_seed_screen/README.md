# eps3_seed_screen — how often does a random start find the honeycomb? (ε = 3, both codes)

At ε = 3, the authors' code (released settings, self-attention network) ended in the honeycomb
Wigner crystal from seed 42, and in an even, liquid-like state from its first, clock-seeded start.
The honeycomb's frozen-weight energy is 0.197 meV per electron lower
(`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/`). Our code with the same
settings, seeds 42 and 43, had no honeycomb at its last checkpoints (14,853 and 14,014 iterations;
`runs/stage08/18_electrons_27_sites_eps3_released_seeds/`). This folder runs many short starts of
each code to see how often a start reaches the honeycomb.

Every start: 18 electrons on 27 sites, ε = 3, self-attention network, the authors' released
settings (1024 walkers, learning rate 0.1 / (1 + t/20000), 4 layers, 4 heads, 2 perceptrons,
4 determinants), 5,000 iterations. The learning rate depends only on the iteration, so these are
the first 5,000 iterations of a 200,000-iteration run. The authors' seed-42 run was already a
honeycomb at its first checkpoint (4,709).

| Code | Folders | Seeds |
|---|---|---|
| authors' | `authors/seed_S/` | 1 to 20 |
| ours | `ours/seed_S/` | 1 to 36 |
| ours, from the authors' seed-42 start | `lucky_start/seed_S/` | 1 to 8 |
| ours, with a honeycomb field | `field/seed_42/` | 42 |

Seeds of the two codes with the same number are not the same start: each code draws its weights,
walkers and moves from the seed in its own way.

## Results

`screen_results.py` writes `results/screen.csv` and `results/field.csv`: for each start, S(κ) and
the sublattice shares of the walkers at the last iteration, and the training energy. A start counts
as a honeycomb when its emptiest sublattice holds less than 15 % of the electrons. In the results
the honeycomb starts hold about 3.5 % there and all other starts 22–33 %.

| Starts | Honeycomb at 5,000 iterations |
|---|---|
| authors' code, seeds 1–20 | 0 of 20 |
| our code, seeds 1–36 | 1 of 36 (seed 36) |
| our code from the authors' seed-42 start, seeds 1–8 | 2 of 8 (seeds 2 and 5) |

The honeycomb starts have S(κ) = 2.66–2.67 and 3.5 % of the electrons on the emptiest sublattice;
the authors' seed-42 run at 4,709 iterations has S(κ) = 2.69 and 3.2 %.

**Field run** (`field/seed_42/`, our seed 42, the start of our run that stayed liquid-like): with the
honeycomb field for iterations 0–4,999 the state is a honeycomb (emptiest sublattice 2.7 %,
S(κ) = 2.78). After the field is switched off it stays a honeycomb to iteration 15,000 (3.7 %,
S(κ) = 2.63).

**Long runs** (`long/`): two runs to 200,000 iterations, then a frozen-weight evaluation with
20,000 steps × 1024 walkers (`long/evaluation/`). Energies below are means over the evaluation,
computed from `long/evaluation/<run>/energies.csv` with the energy unit of `screen_results.py`.

| Run | What it is | Frozen energy (meV per electron) | S(κ) |
|---|---|---|---|
| `ours_seed_36` | `ours/seed_36` continued from its checkpoint 5,000 | −96.1361(2) | 2.62 |
| `slaternet_seed_36` | a new SlaterNet run, seed 36 | −94.540(1) | 0.60 |

For comparison, the authors' seed-42 honeycomb has −96.1305(2) and their liquid-like run
−95.9339(2), from the same kind of evaluation
(`authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/results/frozen_energies.csv`).
SlaterNet seed 36 is a different start from attention seed 36 (another network, other initial
weights); it uses the released SlaterNet sizes (1 determinant, 4 layers, width 64, 2 perceptrons).

## The authors' code with any seed (`changes.diff`)

Their `train.py` takes its seed from the clock, or uses 42 when `cfg.debug.deterministic` is set
(lines 368–373); it has no option for another seed. `run_2deg_triangular_potential_screen.py` is
their config script with `cfg.debug.deterministic = True`, 5,000 iterations, and a seed override:
the single call `jax.random.PRNGKey(42)` in their `train.py` is turned into
`PRNGKey(SCREEN_SEED)` (an environment variable). Their code itself is not changed.

`check_seed_override.sh` (output in `logs/check_seed_override.log`) runs three starts of 3
iterations. All its checks passed:
- `SCREEN_SEED=42` starts exactly as the authors' seed-42 run (iteration 0: pmove 0.16832682,
  energy −312.667), and its `config.json` differs from that run's only in `optim.iterations`;
- `SCREEN_SEED=1` starts elsewhere (pmove 0.16871746, energy −304.21844) with the same `config.json`;
- a copy without the override line, run with `SCREEN_SEED=1`, starts as seed 42, so the check
  detects a missing override.

## Lucky start and field

- **Lucky start.** `capture_authors_start.py` runs the authors' seed-42 script unchanged in a
  temporary folder and records the initial parameters and the 1024 initial walkers their `train.py`
  makes, then stops (`authors_seed42_start_gpu.pkl`, captured on the GPU; `authors_seed42_start.pkl`
  is the CPU capture). `lucky_start.py` converts the parameters to our network (a copy of the
  converter in `learn/stage08_own_code/test_networks.py`) and writes them, with those walkers, as an
  iteration-0 checkpoint for our `train_moire.py`. The seed S of our run sets only our burn-in,
  Metropolis moves and KFAC random numbers. So these runs share the authors' starting point, not
  their training path.
- **Field.** `field_training.py` adds to the local energy
  λ Σ_i Σ_j cos(κ_j · r_i). On the moiré sites this is 3λ on sublattice 0 and −1.5λ on the other
  two. With λ = 0.5 code units (1.69 meV), sublattice 0 is raised by 7.6 meV. `field.json` records
  the field. After iteration 4,999 the run continues with plain `train_moire.py` in the same folder.
- `test_lucky_and_field.py` (CPU, 7 tests): the capture is reproducible and its walkers are the
  authors' Gaussian start; the converter copy equals the one in `learn/`; our network with the
  converted parameters gives their network's log|Ψ| and phase; the iteration-0 checkpoint reads back
  with `train_moire.py`'s loader; the field has the values above and the wrapped local energy is the
  plain one plus the field.

## Launchers

Run from this folder:

| Command | What it runs |
|---|---|
| `bash how_this_was_started.sh GPU authors\|ours FIRST LAST` | the screen, seeds FIRST to LAST, one after another |
| `bash start_lucky_and_field.sh GPU lucky FIRST LAST` | lucky starts with our seeds FIRST to LAST |
| `bash start_lucky_and_field.sh GPU field SEED` | the field run |
| `bash continue_to_200000.sh GPU SOURCE NAME` | copies a screen start to `long/NAME/`, continues it to 200,000 iterations, then evaluates it |
| `bash train_to_200000.sh GPU slaternet\|attention SEED` | a new 200,000-iteration run in `long/<network>_seed_<SEED>/`, then its evaluation |

The screen was started with

```bash
setsid nohup flock -n ~/moire-nnvmc/runs/gpu_locks/gpu0.lock bash how_this_was_started.sh 0 authors 1 12 >> logs/gpu0.log 2>&1 < /dev/null &
setsid nohup bash how_this_was_started.sh 1 ours 1 12 >> logs/gpu1.log 2>&1 < /dev/null &
```

(`train_moire.py` takes the GPU lock itself, so the queue of our code must not hold it.) The other
seeds were run with the same launchers. Logs are in `logs/`; each start of the authors' code also
has `authors/seed_S/run.log`.
