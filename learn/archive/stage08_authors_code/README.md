# Stage 8, archived — the authors' code on the paper's system (Fig. 5)

This folder trains the paper's Fig. 5 system with the authors' own code. It is kept as the
reference for our own Stage 8 (`learn/stage08_own_code/`, which trains with the code of
Stages 3–7). Its data are in `runs/archive/stage08_authors_code/` (see the `README.md` there).

The code is PeriodicWave (`external/PeriodicWave`, a submodule pinned at commit 6525d2f), run
with its released configuration: 6 spin-polarised electrons on a 3 × 3 moiré supercell
(9 sites, filling 2/3), ε = 5 and 10, self-attention network (`CustomPsiformer`) and SlaterNet,
200,000 iterations each.

The training files are in this folder; everything after training (frozen-weight evaluation,
analysis, figures) is in `analysis/`.

## Files in this folder

| File | What it is for |
|---|---|
| `run_moire.py` | Trains one run with the authors' code. It executes their config script and intercepts the call to `train.train`, so the configuration is theirs. It changes only the output folder and the seed (`cfg.debug.deterministic`, seed 42), and optionally `--iterations` and `--laplacian folx|default`. The full configuration is written to `config.json` in the run folder. Before JAX starts it checks: one process per folder (a lock), a resumed run must be the same experiment, and a finished run exits at once. |
| `launch_fig5.sh` | Starts the four runs, one queue per GPU (GPU 0: ε = 5, GPU 1: ε = 10; self-attention first, then SlaterNet). Each queue holds `runs/gpu_locks/gpuN.lock`, so two jobs never share a GPU. |
| `test_stage08.py` | The authors' local energy equals ours (Stages 4 + 7) on one wave function: their `folx` path gives the real part, their `default` path the full complex value. |
| `test_run_moire.py` | The checkpoint check that `run_moire.py` uses before resuming or declaring a run finished (incomplete, truncated, wrongly named or damaged files are rejected), and that a restart keeps the iteration target. |
| `test_launcher.sh` | The queue logic of `launch_fig5.sh`, with stand-in programs instead of training: a busy GPU stops the queue, a failed run does not, a second queue for the same GPU refuses to start. |
| `analysis/` | Everything after training. Its own `README.md` lists the files. |

## How to run

From the repository root, with the project environment (`source .venv/bin/activate`):

```bash
# tests (no GPU needed)
cd learn/archive/stage08_authors_code
JAX_PLATFORMS=cpu python test_stage08.py
JAX_PLATFORMS=cpu python test_run_moire.py
bash test_launcher.sh

# training: the four runs took about 21 hours on two GPUs
bash launch_fig5.sh
tail -f ../../../runs/archive/stage08_authors_code/training/logs/gpu0.log
```

A stopped run resumes from its last checkpoint (written every 30 minutes, `log.save_frequency`
in `config.json`) when `launch_fig5.sh` is started again; a finished run exits at once.

## Reading order

1. `run_moire.py` — how the authors' configuration is captured and what is changed.
2. `launch_fig5.sh` — how the four runs are queued.
3. `test_stage08.py` — the check of their Hamiltonian against ours.
4. `analysis/README.md` — what was done with the trained networks.
