# training — the four training runs

One folder per run, written by the authors' code through
`learn/archive/stage08_authors_code/run_moire.py`, plus `logs/` from `launch_fig5.sh`.
Each run folder has a `README.md` with its own numbers.

## Files in a run folder

| File | Contents |
|---|---|
| `train_stats.csv` | One row per training iteration (200,000). Columns: `step`; `energy`, batch mean of the local energy of all 6 electrons in code units (× 3.375559 / 6 = meV per electron); `ewmean`, `ewvar`, exponentially weighted mean and variance of the energy; `pmove`, fraction of moves accepted; `locstd`, spread of the local energy over the 1024 walkers. |
| `qmcjax_ckpt_NNNNNN.npz` | Checkpoints, written every 30 minutes and at the last iteration (`199999`). Each holds `t` (iteration), `data` (walker positions), `params` (network weights), `opt_state` (optimiser state) and `mcmc_width`. About 1.8 MB each for self-attention and 0.7 MB for SlaterNet. |
| `config.json` | Full configuration of the run, written at its start. |
| `overrides.json` | The authors' command-line arguments and our two changes: the output folder (`log.save_path`) and `debug.deterministic: true` (fixed seed 42). |
| `starts.log` | SlaterNet runs only: one line per start. |

## logs/

`gpu0.log` (ε = 5 runs) and `gpu1.log` (ε = 10 runs): start and end time of each
run and what the authors' code printed. Self-attention took about 11.5 hours per
run (4.8 iterations per second) and SlaterNet about 9.2 hours (6.1 per second),
with both GPUs busy.
