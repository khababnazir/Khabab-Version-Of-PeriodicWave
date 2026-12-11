# Stage 8 speed study: why 18 electrons were slow

Read `speed_study_report.pdf` first (9 pages). With the Stage 3 and 4 defaults (full Hessian for
the Laplacian, plain `det` for the sum of determinants), one training iteration of the attention
network at 18 electrons and 1024 walkers took 0.577 s and 16.9 GiB (`earlier/bench18.log`), and 4096
walkers did not fit on one 24 GiB GPU. The authors' code took about 0.33 s per iteration at 1024
walkers (`earlier/authors_smoke*.out`). Computing the Laplacian with `folx` and adding the
determinants with `slogdet` gives 0.224 s and 1.21 GiB at 1024 walkers, and 0.79 s and 4.87 GiB at
4096 walkers (`speed_results.jsonl`).

`run_all.sh` runs on GPU 0 only (one RTX 3090). Nothing in this folder changes the training code;
the folx kinetic energy is `kinetic_energy_folx` in `learn/stage04_mcmc/local_energy.py`, and both
options are selected in `train_moire.py` with `--laplacian folx --determinants slogdet`.

## Files

| file | what it is |
|---|---|
| speed_study_report.pdf | the report |
| build_report.py | rebuilds the PDF from the figures and the result files |
| make_figures.py | draws fig*.png from speed_results.jsonl and the earlier measurements |
| fig*.png | the five figures of the report |
| run_all.sh | runs every measurement below, one at a time, on GPU 0, with a GPU usage log |
| pieces.py | time and peak memory of one piece of an iteration (`N_EL=6` or `18`; `DETERMINANT=slogdet` to use slogdet) |
| det_alone.py | the determinant step alone, four ways (folx or full Hessian, det or slogdet) |
| full_iteration.py | one whole training iteration (moves + folx local energy + KFAC) |
| folx_kinetic.py | Stage 4's kinetic-energy formula with folx's forward Laplacian (the test copy used here) |
| singular_example.py | what det and slogdet give when one determinant is exactly zero (CPU) |
| jaxpr_probe.py | prints what JAX hands to folx for det and for slogdet (CPU) |
| speed_results.jsonl | one JSON line per run of run_all.sh (30 October 2026, 31 runs) |
| singular_example.json | output of singular_example.py, float64 and float32 |
| gpu_usage.csv | nvidia-smi every 2 s, both GPUs, during run_all.sh |
| production_check.py | the fast and the reference local energy in single precision on the GPU, Table II network at 18 electrons |
| progress.txt | start and end time of every run (06:49 to 07:05) |
| logs/ | full output of every run |
| earlier/ | the earlier 18-electron measurements quoted in the report (pieces18, bench18, folx checks, the authors' smoke tests on one and two GPUs), with their logs |

`run_all.sh` also writes `system_usage.csv` (CPU and memory every 2 s); that line was added after
the 30 October run, so the file is not in this folder.

## Repeat

```
cd learn/stage08_own_code/speed_study
./run_all.sh               # about 16 minutes, GPU 0 only
cat progress.txt           # which run is going
uv run --no-project --with matplotlib --with numpy python make_figures.py        # redraw the figures
uv run --no-project --with matplotlib --with reportlab python build_report.py    # rebuild the PDF
```

The project environment has no matplotlib or reportlab; `uv run --no-project --with ...` adds them
for one command without changing the environment.

The scripts in `earlier/` are kept as they ran. All but `bench18.py` refer to paths in /tmp and
need editing before they can run again.
