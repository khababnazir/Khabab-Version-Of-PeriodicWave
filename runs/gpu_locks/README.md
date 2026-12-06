# gpu_locks — one lock file per GPU

Every job that uses a GPU takes an exclusive lock on `gpu0.lock` or `gpu1.lock` in this folder
for as long as it runs. A second job for the same GPU finds the lock taken and stops at once, so two jobs never share a GPU.

The lock is taken by:

- `learn/stage08_own_code/train_moire.py` (training with our code)
- `learn/stage08_own_code/analysis/evaluate_weights.py` and `launch_evaluation.sh` (frozen-weight evaluation)
- `learn/archive/stage08_authors_code/launch_fig5.sh` and its `analysis/evaluate_weights.py`
- `authors_exact_code_runs/code/evaluate_authors_weights.py` and the `how_this_was_started.sh`
  scripts in `authors_exact_code_runs/runs/`

The lock files are empty and are created when needed. They are not in git (`*.lock` in
`.gitignore`). The operating system releases a lock when the job that holds it ends, so nothing
needs to be cleaned up. Do not delete the files while a job is running.
