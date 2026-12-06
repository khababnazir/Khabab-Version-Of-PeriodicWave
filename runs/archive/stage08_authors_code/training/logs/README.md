# logs — launcher logs of the training

`gpu0.log`: ε = 5 runs on GPU 0 (self-attention, then SlaterNet).
`gpu1.log`: ε = 10 runs on GPU 1 (same order).

Lines starting with `===` give the start and end time of each run; the other lines
are what the authors' code printed. Written by
`learn/archive/stage08_authors_code/launch_fig5.sh` and appended to. A later start on 2026-10-28
found all four runs already finished and exited at once.
