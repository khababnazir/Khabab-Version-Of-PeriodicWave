# logs — launcher logs of the evaluation

`gpu0.log` (ε = 5 runs) and `gpu1.log` (ε = 10 runs), written by
`learn/archive/stage08_authors_code/analysis/launch_evaluation.sh`. Each entry gives the start, the
end and the exit code of an evaluation, and what it printed (sanity check,
progress). The logs are appended to. Later starts that found an evaluation already
finished say so and did not repeat it.
