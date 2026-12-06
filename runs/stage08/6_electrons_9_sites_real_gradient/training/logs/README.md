# 6 electrons, 9 sites — training logs

`gpu0.log` and `gpu1.log`: what the two GPU queues of `learn/stage08_own_code/launch_fig5.sh`
printed (appended to, never truncated): start and end of every run with its exit code, and a
progress line every 1000 iterations (energy, accepted moves, step width, iterations per second).
The logs use the old run names (`attention_eps5` etc., used until 2026-11-02).

`gpu0.log` also holds the end of `attention_6e_eps5` (see `../README.md`): the failed start on
2026-10-29 00:17, which found no working GPU, and the restart on GPU 0 at 05:41.

`gpu_monitor_2026-10-29.csv`: `nvidia-smi` every 10 seconds during that restart (05:41–06:25),
for both GPUs: temperature, power, clock, fan, PCIe link width, and the reason the clock is
lowered (`0x20` = software thermal slowdown, `0x01` = idle). In the 246 samples in which GPU 0
was busy (power above 100 W), its temperature averaged 86.8 °C (maximum 91 °C), its fan reached
100 %, and it was in thermal slowdown (`0x20`) in 238 of them.
