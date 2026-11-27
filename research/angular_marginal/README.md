# Turning the play at inference did not improve the integrated forecast

**Keep the identity view.** On all 62,758 requested player-frames from 32 games in weeks 17–18, the unchanged release forecast scored **0.472960 yards**. The predeclared rotation-weighted expectation scored **0.475146** (gain −0.002186, paired whole-game 95% interval **[−0.006660, +0.001595]**, 15/32 games improved). Giving each of eight equally spaced angles equal mass scored 0.485165; the restored 90-degree view alone scored 0.494304. Native coordinates were exactly equal to the archived integrated forecast on every row. No fitting, checkpoint change or angle selection took place.

| RMSE in field yards | Native | Half native plus half uniform | Eight-angle uniform |
|---|---:|---:|---:|
| Week 17 | 0.461131 | 0.465620 | 0.478869 |
| Week 18 | 0.485803 | 0.485541 | 0.492085 |
| Defenders after one second | 0.950905 | 0.953758 | 0.971041 |
| Receivers | 0.316877 | 0.322086 | 0.335760 |

Keeping the moving-corridor and per-player-energy corrections in the field chart isolates the effect of rotating the frozen role backbone. Its training used 12,544 plays from weeks 1–16, seed 0, fixed pass-120 EMA, with random rotations. The additional views did disagree: the primary mixture recovered 0.008490 yd² of coordinate MSE through averaging. Its rotated members cost 0.010563 yd² more than native before that cancellation. Thus their diversity did not compensate for their error. This does not identify whether field boundaries, orientation cues or another cause accounts for the difference. The eight backbone evaluations per play are not justified for this recipe.

[Fixed protocol](protocol.md) · [Full scores, source and forecast hashes](fixed_final/result.json) · [Game error sums](fixed_final/games.csv). The two prediction processes were restricted to observed inputs, ran in parallel on four CPU cores each, and sealed their 809 and 750 plays before opening either weekly output file. The paired intervals use 2,000 whole-game draws, seed 0. To reproduce, from the repository root:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 POLARS_MAX_THREADS=1
taskset -c 64-67 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/angular_marginal/test_geometry.py
# Run these two in parallel in a fresh directory and wait for both to finish.
taskset -c 64-67 .venv-neural/bin/python research/angular_marginal/experiment.py predict --week 17 --run runtime/angular_repro
taskset -c 68-71 .venv-neural/bin/python research/angular_marginal/experiment.py predict --week 18 --run runtime/angular_repro
taskset -c 64-65 .venv-neural/bin/python research/angular_marginal/experiment.py score --run runtime/angular_repro --output runtime/angular_repro/scored
```
