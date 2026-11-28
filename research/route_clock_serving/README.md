# The synchronized-time ensemble reproduces its 0.468095-yard export

**Accepted for development serving.** A single-play callback reproduced the campaign's `time_with_integrated` coordinate RMSE: **0.468094576212 yd** from raw releases versus **0.468094576488 yd** from the export. This covers all 62,758 original player-frames in 1,559 plays and 32 games from weeks 17–18. The candidate has the lowest pooled point estimate of the three compared here, but neither paired interval excludes zero. It did not reach 0.45 yd. These reused development weeks do not establish a private leaderboard gain.

## Performance against raw-serving baselines

The candidate weights are 25% for each synchronized-time Gaussian seed and 50% for the fixed role/corridor/energy member. The equally costly previous ensemble uses two ordinary continuous-landmark Gaussian seeds in those same proportions. The previous two-member ensemble uses the original Gaussian and the same role model in equal proportions. Both baselines were rebuilt from constituent physical coordinates in the [previous sealed single-play replay](../landmark_control_replay/raw/seal.json), not inferred from campaign scores. The common role predictions were byte-identical between the two native replays.

| Scope (player-frames; games) | Candidate RMSE | Previous three | Previous two | Gain vs previous three [95% interval] | Gain vs previous two [95% interval] |
|---|---:|---:|---:|---:|---:|
| Both weeks (62,758; 32) | 0.468095 | 0.469353 | 0.470690 | +0.001259 [−0.001408, +0.005284] | +0.002596 [−0.001304, +0.007431] |
| Week 17 (33,076; 16) | 0.460860 | 0.463730 | 0.464603 | +0.002870 [−0.001832, +0.009953] | +0.003743 [−0.001449, +0.011605] |
| Week 18 (29,682; 16) | 0.476027 | 0.475541 | 0.477382 | −0.000486 [−0.002000, +0.001161] | +0.001355 [−0.003373, +0.006240] |
| Defensive coverage after frame 10 (12,532; 32) | 0.941161 | 0.943249 | 0.947056 | +0.002088 [−0.003121, +0.009565] | +0.005895 [−0.003456, +0.017042] |

All numbers are yards. Gain is baseline minus candidate; positive favors the candidate. The two-seed candidate won 17/32 games against each baseline and was worse than the equally costly ensemble in week 18. Intervals resample whole games 2,000 times with seed 0, re-pooling squared errors and coordinate counts in each draw. An independent implementation rebuilt all **28 point scores and eight intervals** from original label CSVs; the largest score or interval discrepancy was 4.45×10⁻¹⁶ yd. [Scores and coordinate checks](scored/result.json) · [Game totals](scored/games.csv) · [Independent acceptance](scored/acceptance.json).

## What was verified

- **Weights and source.** Only the two fixed pass-120 exponential-moving-average checkpoints were read from `t_a800`, 20,142,398 bytes each. Remote and local SHA-256 identities match the accepted seed-0/1 full runs at commit `c013e54edaeb6a099611e514f3c8ba7dfc8b9251`. Training source hashes match the Git blobs, and each checkpoint's training state, model, loss-model identity, time-clock control, seed, normalization and source were checked against the accepted run or pinned serving code. The fixed role, corridor, and energy files were loaded locally with their own checksums. [Read-only fetch receipt](fetch.json) · [Campaign acceptance](../../runtime/route_progress_clock/monitor/final/full_acceptance.json).
- **The original clock.** Only four landmark channels are resampled: player offsets to the ball destination and to the designated receiver. Both players' positions use the same evenly spaced timestamps spanning the latest at most 39 observations, ending at release. Up to 20 samples are retained, left-padded with normalized zero. Position, orientation and velocity retain their native last-20-frame clock. The serving implementation interpolates positions first, independently of the [training implementation](../../src/nfl_route_history.py), which interpolates offsets. The normalized landmark tensors matched **exactly on all 1,559 plays**: 213 had fewer than 20 observed frames, 1,219 had 20–39, and 127 had more than 39. This is the campaign's synchronized **control**, not the adaptive route-progress treatment.
- **Inputs and cost.** Each [callback](predictor.py) took one shuffled raw observation table and one independently shuffled request table. Requests came only from observed request flags and supplied horizon; the callback returned coordinates in incoming order. Eight single-threaded workers alternated pandas and Polars. Forward hooks counted exactly 1,559 calls to each of the two Gaussian encoders and the role encoder: three backbone evaluations per play, not two. Linux Landlock denied both label CSVs, training caches, archived forecasts and prior raw points while each worker generated its forecasts. Only after the [all-key seal](raw/seal.json) were labels and comparator tables opened for scoring.
- **Coordinate parity.** Seed 0 scored 0.473799519 yd, seed 1 scored 0.477129242 yd, and their mean scored 0.472919387 yd. For all three, the maximum per-coordinate discrepancy from the export was 1.43×10⁻¹⁴ yd. The role member scored 0.472960202 yd (maximum discrepancy 1.01×10⁻⁶ yd). The final blend differed by at most 5.04×10⁻⁷ yd per coordinate and 2.77×10⁻¹⁰ yd in pooled RMSE, within the [frozen tolerances](protocol.md). No fitting, shipping, or Kaggle submission took place.

## Reproduce

From the repository root, keep the original observation/output CSVs, prior raw point table, accepted campaign mirror, pinned role/corridor/energy files, and the two acquired weights. Verification of existing results needs neither an SSH connection nor another inference run:

```bash
study=research/route_clock_serving
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
PYTHONPATH=.:src:scripts taskset -c 68-71 .venv-neural/bin/python -m pytest -p no:cacheprovider -q "$study/test_history.py"
taskset -c 68-71 .venv-neural/bin/python -Bu "$study/score.py" verify "$study/raw" "$study/scored"
```

For a new replay, run the following **only in fresh output directories**. Initial acquisition, if both weights and their receipt are absent, is `taskset -c 68-69 .venv-neural/bin/python -Bu "$study/fetch.py"`. It reads just those two files from the remote release. All compute is local after acquisition.

```bash
taskset -c 68-79 bash "$study/launch.sh" "$study/raw_reproduction"
taskset -c 68-71 .venv-neural/bin/python -Bu "$study/score.py" score "$study/raw_reproduction" "$study/scored_reproduction"
taskset -c 68-71 .venv-neural/bin/python -Bu "$study/score.py" verify "$study/raw_reproduction" "$study/scored_reproduction"
```

The study occupies about 53 MB including both weights and all sealed coordinates. [Worker and disk-monitor logs](raw/logs) · [Scoring log](score.log) · [Verification log](verify.log). The recorded launcher printed harmless notices while waiting again on already-reaped workers; all eight shards sealed and the collector succeeded. The current launcher waits once per process; the numerical and data-access code is unchanged.
