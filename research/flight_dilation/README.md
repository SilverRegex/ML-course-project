# Time dilation of real long passes

**Keep the original-tempo control for this continuation.** Uniform dilation scored 0.483737 yards against 0.477784 for the same supplemental plays at their original durations. The paired RMSE reduction was −0.005953 yards (95% interval −0.020603 to +0.011156), with 10 of 32 games improved. The point estimate worsened in both weeks and on long flights. The interval spans gains and losses. Neither the 0.450000-yard target nor the predeclared follow-up criterion was reached. [Raw scores and paired uncertainty](result.json) · [Per-game error sums](games.csv)

| Original development requests | Rows | Untouched champion | Original tempo | Dilated tempo | Dilation gain vs. original (95% interval, yards) |
|---|---:|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.477784 | 0.483737 | −0.005953 [−0.020603, +0.011156] |
| Original flights ≥1.5 s | 27,486 | 0.684988 | 0.683048 | 0.691250 | −0.008202 [−0.031675, +0.018883] |
| Defenders beyond 1 s | 12,532 | 0.957043 | 0.957157 | 0.974257 | −0.017100 [−0.049020, +0.017556] |
| Targeted receivers | 17,966 | 0.335007 | 0.328917 | 0.322257 | +0.006660 [−0.008990, +0.027064] |

These pooled coordinate RMSEs use original yards, all eligible rows from the 1,559 plays of weeks 17–18, and 2,000 paired whole-game bootstrap draws with seed 0. The original-tempo control's gain over the untouched champion was +0.001250 yards [−0.002771, +0.006155]. The dilation arm's gain over that champion was −0.004704 [−0.022003, +0.016673]. This previously inspected split and one initialization provide development evidence for the specific intervention and budget.

Both arms completed three passes of 196 updates, **588 updates per arm**. Each updated 1,460,290 of 5,005,452 parameters and used 37,632 main play exposures plus 9,408 supplemental exposures. The main streams contained the same 1,876,997 valid player-frames. Dilation expands the time grid and supplied 978,857 supplemental player-frames versus 779,444 for the control. The receipts matched on play order, supplemental draws, main geometry/origin shifts, and supplemental orientation transforms. The two concurrent CPU runs took 216–218 seconds each from optimizer setup through final checkpoint replay, excluding initialization. [Control receipt](../../runtime/flight_dilation/real/result.json) · [Dilated receipt](../../runtime/flight_dilation/dilated/result.json)

Eleven focused CPU tests passed in 1.83 seconds, covering time and angle interpolation, physical scaling, release and terminal coordinates in both field directions, forecast-mask alignment, future-target isolation, horizon capacity and deterministic draws. All 2,398 eligible real passes also passed the anchor, endpoint and identity audit. The reloaded models matched every original development key and label. An independent calculation from the 32 per-game row counts and error sums reproduced all three pooled scores and paired intervals within 1e−13 yards. The two checkpoints, forecasts, logs, scripts and receipts used about 43.5 MB of additional storage. [Focused tests](../../tests/test_flight_dilation.py) · [Test log](../../runtime/flight_dilation/tests.log)

## Training construction

The 2,398 eligible long passes came from all 240 training games in weeks 1–16. The supplemental cohort comprised real flights lasting 15–36 original frames. One further 40-frame pass would have exceeded the model's 48-frame output capacity after stretching. Each pass's new integer horizon was the nearest frame to 1.25 times its original duration, with half-frame ties rounded up. The effective ratio ranged from 1.2353 to 1.2778. For each epoch both arms used a shuffled traversal of the same cohort followed by another shuffled 738 draws, giving 3,136 supplemental examples. [Pre-fit protocol](protocol.md) · [Full pool and draw audit](audit.json)

Every source time is indexed relative to the real release. New input positions and labels are interpolated on their respective sides of that instant. The release and last tracked player positions remain exact, as do the ball landing point, passer, targeted receiver and requested players. Motion and facing directions use the shortest angular arc. Speeds are divided by the effective ratio and accelerations by its square. The football's release-to-arrival duration is a supplied condition. Player tracks alone cannot verify catch outcome or establish that players in a naturally slower throw would react like this interpolation. [Transformation](transform.py)

Both continuations start from the seed-zero fixed pass-120 physical-Huber champion. The fixed-budget continuation objective is physical-coordinate squared error. Each optimizer step weights the error over 64 ordinarily augmented plays by 0.75 and the error over 16 supplemental examples by 0.25. The matched control uses those same physical supplemental plays at their original tempo. Both arms enable the usual supplemental rotation, reflection and translation and preserve the actual release. The main stream retains the original origin-shift augmentation. The final player-attention layer and original mean decoder receive gradients. BatchNorm statistics stay fixed and dropout is disabled. Each arm runs on eight local CPU threads in FP32, with fresh AdamW at learning rate 0.0001, weight decay 0.0001, gradient norm cap 10 and an exponential moving average with decay 0.99. Checkpoints are saved at the fixed final update. [Training source](train.py)

## Reproduction

From the repository root use the existing `.venv-neural`, checksum-pinned leading-reference cache and pass-120 Huber checkpoint. The launcher expects fresh experiment output paths and starts the two CPU processes concurrently. Its command lines, PIDs, CPU affinities and log locations are in the [launch receipt](../../runtime/flight_dilation/launch.json). Run the comparison after both arm result files have been published. Each arm's checkpoint and its original-coordinate predictions are under `runtime/flight_dilation/`.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-neural/bin/python -m pytest -q -p no:cacheprovider tests/test_flight_dilation.py
.venv-neural/bin/python research/flight_dilation/audit.py
.venv-neural/bin/python research/flight_dilation/launch.py
.venv-neural/bin/python research/flight_dilation/compare.py
```
