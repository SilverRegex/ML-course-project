# Older pre-pass tracking and late defender displacement

Adding summaries from before the last 20 observed frames increased held-out defender endpoint RMSE from **1.6911 to 1.6995 yards**. The gain, defined as recent-history RMSE minus enriched RMSE, was **−0.0084 yards** (paired whole-game 95% interval **−0.0172 to +0.0007**). All five pooled fold gains were negative. This feature set did not pass the predeclared criterion for pursuing older history. The comparison estimates the predictive value captured by these summaries and this regressor. The information lost by truncation in a champion-scale sequence model remains unmeasured. [Frozen protocol](protocol.md) · [Results](result.json)

| Defender endpoint, tracks with older history | Endpoint rows | Constant velocity RMSE | Last-20 control RMSE | With older summaries RMSE | Gain and 95% interval, yards | Games won |
|---|---:|---:|---:|---:|---:|---:|
| 1.5 seconds | 7,244 | 3.1175 | 1.4157 | 1.4220 | −0.0063 [−0.0128, +0.0005] | 106 / 240 |
| 2.0 seconds | 3,361 | 4.3928 | 2.1690 | 2.1808 | −0.0118 [−0.0301, +0.0064] | 109 / 236 |
| Pooled | 10,605 | 3.5713 | 1.6911 | 1.6995 | −0.0084 [−0.0172, +0.0007] | 107 / 240 |

Each entry measures pooled x/y coordinate RMSE in yards, on original field coordinates. The 1.5-second and 2-second endpoints each contribute once when a defender is requested for both. The five pooled fold gains were −0.01548, −0.00122, −0.00620, −0.00658 and −0.01337 yards. The intervals use 3,000 paired whole-game bootstrap draws, seed 427. On all 10,947 eligible endpoints, including shorter histories using the common recent-history forecast, RMSE went from 1.6925 to 1.7006 yards, a gain of −0.0081 [−0.0167, +0.0007]. [Out-of-fold coordinates](oof_predictions.parquet)

**Coverage.** The training roster contains 12,544 retained plays and 28,437 requested defender trajectories across 240 games in 2023 weeks 1–16. Of 7,485 tracks reaching 1.5 seconds, 7,244 (96.8%) had observations before the last 20 frames. At 2 seconds, 3,361 of 3,462 (97.1%) had older history. The covered sample spans 2,301 plays. Results describe long requested defender trajectories at the actual release. Weeks 17–18 were excluded from features, labels, fitting and evaluation. [Weekly counts and raw file hashes](table_receipt.json)

**What the comparison isolates.** Both arms trained on the same four training-game folds and predicted the same fifth fold, using all five assignments from the earlier training-game screen. The physical target was the x/y error of extrapolating the defender's last 0.3-second velocity chord. Each arm used the same histogram gradient booster settings for separate axes and endpoints. The strong control used 195 inputs, including defender and receiver motion over the last 20 frames, field and ball geometry, known requested horizon and observed history length. The treatment added 78 summaries of the strictly older positions, such as early defender–receiver alignment, displacement, speed, path length and turn excess. A test perturbed only old frames and verified that every recent input and the constant-velocity anchor stayed identical. Holding history length common prevents elapsed time alone from explaining the effect. These training-game endpoint scores answer a different question from the full-trajectory development RMSE screen. [Features and labels](build_table.py) · [Fit and paired scoring](screen.py)

**Cost and verification.** Reading and preparing the 16 raw weeks took 35.64 seconds. The 40 fits and scoring took 9.28 seconds of wall time with 12 CPU workers and one numerical thread per worker, using 94.80 summed fit CPU seconds. Maximum individual worker resident memory was 218 MiB. The raw replay used an independent join to check every endpoint key and label, the velocity anchor, the game assignments, game wins and fold gains. The largest difference in recomputed RMSE or fold gain was 4.45 × 10⁻¹⁶ yards. No GPU jobs were queued. [Fit log](fit.log) · [Replay verification](verification.json)

From the repository root, reproduce the frozen screen and verification with the existing Python environment and pinned training CSVs. The first command rebuilds the local feature tables. Omitting `--rebuild` uses the saved tables.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python -u research/older_history/screen.py --rebuild
.venv-neural/bin/python research/older_history/verify.py
```

The three derived feature/input parquets are intentionally not versioned; use `--rebuild` on a fresh checkout. The much smaller keyed out-of-fold prediction artifact and the raw-file, table and scoring hashes are retained for review.
