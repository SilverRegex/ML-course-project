# Release formation on the frozen Huber champion

**Retain the ordinary geometry correction for this comparison. The 22 release-formation features increased full-trajectory development RMSE by 0.003311 yards against the matched ordinary head.** The paired whole-game 95% interval for the increase is +0.000017 to +0.007184 yards. The formation head improved nine games and worsened 23. It missed the prespecified practical screen of a 0.005-yard gain over the untouched champion and a positive gain over the ordinary head. [Frozen protocol](protocol.md) · [All scores and intervals](result.json)

| Full-trajectory forecast | Pooled coordinate RMSE (yards) | Gain vs. untouched champion (yards, 95% interval) |
|---|---:|---:|
| Frozen seed-0 physical-Huber champion, pass 120 EMA | 0.479033 | Reference |
| Champion with ordinary geometry residual head | 0.477629 | +0.001405 [−0.001548, +0.004233] |
| Champion with geometry and 22 formation features | 0.480940 | −0.001907 [−0.004786, +0.001006] |

Every original requested row in weeks 17–18 was scored in field yards. The 62,758 rows span 1,559 plays and 32 games. The 2,000 paired bootstrap draws resampled whole games with replacement, seed 0. A positive gain is a reduction in pooled coordinate RMSE. This is a previously used development split.

| Predeclared slice | Rows | Ordinary RMSE | Formation RMSE | Gain from formation (yards) |
|---|---:|---:|---:|---:|
| All defenders | 44,792 | 0.524038 | 0.528264 | −0.004226 |
| All targeted receivers | 17,966 | 0.335007 | 0.335007 | 0 |
| Defenders, frames 1–5 | 17,395 | 0.053379 | 0.053571 | −0.000192 |
| Defenders, frames 6–10 | 14,865 | 0.239720 | 0.240630 | −0.000911 |
| Defenders, frames 11 onward | 12,532 | 0.953634 | 0.961647 | −0.008013 |
| Week 17 | 33,076 | 0.476074 | 0.479272 | −0.003198 |
| Week 18 | 29,682 | 0.479356 | 0.482792 | −0.003436 |

Late defenders had the largest point increase in error. The 95% interval for their formation gain spans −0.017513 to +0.000145 yards. The raw forecasts, scores for all-player horizon buckets, per-slice intervals and game-level squared-error sums are available for replay. [Forecasts](../../runtime/champion_formation/forecasts.parquet) · [Scores](result.json) · [Game sums](games.csv)

## Pairing and replay

The frozen pass-120 EMA champion used train-only normalization. Both residual heads fitted 356,646 requested defender-frame rows from the same 12,544 retained training plays in weeks 1–16. The split spans 240 training games. The ordinary input has 31 columns describing the clock, proposed displacement and velocity, and geometry of the defender, targeted receiver, landing point and other observed defenders. The candidate appends the original 22 release-formation variables in their frozen order. They reproduced the earlier pilot's 7,485 overlapping defender tracks exactly. A pre-fit membership check caught 21 defender tracks from excluded plays in the initial table build. Restricting the builder to the two retained rosters corrected the population before fitting. [Formation receipt](formation_inputs.json) · [Training and development replay](extraction.json)

Both arms fitted one histogram gradient booster per field axis on the same in-sample champion training forecasts. The objective predicts direction-unified residual yards per second, weighted by squared elapsed time. The inference correction multiplies by elapsed seconds and restores the field direction. Both arms use 80 iterations, learning rate 0.05, 15 leaves, at least 80 samples per leaf, L2 penalty 5, 127 bins, seed 0 and disabled early stopping. Receiver rows use the untouched champion. [Fit receipt](fit_receipt.json)

Every original-yard coordinate of both the untouched champion and the refitted ordinary head matched its corresponding forecast in the request-context archive exactly. The separate published final-pass champion archive differs from the request-context CPU replay by at most 0.000000883 yards per coordinate. That difference is shared by both paired arms. Independent scoring from the two original target CSVs reproduced all three pooled RMSEs and all three game intervals. The saved candidate head reproduced every batch forecast exactly from the play's observed release tracking and keyed champion predictions. The Python single-play verification took 16.86 seconds for 1,559 plays, about 10.8 ms per play, excluding champion inference. [Verification](verification.json) · [Earlier ordinary control](../request_context/protocol.md)

## Completed shell experiment

The earlier training-only shell experiment scored 10,947 late defender endpoints in five held-out game folds. Static release formation improved the 195-feature defender–receiver endpoint regressor by 0.033390 yards [0.020830, 0.046017]. Adding assignment evolution to that formation model worsened the endpoint score by 0.011585 yards. The present comparison directly measures incremental value on full champion paths with an ordinary head that already observes other-defender geometry. [Shell experiment](../coverage_shell/README.md)

## Reproduction and inference

Run from the project root using the existing local cache and CPU environment. All generated artifacts are under the two champion-formation directories. The extract and preparation steps are independent. Per-phase logs from this run are under `runtime/champion_formation/`.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python -u research/champion_formation/extract.py
.venv-neural/bin/python -u research/champion_formation/prepare.py
.venv-neural/bin/python -u research/champion_formation/fit.py
.venv-neural/bin/python -u research/champion_formation/score.py
.venv-neural/bin/python -u research/champion_formation/verify.py
```

For serving, pass one play's raw tracking DataFrame, that play's keyed champion `pred_x` and `pred_y` in original yards, and `joblib.load('runtime/champion_formation/formation_head.joblib')['models']` to `predict_play` in `serving.py`. It accepts full observed tracking or just the complete release roster and emits corrected coordinates in input forecast order. The two fitted estimators occupy 163,961 bytes compressed in scikit-learn 1.7.2. [Inference function](serving.py) · [Saved candidate head](../../runtime/champion_formation/formation_head.joblib)
