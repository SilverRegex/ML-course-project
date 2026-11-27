# Using receiver forecast error to adjust defender training targets

The fixed 0.35 adjustment scored **0.477898 yards** of pooled per-coordinate RMSE, compared with **0.477657** for the matched unadjusted true-release decoder. The adjustment increased RMSE by **0.000241 yards** (paired 95% interval **−0.000168 to +0.000644**) and improved 13 of 32 games. The frozen starting champion scored **0.479033**. The adjusted model finished **0.027898 yards above the 0.450000 target**. [Frozen protocol](protocol.md) · [Full results](result.json)

Both decoders started from the seed-0 pass-120 Huber EMA. Development covered all 62,758 original player-frame keys in 1,559 plays from weeks 17–18. Errors are in original field yards. The interval uses 2,000 paired whole-game bootstrap draws, seed 0, with pooled RMSE recalculated using each draw’s row counts.

| Development slice | Rows | Original champion | Unadjusted decoder | Adjusted decoder |
|---|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.477657 | 0.477898 |
| Defenders | 44,792 | 0.525832 | 0.524490 | 0.524855 |
| Receivers | 17,966 | 0.335007 | 0.333385 | 0.333156 |
| Frames 1–10 | 46,160 | 0.156993 | 0.156272 | 0.156409 |
| Frames 11–32 | 16,598 | 0.893927 | 0.891491 | 0.891912 |
| Defenders, frames 11–32 | 12,532 | 0.957043 | 0.954794 | 0.955422 |
| Receivers, frames 11–32 | 4,066 | 0.662596 | 0.659191 | 0.658709 |

The adjusted model lost 0.000366 yards to the matched control on defenders and gained 0.000230 yards on receivers. Although receiver labels stayed identical, both roles share decoder parameters, so their fitted predictions could change. The experiment covers one seed on a repeatedly inspected development split. [Per-game errors and counts](games.csv)

| Candidate | Comparator | Comparator minus candidate RMSE, yards | Paired 95% interval, yards | Games won / 32 |
|---|---|---:|---:|---:|
| Adjusted | Unadjusted | −0.000241 | [−0.000644, +0.000168] | 13 |
| Adjusted | Original champion | +0.001135 | [−0.000536, +0.002722] | 18 |
| Unadjusted | Original champion | +0.001376 | [−0.000144, +0.002852] | 21 |

## What the comparison identifies

For each requested defender at a given play and frame, subtract 0.35 times the receiver’s observed-minus-frozen forecast error from the defender’s training target in yards. The frozen receiver prediction and the fitted decoder see the same rotation, reflection and translation, at the real release. Within-play receiver release position and target mean cancel when forming the difference. The implementation applies the two physical displacement scales and broadcasts the resulting two-coordinate error only to defenders at that play and frame. It uses the original receiver target in every loss. [Training implementation](train.py)

Under squared loss, conditional on release observations `X`, the adjustment shifts the expected defender target by `−0.35 × (E[receiver position | X] − frozen receiver forecast(X))`. A systematic receiver forecast error therefore biases the defender target in the opposite direction. The frozen champion also trained on these weeks, so the training residuals can differ from residuals on new games.

Both arms exposed all 12,544 retained weeks 1–16 training plays at each of passes 121–123. Each pass used 356,646 defender rows and 142,203 receiver rows. Both arms shared the frozen encoder output and used batch size 64, fresh AdamW at 0.0001, weight decay 0.0001, gradient norm cap 10 and EMA decay 0.99. Each updated 407,362 of the 5,005,452 champion parameters. All 588 updates used true release. Dropout and BatchNorm stayed in evaluation mode. Order, sampled and applied shifts, rounded field axes, and unadjusted per-pass MSE matched the archived control. **Every tensor** in the independently replayed final unadjusted EMA matched the archived checkpoint exactly. This permitted reuse of the pinned control forecasts. [Earlier control](../decoder_adaptation/receipts/true.json)

## Leakage checks, costs and reproduction

The packed frozen receiver prediction matched the full frozen champion exactly on the first transformed batch of each pass. Six focused CPU tests covered the physical sign and scales, multiple plays and receiver slots, frame alignment, receiver invariance, padded labels, wrong origins, target masks and leakage. Independent development inference used the existing observation-only encoder with dummy futures. Forecasts were written before loading raw scoring labels. An independent raw-CSV reread reproduced all three scores and paired intervals. The largest difference between the independent unadjusted replay and the archived control forecast was 0.000000713 yard. [Tests](test_adjustment.py) · [Scorer](score.py) · [Verification receipt](verification.json)

Training both decoders and checking the frozen receiver took **191.61 seconds** on eight local PyTorch CPU threads, with two loader workers. The independent release-only replay of both final states, including data loading, took **24.86 seconds**. The saved candidate uses one standard champion forward per prediction and has 5,005,452 parameters. The two assigned directories contain about **22.8 MB** of new artifacts. Checkpoint SHA-256 is `0714c5477c526659f875d2828dc8adc8e9088feb203b352de0af5e2e70c55ff5`. Forecast parquet SHA-256 is `446b92d95bdc251017a72c4faf14261fa5ceadf41d78ebaa41e4f52035f31ef2`. [Runtime checkpoint](../../runtime/defender_control_variate/fit/adjusted.pt)

From the repository root, use the project Python environment, existing pinned source/control checkpoints, retained cache and weekly raw CSVs. The two output directories must be fresh.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python research/defender_control_variate/train.py --output runtime/defender_control_variate/replay_fit
.venv-neural/bin/python research/defender_control_variate/score.py --fit runtime/defender_control_variate/replay_fit --output runtime/defender_control_variate/replay_scores
.venv-neural/bin/python research/defender_control_variate/verify.py --evaluation runtime/defender_control_variate/replay_scores
.venv-neural/bin/python -m pytest -p no:cacheprovider -q --basetemp=runtime/defender_control_variate/test_tmp research/defender_control_variate/test_adjustment.py
```
