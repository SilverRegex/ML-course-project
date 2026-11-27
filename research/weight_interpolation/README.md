# Fixed 50/50 interpolation of the Huber and Gaussian champions

The single interpolated model scored **2.113861 yards** of pooled per-coordinate RMSE on the 2023 weeks 17–18 development set. Its error exceeded the native Huber champion by **1.634828 yards** (paired 95% interval **1.532282 to 1.726416**) and exceeded each of the five comparators in all 32 games. The equal average of the two native predictions scored **0.475183 yards**. Its gain over Huber was 0.003851 yards (95% interval −0.000035 to +0.007817), below the discovery screen of 0.005 yards. [Results](result.json)

Both sources trained on 12,544 plays from weeks 1–16 with seed 0, FP32 and batch size 64. We used each source’s fixed pass-120 exponential moving average (EMA). The coordinator committed the one-coefficient protocol at `700d723bb30b3cf13375835d6f8534320799508e` before scoring. The evaluation used 1,559 plays, all 62,758 requested player-frame keys, batch size 64 and two CPU math threads. Role routing used the roles in the pre-release input CSVs. The after-one-second subset starts at frame 11 and ends at the last observed development target, frame 32. [Protocol](protocol.md)

| Prediction rule | All 62,758 | Defenders 44,792 | Receivers 17,966 | After 1 s, 16,598 |
|---|---:|---:|---:|---:|
| Single 50/50 weight midpoint | 2.113861 | 2.062582 | 2.236594 | 3.720076 |
| Native Huber | 0.479033 | 0.525832 | 0.335007 | 0.893927 |
| Native Gaussian | 0.479873 | 0.528679 | 0.327960 | 0.897335 |
| Huber defenders, Gaussian receivers | 0.477635 | 0.525832 | 0.327960 | 0.891740 |
| Gaussian defenders, Huber receivers | 0.481265 | 0.528679 | 0.335007 | 0.899509 |
| Equal average of the native predictions | 0.475183 | 0.522679 | 0.328081 | 0.887756 |

All scores are RMSE in yards. The JSON records each role × horizon cell. For the single weight midpoint, defender RMSE rose from 1.012370 in the first second to 3.545035 afterward. Receiver RMSE rose from 1.127365 to 4.214082. [Role and horizon results](result.json)

| Comparator | Excess RMSE of the weight midpoint, yards | Paired 95% interval, yards |
|---|---:|---:|
| Native Huber | +1.634828 | [1.532282, 1.726416] |
| Native Gaussian | +1.633988 | [1.528926, 1.726094] |
| Huber defenders, Gaussian receivers | +1.636226 | [1.532636, 1.727441] |
| Gaussian defenders, Huber receivers | +1.632596 | [1.527868, 1.724488] |
| Equal average of the native predictions | +1.638678 | [1.534972, 1.731058] |

Each of the 2,000 bootstrap draws resampled 32 whole games with replacement, paired across models, using seed 0. Each draw recomputed pooled RMSE with the sampled player-frame counts. These intervals describe variation across this repeatedly inspected development split conditional on the two trained checkpoints. The experiment alone cannot distinguish how much of the midpoint error came from learned weights versus BatchNorm running statistics. [Game-level row counts and squared-error sums](games.csv)

## Integrity and reproduction

The two native heads reproduced every archived x/y coordinate bit for bit. Raw-CSV rescoring gave **0.47903334227097266** for Huber and **0.4798731279591866** for Gaussian. The local Gaussian RMSE differed from its independent CPU report by `5.55e-17` yard under a different floating-point reduction order. All three models had the same tensor names, dtypes and shapes, with schema SHA-256 `d39e30fb51696ce576b073e763bef8a68b31dd3b8a4283620e0fd69c0cb9ee9f`. Each forward returned a point-forecast tensor of shape `[batch, 22, 48, 2]`.

The midpoint averaged all 103 learned tensors (5,005,452 parameters) and all 34 BatchNorm running means and variances in FP64, then cast once to FP32. All 17 integer batch counters equaled 23,520 in both sources. An independent NumPy calculation matched every serialized midpoint tensor. A separate read of the saved predictions and original CSVs reproduced all 32 game totals and all five paired midpoint intervals. Evaluation loaded the saved state into a standard `ChampionModel` in evaluation mode. [Scoring script](evaluate.py)

| Artifact | SHA-256 |
|---|---|
| Serialized midpoint checkpoint | `957f38f7ecaf11bfa1a7dcfdbe11b64049f3cc9b91b3ecba9e85773849548f4a` |
| Midpoint tensor content with schema | `82e9cafde5a024380c6919a1c8e541210b51570f754342727c80537cf69a7f85` |
| Midpoint keyed predictions | `3d57248eb814964acb18c87b4ca817256bc5cf9b76d55565d0fac50c63b4533d` |
| Full result JSON | `09968000d921fc1e3408fbef3396648da7a65b86d1723b18abe5de71be94dbf1` |

From the project root, with the verified source checkpoints and evaluation receipts at the paths recorded by the script, replay into a fresh local directory. The original model and predictions are in `runtime/weight_interpolation/midpoint/`.

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -u research/weight_interpolation/evaluate.py \
  --output runtime/weight_interpolation/replay
```
