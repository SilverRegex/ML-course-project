# A frozen generic time-series prior for NFL motion

Amazon Chronos-Bolt-Tiny ran on the local CPU and made substantially better standalone motion forecasts than the same architecture at seed-932 random initialization. Its learned features supplied very little additional signal to the frozen Huber champion. For this readout, the random initialization produced a lower pooled RMSE by 0.001206 yards [0.000333, 0.002230]. The pretrained arm missed the registered transfer and practical promotion criteria. [Protocol](protocol.md) · [Numerical results](result.json)

| Predictor | All rows | Defenders | Targeted receivers | Frames after one second |
|---|---:|---:|---:|---:|
| Unchanged champion | 0.479033 | 0.525832 | 0.335007 | 0.893927 |
| Champion and pretrained prior | 0.478980 | 0.525553 | 0.335831 | 0.893857 |
| Champion and random prior | **0.477774** | **0.524483** | **0.333995** | **0.891446** |

Values are pooled per-coordinate RMSE in original field yards. Both arms used identical nine-feature ridge regressions for each role and axis, trained on 498,849 coordinate pairs from 240 training games in weeks 1–16. The backbones used the same 8,652,672-parameter architecture. Each processed four univariate 10 Hz series per track from the last up to 32 available position and velocity observations. The two fitted arms ran concurrently with four CPU math threads each. Together, feature extraction, fitting, and scoring took 28.8 seconds on this machine, excluding setup and existing champion extraction. [Implementation](run.py)

The raw weeks 17–18 score covers all 62,758 player-frame keys across 1,559 plays and 32 games. The pretrained arm improved on the champion by 0.000053 yards [−0.000848, +0.000920] and beat the matched random arm in 12/32 games. The random arm improved on champion by 0.001259 [0.000200, 0.002477]. Intervals use 2,000 paired resamples of whole games, seed 0, and re-pool coordinate errors within each draw. The standalone integrated median-velocity forecast gave 1.511666 yards with pretraining and 3.013529 with random weights. The corresponding direct median-position forecasts gave 2.874302 and 7.419742 yards. The fixed downstream ridge can shrink or combine these priors with the champion's trajectory. A better standalone extrapolator can still provide redundant information for that correction. This single random draw does not establish a general benefit of random features. [Game sums](games.csv)

Amazon's model card and first-party registry specify Apache-2.0 for `amazon/chronos-bolt-tiny`, revision `a0e552de83495b5c28c14c71c374f3e33280b340`. Downloaded weights matched the registry's 34,622,352-byte LFS object and SHA-256 `75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32`. The installed Chronos 1.5.3 implementation matched the corresponding file in upstream commit `fcd09fe8b6bf57643bde7847bf42a6719b7ee205`. Both models used the publisher's evaluation code. The registry's tied T5 input embeddings were restored as aliases of the supplied shared weight before a strict state load. [Pinned Amazon model card](https://huggingface.co/amazon/chronos-bolt-tiny/blob/a0e552de83495b5c28c14c71c374f3e33280b340/README.md) · [First-party implementation](https://github.com/amazon-science/chronos-forecasting/blob/fcd09fe8b6bf57643bde7847bf42a6719b7ee205/src/chronos/chronos_bolt.py) · [Source and dependency receipt](source.json)

The card describes nearly 100 billion observations in pretraining. The individual upstream samples, rights governing each source dataset, and any overlap with NFL or related histories could not be verified. Apache-2.0 identifies the released model and software license. Treat this as a development feasibility result. The NFL split had already informed previous model comparisons, and the champion supplied in-sample proposals for training the correction.

The weight, config, card and seven wheel downloads total 49,580,975 bytes, plus small metadata, license and source-code requests. Task-local dependencies, weights, keyed predictions, readouts and research files occupy about 104 MB in logical file bytes. The downloaded artifacts and all package installs are under `runtime/pretrained_motion_prior`. Local verification reopened both readouts and both frozen encoders, reproduced their forecasts with zero maximum coordinate difference, aligned the raw CSV keys, and recomputed all seven full-set scores and the paired game intervals. [Verification receipt](verification.json)

Run from the project root to replay the saved models and verify the sealed outputs:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv-neural/bin/python research/pretrained_motion_prior/verify.py
```

For a fresh fit, use `research/pretrained_motion_prior/run.py` under the same environment, with the pinned `model/` and `packages/` available and fresh result/readout paths. The original command and fit log use `runtime/pretrained_motion_prior/run.log`. The source receipt includes the exact wheel versions and URLs, plus the model revision and weight download URL.
