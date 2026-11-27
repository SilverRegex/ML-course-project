# Augmented-training BatchNorm recalibration of the champion midpoint

Recalibration removed 36.5% of the original midpoint's RMSE gap to the Huber champion. The recalibrated midpoint still trailed the original Huber champion by 1.038630 yards and lost on every development game. This arm falls short of the prespecified 0.005-yard improvement criterion.

| Frozen checkpoint | Original RMSE (yards) | Recalibrated RMSE (yards) | Improvement from calibration (yards, paired 95% interval) | Games improved |
|---|---:|---:|---:|---:|
| 50/50 Huber/Gaussian midpoint | 2.113861 | 1.517664 | +0.596197 [0.560895, 0.627410] | 32/32 |
| Original Huber champion | 0.479033 | 0.480741 | −0.001707 [−0.002778, −0.000696] | 8/32 |

Changing only the running means and variances across 17 BatchNorm layers improved the midpoint on all games. Its calibration gain exceeded the Huber control's by 0.597905 yards [0.562221, 0.628698]. This supports a mismatch between the midpoint's inherited running moments and the activations its interpolated weights produce. Other causes of its remaining error were outside the experiment. Relative to the original Huber champion, the calibrated midpoint had **1.038630 yards higher RMSE** [0.969600, 1.102647]. All intervals use the same 2,000 paired resamples of 32 whole games, bootstrap seed 0. They describe variation across these development games for these checkpoints. Training-seed variation and fresh held-out games were not evaluated.

Both arms saw the same 12,544 weeks 1–16 plays at seed 0, pass 120, in 196 batches of 64. Of these, 7,827 had a positive forecast shift and 4,717 retained the true origin. Calibration used only observed model inputs, disabled dropout and preserved all parameters and batch counters. Both sets of 34 running buffers changed. Each model required one extra forward pass through the training set, zero optimizer steps, and the ordinary champion evaluation graph at inference. The paired calibration took 117.2 seconds wall time with both CPU models running concurrently, six PyTorch threads per model and two shared loader workers. The four raw weeks 17–18 evaluation passes and setup brought the total to 166.0 seconds. Independent rescoring of the saved predictions matched every reported RMSE within 4.5e-16 yard over 62,758 player-frames, 1,559 plays, and 125,516 coordinates.

From the repository root, reproduce into a fresh directory with the following command (the recorded run used the default `artifacts` directory).

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  .venv-neural/bin/python -u research/midpoint_aug_bn/run.py \
  --output research/midpoint_aug_bn/reproduction
```

The [frozen protocol](protocol.md) and [script](run.py) specify moment pooling and loader order. The [result record](artifacts/result.json) pins checkpoints, inputs, split, script, protocol, outputs and replay conditions. [Game sums](artifacts/games.csv) and [keyed predictions](artifacts/predictions.parquet) support independent paired comparisons. Load the corresponding [midpoint buffers](artifacts/midpoint_bn.pt) or [Huber buffers](artifacts/huber_bn.pt) over the exact source state identified in the record. The original checkpoints and midpoint study artifacts are separate inputs.
