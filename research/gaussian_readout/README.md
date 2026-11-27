# Shared true-release readout on the Gaussian champion

The reloaded Gaussian champion with its calibrated point projection scored **0.480448168 yards RMSE**. The frozen correction worsened its native score by **0.000575040 yards** on the 2023 weeks 17–18 development set, winning 15 of 32 games. The same correction recipe improved the Huber champion by 0.000572010 yards. Gaussian gain minus Huber gain was **−0.001147050 yards**, with a paired 95% whole-game interval of **[−0.002506362, +0.000151373]**. This seed and split give no evidence that the variance-trained point mean benefits more from this particular readout. [Exact results](result.json)

| Reference | Reference pooled coordinate RMSE (yards) | Folded Gaussian gain (yards) | Paired 95% interval (yards) | Games won by folded Gaussian |
|---|---:|---:|---:|---:|
| Native Gaussian | 0.479873128 | −0.000575040 | [−0.001673694, +0.000571814] | 15/32 |
| Native temporal Huber | 0.479033342 | −0.001414825 | [−0.009344563, +0.006432410] | 16/32 |
| Huber with folded shared readout | 0.478461332 | −0.001986835 | [−0.009744804, +0.005676429] | 16/32 |

All models used the same pass-120 EMA and seed-0 recipe for their respective backbones. The two readout fits each used the 12,544 retained weeks 1–16 plays at actual release, in evaluation mode, totaling 498,849 requested player-frames. Both use the original Huber fitting function to solve for one physical x/y correction on 32 decoder channels plus a free intercept. The ridge coefficient is 0.01 times the mean diagonal of the centered training feature covariance. The Gaussian transfer used one fixed fit, batch 64, CPU float32 inference and float64 statistics. Its fit and evaluation took 94.35 seconds with eight PyTorch threads and two loader workers. The experiment reuses the same training seed and a repeatedly inspected development split. [Predeclared protocol](protocol.md) · [Fit and replay](transfer.py)

For the materialized Gaussian checkpoint, only `head.head_mu.0.weight` and `head.head_mu.0.bias` changed. The single-backbone model has 5,005,452 parameters. Loading the saved weights and scoring all 62,758 raw player-frame rows (1,559 plays, 32 games) gave a score within 0.0000000021 yards of applying the correction explicitly. The largest coordinate difference was 0.00000976 yards. Whole-game intervals used 2,000 paired bootstrap draws, seed 0, repooling coordinates within each draw. The 0.005-yard screen against native Huber requires 0.474033342 yards, 0.006414825 below this candidate. The independent verifier matched every folded tensor, raw label, key, pooled score, interval and game win count. [Verification](verification.json) · [Per-game sums](games.csv)

The coefficients are in [coefficients.json](coefficients.json). The materialized [model](../../runtime/gaussian_readout/fit/model.pt) and [keyed physical predictions](../../runtime/gaussian_readout/fit/predictions.parquet) are local runtime artifacts. Reproduce from the repository root with the pinned source checkpoints and native prediction files. Use a fresh output directory for each fit.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/runtime/gaussian_readout/tmp"
mkdir -p "$TMPDIR"
.venv-neural/bin/python -u research/gaussian_readout/transfer.py --output runtime/gaussian_readout/replay
.venv-neural/bin/python research/gaussian_readout/verify.py runtime/gaussian_readout/replay
```
