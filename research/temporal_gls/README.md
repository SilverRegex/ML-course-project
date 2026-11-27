# Conditional temporal GLS in champion point training

The final temporal generalized least squares (GLS) decoder scored **0.477497973 yards** on all 62,758 raw week 17–18 player-frames from 1,559 plays and 32 games. The matched physical MSE decoder scored **0.477657283 yards**. The predeclared loss change gained **0.000159310 yards** and won 23 of 32 games. The descriptive paired 95% interval was **[+0.000074197, +0.000256223] yards**. The GLS forecast remains **0.027497973 yards above the 0.450000 goal**. This is a small single-seed effect on the repeatedly inspected development games. [Result and hashes](result.json) · [Per-game error sums](games.csv)

| Comparison | Reference RMSE (yards) | Candidate gain (yards) | 95% whole-game interval (yards) | Wins / games |
|---|---:|---:|---:|---:|
| GLS versus matched MSE | 0.477657283 | +0.000159310 | [+0.000074197, +0.000256223] | 23 / 32 |
| GLS versus native pass-120 Huber | 0.479033342 | +0.001535369 | [−0.000001179, +0.003043936] | 21 / 32 |
| Matched MSE versus native pass-120 Huber | 0.479033342 | +0.001376059 | [−0.000143625, +0.002852087] | 21 / 32 |

The GLS gain over MSE was 0.000066 yards in frames 1–10 and 0.000291 after frame 10. After one second, the gain was 0.000272 for defenders (12,532 rows) and 0.000388 for receivers (4,066 rows). All intervals above use 2,000 paired resamples of 32 games with replacement, seed 0, repooling all sampled coordinates. The independent verifier reproduced the scores and intervals to 1e-14 yards. [Verification](verification.json)

**What changed.** The weighting used only the original champion's true-release errors on 498,849 weeks 1–16 player-frames. The empirical correlation of residuals at frames 10 and 20 was 0.823760 across 3,462 defender trajectories and 0.793682 across 1,078 receiver trajectories. Shrinkage reduced those correlations to 0.595792 and 0.532083. For each player's valid frames the loss inverted the selected marginal matrix, normalized the precision to unit average eigenvalue, and mixed it equally with physical MSE. For a 20-frame request, a constant error through time received 0.516 of its MSE weight for defenders and 0.518 for receivers. An alternating error received 1.082 and 1.092 respectively. Inference uses the original 5,005,452-parameter point model. [Frozen protocol](protocol.md) · [Conditional-mean assumptions and comparison with a low-rank Gaussian](method.md)

**Paired training.** Both arms started from the seed-0 pass-120 Huber EMA, updated the same 407,362 decoder parameters on the same 588 true-release batches of 64, and used identical AdamW settings, field transforms and EMA decay of 0.99. Each of three passes covered all 12,544 training plays. Every final MSE tensor and all its reloaded development coordinates matched the archived control exactly. Paired CPU fitting took 199.8 seconds with eight PyTorch threads, and scoring took 24.8 seconds. The correlation arrays, final weights, keyed forecasts and progress logs reside in `runtime/temporal_gls/`. [GLS weights](../../runtime/temporal_gls/fit/gls.pt) · [Keyed predictions](../../runtime/temporal_gls/predictions.parquet)

**Reproduction.** Run from the project root in a clean checkout with the pinned origin-innovation train parquets, common cache, raw weekly CSVs, native Huber and archived MSE artifacts present. The fit and scorer use fresh output paths to preserve run evidence. The last command alone rechecks the completed run. The two focused CPU tests passed, including comparison with a dense marginal solve, finite gradients with poisoned padding, and a counterexample to slicing a full inverse.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TMPDIR="$PWD/runtime/temporal_gls/tmp"
mkdir -p "$TMPDIR"
.venv-neural/bin/python -m pytest -q -o addopts= -p no:cacheprovider research/temporal_gls/test_temporal.py
.venv-neural/bin/python -u research/temporal_gls/fit.py > runtime/temporal_gls/fit.log 2>&1
.venv-neural/bin/python -u research/temporal_gls/score.py > runtime/temporal_gls/score.log 2>&1
.venv-neural/bin/python research/temporal_gls/verify.py
```
