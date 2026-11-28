# Horizon-specific reads of observed motion

Keep the untouched Gaussian member. With the seed-0 role/corridor/energy member fixed at 50%, reading six past tokens at each future frame scored **0.471963 yd**, versus **0.471755** for repeating the last token and **0.470690** without the adapter. The six-token blend won 18/32 games against the matched readout, but its pooled gain was −0.000208 yd (paired 95% interval −0.001141 to +0.000680). Against the untouched blend it won 13/32; gain −0.001273 (−0.003903 to +0.000935). Neither interval excludes zero. Week 18 favored the six-token blend (0.476300 vs 0.477382 untouched); week 17 did not (0.468036 vs 0.464603). These are repeatedly used development games, not official test scores.

| Gaussian member | Alone, yards | Fixed 50/50 blend, yards |
|---|---:|---:|
| Untouched | 0.479873 | 0.470690 |
| Repeat final token | 0.482262 | 0.471755 |
| Six ordered tokens | 0.483210 | 0.471963 |

Both adapters used the same initialization, 44,226 learned parameters and 1,288 optimizer steps on all 498,849 requested training frames over eight passes (weeks 1–16). All 62,758 development requests in 1,559 plays and 32 games (weeks 17–18) contributed to pooled coordinate RMSE. Intervals use 2,000 paired game resamples, seed 0. This fixed-backbone, individual-member squared-error fit does not test retraining the full encoder. [Protocol](protocol.md) · [Results](run/score/result.json) · [Game sums](run/score/games.csv)

The adapter has 48 distinct post-interaction queries per requested player, not one pre-interaction attention pool. The frozen stem's measured input-gradient supports were exactly `[0,14]` through `[5,19]`: changing later frames cannot alter an earlier token. Both initial corrections were exactly zero, and all three projections had nonzero gradients on the opened copy of the control. [Six-token audit and weights](run/six_tokens/fit.json) · [Repeat-final audit and weights](run/repeat_final/fit.json). The [independent CPU replay](run/verification.json) rebuilt the three source role components and Gaussian, reconstructed both adapters without calling their forward methods, and predicted every raw request in reversed per-play order. All seven forecasts matched within 0.000010 yd per coordinate; maximum game-level RMSE difference was 0.000000174 yd. It also reproduced both primary intervals and win counts.

Run from the repository root with the pinned weights listed in [the ensemble seal](run/seal.json); use a fresh output directory. The launcher uses CPU cores 32–43 for original-weekly packing and GPUs 2/3 for the paired fit. [Original logs](run/logs/) and adapter checkpoints `run/{six_tokens,repeat_final}/adapter.pt` are retained.

```bash
study=research/horizon_history; out=$study/repeat
bash "$study/launch.sh" "$out"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
.venv-neural/bin/python -Bu "$study/score.py" seal "$out"
.venv-neural/bin/python -Bu "$study/score.py" score "$out"
taskset -c 32-43 .venv-neural/bin/python -Bu "$study/verify.py" "$out"
```
