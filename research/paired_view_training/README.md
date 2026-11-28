# Training-view agreement improved; native development accuracy did not

**Keep the unchanged Gaussian + role/corridor/energy pair.** Explicitly penalizing disagreement between matched release views reduced their mean squared difference on training data by 5.41%, but improved the two-model development forecast by only **0.000010 yards** versus matched two-view supervision (paired 95% interval **−0.000095 to +0.000117**; 15/32 games). Both continuations lost to the untouched pair in both weeks. The consistency pair's gain versus that pair was **−0.000741 yards** (−0.001525 to +0.000046; 13/32 games). Neither the predeclared promotion criterion nor the 0.450000-yard target was met.

Pooled coordinate RMSE in yards, from original observations with **one native forward per member per play**. The integrated role/corridor/energy forecast is unchanged and always receives half the weight. Rows count requested player-frames; the late-defender subset starts at frame 11.

| Development set | Rows | Untouched pair | Two supervised views | Same supervision + consistency |
|---|---:|---:|---:|---:|
| Weeks 17–18 | 62,758 | **0.470690** | 0.471441 | 0.471431 |
| Week 17 | 33,076 | **0.464603** | 0.465427 | 0.465352 |
| Week 18 | 29,682 | **0.477382** | 0.478053 | 0.478115 |
| Late defenders, both weeks | 12,532 | **0.947056** | 0.948364 | 0.948379 |

Without averaging with the role member, the Gaussian RMSEs on the same 62,758 rows were 0.479873 untouched, 0.480648 with two supervised views, and 0.480537 with consistency. The incremental standalone gain of 0.000111 yards (−0.000099 to +0.000322) largely disappeared in the pair. Intervals resample whole games 2,000 times at seed 0 and repool coordinate counts; they do not measure training-seed variation or private leaderboard performance.

## What changed

Both arms warm-started from the seed-0, pass-120 Gaussian checkpoint. Each of 392 AdamW updates supervised the native and physically mirrored release of the **same** 64 plays, using both labels in yards. Every pass covered the same 498,849 requested player-frames per view (12,544 weeks 1–16 plays, 240 games); both arms made two passes, changed the same 1,460,290 parameters and retained the fixed ending exponential moving average. Training disagreement at those final weights was 0.014301 yd² for supervision alone versus 0.013527 yd² with consistency. The comparison isolates the added penalty, not the effect of introducing mirror augmentation in the first place.

Where the conditional motion law reflects with the observations, the optimal squared-error forecast (its conditional mean) must reflect too. That need not hold on native plays, and assuming symmetry of the *mean* does not require the two paths to be individually deterministic or the full distributions to match. Separately scoring both views already penalizes disagreement. The explicit term doubles that component without reducing either supervised term. See the [frozen protocol and loss identity](protocol.md). Unlike [test-time view averaging](../sideline_symmetry/README.md), [augmented midpoint calibration](../midpoint_aug_bn/results.md) or [random augmentation controls](../../docs/champion_boundary_controls.md), this test couples forecasts during gradient updates only; it does not change data exposure, BatchNorm statistics, or serving cost.

## Evidence and reproduction

The CPU replay reconstructed all 1,559 plays directly from the two weekly input CSVs with shuffled request and observation order. Inference workers were denied filesystem access to future coordinates and prior forecast tables. The original Gaussian and integrated coordinates reproduced their archives within 1.5×10⁻¹⁴ and 1.1×10⁻⁶ yards respectively. Separate scoring and [independent verification](run/scored/verification.json) reproduced all 24 paired intervals and every point score within 3.3×10⁻¹⁶ yards. See the [scored results and training receipts](run/scored/result.json), [per-game sums](run/scored/games.csv), [raw replay seal](run/replay/seal.json), [dispatch log](dispatch.log) and [training/replay logs](run/logs/). Final trained tensors, forecast coordinates and all logs fit in 22 MB; no shared files were changed.

From the repository root with the pinned parent checkpoints, original weekly CSVs and project Python environment present, choose a fresh directory **under this study**. The launcher runs both fits concurrently on local GPUs 4/5; the replay uses eight CPU workers, each with a single PyTorch thread. No remote service or extra training data is required.

```bash
study=research/paired_view_training
out="$PWD/$study/reproduction"
bash "$study/dispatch.sh" "$out" && bash "$study/replay.sh" "$out"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-neural/bin/python -Bu "$study/score.py" score "$out" && .venv-neural/bin/python -Bu "$study/score.py" verify "$out"
.venv-neural/bin/python -Bm pytest -q -p no:cacheprovider "$study/test_views.py"
```
