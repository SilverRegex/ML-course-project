# Estimating rare trajectory corrections without discarding them

Separating typical corrections from the probability and magnitude of large errors beat training the same head directly by mean squared error. It did **not** beat leaving the parent forecast alone. The fixed tail head scored **0.473120 yards**; the identical point-MSE head scored **0.479855** and the untouched four-path parent **0.472960**. Relative to point-MSE the reduction was **0.006734 yards** (23/32 games, paired 95% interval **0.001941 to 0.011785**). Relative to the parent the reduction was **−0.000160 yards** (16/32, **−0.002620 to +0.002460**). Keep the parent. The matched comparison supports the loss over this particular point fit, not an improved deployable system.

| Development subset | Unchanged parent | Point-MSE correction | Conditional tail correction |
|---|---:|---:|---:|
| Week 17 | 0.461131 | 0.469641 | 0.458797 |
| Week 18 | 0.485803 | 0.490986 | 0.488587 |
| All defenders | 0.522627 | 0.528550 | 0.522688 |
| Targeted receivers | 0.316877 | 0.328383 | 0.317460 |
| Defenders after 1 second | 0.950905 | 0.961122 | 0.950787 |

The [protocol](protocol.md) was committed before either fit. Each arm used the same 21,092 parameters and zero initial correction. The classifier estimates positive and negative tail probabilities in each coordinate; two regressions estimate the mean amount beyond the threshold *conditional on that tail*. The central regression estimates the mean clipped value across **all** observations. The sum of these three signed contributions is the conditional mean in an unrestricted population model. The tests check this identity, including the zero expected gradient, on a known skewed distribution. The observed development pattern is compatible with a regularizing effect of decomposition; this experiment does not establish the cause.

Both arms used four CPU cores, training weeks 1–16 (12,544 plays, 240 games, 498,849 player-frames per pass), eight passes, 1,568 AdamW updates and seed 37. The release features and forecasts came from the same seed-0/pass-120 role-specialized model, moving-corridor correction and four-path expectation. These are in-sample parent forecasts for head fitting. After reloading both heads, the release process sealed predictions from the validation feature file, which contains no target coordinates. A separate process reopened the two raw weekly label files, verified every game/play/player/frame key and the bitwise identity of all 125,516 parent coordinates, then scored all 62,758 player-frames in 1,559 plays and 32 games. The 95% intervals repool errors after resampling entire games (2,000 draws, seed 0). The weeks have been used for previous research; no official competition score is claimed.

[Full scores, checkpoint hashes, exposure and intervals](fixed_final/result.json) · [Per-game coordinate-error sums](fixed_final/games.csv) · [Fitting log](../../runtime/tail_expectation/fit.log). Reproduce from the repository root with the [hash-pinned release extractions](../late_defender_specialist/inputs.json) in place:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
taskset -c 64-67 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/tail_expectation/test_objective.py
taskset -c 64-67 .venv-neural/bin/python -u research/tail_expectation/study.py runtime/tail_expectation/repro_fit
taskset -c 64-67 .venv-neural/bin/python research/tail_expectation/score.py runtime/tail_expectation/repro_fit runtime/tail_expectation/repro_score
```
