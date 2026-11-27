# Sideline averaging on two fixed-pass forecasters

**Keep the single-view moving corridor.** On the full 32-game development split it scored 0.474622 yards. Giving equal weight to the original forecast and the restored, laterally reflected forecast scored 0.475471. The gain from adding the second view was −0.000850 yards (paired 95% whole-game interval −0.006688 to +0.003276). The two-view estimator won 20 games but had a larger pooled error. All 62,758 real targets count equally in the pooled coordinate score; a vote by game gives a different result. No parameters were fit and both forecasts used the same seed-0 pass-120 EMA weights. [Frozen protocol](protocol.md) · [Scores and model hashes](result.json) · [Per-game sums](games.csv)

| Forecaster | Original | Reflected only | Equal average | Week 17 average | Week 18 average |
|---|---:|---:|---:|---:|---:|
| Huber champion | 0.479033 | 0.482552 | 0.478772 | 0.479531 | 0.477925 |
| Role-specialized champion + moving corridor | 0.474622 | 0.481252 | 0.475471 | 0.469219 | 0.482343 |

For the corridor model, averaging reduced coordinate MSE by 0.002362 yd² compared with the mean error of the two independent views. But replacing half of the original predictions with the reflected ones had an error cost of 0.003169 yd² before averaging. The cost outweighed the gain. For the plain champion the two terms were 0.001942 and 0.001692 yd²; its 0.000261-yard RMSE gain was also inconclusive. The [winning public notebook](../public_solutions/code/chack3/nfl2026-1st-place-inference/source.py) also evaluated original and flipped views, in a different setup with model families and clipping. This pilot cannot identify the benefit of that entire setup. It does not warrant doubling inference on the current candidate.

Predict from raw weekly input CSVs on CPU; then run the scoring process against the original output CSVs. The one-view champion coordinates matched the archived predictions exactly; the largest corridor discrepancy was 1.20e−7 yards. A second implementation verified 24 slice scores and four paired comparisons on the raw keys. The two weeks have been used in previous research. `games.csv` contains sums of the mean squared x/y error per requested row (the denominator is `rows`). [Evaluator](evaluate.py) · [Independent verification](verify.py)

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
.venv-neural/bin/python research/sideline_symmetry/evaluate.py predict runtime/sideline_symmetry/fixed --workers 6
.venv-neural/bin/python research/sideline_symmetry/evaluate.py score runtime/sideline_symmetry/fixed
.venv-neural/bin/python research/sideline_symmetry/verify.py
```

Run prediction in a fresh directory; `fixed` is the reference location expected by the verifier. The release-only forward pass for both models and both views took 35.72 seconds with six single-thread workers. The seal in `result.json` pins the prediction table, raw inputs, evaluator and upstream serving manifest.
