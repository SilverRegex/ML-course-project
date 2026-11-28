# Removing the fixed four paths helps the distribution, not the submitted point

The replacement assigns each player a **continuum of possible whole paths**. Two independent uniform variables, held fixed through the play for that player, modulate smooth displacement curves. The point forecast is the exact conditional mean: it does not sample, enumerate candidates, or select a mode. Its per-player energy score improved against the matched four-path energy head in every development game at each of three backbone seeds. Its point accuracy did **not** replicate. Keep the operating point forecaster unchanged; retain the new head as an uncertainty-modeling experiment.

## Point forecasts

Pooled physical per-coordinate RMSE in yards (lower is better). Every column uses the same 62,758 original player-frames, 1,559 plays, 32 games in weeks 17–18. “Paired” means a fixed 50/50 coordinate mean with the same unmodified seed-0 Gaussian model. “Mean-only” uses the continuous head trained by MSE of its analytic mean.

| Role backbone seed | Four-path energy | Continuous energy | Mean-only | Paired four-path | Paired continuous | Paired mean-only |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.472960 | 0.473666 | 0.475075 | 0.470690 | 0.471198 | 0.471306 |
| 1 | 0.483588 | 0.484165 | 0.485218 | 0.476762 | 0.477094 | 0.477034 |
| 2 | 0.485489 | 0.485011 | 0.483686 | 0.477804 | 0.477599 | 0.476440 |

Positive gain = comparator minus continuous RMSE. Intervals are paired 95% percentiles from 2,000 whole-game resamples, seed 0. Each row is conditional on one fitted backbone; the development games are the **same** across rows, not three independent test sets.

| Seed | Paired gain vs four paths [95% interval] | Paired gain vs mean-only [95% interval] |
|---:|---:|---:|
| 0 | −0.000508 [−0.001186, +0.000024] | +0.000108 [−0.001058, +0.001286] |
| 1 | −0.000332 [−0.000909, +0.000255] | −0.000061 [−0.001304, +0.001223] |
| 2 | +0.000204 [−0.000211, +0.000631] | −0.001159 [−0.003484, +0.000874] |

No seed beat both pair controls, and none reached the 0.450000-yard goal. The complete [seed 0](fixed_final/seed_0/result.json), [seed 1](fixed_final/seed_1/result.json), and [seed 2](fixed_final/seed_2/result.json) reports include the unadapted parent, Gaussian alone, archived four-path mean-MSE comparator, weeks, roles, late defenders, and standalone intervals.

## Distribution forecasts

This scores the distribution of each player's **entire requested trajectory** with a distance measured in RMS yards over its coordinates, then pools tracks with coordinate-count weights. Lower is better; this is not point RMSE, a density score, or a test of cross-player dependence.

| Seed | Four-path energy score (exact) | Continuous energy score (numerical) | Gain [95% game interval] | Games improved |
|---:|---:|---:|---:|---:|
| 0 | 0.240064 | 0.227066 | +0.012998 [+0.012173, +0.013828] | 32/32 |
| 1 | 0.241379 | 0.228391 | +0.012988 [+0.012126, +0.013829] | 32/32 |
| 2 | 0.242069 | 0.228509 | +0.013559 [+0.012649, +0.014497] | 32/32 |

Four independently scrambled Sobol rules each integrated 256 pairs of two-dimensional draws (seeds 8101–8104). The game intervals **condition on these numerical rules**. Between-scramble standard errors of the pooled score were 0.000668, 0.000684 and 0.000658 yards, respectively; truncating each rule to its first 128 pairs changed the pooled score by at most 0.000174 yards. These errors are not included in the game intervals. Eight fresh independent pairs per player and update estimated energy during training. Neither budget defines a support size or enters the point forecast.

At a fixed release, write the two independent standardized uniforms as `a,b`. At frame `t` the correction is `M(t) + A(t)a + B(t)b + C(t)ab`. Each coefficient is time in seconds times a cubic Bernstein curve over the requested horizon. The three random terms have zero mean and identity covariance. Therefore the mean is `M(t)` and the stacked-coordinate covariance is `L Lᵀ`, where `L` has columns `A,B,C`. As fitted, RMS coordinate standard deviation was 0.364–0.373 yards; no requested track collapsed to zero spread. The interaction term accounted for only 1.00–1.06% of total coordinate variance. Support is bounded, connected and at most two-dimensional in path space; covariance rank is at most three. This is a specific non-Gaussian family, not an unrestricted law or evidence of correctly calibrated tactical alternatives.

On three deterministic fitted tracks per seed, 3×3 Gauss–Legendre moment quadrature reproduced analytic means within 2.2e−14 yards and covariances within 5.4e−15 square yards. With 65,536 independent draws, the largest sample-mean deviation was 0.00247 coordinate standard deviations, and the largest relative covariance error was 0.00369. Separate tests check coordinate-count weighting, gradients, padding, mean initialization and a CUDA optimizer update.

## What was matched

The [protocol](protocol.md) and [source/parent freeze](freeze.json) preceded all fitting. Each backbone was its own original seed's fixed pass-120 role model and frozen moving-corridor correction, not the old four-path predictor. We rebuilt its original 269 release features and canonical residuals from all 12,544 weeks 1–16 plays in 240 games. Each of the six new fits saw all 498,849 requested frames per pass, for eight passes, 64 plays per batch and 1,568 updates. Continuous and mean-only heads shared initial weights (19,360 parameters), the same initial embedding as the original four-path head (19,620 total parameters), seed 37, original play permutations, AdamW settings, and final-only selection. The archived four-path heads were **reused**, not refitted. They were trained on CPU under the matched recipe; the new heads trained on local GPU 6. Family, output parameterization, and numerical energy estimator differ in the comparison with four paths; the continuous mean-only arm isolates the training loss within the new family.

Predictions were regenerated from raw week-17/18 input CSVs and ending states, with development outcomes and the archived coordinate tables denied by Linux Landlock. All original raw keys and descriptors matched. The regenerated parent and both four-path mean forecasts agreed exactly with their archived field coordinates for every seed, as did the original seed-0 Gaussian pair. The Gaussian forecasts for the new pairs are the checksum-pinned original table, not a new Gaussian fit. Four-path energy totals were independently reconstructed from the archived offsets, probabilities and raw labels. No blending, tuning or deployment followed evaluation on these repeatedly inspected games.

The independent [single-play point predictor](serve.py) takes a matching frozen parent and the fitted continuous checkpoint. It evaluates **only the location projection** in NumPy: no four-path control, dispersion projections, latent draws or numerical integration. As a serving check (not another model comparison), it replayed the first play by ID in each of the 32 games, with shuffled raw tracking and requests. Each seed covered the same 1,326 rows; maximum absolute coordinate discrepancies against the full sealed forecasts were 4.21e−6, 4.74e−6 and 3.78e−6 yards. [Seed 0 receipt](fixed_final/seed_0/serving_check.json) · [Seed 1 receipt](fixed_final/seed_1/serving_check.json) · [Seed 2 receipt](fixed_final/seed_2/serving_check.json).

## Reproduce

From the project root, use the original hashed parents, data and references in [the freeze](freeze.json) and the repository `.venv-neural` (recorded Torch 2.6.0+cu124). Use an empty `runtime/continuous_path_law` in a fresh working copy with the pinned upstream runtime present; do not overwrite an existing campaign. The research evidence bundle is separate from runtime. The study made no Git commit and changed no serving configuration.

```bash
export CUDA_VISIBLE_DEVICES=6 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:scripts
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p runtime/continuous_path_law
study=research/continuous_path_law
.venv-neural/bin/python -Bm pytest -p no:cacheprovider -q "$study/test_law.py"
for phase in fit predict score; do
  .venv-neural/bin/python -Bu "$study/campaign.py" "$phase" || break
done
```

The launcher runs three seed processes in parallel on local CPU sets 96–107; only fitting uses GPU 6. It logs every eight seconds and fails on stale workers, abnormal exits or exceeding the 250 MB limit. [Fit monitor](../../runtime/continuous_path_law/fit_monitor.jsonl) · [prediction monitor](../../runtime/continuous_path_law/predict_monitor.jsonl) · [scoring monitor](../../runtime/continuous_path_law/score_monitor.jsonl). [Compact evidence](fixed_final/summary.json) binds the per-seed states, game totals and full scores. The larger keyed means and law coefficients remain under `runtime/continuous_path_law/seed_*/`; every seed's `sealed.json` includes their hashes. To regenerate the compact bundle in a fresh output tree, run `archive.py` once after scoring, then `check_serving.py SEED` for each seed using the same environment.
