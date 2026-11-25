# Leading-method validation diagnostics

`scripts/analyze_leading.py` compares the common champion, target-interaction,
spatiotemporal and coarse-to-fine runs using existing artifacts. It runs on CPU,
does not construct models or modify training, and does not benchmark inference.
This document specifies metrics; it contains no experimental results.

From the project root, after jobs finish:

```bash
.venv-neural/bin/python -B scripts/analyze_leading.py \
  --root out/neural/leading_round_20261125 \
  --output research/leading_methods/comparison
```

`--root` also accepts the `runs/` directory directly. Add `--allow-running` to
inspect completed best-checkpoint artifacts from still-running jobs. Running
runs are labelled `interim`; the overall comparison is `complete` only when all
four runs are complete and included. Missing checkpoints/results are listed under `skipped_runs`, not
invented. If none are available, analysis state is `unavailable`.

## Artifact consistency and labels

The analyzer snapshots file bytes in memory and checks file identity, size,
modification time and change time across the entire read window. Completed
runs must have `status.json`, `conditions.json`, `epochs.jsonl`, `best.pt`,
`result.json` and `validation_predictions.parquet`. The result hashes must
match the checkpoint and prediction snapshots. Checkpoints deserialize on CPU
with `weights_only=True`; their selected pass, model kind, conditions and
score must agree with the epoch log. No arbitrary model class is unpickled.

For a running job, a new best checkpoint/prediction pair can be in the middle
of publication. Only a pair matching the last published completed-pass
metadata and score is accepted. Changed files or inconsistent published best
metadata cause an explicit skip; malformed artifacts or a raw rescoring
mismatch fail analysis. Retry once the writer has completed its publication.
Run snapshots can come from different wall-clock times; the exact completed
pass count and epoch records are retained separately for every model.

The checksum-verified local cache `data/cache/leading_reference/data.pkl`
supplies validation identities and the `i_info_df` role mapping from raw input
player metadata. The cache is a trusted local pickle, not a downloaded or
untrusted input. Roles are joined on game/play/player identity, accepting
numeric-string IDs. The analysis independently reads original raw output CSVs
for **all validation weeks** in that cache, in float64 with round-trip parsing,
and verifies raw file hashes against cache provenance. Cache validation future
keys must equal the complete raw weeks. The cache cannot silently define a
smaller validation universe. Role coverage is checked without dropping rows.

All game/play/player/frame IDs are normalized to positive int64 and sorted.
Fractional IDs, overflow, nulls and duplicates, including duplicates created
by normalizing decimal strings, are errors. Each model must contain exactly
the same full key set, week/direction metadata, and finite predictions and
labels. Stored labels must agree with raw labels within **1e-9 yards**. Scores
always use the independently read raw float64 labels. Subset/smoke runs are
refused; an outer-key discrepancy is never repaired with an inner join.

## Metrics and uncertainty

For target row `i`, let `s_i = (pred_x-x)^2 + (pred_y-y)^2`. Every reported
pooled coordinate RMSE is `sqrt(sum(s_i)/(2*N))`, in yards. It is not the mean
of row, player, play or game RMSEs. Each breakdown records target-row and
coordinate counts, squared-error sums, pooled RMSE and the fraction of the
model's total squared error contributed by that group.

| Output | Meaning |
|---|---|
| `models.csv` | Pooled RMSE, parameter count, selected/completed/requested passes, live/EMA kind, recorded training elapsed seconds and completeness |
| `horizon.csv` | Exact future frame breakdown; elapsed seconds = `0.1 * frame_id`, so frame 1 is 0.1 seconds |
| `roles.csv` | Breakdown by the keyed input player role |
| `plays.csv` | Per-play errors and ranks by squared-error contribution and by RMSE |
| `games.csv` | Per-game errors, counts and contributions |
| `pairs.csv` | Residual correlations, win/tie fractions and fixed equal-blend diagnostics for every unordered pair |
| `bootstrap.csv` | Paired whole-game confidence intervals for model differences and blend improvements |
| `comparison.json` | Full conditions, source/cache/raw/artifact hashes, complete epoch records, attribution, error tails and all pair summaries |

Worst-tail concentration is the share of total squared error in the worst
1%, 5% and 10% of rows or plays, ranked by **squared-error sum**. Selected
counts use `ceil(fraction * count)`, with at least one unit. This measures error
contribution; it differs from ranking plays by RMSE. Both play ranks and the
ten largest play contributions are retained. A perfect model has zero tail
share by convention.

Pairwise complementarity reports Pearson correlations of flattened coordinate
residuals, separate x/y residual correlations and row squared-error correlation.
Constant residuals have undefined Pearson correlation, stored as JSON null.
The residual cross-product mean and row win/tie fractions are also retained.
Blends always use `0.5 * prediction_a + 0.5 * prediction_b`, in original
coordinates. No labels enter the blending function, no weights are fitted,
and no candidate weights are searched. Improvements are reported relative to
the better constituent and the best observed single model. These are
validation diagnostics, not a proposal to deploy a selected ensemble.

Every pair uses **2,000** bootstrap resamples with NumPy seed **0**, clustering
on whole `game_id`. A resample draws the original number of games with
replacement; every drawn game contributes all its rows, including duplicates
when drawn repeatedly. Each resample recomputes both pooled coordinate RMSEs
with the resample's actual row-count denominator. The same draws are used
for both models. Percentile bounds are the 2.5th and 97.5th percentiles.
`improvement_yards` is baseline RMSE minus candidate RMSE, so positive favors
the candidate. For `model_a_over_model_b`, the candidate is model A; for blend
comparisons, the candidate is the fixed equal blend. The constituent/best-single
baseline is fixed by the full validation score before resampling. Pairwise
intervals have no multiple-comparison correction.

All numeric training conditions are preserved verbatim in JSON, including
seed, batch size, budget, widths, controls, augmentation/scaling recipe,
optimizer, precision, selected pass and full source/cache provenance. Training
elapsed time is the runner's recorded time through its completed pass, including
validation; it is not a normalized GPU benchmark or inference latency. Peak
inference memory and latency remain `not_measured` for a separate parent-run
benchmark.

The champion retains its reference architecture under the common runner.
The other three architectures reconstruct ideas from public sources and
writeups; they are not exact reproductions of unavailable author pipelines.
Attribution is carried into each result. Capacities need not match. These
are **single-seed, validation-selected** checkpoints; this holdout has already
guided design and is not an independent test. Game intervals condition on the
selected checkpoints, exclude training-seed uncertainty and do not correct
selection bias. Source precomputed statistics retain unknown fitting
provenance. Confirm any design choice using additional seeds and independent
grouped validation before claiming stable generalization improvements.

Synthetic CPU regression tests are in `tests/test_leading_analysis.py`:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -B -m pytest -q \
  -p no:cacheprovider --basetemp=tests/.tmp/leading-analysis \
  tests/test_leading_analysis.py
```
