# Leading-method validation diagnostics

`scripts/analyze_leading.py` compares discovered leading-method runs, controls
and training seeds using existing artifacts. It runs on CPU,
does not construct models or modify training, and does not benchmark inference.
This document specifies metrics; it contains no experimental results.

From the project root, after jobs finish:

```bash
.venv-neural/bin/python -B scripts/analyze_leading.py \
  --root out/neural/leading_round_20261125 \
  --output research/leading_methods/comparison
```

`--root` also accepts the `runs/` directory directly. There is no fixed model
list or required count of four. All immediate run subdirectories are included.
When `plan.json` exists at the round root (or above a supplied `runs/`), every
`jobs[].name` is also expected, including jobs whose directory does not yet
exist. Unplanned actual directories remain visible; missing planned jobs are
listed under `skipped_runs`. Invalid or repeated plan names fail. Without a
plan, completeness describes the discovered directories only; the analyzer
cannot infer an uncreated, unnamed job.

Moved remote artifacts retain their immutable absolute cache paths in all
conditions/checkpoints. Supply `--cache data/cache/leading_reference` to use an
explicit local replica. Its SHA256, complete independently read raw labels and
training/validation split must match every run. The analyzer records original
paths and the actual replica path; it never edits conditions or silently accepts
an unavailable path. This supports CPU analysis without transferring raw CSVs
to an active remote training release.

Add `--reference-root` for a previous completed round, repeating the option to
include multiple roots. For example, substitute the new round's actual path:

```bash
.venv-neural/bin/python -B scripts/analyze_leading.py \
  --root out/neural/NEW_ROUND \
  --reference-root out/neural/leading_round_20261125 \
  --output research/leading_methods/NEW_COMPARISON
```

Every root uses the same discovery/plan rules. Duplicate run names at different
canonical paths are errors; the same canonical run path supplied through
multiple roots or symlinks is loaded once. `roots` records discovery, expected
names, roles, plan contents and plan hashes; each model records its contributing
root(s). Seed and model controls remain per-run conditions. Reference roots
always require complete runs. `--allow-running` permits coherent published
best snapshots only for the primary root. Running runs are labelled `interim`;
the overall comparison is `complete` only when every expected/discovered run
across all supplied roots is complete and included. If none are available,
analysis state is `unavailable`; no scores are invented.

## Artifact consistency and labels

The analyzer snapshots file bytes in memory and checks file identity, size,
modification time and change time across the entire read window. Completed
runs must have `status.json`, `conditions.json`, `split.json`, `epochs.jsonl`, `best.pt`,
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
Each run's sorted training and validation game/play/week identities must also
match the common cache. Duplicates, training/validation game overlap, inconsistent
play identifiers or a changed split fail, even if prediction keys still match.
Reports store split counts and canonical hashes instead of repeated play lists.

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
| `models.csv` | Explicit model/loss/seed labels, pooled RMSE, parameter count, selected/completed/requested passes, live/EMA kind, recorded training elapsed seconds and completeness |
| `horizon.csv` | Exact future frame breakdown; elapsed seconds = `0.1 * frame_id`, so frame 1 is 0.1 seconds |
| `roles.csv` | Breakdown by the keyed input player role |
| `plays.csv` | Per-play errors and ranks by squared-error contribution and by RMSE |
| `games.csv` | Per-game errors, counts and contributions |
| `pairs.csv` | Residual correlations, win/tie fractions and fixed equal-blend diagnostics for every unordered pair |
| `bootstrap.csv` | Paired whole-game confidence intervals for model differences and blend improvements |
| `comparison.json` | Full conditions once per run, source/cache/raw/artifact/split hashes, root plans, complete epoch records, attribution, error tails and all pair summaries |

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
optimizer, precision, selected pass and full source/cache provenance. Conditions
are stored once under each model's `conditions`; the compact
`result_snapshot` omits its already-verified identical conditions and points
back through `result_conditions`. Raw prediction and tensor snapshots are
not embedded in reports. Recorded source hashes are preserved from each run;
adding a new module to the current checkout does not invalidate old checkpoints.
Training elapsed time is the runner's recorded time through its completed pass, including
validation; it is not a normalized GPU benchmark or inference latency. Peak
inference memory and latency remain `not_measured` for a separate parent-run
benchmark.

Each model has explicit `model_name`, `loss_name` and `seed` in JSON and
`models.csv`. `loss_name` uses the recorded `arguments.loss` when available;
older runs retain the full recorded `conditions.loss` description. Both the
description and `loss_label_source` are preserved. Missing loss metadata is
null with source `not_recorded`; the analyzer never guesses it from a model
name. Existing breakdown CSVs keep `model` as the unique **run name**, so join
them to `models.csv` on `model = run` for architecture/loss/seed labels.

The champion retains its reference architecture under the common runner.
The target-interaction, spatiotemporal and coarse-to-fine architectures reconstruct ideas from public sources and
writeups; they are not exact reproductions of unavailable author pipelines.
The selective architecture and its controls test a **new local mechanism
hypothesis**, not a public winning method or an established improvement.
The prospective `recurrent_delta`, `rope_recurrent` and `dual_auxiliary`
candidates are labelled reconstructions, not verified original author
pipelines. Their recorded loss recipes and seeds stay distinct when comparing
against prior roots; name discovery does not depend on a model registry.
Attribution is carried into each result. Capacities need not match. Each run
is a checkpoint from one recorded seed; multiple seeds remain separate models
in the comparison and are not silently averaged. These are
**validation-selected** checkpoints; this holdout has already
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

## Numerical review before adding source-specific objectives

Review of the current common adapter/trainer and independent robust-loss
helpers on 2026-11-25 found the following integration requirements. No shared
trainer, adapter or loss module was changed by this review. At inspection time
the trainer still always used `0.2 * trajectory_loss(..., auxiliary_weight=4)`;
model names alone do not activate a different objective. The original complete
second/third/fifth-place author pipelines remain unavailable, so exact recipes
and any newly proposed auxiliary semantics need explicit attribution.

| Requirement | Counterexample or boundary condition |
|---|---|
| Restore physical coordinates once using `displacement = z*std + mean`; recurrent increments must be accumulated in uncentered units. | With archived x mean 2.486389 yards, standardized physical zero is about -0.622878. Cumulatively summing centered targets for a physical x path `[1,2,3]` then decoding gives about `[1,0.513611,1.027222]`, not that path. |
| Keep source motion normalization distinct from coordinate normalization. | The four auxiliary channels use their own means/stds. Source first/second differences are yards per frame and yards per frame squared, not yards/second and yards/second squared. At 0.1 seconds/frame, a difference of 1 yard is 10 yards/second; a second difference of 0.25 yard is 25 yards/second squared. |
| Specify the initial motion boundary. | Source first acceleration subtracts the final historical coordinate difference from the first future difference. The independent future-only motion helper intentionally leaves first acceleration unsupported. Speed/direction-derived historical velocity is not guaranteed to equal a historical coordinate difference. |
| Use the augmented observation boundary and horizon. | Frame shift moves history frames into the beginning of the target. Derivative anchors must use the shifted final observations; neither the original raw last position nor original horizon remains correct for training. Evaluation retains the original boundary and all raw forecast keys. |
| Construct derivative masks from every required adjacent slot before arithmetic. | `player_mask` includes context players without labels. Padded target zero is not physical zero after decoding; differentiating across the valid/padded boundary creates a false motion penalty. Gap-spanning differences and partially valid smoothing windows must be excluded. Select valid slots before subtracting NaN/Inf padding. |
| Convert mixed-precision model outputs and targets to a common FP32 loss dtype. | A direct CPU invocation with half-precision means and float32 targets confirms the existing robust helper raises its identical-dtype validation error. Disabling autocast around loss arithmetic alone does not convert an already-half prediction. CUDA integration still requires a parent-scheduled check. |
| Define robust thresholds, variances and time reductions in explicit units. | Huber on normalized coordinates has unequal physical x/y thresholds. A physical variance uses `variance_z * std**2`, without adding the mean. Source log-variance and the common `softplus(raw)+0.001` logits are not interchangeable. Weight a loss once, rather than squaring a weighted residual, unless the recovered objective specifies otherwise. |
| Define new auxiliary objectives and their own support/denominator explicitly. | The common four-channel target represents coordinate differences, not an unspecified dual objective. Its current 0.2/0.8 balance is verified for independent coordinate means; adding channels without an explicit reduction changes that balance. Missing motion support should yield a differentiable zero. |
| Keep future supervision outside model inputs and inference. | The trainer currently excludes the known target fields by name. Any new auxiliary labels, masks or teacher-forcing inputs require an explicit input contract; otherwise an added batch key can enter the model-input dictionary. Future-key coverage must stay unchanged. |

The adapter stores the four auxiliary statistics as dataset attributes but
does **not** currently return them in each batch; `target_mean/std[2]` only
describe coordinate displacements. A source-specific loss needing physical
auxiliary values must receive the correct four-channel constants explicitly.
Loss-specific hyperparameters, derivative units, masking rules, random-kernel
seeds and time normalization must be recorded in conditions. Compare each
architecture with the common loss before attributing effects to a new loss.
The analyzer keeps models, losses and seeds separate for this purpose.

Verification used synthetic CPU fixtures with one thread: 48 analyzer tests
passed, plus 53 adapter/robust-loss tests. The latter produced four Python 3.13
fork warnings from the two-worker determinism check. The Gaussian comparison
includes value and gradient parity with the unmodified extracted source loss.
These checks establish the existing contracts, not CUDA correctness or source
equivalence of the prospective recurrent/rotary/dual-auxiliary models, whose
implementations were not present during this review.
