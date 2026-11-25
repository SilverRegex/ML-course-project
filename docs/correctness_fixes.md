# Correctness fixes and verification

The fixes address category encoding, historical feature definitions, target
coverage, inference alignment, ablation membership and elapsed-time analysis.
The original baseline artifacts came from commit `c6cffc0`. Their saved
validation predictions remain useful for checking metric arithmetic, while
their categorical validation encoding and historical features need rebuilding
for subsequent training runs.

## Behavior after the fixes

- Training fits one category vocabulary. Both coordinate models persist it as
  an XGBoost attribute. Validation and serving reuse it, including when a batch
  contains only one player role. Unseen labels receive code `-1`.
- Validation and inference use the tree range ending at `best_iteration + 1`.
- A history window of width `W` includes observed frames from release minus
  `W - 1` through release. Its path sums displacements between observations
  inside that window. Heading dispersion uses circular standard deviation in
  degrees, with the mean resultant length clipped to avoid floating-point
  overflow for opposing headings.
- Historical keys must be unique and all observed players in a play must share
  a release frame. Prediction flags and positive integer horizons are validated
  before feature assembly.
- Target keys must exactly match every prediction player's future frames
  `1..H`. Missing, repeated, orphan and out-of-horizon target rows fail before
  joining. Cache construction selects the corresponding split's target games
  after validating full-season coverage.
- Requests retain their original order. Duplicate, unmatched and out-of-horizon
  requests fail. Request `id` is optional for the Python helper. The mock-test
  script exports the gateway's two coordinate columns.
- Ablation groups remove all designated columns. Five-frame history retains all
  eleven five-frame summaries. Landing geometry removal retains `reach_at_H`,
  which depends only on speed and horizon.
- Elapsed time is forecast frame number times 0.1 seconds. Time buckets cover
  every validation row. Error analysis requires saved prediction keys and target
  coordinates to match the current validation cache.

Feature definitions carry version 2 in caches and model attributes. Rebuild
the caches and train the coordinate models with the corrected training script
to supply the required history definitions and category metadata.

## Validation conditions and results

Verification uses Python 3.13.11, NumPy 2.5.5, pandas 2.3.3, PyArrow 22.0.0,
XGBoost CPU 2.1.4 and pytest 9.1.1. The recorded source manifest identifies the
49 raw files and their hashes. Source and consolidated-data hashes are in
`out/correctness/verification.json`.

The regression suite passes 42 checks. It includes synthetic constant-speed
motion, the 359-degree/1-degree heading boundary, unknown categories, invalid
future keys and requests, model serialization, batch invariance, and the normal
cache, training and mock-submission entry points.

Full-season coverage matches 562,936 future target keys with zero missing or
unexpected keys. The rebuilt temporal split contains 500,178 training rows from
weeks 1–16 and 62,758 validation rows from weeks 17–18. Elapsed-time analysis
covers all 62,758 validation rows.

The real-data model check samples 64 complete training plays with 2,430 target
rows and 16 validation plays with 550 target rows using seed 0. Category labels
come from all training rows in weeks 1–16. Each coordinate model uses depth 4,
learning rate 0.1, 24 maximum rounds, four-round early stopping, minimum child
weight 4, the histogram tree method and four CPU threads. The selected zero-based
iterations are 23 for x and 21 for y.

| Model on the sampled validation plays | Pooled coordinate RMSE in yards |
|---|---|
| Constant velocity | 1.807058 |
| Corrected XGBoost verification model | 1.425851 |

The relative RMSE reduction on this sample is 21.1%.

Full baseline training uses all 500,178 target rows from weeks 1–16 and validates
on 62,758 target rows from all 1,559 plays in weeks 17–18. Its configuration uses
seed 0, depth 8, learning rate 0.08, subsample and feature subsample 0.8, minimum
child weight 32, 128 histogram bins, 1,200 maximum rounds, 60-round early stopping
and 120 CPU threads. The selected zero-based iterations are 860 for x and 1,192
for y.

| Model on all validation plays | Pooled coordinate RMSE in yards |
|---|---|
| Constant velocity | 1.645346 |
| Original saved XGBoost | 0.750789 |
| Corrected full XGBoost | 0.739715 |

The full run reduces RMSE by 0.011074 yards, or 1.48%, relative to the original
saved baseline. These results combine the implemented fixes. Both runs use the
validation weeks for early stopping. Training parameters and source/cache hashes
are stored in `out/baseline_xgb.json`.

Training-time and serving predictions match exactly after serialization. The
mock test contains 143 plays and 5,837 requested rows. Whole-set and per-play
inference produce identical, finite coordinates and retain every request.

## Reproduce the checks

Run from the repository root with the pinned dependencies installed. Raw inputs
follow `data/source_manifest.json`. Large raw files, caches, verification models
and mock submissions are generated locally. The repository records the source
manifest, verification summary and relevant logs.

```bash
python -m pytest -q -p no:cacheprovider
python scripts/build_parquet.py
mkdir -p logs/correctness
python -u scripts/build_cache.py > logs/correctness/build_cache.log 2>&1
python -u scripts/audit_stats.py > logs/correctness/audit_stats.log 2>&1
python -u scripts/error_analysis.py > logs/correctness/error_analysis.log 2>&1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u scripts/check_correctness.py > logs/correctness/verification.log 2>&1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=120 TRAIN_FRAC=1.0 python -u scripts/baseline_xgb.py > logs/correctness/full_baseline_xgb.log 2>&1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u scripts/predict_test.py > logs/correctness/full_predict_test.log 2>&1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u scripts/error_analysis.py > logs/correctness/full_error_analysis.log 2>&1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u scripts/check_correctness.py --full > logs/correctness/full_verification.log 2>&1
```

The run's exact sampled play keys, parameters, selected iterations, metrics and
model hashes are written to `out/correctness/verification.json`. The full model
verification is written to `out/correctness/full/verification.json`. The
regenerated `out/error_analysis.json` analyzes the corrected full baseline's
validation predictions with the corrected feature summaries and time units.
