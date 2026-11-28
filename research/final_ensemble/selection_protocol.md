# Frozen ensemble selection on game-excluded predictions

This protocol is fixed before any prediction scores from this campaign are
opened. The population is the retained 14,103 plays, 272 games and 561,607
requested player-frames in weeks 1–18, partitioned by `game_folds.json`. No old
240-game predictions, development scores or official private scores enter this
selection. The family order everywhere is **native Gaussian, longer-history
Gaussian, role predictor with its matching corridor and energy heads**.

## Inputs and guards

Use one seed-0, fixed-final prediction file for each family and each of the three
held-game folds. Every model, normalization and role head must have excluded its
entire held games. A frozen JSON input manifest names all nine directories and
pins the assignment, identity, fitting receipt, normalization and prediction file
hashes. Reject smoke runs, wrong seeds or families, changed files, nonfinite
coordinates, noninteger or duplicate original keys, missing or extra requests,
inconsistent week/role metadata, games crossing folds, incomplete family
coverage, and any fitting/held-game overlap. Check fitting games equal the exact
held-fold complement, not merely that two lists are disjoint. The same fold's
normalization contract must agree across all three families.

Validate every sealed forecast before `common.raw_labels` opens raw outcome
coordinates. Then join labels on the exact sorted original keys; never perform
an inner join that silently drops requests. Coordinates, predictions, the
objective and reported errors are in original field yards.

## Fixed rules and coefficient model

The deterministic fallback is `[0.25, 0.25, 0.50]`. The two other fixed candidates
are `[0, 0.50, 0.50]` and `[1/3, 1/3, 1/3]`. Also evaluate one learned candidate:
three nonnegative coefficients summing to one, with no intercept, shared by both
coordinates and all players, roles, weeks and horizons. Minimize pooled
per-coordinate squared yard error plus `lambda * sum((weight - prior)^2)`, where
the prior is the fallback. The only ridge grid is `[0.01, 0.1, 1, 10]`; its scale
is squared yards. Do not tune the grid from these outcomes.

The outer folds are the three original whole-game held folds. For each outer
fold, coefficient fitting and ridge selection see only the other two folds'
games. Select ridge by five inner whole-game folds, deterministic from source
fold, week, request counts and seed 20261128, using pooled coordinate RMSE across
all inner held rows. No coordinate, frame, player or play of one game may cross
an inner split. A ridge tie within 1e-12 yards favors the stronger ridge. Refit
the chosen ridge on the outer fitting games and predict that outer held fold
once. Concatenate the three held predictions; this outer score is the primary
assessment of coefficient learning. Fixed candidates use the identical rows.

## Reflection and promotion

When all nine files contain reflected forecasts, evaluate both original
predictions and their fixed 50/50 average with sideline-reflected predictions.
The reflection choice applies equally to all three families. In each outer
split, its predeclared gate compares these two views on the outer fitting games
only, using the fallback weights: adopt the
reflection average only for at least 0.001 yards pooled RMSE improvement and a
strictly positive lower paired 95% game-bootstrap bound. Missing reflection
columns in every file means original-only; partial reflection coverage is an
error. Do not fit reflection fractions or make family-specific choices.

Use that outer-fitting gate's selected view for inner ridge selection,
coefficient fitting and prediction on the untouched outer fold. The fixed
fallback and fixed alternatives use the same outer-selected view. Concatenating
outer predictions therefore evaluates the entire reflection-plus-coefficient
procedure; report the original-only fallback separately. An alternative fixed
candidate or the learned rule can replace the adaptive-view fallback only for at least
0.001 yards outer RMSE improvement and a strictly positive lower paired 95%
bound against the fallback. If multiple candidates pass, choose the lowest outer
RMSE; a tie within 1e-12 yards prefers the fixed role/longer average, then the
equal-three average, then learned coefficients. Pure-family scores are
diagnostic, never extra candidates.

Use 2,000 paired bootstrap draws, seed 0, sampling complete games independently
within each original held fold. Recompute coordinate-pooled RMSE in each draw;
do not average game RMSEs or bootstrap individual coordinates. Publish game error
sums and counts, fold scores, coefficient/ridge split audits and both reflection
analyses. The positive improvement direction is fallback minus candidate.

## Final fitting and interpretation

After the outer analysis and gates are fixed, apply the same fallback-weight
reflection gate to all OOF games to choose the final serving view. Choose the
learned rule's final ridge by the same five inner whole-game folds on all OOF
games under that final view. Fit its final
coefficients on all OOF predictions exactly once. Publish those coefficients
alongside the selected deployment weights, but do not score the final fitted
weights on their own fitting labels or use such a score for promotion. Final
serving uses equal seed averages (seeds 0, 1 and 2) inside each family before the
locked family weights and selected reflection rule; no seed selection.

These games were explored historically. Meta-level cross-validation excludes
outer outcomes from coefficient and ridge fitting, but base learners for other
folds were trained on overlapping games, including games in the outer scoring
fold. It is conditional on the existing cross-fitted base models, not a fully
nested retraining experiment or an untouched architecture test. The reflection
gate is included inside every outer fitting set; the final all-OOF view is the
refit of that procedure. Selecting among the predeclared rules still introduces selection bias;
the winning score and confidence bounds are not a new unbiased test or a
multiple-comparison-adjusted guarantee. Bootstrap intervals condition on the
fitted models and do not cover training randomness or the transfer from seed-0
OOF models to final three-seed averages.

## Selection interface

`selection.prepare(frame, manifest=assignment, receipts=records)` validates a
wide, labeled table with original keys, `week`, `fold`, `role`, `x`, `y`, and
`{native,long,role}_{x,y}`. Optional reflection columns are
`{native,long,role}_flip_{x,y}`. Normalized receipt records contain `family`,
`fold`, `smoke`, `seed`, `fit_games`, `held_games`, `rows`, `keys_sha256`, and
`normalization_sha256` (the contract digest).

`selection.prepare_from_manifest(path)` validates the nine raw forecast files
and their receipts before loading labels. The JSON schema is
`final-ensemble-selection-input-v1`: `assignment` is a path relative to the
project root, `assignment_sha256` its byte digest, and `artifacts` has nine
entries with `family`, `fold`, `directory` and byte digests named
`identity_sha256`, `fit_sha256`, `normalization_sha256`, and
`predictions_sha256`. Production artifact directories are
`runtime/final_ensemble/fold_N/FAMILY_seed0`; each contains `identity.json`,
`fit.json`, `normalization.json`, and `predictions.parquet`. Identity keys and
fitting receipt bindings are checked against the producer's schema.

`final_decision(prepared)` returns a decision object with `report`,
`outer_predictions`, and `game_sums`. The command line has `prepare` and
`decide` subcommands, immutable output directories, JSON receipts and file
digests. Prepared data retains the original sealed input manifest so decision
replay can check provenance. No GPU, model fitting, remote access or submission
is part of selection.
