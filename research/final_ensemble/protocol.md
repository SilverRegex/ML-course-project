# Corrected final ensemble submission

This campaign replaces the mistaken submission of development-trained weights.
The objective is the best defensible final submission, with all labeled data used
for each final model. The already observed private scores are not tuning targets.

## Frozen scope before any campaign score

* Retain the verified 14,103 plays, 272 whole games and 561,607 requested future
  rows from weeks 1–18. Keep the five documented source exclusions. No new data.
* Three families: native-history Gaussian champion; uniform-time 39-frame landmark
  Gaussian champion; native-history role-specialized temporal-Huber champion with
  its own moving-corridor and four-path marginal-energy readouts.
* Train final models from scratch on all 18 weeks at seeds 0, 1 and 2 for every
  family. Average seeds equally within a family, never choose the best seed.
* Backbone budget: 120 passes, batch 64, drop the random final incomplete batch,
  FP32, RAdam 0.0005, decoupled weight decay 0.0001, clipping 200, EMA 0.9995
  after pass 30. No best-checkpoint selection, stopping by score or LR search.
  All plays participate in the shuffled population; the random omitted tail is
  not a permanently excluded split. Counts must be recorded per pass.
* Fit normalization anew using precisely each model's fitting games. Final models
  use all 18 weeks. Fold models exclude every held game's features and labels
  from normalization and optimization. Preserve source augmentation.
* Refit moving-corridor (12 passes, seed 731) and marginal-energy (8 passes,
  seed 37) components separately for every role backbone, on its fitting games.
  Include the final partial minibatch and every fitting target row in these fits.
* Independently assign all 272 games, balanced by week and requested rows, to
  three fixed folds. Train every family from scratch at seed 0 on each fold's
  complement. Seal native and sideline-reflected held-game predictions before
  their outcome scorer opens labels. Each raw key occurs once per family.
* Compare fixed family averages, regularized nonnegative regression and
  reflection averaging according to selection_protocol.md. Regression operates
  only on game-excluded predictions. Every learned weight choice is evaluated
  with nested whole-game coefficient fitting; the deterministic fallback is
  [0.25 native Gaussian, 0.25 longer Gaussian, 0.50 role predictor].
* The original development weeks and official private scores cannot choose
  weights, seeds, epochs or TTA. Submit the locked selection once after complete
  all-data refits and serving acceptance. A failed execution can be corrected
  without changing the statistical recipe or hiding its failed receipt.

## Limits and delivery audit

The architectures arose from extensive prior exploration. Repartitioning the
same games does not erase historical selection bias. Coefficient cross-validation
conditional on cross-fitted base models is also not a fully nested architecture
search. Report these limits; do not label these games an untouched final test.
All-data fitting improves data utilization, not retrospective unbiasedness.

Completion requires all nine final backbones and matching role heads, held-game
comparison and selected weights, exact fitting cohort/statistics, final-pass
optimizer/EMA counts, raw single-play serving replay with labels inaccessible,
official gateway coverage/order, an immutable new Kaggle notebook version and
the resulting official private score. Existing development-model submissions
do not satisfy these requirements.

Work is parallel and monitored. Immutable source digests and commands accompany
every run; no automatic retries or overwrites of historical experiments. Keep
bounded resumable states and mirror completed bulky states to the already
authorized remote storage when necessary. Do not modify shared global settings.
