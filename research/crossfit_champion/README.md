# Three out-of-game Champion teachers for the original training cohort

The three full teacher fits are complete. Each of the 498,849 retained weeks 1–16 target rows has exactly one forecast from a seed-0 Huber champion trained and normalized on the other 160 games. On their respective 80 held-out games, the fixed pass-120 EMA models scored 0.514653, 0.485487 and 0.497012 yards. Pooling coordinate squared errors across the three folds gives **0.499173 yards** (12,544 plays, 240 games). This is a training-cohort out-of-game score for the reduced-data champions, not a score for the integrated candidate or for weeks 17–18. The merged table SHA-256 is `cf565047c5d6b60c332be4ae6f29f76bbf07c3154c8bba41aed25e5d8f0eebb3`. [Production receipts](production_merge.json) · [Frozen game assignments](game_folds.json) · [Implementation](crossfit.py)

| Fold | Fit games / plays | Fit target rows | Held games / plays | Held target rows | Full optimizer updates |
|---|---:|---:|---:|---:|---:|
| 1 | 160 / 8,373 | 333,207 | 80 / 4,171 | 165,642 | 15,600 |
| 2 | 160 / 8,403 | 332,623 | 80 / 4,141 | 166,226 | 15,720 |
| 3 | 160 / 8,312 | 331,868 | 80 / 4,232 | 166,981 | 15,480 |

## Population and normalization

Original weekly output files from weeks 1–16 include 500,178 rows over 12,549 plays. Intersecting their forecast keys with the checksum-pinned parent **training** split yields the intended 498,849 rows, 12,544 plays and 240 games. Five plays were outside the retained cache cohort. Fold assignment uses only game, week, retained play IDs and forecast-key counts. Weekly quotas differ by at most one game. Within each week, games are ordered by descending row count, with SHA-256 of seed `20261128` and game ID breaking ties. Each game goes to the eligible fold with the fewest allocated rows so far. The deterministic manifest includes the per-fold complement game lists and forecast-key digests. [Cohort construction](folds.py)

There is one existing 199,476,094-byte cache file on disk. Each fold process verifies and deserializes it once, then drops the development entries and constructs shallow in-memory mappings for its train and held-out datasets. Concurrent processes each need RAM for deserialization. The runner never opens weeks 17–18 raw CSVs. The generic statistics fitter assumes training weeks precede evaluation weeks. A private instance of that fitter replaces just its membership check with disjoint-game validation within weeks 1–16. The underlying feature and target moment calculations are unchanged. During fitting the statistics function receives only fit-play data objects and the held-out play identifiers. The three result digests are pinned in the runner. [Per-fold fit contracts](normalization) · [Shared moments implementation](../../scripts/fit_leading_normalization.py)

## Teacher recipe and cost

Every fold starts a fresh seed-0, 5,005,452-parameter Champion in FP32. The fold runner reuses the common Champion factory, leading dataset/augmentation, masked physical Huber objective and optimizer update. Settings match the discovery Huber champion: batch 64, RAdam with decoupled weight decay 0.0001, constant learning rate 0.0005, gradient norm limit 200, 0.5-yard Huber delta, temporal decay 0.03 and EMA decay 0.9995 beginning at pass 31. Data order is shuffled under seed 0 with incomplete final minibatches dropped. Each fold commits the live weights, optimizer, EMA and random states at every completed pass, replacing its preceding complete state. Nonfinite losses or gradient norms and unexpected skipped updates fail the run. The held-out dataset is first constructed for evaluation after the final state has been committed. There is no validation-driven checkpoint choice or early stopping. [Frozen full-data reference recipe](../discovery_20261127_plan.json)

The three fits require **46,800** full-size training updates in total, versus 23,520 for one 120-pass fit on 12,544 plays. This estimate covers training updates only. Fixed-pass scoring runs once per fold on CPU. CPU-set allocation, detached launch and ongoing supervision belong to the coordinator. Run each command from the same immutable project release, keeping the specified source, cache, raw files and normalization contracts accessible. `RUN_ROOT` can be an absolute path outside the checkout on the authorized storage. Per-fold output must be fresh for an initial launch.

```bash
# Per-fold command template. The supervisor sets FOLD=1, 2 or 3, a disjoint
# CPUSET, THREADS (the number of compute threads), and an absolute RUN_ROOT.
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts \
  OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS=1 \
  taskset -c "$CPUSET" .venv-neural/bin/python -u research/crossfit_champion/crossfit.py fit \
  --fold "$FOLD" --device cpu --threads "$THREADS" --workers 0 --output "$RUN_ROOT/fold_$FOLD"

# After all three production receipts exist, run once from the same release.
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-neural/bin/python research/crossfit_champion/crossfit.py merge \
  --runs "$RUN_ROOT/fold_1" "$RUN_ROOT/fold_2" "$RUN_ROOT/fold_3" --output "$RUN_ROOT/merged"
```

CPU execution needs no cuBLAS configuration. For a later separately scheduled single-GPU fold on a remote host, the equivalent command is `env CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -u research/crossfit_champion/crossfit.py fit --fold "$FOLD" --device cuda:0 --threads 2 --workers 0 --output "$RUN_ROOT/fold_$FOLD"`. GPU execution has not been tested in this work. A per-run filesystem lock prevents concurrent fits using the same output directory. For an interrupted, unpublished fold, `--resume` on its original command verifies run identity and restores the last complete state. Keep all runtime and source arguments identical. Preserve the final state directories through merge.

## Consumer contract and interpretation

`fit` publishes `predictions.parquet`, `identity.json`, `normalization.json`, `training_state/latest.json` and `receipt.json`. The receipt binds the final pass, fold, fit/held play fingerprints, normalization, prediction file and source checkpoint via the run identity and state hashes. `merge` verifies all three completed folds, final state hashes and identities, fold-specific scalers, original retained raw rows, duplicate-free keys, finite positions and independently recomputed fold scores. The final directory containing `teacher.parquet` and `receipt.json` appears only after all checks pass.

The merged Parquet columns are `game_id, play_id, nfl_id, frame_id, week, fold, pred_x, pred_y`. Join on the first four integer keys with one-to-one validation. Coordinates are absolute yards in the **original play direction**, after undoing direction normalization. True coordinates live in a separate raw-label table. A downstream residual in yards is `(raw_x - pred_x, raw_y - pred_y)`. The predictions for each game exclude that game from both the teacher fit and all fitted normalization statistics. The previous full-training teacher had already seen each downstream training game, which can make its residuals artificially easy or unrepresentative at inference. These teachers also train on fewer games than the eventual all-data teacher, so deployment residuals can have a different distribution. Distillation should use out-of-game predictions as fixed training targets. Evaluating a learned correction on the same rows used to fit it still requires an independent assessment design. In a nested evaluation, upstream teachers generating **meta-training** features must also exclude the outer evaluation games, or those games can influence downstream model fitting indirectly.

## Acceptance and reproduction

The real CPU smoke used 128 fitting plays from fold 1's allowed games, seed 0, the full Champion, batch 64, two CPU compute threads, no loader workers and four optimizer/EMA updates. Smoke EMA began at pass 1 to exercise the export path. The freshly loaded pass-2 EMA predicted all **1,264 keys from 37 retained plays** in game `2023091000`. The score calculated using original week-1 CSV labels and the cached-coordinate score both equal 3.8591825120706127 yards. This number is an execution check. The final scorer reproduced the same Parquet bytes from the saved state after additional production merge checks were added. [Real smoke receipt and code versions](smoke_acceptance.json) · [Keyed smoke predictions](smoke_predictions.parquet) · [Training log](logs/smoke.log)

Eleven CPU checks passed in 11.09 seconds with one math thread. Checks include all three fitted contracts, rejection of held-out data access during normalization, the full 498,849-key merge using artificial forecasts, and failures for smoke data, duplicate folds, contamination of fit membership, incorrect pass, corrupt checkpoint and substituted keys. The assembly fixture exercises the production row universe without doing production training. The initial test invocation had a missing parent temporary directory. Creating it resolved all seven setup errors. [Tests](test_crossfit.py) · [Passing log](logs/tests_final.log)

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-neural/bin/python research/crossfit_champion/crossfit.py freeze
# Optional verification of the distributed fold-only sidecars, one command per fold.
.venv-neural/bin/python research/crossfit_champion/crossfit.py prepare --fold 1
.venv-neural/bin/python research/crossfit_champion/crossfit.py prepare --fold 2
.venv-neural/bin/python research/crossfit_champion/crossfit.py prepare --fold 3
mkdir -p research/crossfit_champion/.tmp
.venv-neural/bin/python -m pytest -q -p no:cacheprovider \
  --basetemp=research/crossfit_champion/.tmp/tests research/crossfit_champion/test_crossfit.py
# For a fresh smoke output, use the full fit command with --smoke --threads 2.
```

Frozen code SHA-256 is `580a47519beacd33422fd5916b2b8b8abf663c343ec7a2b639816353e403589e` for `crossfit.py` and `b9a5496aea36943e16371d5a812671968e69ad1dbb52dbe464a4db5e8109e4fa` for `folds.py`. Canonical manifest SHA-256 is `f6aa0af6f61392ab54947e4b3f1f1dc22cafd9afdbae821743553fece7caf42d`. Each run additionally records the common training dependencies and their SHA-256 hashes.
