# Averaging game-fold champions on the temporal development split

**Averaging models trained on subsets did not beat one model trained on all 240 games.** On all 62,758 raw development rows from weeks 17–18 (1,559 plays, 32 games), the equal mean of the three 160-game Huber models scored **0.490090 yards**. Including the full 240-game Huber as a fourth equally weighted member improved that to **0.485592**; the full Huber alone scored **0.479033**. Every member used seed 0 and its own training-only normalization and fixed pass-120 EMA. All three subset models were also individually worse than the full model on this split. Keep training on all available fitting games for the registered multi-seed comparison. [Scores and identities](fixed_final/result.json) · [Per-game coordinate-error sums](fixed_final/games.csv) · [Frozen protocol](protocol.md)

Versus full Huber, the three-member mean gained **−0.011057 yards** (paired 95% interval **[−0.014630, −0.007516]**, 4/32 games won); the four-member mean gained **−0.006558** (**[−0.009221, −0.003972]**, 6/32). Giving each member equal weight recovered 0.004252 yd² of coordinate MSE relative to the average *member* MSE of the three folds, but this did not offset the smaller fitting population and lower number of updates per member. Nothing here tests averaging several full-data seeds. The callback completed and the frozen forecasts are under `runtime/game_bagging/final/`.

## Verified fitting population

| Fold champion | Fitting games | Fitting plays | Requested fitting rows | Held-out training games | Development games seen during fitting or normalization |
|---|---:|---:|---:|---:|---:|
| Fold 1 | 160 | 8,373 | 333,207 | 80 | 0 |
| Fold 2 | 160 | 8,403 | 332,623 | 80 | 0 |
| Fold 3 | 160 | 8,312 | 331,868 | 80 | 0 |

All 240 training games are from 2023 weeks 1–16. Each appears in two fitting bags and one held-out partition. Each pair of bags shares 80 games. The audit checked the training and held-out play key hashes, the run identities and their exact source checksums. It reconstructed **all three complete normalization contracts**, including input statistics and displacement/auxiliary target statistics, from dictionaries containing only each complement's fitting plays. The resulting contracts equaled the immutable training artifacts. The 32 games and 1,559 plays from weeks 17–18 are disjoint from every fitting set. Recomputing the contracts and checking the raw training keys took 50.4 seconds with two CPU cores. [Normalization audit](normalization_audit.json) · [Producer's fixed folds](../crossfit_champion/game_folds.json)

## Post-merge evaluation

The consumer has its own PID, output directory and process locks. It reads the producer artifacts in place. After the supervisor reports completion, it verifies the merged forecast hash, all 498,849 original training keys, all three fold receipts, per-fold out-of-fold forecasts and raw scores, exact optimizer/EMA counts, training-state hashes and the immutable pass-120 EMA identities. It then uses each member's normalizer to encode release observations and decode original-field coordinates. No normalization or checkpoint is shared across fold fits. The full 240-game Huber model is replayed with its own contract and checked against its published raw-key CPU replay.

The locked forecast table contains each fold champion, full Huber, the fixed three-fold mean and the fixed four-way mean. The last two are arithmetic averages in physical yards across already-aligned player/frame keys. The callback scores the original weekly CSVs after writing the forecasts. It reports all six pooled RMSEs on 62,758 rows, nine paired game contrasts (2,000 resamples, seed 0), week/role/late slices, pairwise forecast disagreement and the MSE diversity decomposition. Training on 160 games changes the individual fits’ sample size; inference requires three full forwards for the fold mean and four for the other mean. The callback records separate forward and input-to-output times for each model. The prespecified analysis selects no member or blend weight from development outcomes. [Scoring code](score.py)

The real end-to-end readiness check used the published pass-2 smoke checkpoint on 37 plays from one week-1 training game. It reproduced all 1,264 keys with maximum original-coordinate difference 1.42 × 10⁻¹⁴ yards. A separate synthetic fixture exercised both fixed means, six pairwise disagreements, two diversity decompositions and all nine game-bootstrap comparisons. An independent computation reproduced its scores and intervals within 2.23 × 10⁻¹⁶. [Training-game smoke receipt](smoke.json) · [Scoring check](scoring_check.json)

## Reproduction and outputs

The detached consumer runs `research/game_bagging/after_merge.py` every 60 seconds until the verified merge can be scored. Its affinity is restricted to local CPUs 158–159, outside the producer's reservations. The heartbeat goes to `runtime/game_bagging/status.json`; the post-merge execution log goes to `runtime/game_bagging/score.log`. It atomically publishes `runtime/game_bagging/final/{forecasts.parquet,games.csv,result.json}`. Live fold checkpoints remain in the producer directory; the study only writes its own small tables and receipts. The scoring command is idempotent after publication.

From the repository root, reproduce the readiness checks into the terminal or a new file. After a completed merge, the final command scores the fixed members or verifies the existing score receipt.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
.venv-neural/bin/python -Bu research/game_bagging/audit.py --recompute
.venv-neural/bin/python -Bu research/game_bagging/score.py --smoke
.venv-neural/bin/python -Bu research/game_bagging/check_scoring.py
.venv-neural/bin/python -Bu research/game_bagging/score.py
```
