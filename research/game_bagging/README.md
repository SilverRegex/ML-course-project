# Averaging game-fold champions on the temporal development split

**The study is ready and its one-shot local CPU callback is live.** At attachment, the three frozen producer folds had committed passes 49, 45 and 46 of 120. The callback waits for the supervisor's completed merge before loading any production EMA or generating any forecast on weeks 17–18. The live heartbeat and the eventual result are under `runtime/game_bagging/`. [Live status](../../runtime/game_bagging/status.json) · [Verified attachment](readiness.json) · [Frozen protocol](protocol.md)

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
