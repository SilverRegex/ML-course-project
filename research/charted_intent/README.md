# Charted coverage and receiver route at late defender endpoints

**Defer training a pre-pass intent predictor for these labels.** Giving the endpoint model both post-play chart labels reduced held-out coordinate RMSE by **0.0020 yards**, from 1.6925 to 1.6905. The paired 95% game interval was **−0.0030 to +0.0070 yards**, and three of five folds improved. The prespecified evidence threshold required a positive lower bound and improvement in at least four folds. The result concerns the incremental value of these two chart concepts given the existing geometry and this estimator. It leaves the value of individual defender assignments and richer tactical supervision open. [Frozen protocol](protocol.md) · [Full results](result.json)

| Features added to release geometry | Pooled RMSE, yards | Gain vs geometry, yards | Paired 95% game interval, yards |
|---|---:|---:|---:|
| Geometry alone | 1.69247 | — | — |
| Primary receiver route | 1.69443 | −0.00196 | [−0.00705, +0.00300] |
| Defensive coverage type and man/zone | 1.69133 | +0.00114 | [−0.00364, +0.00609] |
| Route and coverage together | 1.69048 | +0.00199 | [−0.00300, +0.00699] |
| Route and coverage shuffled within game | 1.69362 | −0.00115 | [−0.00494, +0.00282] |

The comparison pooled 10,947 defender endpoints from 7,485 tracks on 2,398 plays across 240 games in 2023 weeks 1–16. The joint gain was +0.00290 yards at 1.5 seconds (7,485 endpoints) and +0.00081 at 2.0 seconds (3,462 endpoints). Geometry plus both labels won 123 of 240 games. Restricting the comparison to the 10,812 endpoint rows with all three chart fields gave a gain of +0.00130 yards [−0.00367, +0.00625]. Correctly matched charts beat within-game shuffled charts by +0.00314 yards [−0.00207, +0.00831]. [Endpoint and fold results](result.json) · [Keyed out-of-fold forecasts](oof_predictions.parquet)

## Availability, joins and leakage

The canonical asset is the nflverse 2023 **play-by-play participation** parquet. The nflreadr loader documents **FTN Data via nflverse** as the source from 2023 and says the data arrive after all postseason games. It licenses the data under **CC BY-SA 4.0**. The annual parquet is 4,700,238 bytes and its SHA-256 matches the GitHub release digest. The raw download is kept in `runtime/charted_intent`. Charting-derived data in this study retain CC BY-SA 4.0. Modifications include selecting plays, encoding three categories, and aggregating counts and results. [Official loader and attribution](https://nflreadr.nflverse.com/reference/load_participation.html) · [Canonical release](https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation) · [License](https://creativecommons.org/licenses/by-sa/4.0/) · [Source receipt](source.json)

All 12,544 retained training plays had exactly one match on legacy NFL game ID and play ID, including all 2,398 plays with eligible endpoints. The nflverse game identifier independently confirmed season, week and one-to-one game mapping. On the full roster, 59 plays lacked a route and 28 lacked both coverage fields. All three fields were present for 12,465 plays. In the endpoint cohort, 23 lacked a route, 11 lacked coverage and 2,365 had all fields. Missing categories were encoded as zeros and those plays remained in every arm. The scoring population stays within retained weeks 1–16. [Weekly coverage and category counts](result.json)

`route` describes the **primary receiver’s** charted path and carries no receiver ID. `defense_coverage_type` and `defense_man_zone_type` describe the **whole defense** and carry no per-defender assignments. These annotations can reflect how the play unfolded after release. Their only use here was an offline oracle given access to the labels for its held-out games. The loader selected three chart columns and identifiers for joining. The model received geometry and the specified encodings. Play IDs, game IDs, weeks, players, pressure, time to throw, air yards and other participation columns did not enter the estimator. [Official field definitions](https://nflreadr.nflverse.com/articles/dictionary_participation.html) · [Join and model code](screen.py)

## Comparison and reproduction

The geometry control used the 195 release-time features from the existing older-history study. This experiment adds external charting to that control. Each arm used separate x/y regressions for each endpoint, the same constant-velocity anchor, and the original five disjoint 48-game folds. Gradient boosting used 180 iterations, learning rate 0.065, 23 leaves, minimum leaf size 30, L2 penalty 3, 127 bins and seed 31. A shuffle moved the complete chart tuple between eligible plays within each game, using seed sequence `[20261127, game_id]`. Paired intervals use 3,000 whole-game resamples with seed 427. All 100 fits together took 15.1 wall seconds with 16 CPU processes and one numerical thread each. Every geometry-control prediction exactly reproduced its archived coordinate. [Estimator and geometry](../older_history/screen.py) · [Protocol](protocol.md)

From the repository root, download the public asset, verify its bytes and run the screen. Use an existing `.venv-neural` and the pinned training CSVs. On a fresh checkout the script reconstructs missing geometry tables inside `runtime/charted_intent`. For a repeat run choose another fresh output directory with `--output`. The final command rereads raw weekly endpoint labels and independently checks player/frame membership, folds, missing charts, scores and game wins.

The independent replay matched all 10,947 endpoint keys and raw labels, every whole-game assignment and each comparison’s game-win count. Its largest absolute discrepancy across the reported RMSEs, pooled gains and fold gains was 4.45 × 10⁻¹⁶ yards. [Verification receipt](verification.json) · [Fit log](fit.log)

```bash
mkdir -p runtime/charted_intent
curl --fail --location --silent --show-error \
  https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_2023.parquet \
  --output runtime/charted_intent/participation_2023.parquet
echo 'b157736972248e6f71e0c5ad6c1010b71375a500a63944dc4956c65de263e5a6  runtime/charted_intent/participation_2023.parquet' | sha256sum --check
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python -u research/charted_intent/screen.py > runtime/charted_intent/screen.log
.venv-neural/bin/python research/charted_intent/verify.py > runtime/charted_intent/verification.json
```
