# Player identity, position and size at late endpoints

Adding measured size and a context-dependent player-ID correction to the position-aware control **increased pooled endpoint RMSE from 1.57983 to 1.58978 yards**. The predeclared gain was **−0.00995 yards** (paired whole-game 95% interval **−0.01560 to −0.00458**). The correction lost in 143 of 240 games and all five outer folds. All four role-by-endpoint point estimates favored the position control. [Frozen protocol](protocol.md) · [Results](result.json)

| Endpoint | Player-frames | Recent motion | With position | With position and size | With position, size and player ID | Gain over position, yards (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Defender, 1.5 s | 7,485 | 1.41700 | 1.41918 | 1.41979 | 1.42971 | −0.01053 [−0.01594, −0.00536] |
| Defender, 2.0 s | 3,462 | 2.17172 | 2.17867 | 2.17399 | 2.18620 | −0.00753 [−0.02087, +0.00570] |
| Receiver, 1.5 s | 2,399 | 0.98240 | 0.98295 | 0.98016 | 0.99560 | −0.01265 [−0.01858, −0.00644] |
| Receiver, 2.0 s | 1,078 | 1.41850 | 1.42029 | 1.41887 | 1.43858 | −0.01829 [−0.03403, −0.00307] |
| **Pooled** | **14,424** | **1.57634** | **1.57983** | **1.57819** | **1.58978** | **−0.00995 [−0.01560, −0.00458]** |

The entries are pooled x/y coordinate RMSE against original physical endpoints. Each track reaching both endpoints contributes one row at each. Constant-velocity extrapolation scored 3.46939 yards on the pooled rows. All learned models predicted the residual from the same extrapolation. Uncertainty uses 3,000 paired whole-game resamples, seed 427, with each draw pooling its sampled coordinate errors and row counts. [Per-game sums](games.csv)

| Prespecified addition | Pooled gain, yards | Paired 95% interval | Games improved / 240 |
|---|---:|---:|---:|
| Position hierarchy over recent motion | −0.00349 | [−0.00788, +0.00083] | 120 |
| Height and weight over position | +0.00165 | [−0.00202, +0.00534] | 116 |
| Player ID over position and size | −0.01159 | [−0.01600, −0.00713] | 82 |
| All three additions over recent motion | −0.01344 | [−0.01971, −0.00726] | 89 |

The ID comparison uses exactly the same position-and-size forecast in both arms before adding the player correction. On 558 endpoints from players absent from the appropriate training cohort, the predictions were exactly equal. For 3,707 endpoints with 1–7 other-game training examples for that role, endpoint and player, the ID gain was −0.00647 yards [−0.01472, +0.00181]. On 10,159 endpoints with eight or more examples, the ID gain was −0.01446 yards [−0.01973, −0.00930]. The observed loss therefore persisted among the better-represented players. [Exposure results](result.json)

## Relation to the 0.45-yard target

Moving the fixed-pass Huber champion from 0.479033 to 0.450000 yards on weeks 17–18 requires **0.029033 yards lower full-trajectory RMSE**, equivalent to **0.026973 yd² less mean squared error per coordinate**, or 11.75%. The audit measured a **0.031531 yd² increase** in mean squared error per endpoint coordinate for the complete player model versus the position control. This fixed use of identity and size supplies no evidence of a gain toward that target. [Champion score](../weight_interpolation/result.json) · [Endpoint results](result.json)

For scale, the 14,424 scored endpoints make up only 2.89% of the 498,849 requested training player-frames. In an illustrative allocation using that row share, achieving the entire 0.026973 yd² budget through these two frames alone would require 0.933 yd² lower error per eligible coordinate. The full-trajectory reference uses a different split and a different model. Effects at other frames, with other identity representations or in a champion-trained decoder remain unmeasured.

## Cohort, controls and verification

We used the 12,544 retained plays in weeks 1–16. Of 28,437 requested defender tracks and 12,544 requested receiver tracks, 7,485 defenders and 2,399 receivers reached 1.5 seconds. All had sufficient observed history and a tracked counterpart. The resulting 9,884 tracks covered 2,399 plays and 832 distinct players. Height, weight and position were available for every eligible track. All 16 weekly raw input and output files were checked against their pinned hashes. [Cohort counts](table.json)

The motion control uses 195 covariates from the older-history audit, including the last 20 observed positions of the player and counterpart, their pre-release velocities, known request horizon and ball geometry. We reused the original defender inputs and held-out forecasts. For each receiver, the counterpart is the nearest observed defensive-coverage player at release. We applied the original feature builder with the receiver as the focal player and checked its physical labels against the raw output CSV. Position, measurements and ID refer to the focal player. [Table preparation](prepare.py) · [Earlier defender audit](../older_history/README.md)

Five fixed 48-game outer folds each supplied one held-out prediction per eligible endpoint. For each outer fold, the four remaining folds also supplied inner game-held-out residuals to fit the position and ID corrections. The nonlinear motion booster used fixed older-history settings. The position-only control included one-hot fine and broad positions in the booster and regularized role, position-family and fine-position residuals. Player-specific coefficients could depend on the signed release velocity and direction to the ball, and shrank toward the position-and-size forecast. The split tests transfer across held-out games within a season. Other-season and strictly chronological transfer require different evidence. [Fitting and scoring](audit.py)

Preparation took 34.6 seconds. The 260 fixed booster fits and scoring took 21.6 seconds of wall time with 20 local CPU workers and one numerical thread each. An independent raw replay verified all 14,424 endpoint keys, coordinates and player metadata, the game folds, other-game exposure counts, exact unseen-player fallback, all pooled RMSEs and all five paired intervals. The forecast parquet SHA-256 is `e4d2720877cd5f96fde8b7e64299993a57ef55edab73a1bfd39bbc82cf02dbd3`. [Verification](verification.json) · [Held-out forecasts](oof_predictions.parquet)

From the project root, use the pinned local older-history tables and training CSVs. `prepare.py` writes a rebuildable keyed input table under this directory.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python research/player_tendency/prepare.py
.venv-neural/bin/python research/player_tendency/audit.py
.venv-neural/bin/python research/player_tendency/verify.py
```
