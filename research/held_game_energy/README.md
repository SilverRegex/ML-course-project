# Four-path energy forecasts on held NFL games

**The distributional improvement held across all 240 unseen games. The coordinate RMSE improvement was inconclusive.** Each game was scored once by a plain Huber teacher and two matched four-path heads fitted only on the other 160 games. Compared with training the same head on the mean's squared error, per-player energy training reduced the whole-trajectory marginal energy score by **0.015254 yards**, paired 95% interval **[0.014604, 0.015925]** (240/240 games improved). Its expected trajectory improved coordinate RMSE by **0.000663 yards**, interval **[−0.000941, +0.002319]** (146/240 games improved). This supports the four-path distributional forecast under its own proper score. It does not establish a lower competition RMSE. [Full results](result.json) · [Independent raw replay](verification.json)

| Fixed forecast | Marginal trajectory energy, yards (lower is better) | RMSE, all coordinates | RMSE, defenders after 1 s |
|---|---:|---:|---:|
| Unmodified Huber teacher | 0.326296 | 0.499173 | 1.015465 |
| Four paths trained on squared error of their mean | 0.262420 | 0.498271 | 1.014138 |
| Four paths trained on marginal energy | **0.247166** | **0.497608** | **1.013377** |

The held predictions cover 498,849 player-frames, 40,981 tracks and 12,544 plays across training weeks 1–16. Each fold used a frozen seed-0 pass-120 teacher, training-only scales, and two identical seed-37 heads trained for eight passes. All 240 games enter the overall comparison without duplicating a game across folds. These results concern the plain Huber teachers; the full role/corridor model on weeks 17–18 is a different experiment. Per-game totals are available for [coordinates](point_games.csv) and [marginal energy](energy_games.csv).

## What this measures

Each comparison uses its fold's **plain Huber Champion**, fixed final EMA and normalization from the 160 fitting games. The baselines are the same-fold native trajectory and the probability-weighted mean of a four-path head fitted by coordinate MSE. The treatment fits the same architecture by per-player marginal energy score. The point metric is pooled original-yard coordinate RMSE; the distribution metric weights each requested player's whole-trajectory marginal energy by its coordinate count. Positive gain means lower error for the candidate. The registered primary comparison is player-energy vs. MSE on marginal energy. The point estimates and intervals answer a separate accuracy question. This experiment covers weeks 1–16 and a plain backbone. The 0.472960 development candidate uses a different role-specialized backbone and corridor readout. [Frozen protocol](protocol.md)

| Held fold | Fit games | Held games | Fit plays | Held plays | Held player-frame rows | Updates per production head |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 80 | 8,373 | 4,171 | 165,642 | 1,048 |
| 2 | 160 | 80 | 8,403 | 4,141 | 166,226 | 1,056 |
| 3 | 160 | 80 | 8,312 | 4,232 | 166,981 | 1,040 |

The CPU preflight reconstructed requested keys from the raw weekly tracking inputs and checked their exact equality with the 498,849 retained raw output keys. It verified all three teacher identities, normalization sidecars and complement memberships, with each of the 240 games held once. The registered eight-pass, batch-64 head fits use the last partial minibatch in each fold. [Membership and key verification](preflight.json)

## End-to-end smoke

Using the existing two-pass fold-1 smoke teacher and its own normalization, the consumer fitted each head on 128 allowed plays (4,762 requested rows; two optimizer updates per head), then ran observation-only inference on all 37 retained plays in one disjoint held game. The forecast process used a Linux Landlock file-read allowlist and confirmed that the raw label file and future-containing feature cache were inaccessible. All 1,264 held keys matched. The raw-input native replay agreed with the smoke teacher's archived positions to 1.43e−14 yards per coordinate. A separate implementation rederived whole-trajectory marginal energies, raw point errors and game intervals for the 115 players-across-plays. This is an execution check on one game. [Smoke receipt](smoke.json) · [Independent replay](smoke_verification.json) · [Sealed smoke forecasts](../../runtime/held_game_energy/smoke/release/seal.json)

## Production artifacts

The consumer uses four CPU cores (60–63) and processes the folds sequentially. Head-fitting arrays stay in memory. Each fold under `runtime/held_game_energy/production/` receives its two small fitted heads, keyed point forecasts, scene probabilities, four path offsets and seal. The consumer verifies each full pass-120 state and EMA update count against the producer's original receipt and reconciles the merged Parquet with the three fold tables. Within each fold the weekly reader filters raw CSV bytes by eligible game/play key before parsing coordinate fields. Head fitting receives only the fitting roster; held inference receives the held release inputs and sealed heads.

The [independent verifier](verify.py) reproduced the point and marginal scores and the paired intervals from the raw labels and sealed paths to within 2.17e−16 yards. Intervals use 2,000 paired whole-game draws, seed 0. [Training and sealing](pilot.py) · [Scoring](score.py) · [Final heartbeat](../../runtime/held_game_energy/status.json)
