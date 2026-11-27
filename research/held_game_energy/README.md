# Four-path energy forecasts on held NFL games

The detached CPU consumer is attached to the existing three-teacher producer. It checks the independently published merge, fits both heads for each fold, seals every held forecast, then scores and independently verifies the pooled results. The heartbeat records the producer's committed passes while waiting and the current subprocess and log during computation. The worker owns its output under `runtime/held_game_energy`. [Live status](../../runtime/held_game_energy/status.json) · [Launch receipt and source digests](../../runtime/held_game_energy/launch.json)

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

Upon completion, `research/held_game_energy/result.json` will contain pooled and per-fold RMSE, marginal energy, game wins, and paired 95% intervals from 2,000 whole-game bootstrap draws (seed 0). `verification.json` will contain an independent score replay; the live status marks completion only after this check. Per-game sufficient statistics stay beside the sealed production outputs. [Training and sealing](pilot.py) · [Scoring](score.py) · [Independent verification](verify.py) · [Detached consumer](watch.py)
