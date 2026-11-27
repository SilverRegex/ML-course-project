# Estimating release motion from tracking-provider measurements

**Retain the frozen champion for this comparison.** Adding the full release observer to its proposal raised development RMSE from 0.479033 to 0.485462 yards. The full observer raised RMSE by 0.005321 yards relative to the positions observer (paired whole-game 95% interval +0.002641 to +0.007787). Adding scalar acceleration and its derived discrepancies to the speed/direction/facing arm raised RMSE by 0.004492 yards (+0.001438 to +0.007618). That addition improved six of 32 games. [Pre-fit protocol](protocol.md) · [Scores and all paired intervals](result.json)

| Original-yard trajectory RMSE | Requested rows | Frozen champion | Recent positions | Positions + speed, direction, facing | Full including scalar acceleration |
|---|---:|---:|---:|---:|---:|
| All | 62,758 | **0.479033** | 0.480142 | 0.480971 | 0.485462 |
| Late defenders, frames 11+ | 12,532 | 0.957043 | **0.956763** | 0.956881 | 0.965428 |
| Targeted receivers | 17,966 | **0.335007** | 0.340631 | 0.344232 | 0.348515 |
| All players, frames 5+ | 42,606 | **0.580860** | 0.582203 | 0.583196 | 0.588644 |

For late defenders the full observer increased RMSE over positions alone by 0.008665 yards (+0.002973 to +0.014134). The positions-to-full comparison also worsened in each development week. Intervals resample all rows of each sampled game, with 2,000 paired percentile draws and seed 0. These are repeatedly inspected development weeks 17–18, with 1,559 plays, 5,038 requested tracks and 32 games. [Per-game squared-error sums](games.csv)

## Which motion signals transferred?

| Held-out state error, lower is better | Tracks | Training constant | Positions | Positions + speed, direction, facing | Full |
|---|---:|---:|---:|---:|---:|
| Along-heading acceleration RMSE (yd/s²) | 5,038 | 2.6055 | 0.6948 | **0.6331** | 0.6757 |
| Signed turn-rate RMSE (rad/s) | 4,969 | 1.1372 | **0.5467** | 0.5536 | 0.5550 |
| Chord reliability, Brier score | 5,038 | 0.20406 | 0.06155 | 0.05310 | **0.05219** |

Reported speed/direction/facing improved acceleration RMSE over positions by 0.06171 yd/s² (paired 95% interval +0.04131 to +0.08130) and reliability Brier score by 0.00845 (+0.00608 to +0.01094). Adding scalar acceleration worsened acceleration RMSE by 0.04262 yd/s² (+0.02976 to +0.05637). Its extra reliability gain was 0.00090 (−0.00148 to +0.00330). The turn-rate interval also spans zero. Thus there is held-out information about the continuation of short-term motion, but the fixed smooth readout translated it into worse point forecasts. The comparison isolates the addition of `a` and its six window summaries to this observer, with one seed and one fixed training budget.

## Measurement and controls

Every arm conditions on the same seed-0 pass-120 Huber champion forecast, role, horizon and supplied landing geometry. The positions arm's added tracking inputs derive only from positions. The shared champion proposal already incorporates speed, direction and facing. Release features compare position chords over one, three and six intervals with previous chords and with reported motion. Interval discrepancies capture disagreement between measured velocity and finite differences. The acceleration arm also sees the provider's scalar `a` at release, window means and discrepancies against the magnitude of velocity change. The model handles it as a magnitude measurement. [Release inputs and field definitions](features.json)

The three supervised state outputs estimate (i) acceleration along the release chord heading, (ii) signed turn rate and (iii) the probability that extrapolating the last 0.3-second position chord lands within 0.35 yards of the actual position at 0.4 seconds. The first two targets use the future 0.2–0.4 s chord and a 0.45 s separation between chord midpoints. Both chord speeds must exceed 0.5 yd/s for the angular target. Original in-flight coordinates enter only supervision and scoring. The predicted states and release representation determine three smooth coefficients per axis. The correction starts at zero and extends across every requested frame. [Model](model.py) · [Data and state definitions](data.py)

All three heads fitted 498,849 physical-coordinate rows on 40,981 tracks in 12,544 training plays across 240 games, weeks 1–16. The frozen champion had also trained on these games. Each arm used all 57 allocated inputs with missing feature groups masked to zero, 8,475 parameters, the same initialization, the same 20 passes and the same 3,220 optimizer updates. The arms had 31, 50 and 57 available columns. Training-only standardization and minibatch-order digests are recorded. Each model used a single CPU math thread and all three fits ran concurrently. The code evaluates exactly the full trajectory squared-error objective via per-track sufficient statistics, omitting its parameter-independent additive constant. Each final checkpoint regenerated its saved predictions exactly. Per-game error totals independently reproduced all six pooled confidence intervals. [Fit receipts](fits.json) · [Verification](verification.json)

## Relation to previous tests

The boundary-velocity probe uses a fixed cubic correction with support on frames 1–4, driven by observed velocity and the first champion-predicted secant. The older-history endpoint pilot provided measured defender/receiver kinematics to both arms and tested the tracking prefix. The in-flight transition pilot tested recurrent state supervision. The current controlled comparison isolates provider kinematics and scalar acceleration on every requested trajectory frame. [Earlier boundary probe](../../scripts/probe_boundary_velocity.py) · [Older-history pilot](../older_history/protocol.md) · [In-flight transition pilot](../flight_transitions/protocol.md)

## Reproduction

From the repository root, use the existing checksum-pinned `runtime/champion_formation` proposal and training-target archives. Training and scoring are separate processes. The feature build reads only raw input CSVs and retained split membership. The fit reads the training labels and writes complete development forecasts and state estimates before the scoring process opens the development labels. The new experiment uses about 24.2 MB of storage, including three reloadable heads and all keyed predictions.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-neural/bin/python research/release_state_observer/data.py
.venv-neural/bin/python research/release_state_observer/fit.py
.venv-neural/bin/python research/release_state_observer/score.py
.venv-neural/bin/python research/release_state_observer/verify.py
```
