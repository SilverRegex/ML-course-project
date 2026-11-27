# Does the observed defensive roster identify a useful historical unit tendency?

**Keep the frozen champion.** Across all 62,758 original weeks 17–18 player-frames, the roster-linked unit prior scored 0.497130 yards against 0.497084 for the pooled prior. The paired reduction in pooled coordinate RMSE was −0.000045 yards (95% interval −0.000491 to +0.000424). Roster matching beat the within-week shuffled control by +0.000398 yards (−0.000153 to +0.000946). Neither comparison establishes an incremental unit signal. The fixed 10% physical-prior blend materially worsened the champion. [Frozen protocol](protocol.md) · [Full results](results.json)

| Complete forecast | Overall RMSE (yd), 62,758 rows | Late-defender RMSE (yd), 12,532 rows |
|---|---:|---:|
| Frozen pass-120 seed-0 Huber champion | **0.479033** | **0.957043** |
| Champion + pooled no-team prior | 0.497084 | 0.998068 |
| Champion + roster-linked unit prior | 0.497130 | 0.998177 |
| Champion + shuffled-unit prior | 0.497528 | 0.999171 |

The three candidate paths use 90% champion and 10% prior for requested defenders. All 17,966 receiver rows use the champion directly. Late defenders are requested defender frames 11 onward. The unit forecast improved 15 of 32 games against the pooled forecast and 16 against the shuffled forecast. Its RMSE increase against the untouched champion was 0.018096 yards (+0.011413 to +0.025019). Each interval uses 2,000 paired whole-game bootstrap draws, seed 0. This was a single fixed blend on a previously inspected development split. [Weekly and role comparisons](results.json) · [Per-game error sums](games.csv)

## Training-only signal

The training screen predicted individual and collective defender paths directly from release velocity and the estimated collective response. Every fit used a complete prefix of earlier games. No champion predictions entered this screen or the donor estimates. The successive fit/score windows were weeks 1–4/5–8, 1–8/9–12 and 1–12/13–16. The roster-linked minus baseline **improvements** in individual late-defender RMSE against the pooled fit were −0.00147, −0.01018 and −0.00577 yards respectively.

| Held training response | Rows | Pooled RMSE | Roster-linked RMSE | Shuffled RMSE | Roster-linked gain vs. pooled (95% interval, yd) |
|---|---:|---:|---:|---:|---:|
| Individual late defenders | 70,796 | 2.731675 | 2.737466 | 2.744233 | −0.005791 [−0.013212, +0.001674] |
| Mean across requested defenders at a play/frame | 22,744 | 1.595924 | 1.605462 | 1.616768 | −0.009538 [−0.021171, +0.002147] |

The screens covered 176 held games. Individual late defenders gained +0.006767 yards over shuffled responses [−0.003836, +0.017517]. Performance against the pooled baseline failed the prespecified screen; the subsequent work was limited to the requested one-shot development comparison and verification. [Block scores, intervals, and fit-game identities](preflight.json)

## What was linked

Within each completed training game, defensive players observed together on a play connect their rosters. This recovered two separate defensive components in each of 240 games. Each unit/game contributes equal-weight sufficient statistics for predicting the collective departure from constant velocity of requested defenders, conditional on release velocity, receiver and landing geometry, and known horizon. A query compares its observed defensive roster with each historical game's components. A unique match requires at least three shared IDs and at least half of the query roster. The linked estimate shrinks toward the pooled response. Each matched component contributes its whole historical estimate, including plays involving other members. The shuffled control reassigns whole response summaries within their original training week while preserving the exact matched roster keys and their counts. The study tests an operational roster-based proxy. Actual coverage calls, named teams and player-specific coefficients were unavailable to the regression. [Estimator](core.py) · [Sealed bank receipt](seal.json)

Roster linkage itself had broad coverage. Of 1,559 development plays, 1,553 had a qualifying historical match. The median was 15 matched prior games, the mean was 13.53, and six plays fell back to the pooled fit. Neither the late-defender slice nor the pooled score benefited materially from the unit weights. The substantial error increase shared by all three blends is distinct from the much smaller differences among the priors. [Query receipt](forecast_receipt.json)

## Chronological use and verification

At deployment a play needs only its own pre-release observations, request metadata, the supplied landing location and the frozen champion proposal. Both evaluation weeks used the identical weeks 1–16 bank. The matched, shuffled and pooled estimates for a query draw exclusively from completed training games earlier than its week. The final bank contains 480 unit/game summaries based on 11,539 plays with requested defenders. Scores from a rolling production update would require a separate evaluation with the appropriate data-availability delay. In a new season, turnover or a sparse roster can reduce match coverage and trigger the pooled fallback.

The independent verifier reconstructed the bank for each training cutoff using only the earlier raw training outcomes and cached release rosters, then checked roster components by an alternative merging algorithm. It recomputed every assignment and checked source-game identity and week for all three training blocks (61,410 historical links, plus their shuffled counterparts) and all development plays (21,087 links, plus their shuffled counterparts). Every query used a distinct game from every donor. Reverse-order serving reproduced every development defender forecast exactly. A separate raw-label join covered every requested week 17–18 key. The whole-game error sums reproduce the intervals. [Verification](verification.json) · [Frozen development forecasts](../../runtime/unit_playbook/predictions.parquet)

From the project root, run the following commands in order. They use the cached release inputs, retained split, original weekly CSVs and pinned champion proposal archive. Fit and prediction run independently of the development scoring process. The work used local CPU affinity limited to four cores, single-threaded numerical libraries, and about 6.6 MB across the assigned directories.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 20-23 .venv-neural/bin/python research/unit_playbook/train.py
taskset -c 20-23 .venv-neural/bin/python research/unit_playbook/forecast.py
taskset -c 20-23 .venv-neural/bin/python research/unit_playbook/score.py
taskset -c 20-23 .venv-neural/bin/python research/unit_playbook/verify.py
```
