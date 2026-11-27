# Can detectable tracking failures explain the champion's late defender errors?

**The measured error budget was too small to take a tracking correction to development.** Giving the champion the exact future of every requested player on every flagged play would improve its in-sample pooled coordinate RMSE by at most **0.000833 yards**, below the predeclared **0.005-yard** threshold. This deliberately credits the hypothetical correction with every forecast error on the play, including errors unrelated to the flag. Under the frozen decision rule, the audit stopped after weeks 1–16. Weeks 17–18 stayed unopened and every training target remained in the denominator. [Protocol](protocol.md) · [Result](result.json)

The audit used seed-0, pass-120 Huber EMA forecasts at the actual release on the same 240 games used to train that model. All 12,544 retained plays and 498,849 requested player-frames matched the raw weekly output keys. Raw release positions matched the forecast anchors exactly. The original summed x/y squared error (SSE) was 192,891.08 yd² and pooled in-sample RMSE was 0.439700 yd. On this sample a 0.005-yard gain would require removing 4,361.94 yd². This training RMSE and its oracle ceilings do not measure progress on the 0.450000 development goal.

| Rows hypothetically predicted perfectly | Rows | Tracks | Plays | Removable SSE (yd²) | Maximum all-row RMSE gain (yd) |
|---|---:|---:|---:|---:|---:|
| Five flagged future intervals | 5 | 3 | 2 | 5.41 | 0.000006 |
| Entire requested tracks with a hard input or future flag | 85 | 5 | 4 | 98.69 | 0.000112 |
| Entire plays with any hard input-context or requested-track flag | 489 | 30 | 8 | 730.17 | 0.000833 |
| Entire requested tracks under the looser 1.2-yard step sensitivity | 153 | 9 | 8 | 783.80 | 0.000894 |

The gain calculation is `sqrt(SSE / (2*N)) - sqrt((SSE - flagged_SSE) / (2*N))`, always with `N=498849`. Even the broad play bound covers only 16.7% of the SSE reduction needed for the gate. Cross-checking with a direct raw-row replay that set flagged residuals to zero reproduced the three whole-track/play ceilings. [Verification](verification.json)

## Position, timing and sensor consistency

The release-window check covered all 154,064 observed player tracks, including context players, and 2,872,287 adjacent observed steps. At 10 Hz, reported speed and displacement-derived speed differed by a median of 0.073 yd/s (99th percentile 0.321 yd/s). Where both speeds were at least 2 yd/s, NFL direction measured clockwise from +y agreed with the step heading within 0.79° at the median and 4.89° at the 99th percentile over 2,072,461 steps. Body facing had a 58.97° median difference, consistent with players moving in directions other than where they face. After release, the source supplies x/y alone, so future step speeds use differences of consecutive coordinates, including the release-to-frame-1 interval.

Six observed tracks had a step above 1.5 yards in 0.1 s. Five future steps exceeded the same threshold, all after release frame 1, on three defenders in two week-13 plays. Two players jumped in the same frame on one play. The other play had three flagged steps on one defender. The largest step was 2.89 yards in 0.1 s. Those events are credible discontinuity candidates, even though their forecast errors were modest. No event met the declared fast jump-and-return or freeze-and-restart criteria. The longest run of identical positions in the future data was three intervals. Ordinary turns, field-boundary crossings and close player spacing did not trigger the hard flag. [Five keyed jumps](hard_future_steps.csv)

Within the retained raw data the input players shared contiguous frame IDs, output frames ran from 1 through the requested horizon, and there were no duplicate keys or missing x/y. To check for a hidden time offset despite valid keys, the audit projected the release-to-frame-1 movement onto a stable pre-release velocity. In 23,507 eligible fast tracks, the effective interval had median 0.1021 s, 99th percentile 0.1194 s and range 0.0435–0.1332 s. Of 3,584 plays with at least three eligible tracks, zero showed the predeclared coherent short/long clock signature. This measures moving-player consistency near release. It cannot establish a physical timestamp for every future frame.

## What does explain the tail in these data?

The 93,563 late defender rows (frames 11 onward) accounted for 146,567.91 yd², about 76.0% of all SSE. Median radial position error was 0.678 yd, the 99th percentile was 4.294 yd and the maximum was 12.683 yd. The worst 1% of late rows accounted for 22.2% of late SSE. Grouping errors by defender trajectory, the worst 1% of tracks accounted for 29.3% of late SSE. At frames 21–30, 14,363 rows carried 42.2% of late SSE. Only 466 rows lay beyond frame 30, contributing 2.35% of late SSE despite high average error. The longest requested horizon was 40 frames.

| Future frames | Late defender rows | Pooled coordinate RMSE (yd) | Maximum radial error (yd) |
|---|---:|---:|---:|
| 11–15 | 54,916 | 0.573 | 6.265 |
| 16–20 | 23,818 | 0.975 | 9.714 |
| 21–30 | 14,363 | 1.467 | 12.683 |
| 31–40 observed | 466 | 1.922 | 12.093 |

**Of 549 late defender rows with radial error ≥5 yd, 547 had three consecutive locally smooth steps, and none were on an affected play.** Here smooth means speed ≤13 yd/s, vector step change ≤0.15 yd per interval and heading change ≤30° when both successive speeds are at least 2 yd/s. The maximum error occurred at frame 29, when the actual defender moved 0.394 yards in the last interval and turned 5.68°. All 12 of the largest errors from distinct tracks had three smooth steps. No ≥5-yard late error lay on a track with four consecutive repeated nonzero vector increments or three frozen future intervals. The data are consistent with substantial forecast misses on physically plausible paths. Smoothness cannot detect all occlusions, smooth sensor interpolation or identity swaps, prove intent, or distinguish irreducible uncertainty from model error. [Largest errors with actual and predicted coordinates](largest_late_errors.csv) · [Additional proxy check](verification.json)

## Signals available when forecasting

A catastrophic track here means a requested defender with at least one radial miss ≥5 yards after the first second. There were 124 such tracks among 15,229 late defender trajectories (0.81%). The known horizon provided a strong risk signal for this *ever during the trajectory* definition, which gives long tracks more chances to exceed the threshold. Horizons ≥20 frames identified 113/124 cases (91.1% recall), but only 113/3,462 flagged tracks actually crossed five yards (3.26% precision). The horizon supplies neither the direction of a future miss nor evidence of sensor failure.

A nearest observed player within one yard at release identified 16/124 catastrophic tracks among 1,349 close tracks (1.19% precision). Proximity is a proxy for a difficult scene, not a direct occlusion measurement. None of the five late defender tracks on plays with a hard release-window anomaly suffered a catastrophic miss. Two late defender tracks had a recent reported-versus-measured speed discrepancy above 3 yd/s. One later exhibited a hard jump and neither suffered a ≥5-yard miss. These release observables did not identify a defect population large enough to justify a correction under the gate. [Signature denominators and error shares](result.json)

## Reproduction

From the repository root, the following commands rebuild the audit using four local CPU processes for raw-week extraction and one for pooling. They read training split membership and checksum-pinned source files. Generated tables and logs stay under `runtime/tracking_quality_ceiling/`. The independent verification reads original weekly outputs and proposals again, checks exact per-row SSE and jump membership, and recomputes the fixed-denominator oracle gains.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runtime/tracking_quality_ceiling
.venv-neural/bin/python -u research/tracking_quality_ceiling/audit.py > runtime/tracking_quality_ceiling/extraction.log 2>&1
.venv-neural/bin/python -u research/tracking_quality_ceiling/summarize.py > runtime/tracking_quality_ceiling/summary.log 2>&1
.venv-neural/bin/python research/tracking_quality_ceiling/verify.py
```
