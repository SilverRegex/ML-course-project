# One-match soccer motion pretraining on NFL forecasts

**Keep NFL-only motion pretraining for this configuration.** On the 62,758 original weeks 17–18 NFL development rows, the encoder pretrained with one soccer match scored 0.477833 yards of pooled coordinate RMSE. The equal-update NFL-only control scored 0.477670 yards. The estimated reduction attributable to adding soccer was −0.000163 yards (paired whole-game 95% interval −0.000884 to +0.000595), with 12 of 32 games improved. The frozen champion scored 0.479033 yards. Both heads' gains over the original champion had intervals spanning zero. The predeclared confirmation rule was unmet. [Frozen design](protocol.md) · [Full scores and paired intervals](result.json)

| NFL development requests | Rows | Frozen champion | NFL-only pretraining | Mixed pretraining | Mixed gain vs. NFL only (95% interval), yards |
|---|---:|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.477670 | 0.477833 | −0.000163 [−0.000884, +0.000595] |
| All defenders | 44,792 | 0.525832 | 0.523884 | 0.524327 | −0.000443 [−0.001295, +0.000449] |
| Defender frames 11 onward | 12,532 | 0.957043 | 0.953337 | 0.954283 | −0.000946 [−0.002638, +0.000774] |
| Targeted receivers | 17,966 | 0.335007 | 0.335816 | 0.334903 | +0.000913 [−0.000020, +0.001757] |
| Week 17 | 33,076 | 0.477092 | 0.474168 | 0.474181 | −0.000013 [−0.001041, +0.001085] |
| Week 18 | 29,682 | 0.481187 | 0.481542 | 0.481871 | −0.000329 [−0.001316, +0.000757] |

All measures use original field yards. The intervals use 2,000 paired resamples of entire games with replacement, seed 0. On the full development set, the mixed head's reduction against the frozen champion was +0.001200 yards [−0.000298, +0.002881]. For NFL-only pretraining it was +0.001363 yards [−0.000157, +0.002950]. This is one initialization, one soccer match, a fixed 50% replacement of NFL pretraining draws, and a previously inspected NFL development split. It measures that substitution under a fixed compute budget. [Per-game squared-error sums](games.csv)

## Data and attribution

The sole external match was Fortuna Düsseldorf–SSV Jahn Regensburg, 26 August 2022, match ID `DFL-MAT-J03WOH`. Manuel Bassek, Robert Rein, Hendrik Weber and Daniel Memmert published the DFL-authorized dataset *An integrated dataset of spatiotemporal and event data in elite soccer* (2025). The versioned Figshare dataset is CC BY 4.0. This pilot extracted one match's player coordinates and ball-in-play status, converted meters to yards, resampled the tracking and derived motion windows. The source data and derived match archive carry this attribution. [Dataset DOI](https://doi.org/10.6084/m9.figshare.28196177.v1) · [Methods](https://doi.org/10.1038/s41597-025-04505-y) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Acquisition receipt](source.json)

Eight workers retrieved 88 public HTTP ranges, with 348,945,715 bytes of file payload and zero retries. Streaming XML parsing and the full-file MD5 check covered both halves. The archive contained 56 entity/half blocks, including one ball block per half and player substitutions. The compressed derived match replaced the temporary compressed transport ranges. Acquisition and parsing took 80.95 seconds. All permanent additions across the two assigned directories use about 20.2 MB. [Download log](../../runtime/cross_sport_transfer/download.log) · [Payload ledger](../../runtime/cross_sport_transfer/network.json)

## Training and verification

Each source example gives one second of focal-player and nearest-neighbor motion up to the origin. Soccer positions were divided by 0.9144 to convert meters to yards. The 10 Hz grid used exact observations and midpoints of adjacent 25 Hz samples, with origins placed at an actual 25 Hz frame. Missing data invalidate the affected track window. Selection across the future interval uses only ball-in-play status and label completeness. The encoder sees pre-origin player motion, neighbor offsets and availability masks. Actual subsequent recorded positions supervise focal displacement at 0.3, 0.7 and 1.2 seconds. Source capture and smoothing are those of the provider. Ball, receiver, team and NFL-role semantics are absent from the source encoder.

The source populations were 60,610 overlapping soccer windows from 2,755 in-play origins and 262,763 NFL windows from 21,286 pre-pass origins in NFL training weeks 1–16. Focal players can recur, so the soccer windows are dependent observations of one match. Each encoder trained for 1,000 updates of 256 draws. Both arms shared the same 128 NFL examples in each batch. The other 128 came from soccer or from NFL training history. Each frozen encoder fed an identically initialized release-time residual head. Both NFL heads used the same 498,849 requested rows, 40,981 player trajectories and 12,544 plays, with eight passes and 1,288 optimizer updates apiece. Both received actual NFL release context and a frozen Huber champion forecast. The head trained on in-sample champion training predictions. Fits ran concurrently on local CPUs, one math thread per arm. Input preparation took 24.91 seconds, and the combined fit pipeline including preparation, checkpoint reload and forecast publication took 29.27 seconds. [Fit receipts](fits.json) · [Training source](fit.py)

After predictions were frozen, scoring verified all 62,758 NFL keys against the original two weekly label CSVs. The champion proposal differed from the independent final-pass archive by at most 0.000000883 yards per coordinate. A release-only replay recomputed both models' forecasts exactly for all 1,559 plays. Checks included an analytic meter/yard and time-grid conversion, future-position perturbation, neighbor selection, missing-history masking and replay of every pooled game interval. The derived match also reproduced 69,000 player-or-ball observations from the previously verified two-minute sample. [Verification](verification.json) · [Keyed NFL forecasts](../../runtime/cross_sport_transfer/forecasts.parquet)

## Reproduction

Run in the repository root with the existing archived NFL proposals and tracking cache. The acquisition command first checks the local derived match and skips the network when its checksum matches. The remaining commands run offline. Verification additionally uses the existing two-minute excerpt from the same match.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-neural/bin/python research/cross_sport_transfer/acquire.py
.venv-neural/bin/python -u research/cross_sport_transfer/fit.py
.venv-neural/bin/python research/cross_sport_transfer/score.py
.venv-neural/bin/python research/cross_sport_transfer/verify.py
```
