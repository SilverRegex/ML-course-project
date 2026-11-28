# Native three-backbone serving reproduces 0.469353 yards

**Accepted for development replay.** On weeks 17–18, the single-play callback scored **0.4693532645213 yards** on all 62,758 requested player-frames (1,559 plays, 32 games), versus **0.4693532648673** from the sealed campaign export. The three-member mean improved on both fixed comparators in both weeks. Neither paired 95% interval excludes zero on the pooled development set; these numbers do not establish a private leaderboard improvement.

| Comparator, native prediction | RMSE (yards) | Gain of three-member mean (yards) | 95% paired game interval | Games won |
|---|---:|---:|---:|---:|
| Original Gaussian + role/corridor/energy | 0.4706903010 | +0.0013370365 | −0.0007279033 to +0.0035277205 | 20/32 |
| Previous best: persistent-motion role + original Gaussian | 0.4703180384 | +0.0009647738 | −0.0024822150 to +0.0047458612 | 15/32 |

| Scope | Player-frames | Three-member mean | Original pair | Previous best |
|---|---:|---:|---:|---:|
| Week 17 | 33,076 | 0.463730 | 0.464603 | 0.463916 |
| Week 18 | 29,682 | 0.475541 | 0.477382 | 0.477351 |
| Defenders after frame 10, both weeks | 12,532 | 0.943249 | 0.947056 | 0.945571 |

The two continuous-landmark Gaussian models (no landmark dropout) contribute 25% each; the fixed seed-0 role/corridor/player-energy model contributes 50%. All weights were fixed before evaluation. Scored individually on the same rows, the Gaussian seeds scored 0.479873 and 0.477886, their mean 0.476219, and the integrated role model 0.472960. This comparison uses **three native backbone forwards per play** rather than the original pair's two. It does not identify a benefit of landmark dropout, which was disabled in these models.

## Verification

- **Checkpoint identity:** only the accepted seed-1 final pass-120 exponential moving average (20,142,142 bytes) was transferred. Its local, remote and accepted SHA-256 hashes agree. The remote seed-0 control has different checkpoint metadata but all 154 named state tensors match the local native Gaussian exactly: same dtype, shape and byte digest. The training normalization contract also matches. [Acquisition receipt](fetch.json) · [Campaign binding](../landmark_dropout/verified_start.json).
- **Release-only serving:** the [public prediction function](predictor.py) takes a single request/history pair and returns ordered x/y coordinates. Eight single-thread CPU workers alternated pandas and Polars inputs, shuffling history and request rows. They were denied filesystem reads of both weeks' output CSVs, cached sequences and prior forecast tables. Each encoder ran exactly 1,559 times across the workers; no extra views or fitted parameters. All predictions were [sealed](raw/seal.json) before scoring.
- **Every requested key:** both individual Gaussian forecasts agreed with exports to within 1.43×10⁻¹⁴ yd per coordinate; the role member to within 1.01×10⁻⁶ yd; the submitted blend to within 5.04×10⁻⁷ yd. The blend's pooled RMSE discrepancy was 3.46×10⁻¹⁰ yd. The original pair was recomputed directly; the previous best was taken from its hash-verified per-play raw replay, not inferred from a rounded score.
- **Uncertainty:** 2,000 paired whole-game resamples (seed 0), re-pooling squared errors and coordinate counts in each draw. A separate implementation read both original label CSVs, rebuilt game sums, and verified all eight intervals and all point scores to within 2.78×10⁻¹⁶ yd. [Acceptance](scored/acceptance.json) · [Scores and coordinate checks](scored/result.json) · [Per-game sums](scored/games.csv) · [Frozen protocol](protocol.md).

## Reproduction

From the repository root, retain the existing seed-1 file and fetch receipt; `fetch.py` is only for initial acquisition when both are absent. With the pinned model dependencies and original weekly CSVs available, run the replay and scorers in fresh directories. The example uses ten locally allowed CPU cores in total and no GPU. Reproduction needs no remote access once the checkpoint is present.

```bash
study=research/landmark_control_replay
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
taskset -c 80-89 bash "$study/replay.sh" "$PWD/$study/reproduction"
taskset -c 80-89 .venv-neural/bin/python -Bu "$study/score.py" score "$study/reproduction" "$study/rescored"
taskset -c 80-89 .venv-neural/bin/python -Bu "$study/score.py" verify "$study/reproduction" "$study/rescored"
```

The retained checkpoint, per-shard logs and coordinates, merged forecast and scoring evidence use about 35.3 MB. No shared files, submitted model or training weights were changed.
