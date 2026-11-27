# Inertial-path Bregman scoring for the champion decoder

The Bregman decoder scored **0.477274 yards RMSE**, compared with **0.476986** for the matched squared-error decoder and **0.479033** for the starting champion. Replacing squared error with the registered Bregman score increased RMSE by **0.000288 yards** (paired 95% interval **−0.000584 to +0.001134**) and improved 14 of 32 games. Its gain over the starting champion was 0.001760 yards, below the 0.005-yard practical screen. It finished 0.027274 yards above the 0.450000 target. [Pre-fit protocol](protocol.md) · [Full results](result.json)

| Development slice | Player-frames | Starting champion | Squared-error decoder | Bregman decoder |
|---|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.476986 | 0.477274 |
| Defenders | 44,792 | 0.525832 | 0.524069 | 0.524465 |
| Targeted receivers | 17,966 | 0.335007 | 0.331672 | 0.331558 |
| First second | 46,160 | 0.156993 | 0.156323 | 0.156364 |
| After one second | 16,598 | 0.893927 | 0.890106 | 0.890669 |
| Defenders after one second | 12,532 | 0.957043 | 0.953936 | 0.954691 |
| Receivers after one second | 4,066 | 0.662596 | 0.655362 | 0.655103 |

The Bregman arm had 0.000754 yards higher error on late defenders and 0.000259 yards lower error on late receivers than the squared-error arm. The split covers all original release-time requests in 1,559 plays from 2023 weeks 17–18. Each of 2,000 paired bootstrap draws sampled 32 whole games with replacement, seed 0, and recomputed the pooled coordinate RMSE from their squared errors and row counts. All three intervals include zero. [Per-game counts and squared errors](games.csv)

| Candidate | Comparator | Comparator minus candidate RMSE, yards | Paired 95% interval, yards | Games won / 32 |
|---|---|---:|---:|---:|
| Bregman | Squared error | −0.000288 | [−0.001134, +0.000584] | 14 |
| Bregman | Starting champion | +0.001760 | [−0.000682, +0.004122] | 21 |
| Squared error | Starting champion | +0.002048 | [−0.000206, +0.004353] | 19 |

## Fit and physical-gradient checks

Both arms started from the same seed-0 pass-120 Huber EMA and updated the same 407,362 of the champion’s 5,005,452 parameters. Each saw all 498,849 requested player-frames from 40,981 tracks in 12,544 retained training plays, weeks 1–16, at true release in each of three passes. They used identical shuffled batches of 64 plays, 588 AdamW updates and EMA decay 0.99. The frozen 256-channel post-interaction features were reused in place. Their decoded parent trajectories agreed with the independent keyed training forecasts within `2.21e−6` yards on every requested coordinate. Both arms used FP32 decoder forwards and FP64 yard displacements for the losses. This comparison measures an objective change during fixed decoder continuation at identity geometry. [Fit](fit.py) · [Registered score](../../src/nfl_primary_path_scores.py)

For each player's requested path, the registered score compares observed and predicted displacements relative to the same inertial anchor. The anchor velocity comes from the final observed position and the earliest observation up to three frame intervals before release. The fit uses the measured time separation and the play-direction sign on both axes. The fixed one-yard curvature scale applies to the full requested path. Each player contributes in proportion to the number of requested coordinates.

The asymmetric conditional-mean risk identity held within `2.23e−16` in the FP64 check. The largest gradient component at the conditional mean was `5.04e−17` in magnitude. At the inertial anchor, the Bregman and squared-error gradients agreed within `5.56e−17`. Away from the anchor, the analytic Hessian-times-error gradient agreed with automatic differentiation within `4.17e−17`. Poisoning padded targets left the score identical. All six tests of the registered primary-score module passed. [Gradient and scoring diagnostics](result.json) · [Test log](score_tests.log)

| Starting forecast’s RMS departure from inertia, yards per coordinate | Training tracks | Median Bregman / squared-error output-gradient norm |
|---|---:|---:|
| Under 1 | 22,473 | 0.795 |
| 1 to under 2 | 12,488 | 0.460 |
| 2 to under 4 | 5,423 | 0.270 |
| 4 or more | 597 | 0.160 |

The score preserves the unrestricted conditional-mean optimum while changing how much each finite-model error contributes to a parameter update. The observed attenuation was strongest for forecasts departing most from inertia. These diagnostics alone cannot establish that attenuation caused the development result. The experiment covers one starting checkpoint, one curvature scale and three decoder passes.

## Sealing, costs and reproduction

A separate prediction process reloaded all three ordinary champion states. It rebuilt observations from the original input CSVs with stationary dummy futures, wrote the forecast table read-only, and recorded its SHA-256 before scoring. The process used the existing Linux Landlock helper to reject reads of both weekly output CSVs, the cache containing future observations, the development label parquet and the archived forecast parquet. A separate scorer then verified raw-key/role coverage. Independent rescoring reproduced all three scores, 32 game totals for each model, and all three paired intervals. Replaying the starting champion differed from its archived predictions by at most `8.83e−7` yard per coordinate. [Prediction](forecast.py) · [Scorer](evaluate_pilot.py) · [Independent receipt](verification.json)

On four local CPU cores, input preparation and gradient diagnostics took 9.49 seconds. The matched fits took 10.29 seconds for squared error and 11.30 seconds for Bregman. The sealed three-model replay took 58.71 seconds including input construction and 39.83 seconds in the shared encoding/forward/decoding loop. At inference each arm uses one ordinary champion forward. Added artifacts used about 44.2 MB, including both final checkpoint files. The result records package versions, input identities, shuffle hashes, changed tensors, parameter counts, model hashes and the sealed forecast hash. [Bregman checkpoint](../../runtime/bregman_decoder/fit/bregman.pt) · [Squared-error checkpoint](../../runtime/bregman_decoder/fit/mse.pt)

Run these steps sequentially from the project root with the existing pinned local artifacts. Use a fresh output root and four CPU IDs within the machine's allowed affinity. The recorded run used CPUs 0–3.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
d=runtime/bregman_decoder/repeat
mkdir -p "$d"
taskset -c 0-3 .venv-neural/bin/python -m pytest -p no:cacheprovider --basetemp="$d/tests" -q tests/test_primary_path_scores.py
taskset -c 0-3 .venv-neural/bin/python research/bregman_decoder/fit.py --output "$d/fit"
taskset -c 0-3 .venv-neural/bin/python research/bregman_decoder/forecast.py --fit "$d/fit" --output "$d/release"
taskset -c 0-3 .venv-neural/bin/python research/bregman_decoder/evaluate_pilot.py --fit "$d/fit" --release "$d/release" --output "$d/evaluation"
taskset -c 0-3 .venv-neural/bin/python research/bregman_decoder/verify.py --run "$d"
```
