# Fixed role routing and training exposure at pass release

On the 2023 weeks 17–18 development split, routing defenders to the Huber champion and targeted receivers to the Gaussian champion gives **0.477635 yards pooled coordinate RMSE**. The gain over the stronger fixed-pass champion is **0.001398 yards**, or **27.96%** of the 0.005-yard practical screen. Another 0.003602 yards would be needed to reach 0.474033. Both champions used seed 0, weeks 1–16, batch 64, FP32 and the pass-120 EMA. This comparison measures two trained models on a repeatedly inspected development split. It cannot isolate the effect of a role-specific decoder inside a single model. [Full routing results](diagnostics_routing.json)

| Prediction rule | RMSE, yards |
|---|---:|
| Huber defenders, Gaussian receivers | 0.477635 |
| Huber for both roles | 0.479033 |
| Gaussian for both roles | 0.479873 |
| Gaussian defenders, Huber receivers | 0.481265 |

Each paired gain is the reference RMSE minus the candidate RMSE over all 62,758 player-frames from 1,559 plays. Intervals are percentile intervals from 2,000 paired bootstrap draws of 32 whole games with replacement, seed 0. Every draw recomputes pooled coordinate RMSE with the sampled games' own row counts. A game win means strictly lower within-game RMSE. All comparisons have zero ties. The intervals describe variation across these development games conditional on the two trained checkpoints. [Per-game squared errors and counts](diagnostics_games.csv)

| Candidate | Reference | Gain, yards | Paired 95% interval, yards | Wins / 32 |
|---|---|---:|---:|---:|
| Huber defenders, Gaussian receivers | Huber | +0.001398 | [−0.000549, +0.003383] | 23 |
| Huber defenders, Gaussian receivers | Gaussian | +0.002238 | [−0.004671, +0.009052] | 16 |
| Huber defenders, Gaussian receivers | Reverse routing | +0.003629 | [−0.002842, +0.010060] | 15 |
| Gaussian defenders, Huber receivers | Huber | −0.002231 | [−0.009024, +0.004648] | 16 |
| Gaussian defenders, Huber receivers | Gaussian | −0.001392 | [−0.003381, +0.000548] | 9 |

Against Huber, receivers after one second account for 0.001080 yards of the 0.001398-yard gain, about 77%. Against Gaussian, the Huber defender forecasts gain 0.002765 yards after one second and cost 0.000527 yards in the first second. The following contributions sum to the full RMSE gain in each column. For each slice, divide its reduction in summed x/y squared error by twice the full row count times the sum of the candidate and reference RMSEs. [Slice counts, errors and attribution](diagnostics_routing.json)

| Role and future frames | Rows | Huber defenders / Gaussian receivers gain vs Huber | Same routing gain vs Gaussian |
|---|---:|---:|---:|
| Defender, frames 1–10 | 32,260 | 0 | −0.000527 |
| Defender, frames 11–48 | 12,532 | 0 | +0.002765 |
| Receiver, frames 1–10 | 13,900 | +0.000318 | 0 |
| Receiver, frames 11–48 | 4,066 | +0.001080 | 0 |

Roles came directly from the raw weekly input CSVs. The scoring script checked that role, direction and request flag were constant within each play/player, joined the observed roles to every raw output key and verified exact prediction-key coverage. It checked both prediction hashes against the fixed pass-120 replay snapshot and reproduced each original score within 1e-12 yards. The two weekly input/output hashes and exact prediction hashes are in the result. [Scoring code](diagnostics_routing.py) · [Fixed-pass snapshot](../discovery_remote_20261127/fixed_pass_20261127T140856Z.json)

## How often training starts at pass release

Under the seed-0 training recipe, an estimated **37.25% of play exposures** had `forecast_shift == 0`. Those exposures supplied **29.36% of supervised player-frames**. A positive shift moves the forecast origin earlier and adds the displaced history frames to the target, increasing the number of supervised rows in that example. Zero shift refers only to the time origin. Source rotation, reflection and translation still follow the training recipe. [Exposure estimates](diagnostics_exposure.json)

| Denominator | Zero shift | Positive shift | Approx. 95% sampling interval for zero shift | Sample zero / all |
|---|---:|---:|---:|---:|
| Play exposures | 37.25% | 62.75% | [36.20%, 38.30%] | 3,048 / 8,192 |
| Target player trajectories | 37.18% | 62.82% | [36.05%, 38.31%] | 9,937 / 26,752 |
| Supervised player-frames | 29.36% | 70.64% | [28.21%, 30.50%] | 120,495 / 411,084 |
| Defender player-frames | 29.50% | 70.50% | [28.27%, 30.74%] | 86,160 / 292,540 |
| Receiver player-frames | 28.99% | 71.01% | [27.99%, 30.00%] | 34,335 / 118,544 |

Of all supervised player-frames, 20.23% were the additional frames up to and including release and 50.41% were actual post-release targets predicted from an earlier origin. Together they make up the 70.64% of rows from shifted examples. These are exposure counts before loss weighting. They do not measure the fraction of gradient magnitude due to each group.

The sampling population was 12,544 retained training plays × 120 passes, or 1,505,280 play/pass pairs. The 12,544 plays divide exactly into batches of 64. Using sampling seed 20261127, the script sampled 128 pairs without replacement from each week × 30-pass block, covering weeks 1–16 and passes 1–120. It ran the actual `LeadingPlayDataset` training augmentation using the original index in the **full** training roster, the sampled pass number, training seed 0 and the verified train-only normalization. It verified each target mask and that the emitted horizon equaled the original horizon plus the recorded shift. The configured 0.675 probability attempts a shift, which can round to zero or be constrained by sample length.

The estimates weight each observation by its stratum's population divided by 128. The tabulated counts are unweighted for audit. Approximate sampling intervals use stratum-specific sample variances, the finite population correction and ratio linearization. They describe precision for this fixed seed and retained roster. [Sample receipts](diagnostics_exposure_samples.csv) · [Exposure code](diagnostics_exposure.py)

From the project root, run both commands locally with the existing pinned data and fixed-pass parquets.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-neural/bin/python research/role_priority/diagnostics_routing.py
.venv-neural/bin/python research/role_priority/diagnostics_exposure.py
```
