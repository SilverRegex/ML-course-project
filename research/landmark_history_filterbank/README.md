# Do recent landmark interpolation errors help forecast player paths?

This is a matched, single-seed experiment, not an update to the serving model. Read [the frozen protocol](protocol.md) for the exact clocks, architecture, objective, fixed blend, comparisons and decision rule. A “landmark” here means one of the four coordinates locating the ball destination and targeted receiver relative to a player. Both networks keep the same six native position, facing and velocity channels. The question is whether to expose measured recent errors of the coarse landmark path to the encoder, not whether those positions exist anywhere in the input. The comparison does not isolate a Fourier frequency band or establish that tracking noise causes forecast error.

## Fixed-final finding: do not adopt the measured-detail branch

Both independently trained networks completed all 120 passes, 23,520 optimizer steps and 17,640 moving-average updates each. All 120 play orders, earlier-origin counts and first-batch augmentation fingerprints match. Of 1,505,280 play visits per arm, 941,909 used an earlier forecast origin. The raw-key replay and independent audit finished on 2026-11-28 at 13:49 CST. Evaluation uses weeks 17–18, 32 games, 1,559 plays and **all 62,758** requested player-frames, with no development selection.

| Gaussian trajectory member | Member alone (yards RMSE) | 50:50 with fixed role/corridor player-energy member |
|---|---:|---:|
| Measured recent interpolation errors | 0.483014 | 0.471996 |
| Coarse-only curvature control, same capacity | 0.477602 | 0.469955 |
| Archived synchronized long clock, seed 0 | 0.473800 | 0.467990 |
| Archived native-clock Gaussian | 0.479873 | 0.470690 |

The common role/corridor player-energy member alone scores 0.472960. The measured-detail blend has **0.002042 yards more error than the matched control** (95% paired whole-game percentile interval **+0.000203 to +0.004030**), and **0.004006 more than the archived synchronized blend** (**+0.001063 to +0.007589**). Relative to the native Gaussian blend, measured detail has +0.001306 more error (−0.001279 to +0.003805). Intervals use 2,000 resamples, seed 0; intervals here are for **excess error**, while the JSON reports its negative, improvement. The measured-detail blend misses both the frozen comparative decision rule and the 0.450000-yard target. This is evidence against this implementation on this split at this seed, not against every two-rate model. The intervals reflect game sampling, not retraining variability.

| Evaluation requests | Rows | Measured-detail blend | Coarse-only control blend | Archived synchronized blend |
|---|---:|---:|---:|---:|
| Week 17 | 33,076 | 0.464723 | 0.463643 | 0.461072 |
| Week 18 | 29,682 | 0.479972 | 0.476889 | 0.475581 |
| Targeted receivers | 17,966 | 0.320580 | 0.315514 | 0.314081 |
| Defenders | 44,792 | 0.520496 | 0.519147 | 0.517005 |
| Defenders after frame 10 | 12,532 | 0.948077 | 0.945887 | 0.941491 |
| Observed history ≤20 frames | 8,022 | 0.250651 | 0.247777 | 0.248220 |
| Observed history >20 frames | 54,736 | 0.496209 | 0.494194 | 0.492020 |

These are descriptive slices of the same fixed 50:50 models. Even on histories long enough to have nonzero detail, measured detail does not outperform the coarse-only control. The input audit below shows that this difference in encoding is unusually small in physical units; it does not prove why the final fits differ.

## What to open

- `freeze.json`: pre-fit identities for 123 files including source, plan and model; checksums of the split and archived comparator forecasts. `run/release/` is the immutable execution copy. `run/failed-before-fit/` preserves an earlier launcher argument collision; it produced no optimizer steps. Only the logging function's argument name changed before the fresh freeze.
- `model.py`, `fit.py`: matched branch implementation and training loop. `test_filterbank.py` checks independent interpolation, short/linear/constant limits, physical transforms, permutation, padding and gradients. CPU/CUDA gate receipts under `run/{cpu_gate,cuda_gate}/<arm>/receipt.json` include cache versus independently encoded raw-input replay.
- `run/events.jsonl` records process IDs, devices, disk use and exit status. `run/progress.log` reports both arms and a rolling fit ETA every minute. `run/full/<arm>/epochs.jsonl` records every pass, including identical-order checks and augmented sample signatures; `final.pt` is the fixed final exponential-moving-average checkpoint. No validation curve or best-checkpoint selection.
- `raw.py` reconstructs each play from input CSV observations, predicts both members, and seals the full request-key table. Only then does `score.py` load the two output CSVs. Original key is `(game_id, play_id, nfl_id, frame_id)`. Position RMSE is the root mean squared error pooled over both physical coordinate axes and all selected requests, in yards.
- `fixed_final/forecasts.parquet` and `fixed_final/seal.json` are the outcome-free member predictions and digest. `fixed_final/result.json` gives every score and comparison (two-sided percentile intervals with 2,000 paired whole-game resamples); `fixed_final/games.csv` gives squared-error sums and request counts. `verify_result.py` independently reconstructs all eight slices, all intervals, the raw-label join, and all 120 training-pass checks; it writes `fixed_final/scored_rows.parquet` and `fixed_final/audit.json`.

## Execution conditions

`innovation` is measured native minus interpolated coarse position; `slow_proxy` is a curvature correction computed solely from the same coarse samples. `synchronized` is the pre-existing **seed 0** uniform-coarse landmark model, not an average over two seeds. In the results, a `pair` is an unadjusted 50:50 average with the same archived role/corridor player-energy member in physical coordinates. The native Gaussian pair is a separate historical reference.

The production source was frozen at 13:12:27 CST on 2026-11-28 (SHA-256 `ac4845e6447aacf89c26467185124eb7487ebb26747ecf0f45753a35da71ebba`). From-scratch seed 0, weeks 1–16, 12,544 plays/pass, batch 64, full precision, 196 optimizer updates/pass for 120 passes; both models have 5,079,372 parameters. CPU and CUDA gates used 128 training plays × 2 passes and reloaded their final weights; on the first 32 development plays (1,205 original requests), the largest discrepancy between raw and cache inputs' decoded positions was under `2e-14` yards in all four gates. With the true boundary moved three frames earlier, poisoning the hidden suffix and future labels did not change any supplied observation. This is an execution check, not a held-out performance estimate.

Production started at 13:13:07 CST, measured innovations on local GPU 6 and slow-only proxy on GPU 7. The launcher uses one training process per GPU and six CPU data workers per process. Only pass 120 is scored. To reproduce in a **fresh**, isolated project directory, reuse the data and archived references listed in `freeze.json`, the recorded Python environment, and the exact `run/release/` and `freeze.json` under this study. Run the `launch` command in `freeze.json` with the new absolute project path. It intentionally refuses existing artifacts. Run the CPU tests with `.venv-neural/bin/python -B -m pytest -p no:cacheprovider -q research/landmark_history_filterbank/test_filterbank.py`.

## Size of the input contrast

The separate, post-freeze observation-only `describe_inputs.py` does not access outcomes or affect training. Of the 1,559 week 17–18 plays, 286 (8,022 requested rows) have at most 20 observed frames: both added inputs are exactly zero there. In the other 1,273 plays (54,736 requests), across all active players' last 20 native frames and four landmark coordinates, the measured detail has RMS 0.00865 yards; its slow-only approximation has RMS 0.00620. Their correlation is 0.928; RMS difference 0.00370 yards (`input_description.json`). They are not the same signal, but their typical difference is much smaller than a yard. Because the two networks are trained separately on mixed history lengths, predictions can differ even on short tracks where both added inputs vanish.
