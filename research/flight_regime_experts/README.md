# Flight-duration routing did not improve the fixed Gaussian and role-energy pair

**Keep the untouched pair.** With the same four-path role-energy forecast and fixed 50/50 physical-coordinate weights, whole-play duration routing scored **0.471098 yards** against **0.470690** for the original Gaussian. Routing improved on the equal-expert control by only **0.000039 yards** (paired 95% whole-game interval −0.000109 to +0.000200). The pilot missed both predeclared conditions for two-seed full training, so no full fits were started. These are reused weeks 17–18 development games, not an official test.

| Gaussian member | Member alone, RMSE (yd) | With fixed role-energy, RMSE (yd) | Pair gain vs untouched (95% interval, yd) |
|---|---:|---:|---:|
| Untouched pass-120 Gaussian | 0.479873 | **0.470690** | Reference |
| Two equally weighted residual experts | 0.480028 | 0.471137 | −0.000447 [−0.001016, +0.000121] |
| Two flight-duration-weighted residual experts | 0.479947 | 0.471098 | −0.000408 [−0.000906, +0.000078] |

Scores cover all 62,758 raw player-frames across 1,559 plays and 32 games. Positive gain means lower pooled coordinate RMSE. Intervals resample 32 whole games, 2,000 times with seed 0, and repool coordinate counts and squared errors. The routed pair beat each of the untouched pair and equal-expert control in 14/32 games. The fixed role-energy member alone scored 0.472960. For the **Gaussian alone**, routed minus control performance gain was +0.000080 [−0.000234, +0.000423]; gain vs untouched was −0.000074 [−0.001065, +0.000913]. [Scores and all paired intervals](pilot/scored/result.json) · [Per-game counts and squared errors](pilot/scored/games.csv).

The short-flight result does not support duration routing. On the 38,182 rows from plays lasting at most 15 flight frames, routing beat the untouched pair by 0.000297 yd, **but the equal-expert control was better still** by 0.000040 yd. On the 24,576 rows from longer plays, routing lost 0.000842 yd to the untouched pair (interval for gain −0.001714 to −0.000053). The routed pair also lost to the untouched pair in both weeks and on late defenders. No subgroup was used to revise the gate or choose a model.

## What was fitted

The [preregistered gate](protocol.md) uses the actual future pass duration, not the augmented time to the last request: subtract the observed origin shift from the supplied horizon. The long expert has half weight at 15 frames (1.5 s), with a 3-frame logistic scale. One weight is shared by all players and all future frames in a play. The matched control always assigns each expert half weight. Both received the [same two trainable residual decoders](../../src/nfl_flight_regime.py), the same native Gaussian position and motion loss, and the same frozen seed-0 Gaussian parent and normalization. Initial residuals were zero; all four native mean/variance heads matched exactly. No variance/auxiliary head was dropped to make the point metric look better.

Both seed-0 fits actually ran: 16,576 trainable parameters, two complete augmented passes on the 12,544 weeks 1–16 plays (240 games, 498,849 original player-frames per pass), 64 plays/batch, 392 AdamW updates and final-only EMA. The two passes included 626,394 and 625,581 supervised player-frames after augmentation; 7,868 and 7,837 plays respectively had shifted origins. The fitter checked factual duration against every original request, identical byte hashes for both arms' inputs, labels, masks and order, and unchanged parent tensor hashes. [Routed fit](pilot/routed/fit.json) · [Equal-weight fit](pilot/average/fit.json). Fits ran concurrently on local A800 GPUs 4 and 5; the two optimizer loops took 18.9 s each, excluding startup. No additional model seeds were fit.

## Replay and verification

[Replay](pilot/replay/seal.json) reloaded both adapters, the Gaussian and the role-energy weights. It generated all four members from the raw week-17/18 observation files at shift zero, with GPU 7 for the Gaussian and CPU for the role-energy member. During prediction Linux Landlock denied the two output CSVs, the training cache, and two archived forecast tables. Only after sealing the points were the archived predictions and raw labels opened for comparison. The untouched Gaussian, role-energy and equal-pair maximum coordinate discrepancies from the reference were 0.00000951, 0.00000098 and 0.00000476 yd or less.

The [independent check](pilot/verification.json) rebuilt all 56 scores, 48 paired intervals and per-game error totals from original labels. Separately, it shuffled histories and requests for one short and one long play per game (64 plays, 3,446 requested rows) and replayed each on CPU. It ran the unmodified champion's forward method and inserted each learned convolution directly from the saved tensors; it did not reuse the pilot feature extraction or routing implementation. The largest difference from the batched GPU/CPU replay across the four members was 0.00000761 yd. [Seven unit cases](pilot/tests.log) cover shifted-clock invariance, invalid clocks, native initialization, nonzero gradients and the broadcast gate.

## Reproduce

From the repository root, retain the checksum-bound leading reference cache, original weekly CSVs and the four parent weight files identified in the replay receipt. `launch.sh` requires a fresh output directory under this study, Linux Landlock, the pinned neural environment, and free local GPUs 4, 5 and 7. It writes per-fit, replay, score, verification and 10-second GPU/disk monitor logs inside that directory. The original pilot's [monitor](pilot/monitor.log) and [replay log](pilot/replay.log) are retained. On the original run both fits finished before the replay entry point was installed; replay resumed from the recorded final weights without rerunning a fit. The study occupies under 9 MiB including checkpoints and all keyed forecasts; no shared training scripts or registries were edited.

```bash
study=research/flight_regime_experts
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=2 \
  .venv-neural/bin/python -m pytest -p no:cacheprovider -q "$study/test_model.py"
bash "$study/launch.sh" "$study/reproduction"
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  taskset -c 104-107 .venv-neural/bin/python -Bu "$study/verify.py" "$study/pilot"
```
