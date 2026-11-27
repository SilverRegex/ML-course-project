# Arrival-phase proposals with a learned flight corridor

The serial moving corridor scored **0.476999 yards** on 62,758 raw development rows across 32 games. The gain over arrival phase alone was **0.000416 yards**, and its paired 95% game interval was **[−0.000479, +0.001584]**. The standalone moving corridor scored 0.476896. On this split the serial correction recovered a small additional gain over phase, with insufficient game-level evidence that the gain generalizes.

| Forecast | Weeks 17–18 RMSE | Week 17 RMSE | Week 18 RMSE |
|---|---:|---:|---:|
| Fixed Huber champion | 0.479033 | 0.477092 | 0.481187 |
| Arrival phase alone | 0.477415 | 0.473689 | 0.481533 |
| Static corridor on phase | 0.477161 | 0.473062 | 0.481688 |
| Moving corridor on phase | 0.476999 | 0.472700 | 0.481744 |
| Standalone moving corridor | 0.476896 | 0.473628 | 0.480511 |

The metric is `sqrt(total squared x/y error / (2 × requested player-frames))` in original field yards. Week 17 has 33,076 rows in 16 games, and week 18 has 29,682 in 16 games. The contrasts below are comparator minus candidate RMSE, so positive values favor the candidate. Each interval uses 2,000 paired whole-game draws with seed 0 and recomputes the pooled score using the drawn coordinate count. Weekly draws are restricted to that week's games.

| Candidate versus comparator | Pooled gain [95% interval] | Games won | Week 17 gain [95% interval] | Week 18 gain [95% interval] |
|---|---:|---:|---:|---:|
| Static on phase vs phase | +0.000254 [−0.000466, +0.001067] | 16/32 | +0.000627 [−0.000714, +0.002022] | −0.000155 [−0.000733, +0.000309] |
| Moving on phase vs static on phase | +0.000162 [−0.000184, +0.000639] | 18/32 | +0.000362 [−0.000221, +0.001196] | −0.000056 [−0.000343, +0.000209] |
| Moving on phase vs phase | +0.000416 [−0.000479, +0.001584] | 15/32 | +0.000989 [−0.000638, +0.003083] | −0.000212 [−0.000846, +0.000321] |
| Moving on phase vs standalone moving | −0.000103 [−0.002818, +0.002775] | 15/32 | +0.000928 [−0.003110, +0.005055] | −0.001233 [−0.004720, +0.002031] |
| Moving on phase vs fixed Huber | +0.002034 [−0.002502, +0.007253] | 16/32 | +0.004392 [−0.002701, +0.012832] | −0.000557 [−0.004923, +0.003452] |

Both downstream arms were trained once on weeks 1–16, using 498,849 rows from 40,981 tracks in 12,544 plays and 240 games. They used the archived 1,026-parameter readout, identical initialization and batch permutations at seed 731, 1,932 updates over 12 complete passes of 256 tracks, AdamW at 0.001 with 0.0001 decay, gradient norm cap 1, and final weights at unit correction strength. The champion is the archived seed-0 fixed-pass-120 Huber EMA. The arrival head adds 36,882 frozen parameters. The two serial arms rebuild all proposal-dependent quantities, including competitor selection, using the arrival-phase paths. Their only treatment switch is the static or moving ball geometry. The observed +0.000416 gain decomposes into +0.000254 from fitting the static correction on phase and +0.000162 from changing the corridor geometry under matched fitting.

Training proposals were constructed from the archived observation-derived phase features, play indices and lengths. The phase head and frozen champion readout recover a full 48-frame normalized path. Each track was keyed using its observed input slot and supplied horizon, then decoded using the frozen training normalization, original release position and direction. The stored NPZ error member is excluded. The twelve cached forecast landmarks matched exactly for all 40,981 tracks. Live features rebuilt from release observations on the first and last 64 training plays matched the cached features exactly. The maximum difference from the archived direct champion was 0.00000221 yards across training rows. The phase proposal matched the archived development forecast to 0.000000883 yards.

At inference, `composition.predict_plays(plays, champion, phase_head, encoder)` accepts release-observation records. `load_upstream()` loads the three upstream objects in that order followed by the training conditions. Records carry known game/play IDs, canonical player histories in source order, player metadata, requested IDs/horizon, canonical landing point, original direction, and original-field release, passer and landing positions. `predict_plays` builds a fresh layout, adds the arrival correction, reconstructs every corridor feature and reloads `runtime/phase_corridor/moving.pt`. It returns keyed phase and serial coordinates. The serving path reproduced the otherwise independently prepared corridor layout's serial forecast bit-for-bit across all development keys. Development forecasts were saved before reading raw development labels.

The champion fitted these same training games. The arrival head learned residuals on its in-sample training forecasts. The final corridor learned residuals on the arrival head's own in-sample outputs. This nesting can change the residual distribution seen by the last stage at inference. The bootstrap describes variation across the 32 development games conditional on the fitted models. It does not account for refitting across training sets, seed variation or earlier inspection of these development weeks. These scores support retaining the standalone corridor as the lower-RMSE comparison on this split. Confirming a transferable serial increment requires upstream proposals generated out of fold by game.

`protocol.md` freezes the recipe and comparisons. `result.json` retains model hashes, training records, replay checks, scores and intervals. `games.csv` retains each game's row count and squared-error sums. `verify.py` independently rescales the raw squared errors and checks every saved score, paired interval, game win and checksum. The run took 41.0 seconds on local CPU using two Torch threads. The keyed development forecasts and two small correction states are under `runtime/phase_corridor/`. Extra retained size is recorded in `verification.json`.

From the repository root, verify the saved run with:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  .venv-neural/bin/python research/phase_corridor/verify.py
```

For reproduction in a fresh workspace copy with the archived inputs available and empty serial output directories:

```bash
mkdir -p runtime/phase_corridor/tmp
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  TMPDIR="$PWD/runtime/phase_corridor/tmp" .venv-neural/bin/python -u research/phase_corridor/run.py \
  > runtime/phase_corridor/run.log 2>&1
```
