# Airborne pass corridor on a fixed champion forecast

The moving corridor scored **0.476896 yards** on all 62,758 requested player-frames from 32 games in weeks 17–18. Its incremental gain over static landing and duration was **0.000468 yards**. The paired 95% interval crosses zero. The preregistered promotion screen failed, and the 0.450000-yard target remains unreached. The frozen champion is the seed-0, pass-120 temporal Huber EMA model. Both corrections trained on its in-sample release predictions for 498,849 player-frames from 240 games in weeks 1–16.

| Comparison | Comparator minus candidate RMSE (yards) | 95% paired game interval | Games won by candidate |
|---|---:|---:|---:|
| Moving vs static | +0.000468 | [−0.000218, +0.001509] | 18/32 |
| Moving vs frozen champion | +0.002138 | [−0.000382, +0.005082] | 20/32 |
| Static vs frozen champion | +0.001670 | [−0.000325, +0.003809] | 19/32 |

The static control scored 0.477364 and the champion 0.479033. The intervals resample whole games with replacement 2,000 times using seed 0 and recompute the pooled coordinate RMSE for each draw. The moving increment varied across weeks. Against static it gained 0.001000 yards in week 17 and lost 0.000117 yards in week 18. Most of the point gain over the champion was already present in the static control.

At release, the candidate interpolates a nominal horizontal flight from the passer's last observed position to the supplied landing point. An assumed parabolic height profile modulates reach. For each champion player path the features summarize potential contact, expected wait and competition with the targeted receiver or strongest requested defender. A shared 1,026-parameter network predicts five velocity-adjustment vectors. A degree-four Bernstein polynomial blends the adjustments over normalized time and converts them to a smooth physical displacement. The matched control keeps the ball at the supplied landing point and uses constant height. Both have 29 input features per anchor, seed 731, the same batches of 256 tracks, and 1,932 updates over 12 complete passes. The assumed flight, reach thresholds and contact probabilities are modeling choices. The data provide player tracking and a landing point, without measured airborne-ball locations or interception times.

Both checkpoints were saved before development forecasts were generated. Forecasts were written before development labels were used. Reloading the two states reproduced their coordinates bit-for-bit. Independent full outer key replay against the original weekly output CSVs recovered every development row and every game SSE. The maximum absolute coordinate difference between the extracted direct champion and the archived forecast was 1.42e-14 yards.

The CPU run took 12.49 s wall time and 24.08 process CPU seconds, using two Torch threads and four threads for reading release CSVs. Peak process RSS was 1.21 GiB. Fitting took 3.53 s for static and 3.51 s for moving. With release tables already loaded, computing moving features and reloading its state took 0.034 s for the whole development set and readout took 0.006 s. These timings reuse the existing champion extraction. Both owned directories together occupy under 4 MB in file contents.

The executable protocol is documented in `protocol.md`. `features.py` reads raw release histories and the allowlisted champion prediction columns. `run.py` fits, predicts, scores and records costs. `result.json` retains source, raw CSV, extraction, checkpoint and artifact hashes, plus preregistered slices and game bootstrap results. `games.csv` contains per-game coordinate counts and SSE. `verify.py` independently checks contact mathematics, opponent selection, file hashes, raw-key coverage and saved scores. `verification.json` records the replay. States and keyed predictions are in `runtime/flight_corridor/`.

From the repository root, replay the published predictions without fitting:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
.venv-neural/bin/python research/flight_corridor/verify.py
```

The original fitting command below writes the two named states, forecasts and result files. Run it in a separate workspace copy to retain the published artifacts.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
TMPDIR="$PWD/runtime/flight_corridor/tmp" .venv-neural/bin/python -u research/flight_corridor/run.py \
> runtime/flight_corridor/run.log 2>&1
```
