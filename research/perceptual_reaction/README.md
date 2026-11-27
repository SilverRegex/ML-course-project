# Delayed ball-view gate on the role-plus-moving forecast

The view gate reduced pooled coordinate RMSE by **0.000317 yards** relative to the matched time-and-distance gate. The paired 95% whole-game interval was **−0.000100 to +0.000751 yards**, with 17 wins and 15 losses. The predeclared criterion required a positive lower bound and a gain over the integrated base. The result missed that criterion. [Pre-fit protocol](protocol.md) · [All scores, intervals and gate summaries](result.json)

| Development scope | Rows | Integrated base RMSE | Time/distance RMSE | View RMSE | Gain of view over time/distance (95% interval) | Gain of view over base (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| All requested players and frames | 62,758 | 0.474622 | 0.474648 | 0.474331 | +0.000317 (−0.000100, +0.000751) | +0.000291 (−0.000229, +0.000831) |
| Defenders on flights of at least 15 frames | 20,893 | 0.728500 | 0.728601 | 0.727959 | +0.000642 (−0.000189, +0.001507) | +0.000541 (−0.000480, +0.001617) |

All values are in original field yards. The long-flight scope includes **all** defender frames on those plays. Both scopes cover 32 games in weeks 17–18. Uncertainty comes from 2,000 paired whole-game draws with seed 0, repooling by coordinate count on every draw. The view arm won 17/32 games in each comparison shown. Its gain over the base fell below the 0.005-yard practical threshold, and its score exceeded 0.45 yards. [Per-game squared errors and coordinate counts](games.csv)

The upstream corridor already uses nominal ball distance, height and remaining contact opportunities. The new hypothesis adds bearing relative to release body orientation, nominal elevation above a fixed 1.7-yard observation height, and their backward angular rates along the integrated player's forecast. Both models use the same bounded vector response. The view model combines a smooth angular visibility factor with a learned detection rate. The control's equally sized gate learns from time, distance and their transforms. Both accumulate exposure only through two frames before each correction. Body orientation `o` supplies a facing proxy. Eye gaze, actual ball height and the instant of visual acquisition were unobserved. The comparison assesses the joint predictive value of the angular features and fixed view factor. [Geometry](geometry.py) · [Gate and response](fit.py) · [Original moving corridor](../role_corridor/README.md)

The average view gate across defenders was 0.243, compared with 0.280 for the control. On long flights these averages were 0.296 and 0.377. Despite this difference in gating, the RMS correction per coordinate on long flights was similar at 0.02059 and 0.02053 yards. Both models produced exact zero correction for the first two defender frames. All receiver predictions matched the base. These quantities describe the learned forecasting rule on this development split.

Each 900-parameter model used the identical seed-361 initial state, role and moving-corridor weights, original release observations, defender rows and play permutations. Each took 1,176 updates over 12 passes and all 356,646 requested defender rows per pass from the 12,544 weeks-1–16 training plays. All 28,437 training defender tracks and 3,479 development defender tracks had observed release orientation. The raw request keys, signed coordinate convention and release positions were checked against weekly source CSVs. Features are computed only from release observations, request duration, the hypothesized flight and the precomputed player forecast. Development forecasts were sealed prior to reading the target CSVs. Training proposals come from models fitted on those training games. [Training data](training_data.json) · [View fit](view_fit.json) · [Control fit](control_fit.json) · [Forecast lock](forecast_lock.json)

An initial attempt to replay the parent in development failed the coordinate check before outcomes were opened (maximum difference 0.000038624 yards). The discrepancy did not reproduce when comparing the original readout routine with this study's reconstruction. Its cause remains unresolved. The successful replay used the same code, weights and tolerance. Independently comparing its sealed parent coordinates with the upstream archive yielded exact equality on every coordinate. A separate replay using the original readout reproduced all 356,646 training residual rows exactly. Re-pooling the sealed forecasts and raw outcomes reproduced all reported full/long game intervals to within 2.18×10⁻¹⁶ yards. [Independent verification](verification.json) · [Training parent check](training_base_audit.json)

Eleven synthetic CPU tests passed in 1.90 seconds on one thread. They exercise a 179° to −179° crossing, backward elevation rates, both field-axis reflections, rotation and translation with transformed orientation, zero-range and missing-orientation handling, time/distance control independence, the two-frame delay and invariance to changes in later proposal frames. Training feature preparation took 11.07 seconds. The two fits ran concurrently on disjoint CPU pairs and took 10.28 and 10.08 seconds for view and control. Final replay and scoring took 1.95 seconds. All outputs fit in approximately 41.5 MB. [Tests](test_geometry.py) · [Sealed keyed forecasts](../../runtime/perceptual_reaction/forecasts.parquet)

Reproduce from the project root using the pinned upstream role proposal tables, role and moving weights, and weekly raw CSVs. Choose up to four available CPUs on another machine. Logs and study artifacts are confined to the two study directories.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ARROW_NUM_THREADS=1
mkdir -p runtime/perceptual_reaction
taskset -c 22-25 .venv-neural/bin/python -Bu research/perceptual_reaction/data.py
taskset -c 22,23 .venv-neural/bin/python -Bu research/perceptual_reaction/fit.py view &
view_pid=$!
taskset -c 24,25 .venv-neural/bin/python -Bu research/perceptual_reaction/fit.py control &
control_pid=$!
wait "$view_pid" && wait "$control_pid" && taskset -c 22-25 .venv-neural/bin/python -Bu research/perceptual_reaction/evaluate.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 22 .venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runtime/perceptual_reaction/test_tmp research/perceptual_reaction/test_geometry.py > runtime/perceptual_reaction/tests.log
taskset -c 22 .venv-neural/bin/python -B research/perceptual_reaction/verify.py
```
