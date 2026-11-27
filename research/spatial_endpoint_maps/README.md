# Spatial endpoint maps on the frozen release forecast

The joint log-score map had **0.512212-yard full-path RMSE** on all 62,758 requested player-frames in weeks 17–18. The matched MSE map scored 0.512536 and the frozen champion scored 0.479033. Both maps missed the preregistered promotion and 0.45-yard criteria. Each used one 30,277-parameter raster CNN, identical initialization and batch order, and six passes (966 CPU updates) over all 40,981 training endpoints in weeks 1–16. The map predicts the player's location at the supplied horizon. Forecasts and maps were locked before scoring against weekly CSVs.

| Requested horizon | Development rows | Frozen champion | Joint log score | Matched MSE |
|---|---:|---:|---:|---:|
| 1–8 frames | 9,956 | 0.103114 | 0.116053 | 0.104348 |
| 9–16 frames | 30,322 | 0.267064 | 0.275293 | 0.268004 |
| 17–48 frames | 22,480 | 0.734652 | 0.790097 | 0.794772 |
| All frames | 62,758 | 0.479033 | 0.512212 | 0.512536 |
| Terminal frame only | 5,038 | 0.746436 | 0.770693 | 0.768740 |

All table values are pooled physical coordinate RMSE in yards. Joint log training gained 0.000324 yards over matched MSE on full paths, with a 95% interval of [−0.003147, +0.003670] and wins in 17/32 games. The joint map increased RMSE over the champion by 0.033179 yards, interval [+0.016234, +0.051385]. Intervals resample all frames of a game together, 2,000 draws with replacement, seed 0. The joint model achieved a better distribution score than matched MSE at 1.477169 versus 1.519308 nats per endpoint. Replacing the learned joint map by the product of its own marginals gave 1.465042 nats. On this pilot the learned dependence reduced log-score performance. The product diagnostic preserves the two expected coordinates, so it has identical point predictions.

**Tail behavior.** The training-derived outer support extended ±25.704 yards longitudinally and ±11.407 yards transversely. Bilinear deposition preserves both coordinates inside those bounds. Beyond the support, even a perfect predictor of the encoded target can only put probability on edge representatives. Of 5,038 development endpoints, 47 (0.93%) exceeded one or both outer bounds. All were from 17–48-frame requests. Encoding and decoding the realized endpoints alone gave 0.181760-yard coordinate RMSE on development (0.148671 on training). A post-run attribution found that the 1,324 player-frames belonging to those 47 tracks contributed 89.5% of the joint map's excess squared error over the champion, and 97.2% of its excess on long requests. The physical support is a hard limit. This grouping quantifies where the error occurred and cannot tell how much a different support would recover. All headline metrics include all tracks.

**Model and timing.** All observed athletes' histories were rasterized in a focal release-centered plane aligned to motion and oriented toward the known landing point. Recent versus earlier occupancy and role channels preserve coarse timing, with focal trails, passer, landing and champion landmarks. They discard temporal ordering within each band. A spatial CNN outputs one joint softmax over 225 endpoint cells. A cubic path correction moves the champion to the expected endpoint and preserves the observed release position. The ordinal experiment instead modeled per-frame coordinate marginals. The bridge teacher fit paths conditional on a realized training endpoint. The maps here are predicted entirely at release, including for incomplete passes. The fixed champion's training proposals are in-sample.

The CPU pilot took 69.42 s wall time, 116.02 process CPU seconds, and 2.45 GiB peak process RSS. It used four Torch threads. Preparing all training rasters took 11.68 s. The preloaded end-to-end benchmark included constructing champion source tensors, champion inference, local-plane construction, rasterization, CNN, and decoding physical trajectories. For 32 plays, 103 requested tracks and 1,205 rows, seven interleaved calls after a warmup gave median/p95 latency of 193.55/209.34 ms for champion, 232.04/243.00 ms for joint log score and 235.52/246.37 ms for matched MSE. These timings exclude reading histories from disk. Preparing and predicting the whole development set with the already cached champion forecasts took 5.88 s. Both predictors, raw-key forecasts, probability maps and metadata fit within 14 MB total file contents.

`protocol.md` specifies the pre-fit choices. `spatial.py` implements the plane, splatting, prior, CNN and fractional-time interpolation. `pilot.py` fits both arms, locks predictions, scores and benchmarks them. `result.json` records dependencies on the pinned release inputs, raw CSV and model hashes, costs and intervals. `verify.py` replays all raw keys using saved maps, checks endpoint and release anchors and reconstructs all game intervals. `verification.json` records the replay and the post-run tail attribution. `artifacts.json` indexes the owned files. Map order is given by `runtime/spatial_endpoint_maps/map_keys.parquet`; the two arrays in `maps.npz` are track-major and flatten longitudinal then transverse coordinates (`i*15+j`).

From the repository root the independent replay is:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
TMPDIR="$PWD/runtime/spatial_endpoint_maps/tmp" .venv-neural/bin/python research/spatial_endpoint_maps/verify.py
```

The fitting command uses the same environment, with `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` and `.venv-neural/bin/python -u research/spatial_endpoint_maps/pilot.py > runtime/spatial_endpoint_maps/pilot.log 2>&1`. It overwrites the named artifacts. Use a separate workspace copy to preserve the published run.
