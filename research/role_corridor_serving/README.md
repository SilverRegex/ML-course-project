# Serve the role model with its moving-corridor correction

Use `predict(test, test_input)` once per play. The named gateway callback loads both CPU weight files once per process, verifies their SHA-256 hashes before deserialization, and returns float64 `x` and `y` in the incoming request order. It accepts the official Polars DataFrames and also accepts pandas. The class API takes explicit weight paths if the files are stored elsewhere. [Callback](gateway.py) · [Predictor](predictor.py)

```python
from research.role_corridor_serving.gateway import predict

xy = predict(test, test_input)
```

Each call rebuilds its inputs from observed tracking and request metadata. It normalizes the latest 20 frames using the training statistics embedded in the role checkpoint, forecasts a complete path for every requested player, and anchors it at that player's measured release position. It then computes the moving ball corridor and opposing-player features on those new paths at five anchors. The saved readout adds its correction in the original field axes. Only the loaded models persist between calls. The default weight files total 20,198,838 bytes. The manifest records exact paths, package versions, architecture and feature source hashes, the upstream study, and verification receipts. [Dependency manifest](manifest.json) · [Original model study](../role_corridor/README.md)

**Input contract.** Supply one game/play with 1–22 players, a common consecutive observation clock of at least two frames, finite tracking, one direction and one supplied landing point. Each player needs a stable role and prediction flag. Exactly one observed `Passer` and one observed `Targeted Receiver` supply the encoder's relative features. The passer can be context only. The corridor supports requested `Defensive Coverage` and `Targeted Receiver` players and handles an empty set of requested opponents. For each flagged player, supply exactly one request for each frame from 1 through the common `num_frames_output` (1–48). Request and history rows may be independently permuted. The predictor raises `ValueError` for missing/duplicate keys, gaps, out-of-range requests, or ambiguous roles. The optional request `id` must be unique and non-null when present. The gateway attaches it to the returned coordinates. [Contract tests](../../tests/test_role_corridor_serving.py)

| Verification | Result |
|---|---|
| Development replay | 62,758/62,758 keys across 1,559 plays and 32 games in weeks 17–18. One-play RMSE was **0.474621624822 yards** versus archived **0.474621624814**. The largest coordinate discrepancy was **1.1921 × 10⁻⁷ yards**. |
| Direction and row ordering | All 810 leftward and 749 rightward plays had shuffled requests and shuffled history. Every prediction matched its archived key. Reflection and invalid-input cases also passed in dedicated tests. |
| Official local mock gateway | Accepted 5,837/5,837 requests from 143 plays in three games. Returned finite float64 coordinates. The local output contains `id`, `x`, `y` in gateway order. A fresh model repeated every play with independently shuffled inputs and reproduced every coordinate exactly by request ID. |
| Time and memory | With one Torch thread per process, development replay took 18.42 s using four processes. The official mock gateway took 6.20 s. Direct mock callbacks on a fresh load took 34.60 ms median and 35.98 ms p95 per play. The mock process peaked at 688 MiB RSS. |
| Contract tests | 15 passed in 2.42 s, CPU only, one Torch thread. |

Independent replay first generates requests using flags/horizons and forecasts from the raw weekly input CSVs. It opens the raw target CSVs and archived integrated forecasts for scoring after writing the predictions. The original study's role-only and static-corridor scores and paired comparisons remain in its upstream receipt. The public mock supplies an interface and reproducibility check. Its hidden outcomes are unavailable. [Development receipt](development.json) · [Mock receipt](mock.json) · [Upstream receipt](../role_corridor/result.json)

From the project root, the following commands reproduce the checks in the local workspace. The mock starts the official local gRPC server and gateway and writes their output in `runtime/role_corridor_serving/mock_gateway/`.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
.venv-neural/bin/python -Bu research/role_corridor_serving/replay.py
no_grpc_proxy=localhost,127.0.0.1,::1 .venv-neural/bin/python -Bu research/role_corridor_serving/mock.py
.venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runtime/role_corridor_serving/test_tmp tests/test_role_corridor_serving.py
```

The mock receipt identifies both the gateway-produced local file and a second table that joins predictions to the public player/frame keys. [Keyed public mock output](../../runtime/role_corridor_serving/mock_request_predictions.parquet)
