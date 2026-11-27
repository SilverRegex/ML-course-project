# CPU serving for the four-path role/corridor forecast

The one-play callback reproduces the energy-head transfer on all 62,758 original development requests with pooled coordinate RMSE **0.47296020205 yards**. The official local gateway accepted all **5,837 public mock requests**. The mock provides an interface check and has no ground-truth score. [Final receipt](receipt.json)

```python
from research.role_energy_serving.gateway import predict

xy = predict(test, test_input)
```

`test` supplies IDs and requested frames for one play and `test_input` supplies the observed player histories. The callback returns float64 `x`, `y` in incoming request order. It accepts official Polars inputs and supports pandas inputs. The three CPU weight files are loaded lazily from their original locations and verified by SHA-256 before deserialization. The class constructor also accepts explicit weight paths. [Callback](gateway.py) · [Predictor](predictor.py)

The callback reuses `parse_play` to validate the release and `integrated_batch` with a one-play batch. A temporary hook captures the role model’s own 256-channel post-attention player representation during its sole forward pass. The native moving-corridor readout corrects that pass's point proposal. The energy head consumes the captured representation, six sampled displacements of the corrected native path and the request duration. It assigns four probabilities per play. For each requested player/frame, the callback converts the four offsets back to original field directions, takes their probability-weighted mean in float64, adds the native position and restores request order. The capture lock scopes the temporary hook to the requesting play during concurrent calls. [Verified release feature construction](../role_corridor_energy/release_data.py) · [Transfer forecast arithmetic](../role_corridor_energy/forecast.py)

| Check | Result |
|---|---|
| Raw development inputs | Weeks 17–18, 32 games, 1,559 plays and 62,758 requested rows. Request and observed-history rows independently shuffled for every play. Exactly 1,559 observed role-encoder calls. |
| Development parity | Serving RMSE 0.47296020204673567 yards; archived mean 0.47296020253367854 yards. Maximum absolute point-coordinate difference 1.0062e−6 yards. The four offsets differed by at most 1.1921e−6 yards and play probabilities by 3.15e−8. The reconstructed weighted mean matched the served output exactly. |
| Field direction | All 33,328 leftward rows (810 plays) and 29,430 rightward rows (749 plays) matched their archived keys. Maximum point-coordinate differences were 9.60e−7 and 1.01e−6 yards respectively. |
| Official local mock | Original public inputs, 49,753 observed rows, 5,837 requests, 143 plays and three games. Exactly 143 encoder calls. All IDs and gateway order matched. A fresh model replayed each play with independently shuffled rows and reproduced every output coordinate exactly by ID. |
| Contract tests | 23 CPU cases passed in 3.12 seconds, including eight energy-serving cases. Covered weighted means, symmetry, request ordering, singleton and 48-frame horizons, invalid keys, bad weights, concurrent hook isolation and the Polars callback. |

The transfer archive was produced in batches, whereas serving invokes the model once per play. The coordinate tolerance was 2e−4 yards and the RMSE tolerance was 2e−6 yards, taken from the native corridor serving check. The verified transfer receipts, input hashes, three weight hashes, dependency identities and sealed forecast hashes are recorded in the final receipt. [Development diagnostics](../../runtime/role_energy_serving/development_replay/receipt.json) · [Mock diagnostics](../../runtime/role_energy_serving/mock/receipt.json) · [Contract tests](../../tests/test_role_energy_serving.py)

The development replay took 26.23 s wall time with three workers and one Torch thread per worker. Median callback latency was 36.98 ms and p95 was 39.31 ms. Peak individual worker RSS was 693.1 MiB. The official local mock gateway took 6.78 s after the 0.115 s model load. The mock process, including independent replay, peaked at 675.1 MiB RSS. These memory figures describe individual processes. The development and mock jobs used disjoint CPU affinities within a five-core allocation. The initial development driver attempted to reconfigure Torch interop threads on a reused worker; the completed run initialized each worker once and wrote its artifacts to a fresh directory. [Development log](../../runtime/role_energy_serving/development_run.log) · [Mock log](../../runtime/role_energy_serving/mock.log)

## Reproduce locally

From the repository root, run the following with the existing model dependencies. Both replay commands require a fresh output directory to preserve existing artifacts. The first command runs raw weekly inference, publishes the forecasts, then reads labels and compares with the verified transfer. The second uses the unmodified official local server and gateway over localhost and writes its local mock artifact under the specified output directory.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 20-22 .venv-neural/bin/python -Bu -m research.role_energy_serving.replay --output runtime/role_energy_serving/new_development
taskset -c 23-24 env no_grpc_proxy=localhost,127.0.0.1,::1 .venv-neural/bin/python -Bu -m research.role_energy_serving.mock --output runtime/role_energy_serving/new_mock
taskset -c 20-22 .venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runtime/role_energy_serving/new_test_tmp tests/test_role_energy_serving.py tests/test_role_corridor_serving.py
```
