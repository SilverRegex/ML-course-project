# Local delivery of the 0.468095-yard route-clock ensemble

**Accepted for local CPU inference.** The [inference ZIP](../../runtime/route_clock_delivery/route-clock.zip) produces the original callback's coordinates bit-for-bit on the official public mock and all 62,758 development player-frames. The 0.468094576212-yard coordinate RMSE is the [prior development result](../route_clock_serving/README.md), not a new score. No fit, new label evaluation, credential access, upload, submission or hosted run took place.

## What to deliver

Deliver only `runtime/route_clock_delivery/route-clock.zip`: **55,985,643 bytes**, SHA-256 `de2ac682013c1e45fad3c8b4fdd04a5937804e3e07b1bec05485a9c1a95aea8a`. Its 11 members occupy 60,505,545 bytes extracted. The four Python modules, normalization constants and five pickle-free weight archives implement two synchronized-time models (25% each; fixed exponential moving averages after 120 training passes) and the frozen role/corridor/energy predictor (50%). The last member is the [manifest](../../runtime/route_clock_delivery/payload/manifest.json). There is no evaluator, weekly data, forecast table, training cache, optimizer or environment inside the ZIP. The public evaluator and all replay evidence remain outside it.

Verify the archive against the SHA above before extracting into a clean directory. In a fresh Python process with the extracted directory first on `sys.path`, use:

```python
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from adapter import predict

points = predict(test, test_input)
```

Pass one play's public request and observation tables as pandas or Polars data frames. The callback returns finite float64 `x,y` in request order, in the same table type as `test`. The local public gateway adds request IDs; the callback does not. No path to the project checkout or original checkpoints is required for prediction.

**Tested environment:** Linux x86-64, Python 3.13.11, torch 2.6.0+cu124 in CPU-only mode, NumPy 2.5.5, pandas 2.3.3, Polars 1.36.1, SciPy 1.18.1, PyArrow 22.0.0. The official external gateway also used grpcio 1.76.0 and protobuf 6.33.2. Other library versions, hardware and hosted environments have not been certified.

## What passed

| Check | Independent comparison | Result |
|---|---|---|
| Public gateway | Unmodified official local gateway vs. the original callback in another process, with independently shuffled observations and requests | 5,837 unique keys, 143 plays, 3 games; exact request-ID order, identical x/y bits |
| Raw week 17 | Packaged callback vs. accepted raw points, keyed by game, play, player and frame | 33,076 keys, 809 plays; identical x/y bits |
| Raw week 18 | Same comparison, independently generated requests | 29,682 keys, 750 plays; identical x/y bits |

The raw replay covers **125,516 coordinates across 32 games**, with **0 yd** maximum discrepancy. Each of the three backbones ran once per play. Four fresh workers alternated pandas/Polars inputs and independently shuffled both tables. A worker could read its own week's observation CSV, not the weekly labels, evaluator, native weights, training caches or archived forecasts. Linux Landlock read restrictions were installed before numerical imports or additional threads. All workers used an empty inherited environment except for explicit local settings; the mock used localhost gRPC. This was filesystem read isolation, not a network namespace test.

The [mock receipt](../../runtime/route_clock_delivery/validated/mock.json) was written before raw inference began. Each raw worker wrote a checksum of its forecasts. A separate process validated coverage and wrote the [aggregate seal](../../runtime/route_clock_delivery/validated/raw_seal.json) before the comparison process opened the accepted reference. Inspect the [validation receipt](../../runtime/route_clock_delivery/validated/receipt.json) for timings and hashes. The official gateway's `submission.parquet` is its **local mock output only**.

On this host, with numerical execution single-threaded per worker and the entire launcher restricted to logical CPUs 68–77, the warm public callback took **92.7 ms median / 98.2 ms p95** across 143 plays. Loading the model took 0.295 s; the local gateway loop took 14.35 s (16.34 s including imports and setup). Four parallel raw workers had per-shard medians of 87.4–88.5 ms and p95s of 91.4–95.0 ms. The two owned directories together occupy about **120 MB**, including the extracted payload, logs and audit-only forecasts.

## Reproduce or inspect

Run from the repository root, with the existing local environment; nothing needs to be fetched. On a clean checkout with the pinned inputs present, the build command is `taskset -c 68-77 .venv-neural/bin/python -B research/route_clock_delivery/build.py runtime/route_clock_delivery`. Do **not** rebuild into the accepted directory. The [build receipt](../../runtime/route_clock_delivery/build.json) records two byte-identical ZIPs made from a single generation of input bytes, not two independent training or environment builds.

```bash
study=research/route_clock_delivery
out=runtime/route_clock_delivery
echo "de2ac682013c1e45fad3c8b4fdd04a5937804e3e07b1bec05485a9c1a95aea8a  $out/route-clock.zip" | sha256sum -c -
taskset -c 68-77 bash "$study/validate.sh" repeat >"$out/logs/repeat.log" 2>&1
taskset -c 68-77 .venv-neural/bin/python -IB "$study/provenance.py" "$out/repeat"
```

`repeat` must be a fresh directory name. The recorded run used `validated`. The launcher refuses to overwrite evidence, writes per-worker [logs](../../runtime/route_clock_delivery/validated/logs), and monitors disk usage every five seconds. The [source receipt](../../runtime/route_clock_delivery/validated/delivery.json) binds the model and validation receipt to the [source-only snapshot](../../runtime/route_clock_delivery/validated/source-generation.zip): exact bytes of all 11 inference source inputs and five build/validation files, with no weights or data. This snapshot is provenance, **not** the inference ZIP. Earlier diagnostic logs were retained separately; only `validated/` is acceptance evidence.
