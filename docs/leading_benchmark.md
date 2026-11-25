# Leading-model inference benchmark

`scripts/benchmark_leading.py` measures completed checkpoints from
`scripts/train_leading.py` on one deterministic set of cached validation
histories. It restores each `best.pt` through `make_model`, including recorded
width and controls, and strictly loads its state dict. It performs no training,
loss computation, model selection, dependency installation or source changes.
Supported names are `champion`, `target_interaction`, `spatiotemporal`,
`coarse_to_fine`, `selective`, `recurrent_delta`, `rope_recurrent`, and
`dual_auxiliary`, including their checkpoint-recorded controls.

After the parent assigns an available GPU and all runs finish:

```bash
.venv-neural/bin/python -B scripts/benchmark_leading.py \
  --root out/neural/leading_round_20261125/runs \
  --output research/leading_methods/benchmark_cuda \
  --cache data/cache/leading_reference --device cuda:0 \
  --plays 143 --repeats 5 --warmup 2
```

`--device cpu` uses four PyTorch CPU threads. CUDA devices require an explicit
index. The script does not inspect availability among GPUs or allocate one
automatically; the parent schedules it after training. `--output` must be a new
workspace directory outside the run root and cache. Progress and failures are
written to `events.jsonl` and compact stdout records. Long runs report progress
every 30 seconds, rather than printing prediction tensors.

## Completion and reproducibility

Each discovered run must have `result.json`, matching `conditions.json`, a
complete final `status.json`, `split.json`, and a checkpoint matching the result
SHA-256. A still-running checkpoint is refused even if a usable `best.pt`
already exists. All discovered runs must pass; active runs are not silently
skipped. `--root` is a directory whose direct subdirectories are runs, or one
run directory itself. A launcher root automatically resolves its `runs/`
subdirectory. Direct directories are included only when they own a
`conditions.json`, `best.pt`, or `result.json` marker. A marked incomplete run
fails completion validation; `jobs/`, `source/` and nested metadata are never
interpreted as runs or searched for alternate checkpoints. An unmarked empty
directory is not a checkpoint. The script cannot infer a model that has no run
directory/marker; the parent must separately verify its expected job list.
Checkpoint model name, width, controls, selected pass, score and
conditions must agree with the completed result. No selection weights are
averaged or further adapted. Parameter count is recomputed after restoration.

The common cache is checksum-verified and must match every run's cache hash.
The restored model and its imported model dependencies must match their
recorded training hashes, and the pinned reference configuration must match
the cache. `selective` additionally requires its imported champion components
and target-interaction Entmax primitive to match. Unrelated model hashes are
retained as provenance but excluded from this checkpoint's source check. A
changed current model/dependency requires its checksum-matching archived source;
missing or tampered archives are refused.

Trainer and dataset-adapter evolution does not invalidate older checkpoints
when their archived sources remain checksum-verifiable. Use the current file
if its hash matches, otherwise the run's recorded
`source/scripts/train_leading.py` or `source/src/nfl_leading_dataset.py`.
Only the verified trainer's `make_model` function is compiled; its imports,
training top level, loss and main are not executed. The verified dataset module
is imported separately. Selected model sources and their explicitly imported
local model dependencies are compiled into a private module cache from verified
current or archived bytes. Missing/tampered snapshots fail rather than
substituting an unrecorded implementation. Other shared imports are verified against current
files. `verified_source_paths` records exactly which files were used. No
`sys.modules` replacement or changes to model/trainer sources are performed.

Prepared inputs are reused per adapter checksum, preserving each run's recorded
input path on the same sorted cache histories. All adapter versions must agree
on play/player/history/request sizes. Artifact and applicable source hashes are
checked again before publishing final metrics. Actual input-field lists are
stored per model; the global list records all allowed fields.

Validation plays are sorted numerically by `(game_id,play_id)`. By default the
first 143 plays from the cached weeks 17..18 are used for every model; cache
row order, prediction quality and model name do not influence selection. The
script fails if the requested count exceeds the available validation count.
For full checkpoints, the entire saved validation split must match the common
cache. The exact selected play identities and actual player/history/request
sizes are included in `metrics.json`.

`--allow-smoke` explicitly permits completed smoke checkpoints. Smoke records
and an evidence set containing any smoke record are labeled diagnostic only.
They use the same selected cache histories; their training/selection subset
need not contain all selected plays. They must still use the same cache, and
their saved validation plays must be a subset of its temporal validation set.
These measurements are for exercising the benchmark path, not final model
performance claims. Full and smoke evidence should use separate output roots.

## Label exclusion and layout

Raw future coordinates in the shared cache are never passed to models. Before
dataset preparation, `o_data` values and `o_df` rows are replaced with stationary
dummy coordinates at the last observed positions. Only the existing future
array shape supplies request-player count and horizon metadata; it supplies
no future position values. Source preparation may calculate discarded dummy
targets. An explicit input allowlist removes targets, auxiliary targets,
future masks and sample indexes before custom collation and device transfer.
The common `target_mean/std` remain unbatched `[2]` tensors. Validation uses
no augmentation or loss evaluation.
The allowlist also accepts observed `raw_motion[B,P,20,6]`, canonical
`x,y,s,a,mathematical dir,o` in yards, yards/s, yards/s² and degrees, when the
recorded adapter supplies it. Older adapters without this field remain valid
for their old models. `dual_auxiliary` and the default raw-feature
`recurrent_delta` require it and fail if their recorded adapter lacks it;
the benchmark does not infer angles or invent raw acceleration. Optional
`rope_recurrent` raw motion follows its own recorded model implementation.

This is the common runner's padded layout: batch size one, 22 player slots,
20 observed-frame capacity and 48 forecast-frame capacity. Actual players,
observed history length and requested horizon vary by play and are recorded.
Player/history masks preserve those differences; the tensor dimensions are
not cropped to a model-specific optimum. The full compatible forward is
computed, including all returned standard and declared task fields. Requested
metadata may influence the source static horizon feature,
but future position values and future supervision masks cannot enter inputs.
The benchmark does not represent private-test data, private-test runtime,
or scoring. No accuracy or leaderboard claim follows from this sample.
The common normalized fields use archived champion statistics; reconstructed
raw-feature encoders may also apply their documented fixed physical scales.
The archived statistics' fitting provenance is unknown; these
are not newly fitted training-only statistics or the unavailable author's exact
coarse-to-fine scalers.

`dual_auxiliary` has a learned primary prediction and three dense task outputs:
`input_pair[1,22,20,20,2]`, `endpoint[1,22,20,2]`, and
`correspondence[1,22,20,48,2]`. Its standard `raw_variance`, `auxiliary_mean`
and `auxiliary_raw_variance` are zero compatibility placeholders. The benchmark
requires those standard shapes and zeros, and checks the three extra tasks
for shape, finiteness and repeat equality. It times their full computation,
not an optimized primary-only serving path. Placeholder fields are neither
learned Gaussian uncertainty nor three additional champion Gaussian heads.
Other model names retain four learned compatible heads. Per-model
`forward_contract` documents the difference; no runtime is claimed to match
the unavailable author's actual inference-only implementation.

## Timing and memory definitions

Inputs are prepared once on CPU. One play's allowlisted tensors are transferred
to the assigned device before its warmup and repeats; transfer time is tracked
separately. Each play receives `--warmup` untimed forward calls (default two),
then `--repeats` timed calls (default five). Warmup is per play and covers that
play's dynamic mask path. Repeats for a play run consecutively, in fixed sorted
play order. Forward uses `eval()` plus `inference_mode()`, FP32, no autocast,
disabled TF32 and deterministic math attention, with seed zero. Recurrent
modules flatten their weights before measurement, matching the current
runner's evaluation policy without training or altering saved checkpoints.

The timer uses `perf_counter_ns`. On CUDA it synchronizes the selected device
before starting and after the forward returns, so completed kernel execution
and the post-call synchronization overhead are included. CPU includes Python
and model forward overhead. Timing excludes imports, cache preparation, model
restoration, input transfers, warmup, output CPU copies, equality/finite checks,
coordinate decoding and file writes. This is model-forward latency, not an
end-to-end serving latency or a throughput benchmark.

| Field | Definition |
|---|---|
| `latency_median_ms` | Median of all measured batch-one calls pooled over plays and repeats |
| `latency_p90_ms` | Linear-interpolated 90th percentile of that same call pool |
| `latency_pooled_mean_ms` | Arithmetic mean of that call pool; equal repeat counts give each play equal weight |
| `total_measured_seconds` | Sum of every measured call, including all repeats |
| `mean_total_per_repeat_seconds` | Mean of total latency over the selected plays at each repeat index |
| `total_per_repeat_seconds` | The individual totals over selected plays, one per repeat index |
| `load_seconds` | Checkpoint deserialization, metadata validation, factory construction, strict state loading and device transfer/synchronization; excluded from latency |
| `cache_preparation_seconds` | Cache deserialization, pinned reference loading, selection, placeholder construction and prepared CPU inputs; excluded from latency |
| `input_transfer_seconds` | Sum of separately synchronized transfers of one input play at a time |
| `peak_cuda_memory_allocated_bytes` | Absolute process-local PyTorch allocation high-water mark after reset, including resident model, input and output tensors, warmup and measured forwards |
| `baseline_cuda_memory_allocated_bytes` | Allocated PyTorch device memory with the restored model resident before transferring benchmark inputs |
| `peak_cuda_increment_bytes` | Absolute peak minus that baseline |

CUDA peak statistics are reset for each restored model after loading and before
benchmark input transfers. They exclude restoration's transient allocation
peak. Allocated memory differs from reserved allocator memory, total GPU
memory, driver/context memory and other processes' allocations. CPU memory
fields are null; no CPU peak estimate is invented. Model objects are released
between runs. Inference equality checks retain CPU references, not all GPU
outputs, so memory does not grow with the number of selected plays.

All four standard tensors and declared model-specific task outputs must be
finite and match the first evaluation of the
same play within `rtol=1e-5, atol=1e-6`. The reference is the first warmup call,
or first measured call if warmup is zero. Checks run outside latency timing,
and the maximum observed absolute difference is reported. A mismatch fails
the run rather than producing performance evidence. Equality is checked only
on the same device/software run, not across GPU types or dependency versions.

## Artifacts and limits

`metrics.json` records model/checkpoint/source hashes, restored selected pass,
parameter count, controls, raw per-device statistics, equality tolerance,
actual Python/NumPy/pandas/PyTorch/CUDA versions, GPU properties, CPU threads,
actual/allowlisted input fields, resolved verified source paths, forward-output
semantics, and exact sample identities. `comparison.csv` gives one row per model.
`timings.csv` stores per-play sizes, latency summaries and repeat samples.
`events.jsonl` records progress or failure. Results/checkpoints/cache/source are
read-only; benchmark evidence is written only in the new output directory.

Model size, masks, architecture, width and output capacity are not matched
beyond the shared padded interface. This is a deterministic first-play sample,
not a random population estimate. Five repeats do not supply a confidence
interval for hardware variability. CPU scheduling, clock/thermal behavior,
shared GPU contention, Python checks inside models, and allocator state can
affect time. The first restored model can also encounter one-time backend
initialization beyond its warmup. Compare measurements only with their exact
protocol, hardware and sample. Model load time should not be folded into
per-play latency, and validation inference speed is not private-test speed.

The focused tests need no GPU, real checkpoint, cache or training run:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -m pytest -q \
  -p no:cacheprovider -o addopts= tests/test_leading_benchmark.py
```

The original four-model implementation passed a completed-checkpoint CPU
diagnostic using four numerically sorted validation plays, two measured
repeats, one warmup per play, batch size one, FP32 and four CPU threads in
`.venv-neural` with PyTorch 2.6.0+cu124. Every repeated output tensor matched
exactly in that diagnostic, and input artifact hashes were unchanged. Temporary
evidence was removed after the check. No GPU measurements or final-checkpoint
performance conclusions are reported by that smoke check.
Support for the newly added model names, archived factory/adapter restoration,
optional raw-motion input and dual-task semantics is verified with synthetic
CPU metadata/output fixtures. No full or GPU benchmark is launched by this
compatibility change; the parent runs profiling after checkpoints complete.
