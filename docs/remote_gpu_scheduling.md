# Shared GPU scheduling and optional trainer settings

The coordinator may use remaining VRAM on `t_a800`, including devices with
busy compute. `scripts/run_leading_experiments.py` supplies job validation,
admission and monitoring; the coordinator owns `scripts/train_leading.py`,
remote deployment, profiling and launch. This change performs no remote launch,
installation, GPU query, training or global configuration change locally.

## Job and trainer interface

All added fields default to `None`. Omitted or explicitly null fields add no
trainer flags and are omitted from normalized job records. Existing commands,
immutable launch records and resume plans remain compatible.

| JSON job field | Accepted value | Trainer argument |
|---|---|---|
| `precision` | `float16`, `bfloat16`, `float32` | `--precision VALUE` |
| `optimizer` | Existing `radam`/`adamw`, or `muon_adamw` | `--optimizer VALUE` |
| `muon_learning_rate` | Positive finite number; booleans rejected | `--muon-learning-rate VALUE` |
| `adamw_module_names` | Explicit nonempty JSON array of distinct, nonempty module-name strings | `--adamw-module-names '["head"]'` |
| `ns_dtype` | `float32` or `bfloat16` | `--ns-dtype VALUE` |
| `min_free_mib` | Nonnegative integer; booleans rejected | Scheduling only; no trainer flag |

`muon_adamw` requires both `muon_learning_rate` and `adamw_module_names`.
Muon-specific settings require `optimizer: "muon_adamw"`; an explicit
`transformer_learning_rate` is rejected with that optimizer because it conflicts
with the hybrid grouping. `learning_rate` remains the ordinary AdamW rate.
The trainer owns actual module-name existence, grouping, precision execution,
gradient scaling and optimizer construction. The launcher checks the presence
of every explicitly requested trainer flag through AST before GPU admission,
without importing or executing the trainer. Unsupported trainer options fail
before jobs launch.

The plan contains a JSON array for `adamw_module_names`, not a string containing
JSON. The launcher serializes that array into one subprocess argument; it does
not use Python list repr or shell interpolation. Completion checks the trainer's
recorded argument values, including the parsed module-name array. `ns_dtype`
controls Muon's Newton–Schulz arithmetic independently of model `precision`;
when omitted, the trainer chooses its default. The selected Muon implementation
is explicitly included in immutable job source snapshots even if the trainer
imports it inside an optimizer factory.

For an engineered job, an illustrative explicit configuration is:

```json
{
  "name": "engineered_profiled",
  "model": "engineered",
  "hidden_dim": 256,
  "loss": "gaussian",
  "precision": "bfloat16",
  "optimizer": "muon_adamw",
  "learning_rate": 0.0003,
  "muon_learning_rate": 0.02,
  "adamw_module_names": [
    "backbone.head.head_mu",
    "backbone.head.head_var",
    "backbone.head.head_aux_mu",
    "backbone.head.head_aux_var"
  ],
  "ns_dtype": "float32",
  "min_free_mib": 4096
}
```

The memory minimum and learning rates above illustrate the interface; they are
not measured capacity requirements or an endorsed training recipe. The
coordinator must profile the exact model, batch size, precision and optimizer
and choose a free-memory threshold with headroom before scheduling.

## Admission and monitoring

`Job.min_free_mib` overrides the launcher's global `--min-free-mib` for that job,
including an explicit zero. An unset field retains the global default of
16384 MiB. The override is recorded in the immutable job specification and
cannot change on resume. It never enters trainer arguments or completion
requirements. Jobs with an explicit threshold also record the qualifying
free memory, utilization and admission settings in `gpu_admission`; monitor
snapshots include explicit thresholds in `resource_policy.job_min_free_mib`.

Default admission still permits at most 10% utilization and requires qualifying
samples spanning 30 seconds. For authorized sharing with busy compute, the
coordinator can specify `--max-utilization 100 --idle-seconds 0`; this accepts
100% utilization while retaining each job's free-memory check and optional
`--max-memory-mib` used-memory cap. The launcher uses numeric inventory from
`nvidia-smi` and psutil trainer identities; it never relies on container-visible
GPU process IDs. No default policy or global server setting is changed.

Each pending job refreshes inventory immediately before its admission check,
including jobs considered within the same scheduling iteration. At most one
launcher-owned live job occupies a GPU. A large job that does not fit remains
pending while subsequent smaller jobs are considered. Qualification timers
are separate for each effective free-memory threshold, so a large waiting
job cannot reset a smaller job's timer. Busy samples, insufficient free memory,
or launcher-owned reservations reset the affected qualification window.

Free memory is an admission observation rather than a reservation against
other users. The launcher does not evict processes or retry failed jobs.
Existing monitoring records GPU inventory, job status, ETA and stale-heartbeat
alerts. The coordinator owns adjustments after profiling or external resource
changes. Resume preserves the existing command/environment and source checks.

## CPU verification

The local acceptance command is:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -m pytest -q -x \
  -p no:cacheprovider -o addopts= \
  --basetemp=tests/.tmp/remote_gpu_scheduling tests/test_leading_launcher.py
```

Tests use mocked GPU inventory, process identities and subprocess children.
They check optional flag values and JSON encoding, invalid options, early
trainer-flag rejection, unchanged legacy commands/resume records, completion
argument verification, optimizer source pinning, independent qualification
windows, dynamic memory depletion, later smaller-job admission and one owned
job per GPU at simulated 100% utilization. They do not measure real VRAM,
training stability, remote throughput or performance.

Final local acceptance: **123 passed in 0.30 seconds**, with
`CUDA_VISIBLE_DEVICES=''`, Python from `.venv-neural`, four OpenMP threads and
one OpenBLAS thread. No real subprocess child or GPU inventory query was used.
An initial added loop fixture had an incorrect mock function signature; that
fixture was corrected before the final successful run.

The coordinator's trainer exposes the exact flags above and preserves FP16
when precision is unset. Its current 36-job plan explicitly selects FP32 for
new geometric, path, probabilistic, generative and dynamic-relation jobs.
The coordinator still owns smoke profiling and measured VRAM thresholds before
freezing sources and launching; this launcher acceptance does not supply those
measurements.
