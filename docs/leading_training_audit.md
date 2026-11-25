# Eight-job training reproducibility audit

Read-only runtime audit on 2026-11-25, 17:15–17:23 Asia/Shanghai
(09:15–09:23 UTC). Launch commit: `5765a5d`. No immediate blocker was found
for the six running jobs or the two queued jobs. This is an in-progress
reproducibility review, not a result comparison or completed-run certification.
Only this audit document was written; no sources, plans, jobs, thresholds, or
packaging were changed, and no tests/training were started.

## Evidence and fixed conditions

- Requested plan: `research/leading_methods/top_places_plan.json`.
- Immutable run plan: `out/neural/top_places_round_20261125/plan.json`.
- Run root: `out/neural/top_places_round_20261125`; monitor launcher PID
  `4023578`, distinct from the client session identifier `37061`.
- Plan ID: `2bd66c01d81f48a4804f605fa063c647`.
- Immutable plan SHA-256:
  `252be2449a65932553d713f197dcb693c2a8bd30e3eced8994afadf5e581f07e`.
- Trainer SHA-256:
  `0311292fc2b1d0e7b5a9d5006799dbb3f159d5045306b3aeee1362ffc4ddbfbe`.
- Cache SHA-256, independently rehashed:
  `755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd`.

All eight immutable plan entries agree with the requested plan. The six saved
commands and their `conditions.json` agree with every explicitly planned job
field. All use 120 actual passes, seed 0, batch 64, two DataLoader workers,
four Torch/OpenMP threads, and `cuda:0` inside a single-GPU visible-device
environment. No smoke limits are present. Each live job records 12,544 training
plays/498,849 target rows and 1,559 validation plays/62,758 target rows, matching
the documented weeks 1–16 versus 17–18 split. All six recorded the launch
commit `5765a5dad5f223d1f8fa5775109e56063e72ea9d`.

Saved environments contain only `CUDA_VISIBLE_DEVICES`, `PYTHONHASHSEED`,
`CUBLAS_WORKSPACE_CONFIG`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and
`PYTHONUNBUFFERED`. These values match the live processes. Proxy URLs, tokens,
and cookies are not in the launch records. Runtime environment checks printed
only matching training fields, never the rest of the inherited environment.

## Jobs, recipes, and ownership

Snapshot below: 09:20:24 UTC. All shown passes are completed passes out of 120;
peak memory is Torch peak allocated MiB for batch 64, not total GPU allocation.
All six masters matched saved PID/create-time and full command/output path.
Each had two inherited-command DataLoader descendants; those workers are not
independent trainers. Physical GPU UUIDs agree with the current device query.

| Job | Physical GPU / trainer PID | Actual recipe | Completed passes / allocator peak MiB |
|---|---|---|---|
| `champion_physical_huber_seed0` | 0 / 4024480 | Physical temporal Huber; default champion architecture | 41 / 729 |
| `second_recurrent_huber_seed0` | 1 / 4024482 | Width-128 recurrent model; physical temporal Huber | 41 / 1,075 |
| `third_dual_auxiliary_seed0` | 2 / 4024484 | Width 384; physical Huber plus three auxiliary terms; AdamW | 23 / 3,208 |
| `fifth_rope_huber_seed0` | 3 / 4024487 | Width-128 RoPE/recurrent model; physical Huber; EMA 0.995 | 19 / 4,105 |
| `third_primary_only_seed0` | 4 / 4024489 | Same width-384 architecture and AdamW recipe; physical Huber without auxiliary supervision | 29 / 3,649 |
| `fourth_horizon34_huber_seed0` | 5 / 4024498 | Width-128 target interaction; `prediction_horizon=34`; physical Huber | 32 / 1,378 |
| `second_recurrent_gaussian_seed0` | Pending; no command/PID yet | Planned width-128 recurrent Gaussian primary/motion control | Not launched |
| `fifth_no_rope_huber_seed0` | Pending; no command/PID yet | Planned width-128 fifth counterpart with `rotary=false`, physical Huber, EMA 0.995 | Not launched |

Physical Huber uses a 0.5-yard threshold and `exp(-0.03*t)` once, where `t=0`
at forecast frame 1, divided by the unweighted valid-coordinate count. Inputs
are decoded to yards before loss; no champion motion auxiliary objective is
included in the position-only jobs. Default shared optimization is RAdam,
learning rate 0.0005, weight decay 0.0001, clipping norm 200, constant rate,
and EMA 0.9995 beginning before pass 31. Both fifth jobs explicitly override
EMA to 0.995; their RAdam optimizer is a documented substitution for Muon.

Both third jobs actually have AdamW parameter groups at 0.0003 for remaining
parameters and 0.00005 for attention parameters, cosine scheduling to 0.00001,
weight decay 0.0001, clipping norm 1, and EMA 0.999 after pass 30. Saved groups
contain 2,547,708 remaining and 4,802,432 attention parameters. The attention
group uses instances of `MultiheadAttention` and `TransformerEncoderLayer`;
exact original author groups cannot be inferred. The auxiliary job's recorded
components follow `position + input_pair + 0.1*endpoint + 0.1*correspondence`.
The primary-only job still computes the auxiliary heads, matching the declared
supervision control rather than a head-removal efficiency comparison.

The Gaussian and no-RoPE jobs are validated only as queued plan entries and
pinned source closures. Their eventual saved commands, resolved defaults,
live identities, and completion artifacts require a follow-up audit.

## Source integrity and closure

For each live job, all 14 required source files match its read-only
`jobs/NAME.source/manifest.json`, launch record, immutable per-job plan map,
workspace bytes, and launch-commit bytes. Every trainer-owned source copy also
matches the hashes in `runs/NAME/conditions.json`; its extra unrelated source
files do not alter the required closure. Both queued jobs' required workspace
hashes still match their immutable plan maps.

The common closure contains the archived champion `source.py`, trainer,
reference runner, imported seed helper, leading dataset/objective/Huber modules,
loss and sequence utilities, and their local inference/data dependencies. Each
job adds its selected model. Full AST inspection of every captured local module
found no uncovered local import on these selected execution paths. Omitted
imports are other `make_model` branches, the unused `train_neural.main` model
branches, and the dual-loss import when a non-dual loss is selected.
`nfl_leading_objectives.leading_objective` dynamically imports
`nfl_dual_auxiliary.extra_loss`; it is covered by the dual model's explicit
source root in both third jobs. The current model modules have no further local
imports hidden in their methods.

This does not establish a general dynamic-import guarantee: the closure builder
skips function/class bodies, so future function-local dependencies need manual
review or explicit inclusion. Source copies preserve provenance; child commands
execute the workspace trainer, not a sandboxed snapshot. Required source files
must remain frozen until all queued launches and this round finish. Changes to
unrelated files such as the benchmark script do not change the required closure.

## Resource contention, progress, and queue policy

Actual launcher settings are GPUs 0–5, parallel maximum 6, used-memory maximum
45,000 MiB, free-memory minimum 20,000 MiB, utilization maximum 10%, and an
idle window of 30 seconds. Before launch, monitor samples at 09:10:14 and
09:10:29 UTC showed every selected GPU at 3 MiB used, 81,225 MiB free, and 0%
utilization. Jobs were assigned at 09:10:44–45 UTC, after the qualifying window.
The launcher refreshes the device query before each individual assignment.

Admission limits are not limits on an already-running job. Recorded external
contention increased total allocations/utilization well beyond the admission
thresholds without triggering termination. At 09:15:59 UTC:

| GPU | Total used MiB | Free MiB | Utilization |
|---|---:|---:|---:|
| 0 | 68,248 | 12,980 | 100% |
| 1 | 69,230 | 11,998 | 99% |
| 2 | 71,092 | 10,136 | 99% |
| 3 | 72,714 | 8,514 | 99% |
| 5 | 19,724 | 61,504 | 99% |

GPU 4 subsequently reached 39,589 MiB used/41,639 MiB free at 100%
utilization. The 09:20:24 UTC read-only query saw lower allocations on GPUs
0–5 (1,598–6,046 MiB used and 75,182–79,630 MiB free), confirming that these
are time-varying observations. Aggregate device data do not establish exact
ownership of each external allocation; own ownership is based on subprocess
identity, its visible-GPU mapping, and recorded allocator peaks, never
`nvidia-smi` process IDs.

At 09:20:24, all six trainers were alive with status ages 2–18 seconds, zero
skipped optimizer steps across all completed passes, finite recorded training
losses, and no traceback errors or monitor stall alerts. The 600-second
status-mtime stall check remains active; it warns without killing a child.
Some contention-window passes took 1.93–3.86 times the first-five-pass median
(batch 64, same job/recipe; measured through 09:23:34). This supports a throughput
slowdown, not a dead-process finding. Lifetime-average ETAs can lag resource
changes. No threshold override, termination, or restart is warranted by these
observations alone.

Both queued jobs wait for an owned slot to finish and a selected GPU to pass
admission again for 30 seconds. External allocations above 45,000 MiB, free
memory below 20,000 MiB, or sustained utilization above 10% can keep them waiting
indefinitely. If that occurs, report the observed bottleneck and request a
parent policy decision; do not silently lower thresholds or add GPUs. Current
peaks are well below the free-memory guard, but future external growth is not
reserved against.

## Documentation discrepancies and claim limits

The actual eight-job recipes match `top_places_reproduction.md` and the
second/third/fifth/fourth reconstruction notes. Two reporting issues need care:

1. `leading_launcher.md` labels its AdamW example as the third reconstruction
   but uses `model: "rope_recurrent"` and a matching fifth-model run name.
   The real third jobs correctly use `dual_auxiliary`; this is a documentation
   example error, not a runtime recipe error. Leave the frozen plan/source alone.
2. Champion conditions record the CLI `hidden_dim=128`, but the factory calls
   `ChampionModel()` without that value. Its effective merge/decoder widths are
   the documented 256/32 defaults, with 5,005,452 parameters. Reports must use
   effective architecture dimensions rather than interpret this ignored CLI
   value as a width-128 champion.

Archived normalization statistics have unknown fitting provenance. Current
competition data, shared augmentation, 20/48 capacities, local layer/feature
choices, and optimizer substitutions are declared adaptations. Older-data
pretraining, pseudo-labels, original ensemble, full author implementation, and
winning-score reproduction are absent. Validation is the repeatedly used
temporal split, not grouped out-of-fold or official private evaluation.
After completion, verify final result/checkpoint/prediction checksums and rescore
all keyed predictions before making accuracy or stability claims.
