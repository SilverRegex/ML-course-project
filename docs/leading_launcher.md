The launcher runs an explicit JSON plan using `scripts/train_leading.py` and
the existing `data/cache/leading_reference` cache. It does not create a cache,
install dependencies, or retry failed jobs. The parent chooses when to launch.

For the requested champion and fourth-place interaction controls, save a plan
inside the workspace, for example `research/leading_methods/top_places_controls.json`:

```json
{
  "jobs": [
    {
      "name": "champion_physical_huber_seed0",
      "model": "champion",
      "seed": 0,
      "epochs": 120,
      "loss": "temporal_huber",
      "huber_delta_yards": 0.5,
      "time_decay": 0.03,
      "optimizer": "radam"
    },
    {
      "name": "target_interaction_physical_huber_seed0",
      "model": "target_interaction",
      "seed": 0,
      "epochs": 120,
      "hidden_dim": 128,
      "loss": "temporal_huber",
      "huber_delta_yards": 0.5,
      "time_decay": 0.03,
      "optimizer": "radam"
    }
  ]
}
```

Launch from the project directory once the parent has frozen the trainer and
selected model files:

```bash
nohup .venv-neural/bin/python scripts/run_leading_experiments.py \
  --plan research/leading_methods/top_places_controls.json \
  --root out/neural/top_places_controls \
  --gpus 4 5 --parallel 2 --batch-size 64 --workers 2 --threads 4 \
  --max-memory-mib 45000 --min-free-mib 20000 --max-utilization 10 \
  --idle-seconds 30 --poll-interval 15 \
  > logs/reproduction/top_places_controls_launcher.log 2>&1 &
```

The root must be new. If only GPU 5 qualifies, one job starts and the second
waits; `--parallel 2` sets a maximum, not a requirement to start two at once.
The child sees its assigned physical GPU as `cuda:0`. No selective job is
included in this plan.

All job-specific training options default to `None` in the launcher. Omitted
options produce no additional trainer flags, preserving older commands and
job records. Supported optional fields are `loss`, `optimizer`, `learning_rate`,
`transformer_learning_rate`, `weight_decay`, `clip_norm`, `scheduler`,
`minimum_learning_rate`, `huber_delta_yards`, `time_decay`, `ema_start`, and
`ema_decay`. Values are checked before any launch, and the trainer must expose
every requested flag. `controls` remains a JSON object passed to the model.

The new model names are `recurrent_delta`, `rope_recurrent`, and `dual_auxiliary`.
Their filenames and exact class names are read from the trainer's `make_model`
factory through AST; this accommodates `RoPERecurrentModel` capitalization.
An absent module, class, or factory branch fails before scheduling.

For the third reconstruction's planned AdamW recipe, the job can specify:

```json
{
  "name": "rope_recurrent_seed0",
  "model": "rope_recurrent",
  "seed": 0,
  "epochs": 120,
  "optimizer": "adamw",
  "learning_rate": 0.0003,
  "transformer_learning_rate": 0.00005,
  "scheduler": "cosine",
  "minimum_learning_rate": 0.00001,
  "clip_norm": 1.0,
  "ema_decay": 0.999
}
```

The fifth reconstruction must specify `optimizer: "radam"` while using the
shared trainer. This is a controlled optimizer substitution: the original
Muon optimizer is not implemented here. `loss: "dual_auxiliary"` requires the
matching `dual_auxiliary` model; the trainer owns its extra-loss integration.

Resource selection requires at least 16384 MiB free and utilization at most
10% over qualifying samples spanning 30 seconds by default. Used-memory has
no default cap, so other users' idle allocations do not automatically exclude
a GPU. The command above tightens the free-memory guard to 20000 MiB and adds
a 45000 MiB used-memory cap. Set the free-memory minimum above measured peak
job VRAM with headroom; these thresholds are admission checks, not a memory
reservation. Busy samples reset the idle window. Availability is refreshed
before every assignment, and the launcher reserves at most one own job/GPU.

The launcher writes job stdout/stderr to `root/logs/NAME.log`, immutable command
and allowlisted environment records to `root/jobs/NAME.json`, and trainer PID
plus creation time to `root/jobs/NAME.process.json`. Every new job receives
read-only source copies in `root/jobs/NAME.source`, with a checksum manifest.
The dependency closure includes the trainer, selected model, imported local
dependencies, and archived source. New unrelated `src` modules can coexist;
changing a pinned dependency blocks pending launches. Completion verifies
trainer-recorded source hashes against the relevant job snapshot and checks
checkpoint/prediction checksums. It tolerates extra unrelated source hashes
that the trainer records at actual startup.

To resume monitoring, repeat the same plan/root and training CLI settings with
`--resume`. Existing live/completed jobs use their recorded sources rather than
current workspace hashes. PID, creation time, command, and output must match;
DataLoader descendants with inherited argv are recognized through psutil
parent relationships. Unrelated masters and reused PIDs are rejected. Legacy
plans keep their original records without backfilling new fields or snapshots.
Completed trainer directories are never rewritten, and incomplete abandoned
jobs are reported failed without a restart.

`root/monitor.jsonl` and `root/state.json` contain GPU memory/utilization, actual
trainer PIDs, stage, epoch, ETA, and errors. A `status.json` older than
`--stall-seconds` (default 600) produces an alert without killing the child.
Stopping the launcher leaves trainer sessions alive. Saved environments include
only GPU selection, Python hash seed, CUBLAS configuration, OpenBLAS/OpenMP
thread settings, and unbuffered output; proxy URLs, tokens, and cookies are
never copied into launcher records.
