# Motion-frame training campaign

Compare motion-aligned axes with field axes at backbone seeds 0 and 1. All four jobs use the route-clock training budget and trained-only normalization. The experiment definition is in [the model protocol](../motion_frame/protocol.md); the exact names and arguments are in [training_plan.json](training_plan.json).

The release runs four two-pass CPU gates with CUDA hidden, then four two-pass CUDA gates, each on 128 training plays, 32 validation plays, batch 64. Each gate checks both Gaussian loss components, the four EMA updates and pass-2 raw replay on 1,205 requested keys. CPU checkpoints stay in the remote release. Full runs use the pass-120 EMA and 12,544 training plays. The scorer requires exactly 62,758 original development keys across 1,559 plays and 32 games. It compares each seed against its matched control, equal-weight seed averages, and their 50% blends with the pinned integrated forecast. The local monitor remeasures raw scores and 2,000-resample paired game intervals after the remote comparison is sealed.

Only GPUs 5 and 6 by physical UUID may be assigned. The admission wrapper checks the three predecessor controllers (temporal error sharing, landmark dropout and route clock), their immutable plans and trainer records, process command lines and live or unreaped assignments. Overlapping allowed sets are combined. A predecessor with pending work blocks new assignments. Unrecognized project trainers, changed identities and failed queues prevent admission. Nonproject work may coexist up to 100% GPU utilization. The launcher allows one project trainer per card, refreshes free memory immediately before assignment, requires at least 8,192 MiB for gates, and requires 1.3 times the largest measured model allocation plus 1,536 MiB, rounded up to 256 MiB, for full runs. No process is interrupted.

From the project root, after the coordinator supplies the full integrated SHA:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -B research/motion_frame_ops/stage.py --ship "$MOTION_COMMIT"
```

The shipping command creates one incremental Git delivery under `runtime/motion_frame_ops/delivery/`, checks it into a new detached release on `t_a800`, and verifies the remote process before starting the local read-only monitor. The remote campaign root is `/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/motion-frame-<first12>/out/neural/motion_frame_ops`. Its `controller.log`, `cpu/`, `preflight/`, `full/`, `replay/`, and `comparison/` preserve local-to-host evidence. CPU preflights and full training use the same integrated checkout. Raw forecasts are sealed before the comparison reads held-out targets.

Inspect `research/motion_frame_ops/verified_start.json` and `monitor_start.json` for owner identities; `runtime/motion_frame_ops/monitor/status.json` carries alerts and `monitor.log` captures errors. Never rerun `--ship` after a lost connection. Use `--inspect "$MOTION_COMMIT"` to reconcile the existing controller and `--monitor "$MOTION_COMMIT"` only if the local monitor has not been started. Existing intent records, release directories and controller roots prevent duplicate work. The final local evidence is `runtime/motion_frame_ops/monitor/final/` and `raw_verification.json`.

The local tests use an archived Gaussian replay with artificial offsets to exercise the scoring pipeline; their scores are not motion-model results. Run `CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:src:scripts PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -B -m pytest -p no:cacheprovider -q research/motion_frame_ops/test_ops.py`. The read-only device probe and test log are under `runtime/motion_frame_ops/`.
