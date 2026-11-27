# Discovery round on t_a800, 2026-11-27

The remote queue contains sixteen distinct hypotheses and two matched champion references. Its immutable training checkout is `56f234fe00c0549821d668b38084716544ee59b0`. The older local discovery checks are historical evidence. All CUDA work in this deployment ran on `t_a800`. The previous round has separate outputs and ownership; this deployment neither resumes nor declares that round complete.

## What is actually running

Remote release: `/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/discovery-56f234f`. Relative to this path:

- `out/neural/discovery_full/`: immutable launcher plan, GPU UUIDs, exact per-job commands, source snapshots, live state, `logs/<job>.log` and `runs/<job>/training_state/latest.json`.
- `out/neural/discovery_ops/`: operational receipts, measured acceptance, commands, `full_launcher.log`, and `watchdog/status.json` (alerts in `watchdog/alerts.jsonl`). The watchdog checks process identity and heartbeat every 15 seconds; the launcher records per-trainer progress and errors. Neither automatically retries a failed model.
- `out/neural/discovery_preflight/`: independent two-pass trainer outputs. These small-subset scores do not measure full forecasting performance.

The frozen source plan's 18 configurations are unchanged except for measured per-configuration free-memory thresholds. A slot represents one training process on one physical GPU. The scheduler considers all eight devices before assignment and admits at most eight processes with one owned trainer per card. The startup inventory left seven eligible cards, with the remaining card below 8,192 MiB free. This does not measure the benefit of putting two trainers on one GPU. The `startup_snapshot.json` file is a dated observation, not a live dashboard.

## Verification and reproduction

1. A checked incremental Git bundle rooted at `bc92b32` was fetched into a new detached clone in authorized remote storage. The verified shared Python environment and cache were reused. `deployment.json` pins release, source, environment, driver, actual plan IDs and storage probe. Cache SHA-256: `755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd`. The three read-only-use cache files are hard links; do not write through them. The filesystem had space and accepted a 64 MiB fsynced file; this does not establish an account quota. The only untracked entry observed in trainer conditions was the environment symlink `.venv-neural`.
2. `preflight_plan.json` and `preflight_receipt.json` specify exact commands for all 18 configurations, each on 128 training and 32 validation plays, batch 64, two passes, EMA from the first pass, and no loader workers. Run the operational scripts from the release root. `admit_full.py` reuses the frozen validator to independently compare saved keys and coordinates against cache truth, recalculate pooled RMSE, verify source and selected-state hashes and reload the optimizer/EMA checkpoint. `remote_acceptance.json` records 18 passes of this gate, each with four unskipped optimizer updates and 1,205 held-out rows. This gate measures *execution*, not evidence of accuracy or general CUDA restart equivalence.
3. `launch_full.py` checks the acceptance, plan, source and destination space before starting the full launcher and its watchdog. Its immutable intents prevent a blind second attempt. Do not run it again on this release. The full specification is `full_plan.json`: 12,544 training plays in weeks 1–16, 1,559 validation plays (62,758 requested coordinate pairs) in weeks 17–18, 120 passes, batch 64, two loader workers, seed 0, FP32. Normalization was fitted on training plays only. Preflight and full runs have separate roots. Evaluation uses pooled coordinate RMSE in original yards on a previously inspected development split, not the Kaggle leaderboard.
4. To inspect without using a local GPU or altering any runs, execute from the local repository:

   ```bash
   ssh -o BatchMode=yes t_a800 /AIRvePFS/dair/zcy-data/nfl-trajectory/envs/neural/bin/python - < research/discovery_remote_20261127/inspect_round.py
   ```

The first wave includes all three history encoders (interact before compressing history, separate recent/long windows, and retain several history tokens for attention). Their internal loss defaults to the same temporal Huber recipe as the matched Huber reference; the Gaussian champion is a second strong reference. The other discovery families use their declared objectives. Compare matched epochs and full saved predictions before interpreting early ranks. Seed and game-grouped confirmation still matter after candidate selection.

The prior six code-implementation subagents had finished their assignments. The two independent review turns for this deployment explicitly selected and recorded `agentrouter/gpt-6.2-astra` (history/scoring: `01a21ca2-36dc-7c01-b759-42124022b030`; resources/recovery: `01a21ca2-3705-7373-bb9d-8e7810d9e634`).

## Where can a better model actually gain?

A fixed, parameter-free test used original-field tracking velocity at the last observed frame to correct the first predicted secant. The correction decays to zero at 0.5 s; the model's forecasts from frame 5 onward stay exactly unchanged. The two archived, seed-0 references used 120 passes and the old normalization on the same 62,758 development keys. The Huber reference went from 0.47787512 to 0.47791253 yards and the Gaussian/motion reference from 0.48196445 to 0.48200260. Both deteriorated slightly. Even setting every error on the first four frames to zero would improve the Huber reference by at most 0.00044012 yards. This upper bound applies only to changes confined to those four frames; early observations may still change the entire future prediction.

For the same Huber reference, frames after 1.0 s represent 16,598/62,758 rows (26.45%) and 92.04% of squared error; frames after 1.5 s represent 6,981 rows and 70.87%. The training priorities are therefore history-conditioned anticipation, learned route/turn timing, and credible future player context. Full pooled RMSE remains primary. Do not increase the weight of late frames based on a development-set observation or select only long plays for reporting.

Reproduce with `CUDA_VISIBLE_DEVICES= .venv-neural/bin/python scripts/probe_boundary_velocity.py --output <new-json-path>`. See [the saved results](boundary_velocity_probe.json) and the [per-frame error totals](../cpu_phase/completed_comparison/horizon.csv). The experiment used no validation fitting or test submission. Three CPU tests cover raw-coordinate heading, agreement with an already-correct first secant, unchanged later predictions and rejection of missing rows.
