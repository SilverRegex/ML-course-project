# Deploy the matched pass-frame pair

The coordinator started the detached `t_a800` campaign at 00:38 Beijing time on November 28. The [remote start receipt](remote_start.json) identifies process 7280 and the immutable release. The first live stage was `waiting_for_reservations`; the two new models had not started GPU training. [CPU evidence shipped with this release](deployed_cpu_receipt.json). The command below is the recorded launch command, not an instruction to start another controller. A later integrated release needs its own full commit ID and repeats the gates.

```bash
env CUDA_VISIBLE_DEVICES='' .venv-neural/bin/python research/pass_frame_ops/deploy.py \
  --commit 5c817def2f9c008d4110490c97f64fb4fa903bc9
```

The local stage uses a detached checkout, the project Python environment and hard links to the three cache files and the two raw weekly output CSVs. Gate receipts bind both plan digests, the training source closure, normalization, training commit, optimizer updates and raw fixed-pass replay. The deployment entry point packages the commit relative to the existing role release, verifies the bundle and CPU receipt on arrival, and starts a CPU controller in its own session. An exclusive campaign owner file prevents a second submission across commits. After an interrupted invocation, inspect the owner and receipts before considering another launch. [Deployment entry point](deploy.py) · [Registry and training plans](../pass_frame_registry/README.md)

The controller waits through predecessor scoring as well as training. It checks the role, receiver and proxy owner records against their command lines and process creation times, then verifies terminal receipts and the discovery and receiver scoring evidence. It checks for competing project trainers and launchers again before each assignment. The common launcher refreshes free memory, validates the roster of GPU UUIDs, and excludes its own occupied cards on each dispatch. This serializes the handoff across the named controllers even when free memory becomes available earlier. [Controller](controller.py) · [Observed predecessor identities](prior_owners_check.json)

| Phase | Admission and acceptance |
|---|---|
| Local CPU | Both encoders train for two passes on 128 training plays with batch 64. Each performs four optimizer updates. The pass-2 EMA is replayed against 1,205 raw player-frame keys from 32 validation plays. |
| Remote CUDA | The same two-pass plan runs with an initial 8,192 MiB free-memory requirement, one job per card. Both runs must have finite loss components, zero skipped updates, four optimizer and EMA updates, verified source and model-state hashes, and a matching raw pass-2 replay. |
| Remote full | Both encoders run for 120 passes with batch 64. The admission threshold is the larger measured CUDA peak for this pair times 1.30, plus 1,536 MiB, rounded up to 256 MiB with a 2,048 MiB floor. The scorer exports the pass-120 EMA and checks the original keys and labels for all 62,758 requested rows. Both arms must share the same split, raw-label hashes and parameter count. |

Fixed-pass RMSE is computed in yards using the original weekly data. CPU replay must match the trainer's final CUDA score within the existing absolute tolerance of `2e-6` yards. The controller reports field-frame RMSE minus pass-frame RMSE. A positive difference favors pass alignment. [Raw evaluator](../../scripts/evaluate_discovery_final.py)

The release directory is `/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/pass-frame-<full-commit>`. Within `out/neural/pass_frame_pair/`, `controller.log` and `status.json` show the handoff stage. `alerts.jsonl` records failures, stale trainer reports, competing project owners and prolonged admission waits. Each phase has per-job logs, `state.json`, `monitor.jsonl`, a plan and an acceptance receipt. Fixed-pass exports, raw predictions and evaluator reports are under `replay/<phase>/<job>/`. The local preflight log and start receipt are under `research/pass_frame_ops/local_runs/`.

The CPU rehearsal used the commit in the command above. Six simulated scheduling checks passed, both arms reconstructed their recorded pass-2 RMSE exactly, and the detached bundle advertised the expected commit. At the read-only owner check on November 27 at 16:35 UTC, role training was active, receiver-response was scoring and proxy was waiting. Remote CUDA gates and full results are recorded only by a subsequent deployment. [Rehearsal receipt](local_rehearsal.json) · [Simulation tests](test_ops.py)
