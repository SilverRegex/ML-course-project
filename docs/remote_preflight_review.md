# Remote preflight review

All 22 CUDA preflights completed successfully. Read-only audit found no numerical, memory, source, precision or request/objective blocker. Complete saved states passed integrity checks. **Full CLI pass-boundary CUDA resume remains untested.**

## Scope and provenance

Remote release: `/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/research-9ac4b83` on `t_a800`. Preflight commit `bc9e00e`; first full runs commit `bc92b32`. Inspected training-source hashes agree across them. Final preflight state: `2026-11-25T12:00:49.945854+00:00`. First full-pass snapshot: `2026-11-25T12:04:59.764847+00:00`.

Reviewers used read-only SSH CPU readers, empty `CUDA_VISIBLE_DEVICES`, one CPU thread and disabled bytecode writes. No model execution, GPU access, training, worker launch, remote changes or Git changes occurred. Only this document and `research/remote_a800/preflight_review.json` were written.

## Verified preflight evidence

Each configuration used 128 existing-cache training plays, 32 validation plays, batch64, seed0, two passes and EMA0.9 from the first pass. Environment: PyTorch2.6.0+cu124, NVIDIA A800-SXM4-80GB. These are implementation checks, not accuracy experiments.

- All22 runs exited0, with finite losses/state tensors and zero skipped optimizer updates. Each final state records four optimizer updates and four EMA updates.
- All22 pass2 state hashes, run identities, required state keys, source copies and dependency-closure manifests passed verification. Model, optimizer, scaler/scheduler policy, EMA and Python/NumPy/CPU/loader/CUDA RNG states are present.
- Selected checkpoints and prediction hashes agree with receipts. Every prediction file contains1,205 finite requested player/frame rows without duplicate keys. Recomputed smoke RMSE matches the recorded value within1e-12.
- Sparse launcher snapshots intentionally include only each family dependency closure; complete run snapshots contain the full source set. An initial overly broad file-existence probe was corrected; no corruption was found.

CUDA forward is FP32 for dynamic, geometric, probability, path and generative preflights; probability likelihood is FP64 and generative transport disables outer autocast. Legacy and engineered configurations retain FP16. Validation is FP32 with TF32 disabled and deterministic math attention. The trainer checks exact request/supervision masks for all six exploration families. Physical losses leave unused variance/auxiliary heads untrained; probability and generative jobs use their declared objectives.

## Memory and admission

| Family | Measured maximum allocated MiB | Corrected full minimum free MiB |
|---|---:|---:|
| `generative` | 12632.7 | 18176 |
| `dynamic_relations` | 3169.0 | 5888 |
| `geometric` | 3616.5 | 6400 |
| `rope_recurrent` | 4061.7 | 6912 |
| `dual_auxiliary` | 3217.6 | 5888 |

All36 full-queue thresholds match `ceil((maximum family peak ×1.30 +1536 MiB)/256)×256`. Generation now requires **18,176 MiB**. Its historical provisional preflight threshold6,144 MiB was below its actual12,632.7 MiB allocated peak; geometry likewise exceeded its old2,048 MiB threshold. Corrected admission resolves this concern. Allocator peaks exclude CUDA context and other users; admission is an estimate, not a reservation.

## Replay distinction

The coordinator-run CUDA test log reports **6 passed,94 deselected,24.44 seconds**. Source review confirms actual flow/diffusion sampler and optimizer replay: small synthetic models, AdamW learning rate0.001, five samples, three sampling steps and a checkpointed CPU generator. Restored forward, next loss, parameters, samples and generator state match with zero tolerance; masks/device/autocast are also checked.

No CLI preflight used `--resume`, paused between passes or wrote `resume_events.jsonl`. Full-state integrity does not certify loader/scheduler/GradScaler/EMA/selection continuation at a CUDA pass boundary. That end-to-end acceptance remains for the coordinator.

The FP16 trainer explicitly updates EMA after skipped optimizer updates. No skip was observed in this bounded review. Monitor skips/scale reductions before full-run EMA activates after pass30; EMA update counts must not be treated as successful optimizer counts if skipping begins.

## First full-pass check

At the snapshot, all eight active jobs had completed at least one pass;28 jobs remained pending. Active runs use12,544 training plays,1,559 validation plays,62,758 requested validation rows,batch64,seed0 and120 passes. Early evaluation correctly uses live weights before EMA activation after pass30.

| Active job | Completed passes | Allocated peak MiB |
|---|---:|---:|
| `champion_huber_remote_control` | 3 | 705.1 |
| `dynamic_relations_gaussian` | 1 | 3169.3 |
| `dynamic_relations_physical_mse` | 1 | 3169.3 |
| `restart_fifth_rope_huber_seed0` | 2 | 4052.9 |
| `restart_fourth_horizon34_huber_seed0` | 2 | 1360.9 |
| `restart_second_recurrent_gaussian_seed0` | 3 | 1021.2 |
| `restart_third_dual_auxiliary_seed0` | 2 | 3189.0 |
| `selective_seed0` | 3 | 430.8 |

All inspected full-pass losses/components were finite, skip counts were zero and logs had no CUDA memory/numerical exception. Training files match preflight hashes. Pending families, later batches and changing contention are outside this bounded snapshot.

## Handoff

No immediate blocker. Remaining acceptance: full CLI pass-boundary CUDA resume/replay. Preserve corrected admission and declared precision policies. Smoke RMSE does not support method ranking or improvement claims; the very large but finite diffusion smoke error after four updates is only a numerical diagnostic.

The companion JSON stores concise conditions, common source hashes, per-job integrity/failure results, admission checks, limitations and exact read-only reader scripts. Remote original artifact/log paths are referenced instead of repeated full dumps; the coordinator preserves runtime logs. No monitoring process remains.
