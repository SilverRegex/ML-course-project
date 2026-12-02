# Workspace checkpoint

## December 2 project handoff

The delivery entry point is [docs/project_handoff.md](docs/project_handoff.md).
The final all-week nine-model ensemble is complete: saved official submission
59065910 scored 0.47005 yards private RMSE. The held-game Gaussian history
experiment also completed and failed its promotion rule; compact receipts are
under `research/held_game_landmarks/acceptance/`. The dated process permissions,
GPU assignments and running-job descriptions below are historical records;
new execution requires current resource checks and authorization.

Handoff commits are on `codex/project-handoff`, based on
`codex/leading-methods-study` at `90f788f`. No remote push is part of this
handoff. The earlier GitHub credential dependency below has not been rechecked.
Code, protocols, small scientific results and verification receipts belong in
Git; runtime models, raw data and generated row-level forecasts remain local.
See the handoff for the exact final archive hash and separate transfer needs.

As of November 28, 2026, the user authorizes all eight local GPUs and available GPUs on the separate `t_a800` host. Their physical device identities differ. Check current job ownership and available memory before assigning work. The current goal is a release-only forecast with pooled coordinate RMSE of at most 0.45 yards on all 62,758 weeks 17–18 requests. See the [research index](docs/trajectory_research_status.md) for verified results and their limits. GitHub synchronization is waiting for the user's credential notification; development commits and the offline delivery bundle remain local.

The dated execution history below records earlier permissions and running processes. Use the current campaign receipts and monitors to determine what is running today.

## November 25 remote deployment and earlier execution history

Remote GPU authorization superseded the CPU-only pause for SSH host
`t_a800`: all remote cards with enough remaining VRAM may be used. Local GPUs
remain unused. Remote storage is `/AIRvePFS/dair/zcy-data/nfl-trajectory`, with
the replicated Git checkout under `releases/research-9ac4b83`. Sources contain
CUDA-capable flow/diffusion and per-job precision/Muon/VRAM admission. The plan
is `research/remote_a800/training_plan.json`: six restarted interrupted runs,
six deferred selective runs and 24 current controls, 120 passes / batch 64. Completed
old results remain intact; best-only interruptions cannot exactly resume.
`research/remote_a800/preflight_plan.json` covers bounded remote GPU execution
before full launch. Deployment/authorization/transfer checksums live in the same
directory. New local CUDA-related regression: 1,571 passed / 45 opt-in skipped,
30.50 seconds, CPU-only. Remote 22 preflights and 6 generative CUDA tests passed.
The full 36-job queue is launched (pid 115252), initially 8 jobs on cards 0–7.
Remote gate/admission/launch receipts are copied under `research/remote_a800`.

Latest execution state: all six requested visible Codex independent tasks were
created successfully after the thread-tool retry. Task IDs and bounded write
scopes are in `research/implementation_phase/visible_threads.json`; the earlier
transport failure is preserved separately. All six completed their dynamic,
geometric, probabilistic, generative, path and engineering code/CPU handoffs.
The coordinator integrated the changes with coherent per-direction commits.
Final regression: 1,513 passed, 39 opt-in checks skipped, 4 existing fork warnings,
30.27 seconds with empty CUDA visibility and one CPU math thread. Seven reduced
configurations passed end-to-end checks with seed541, two training/two validation
plays, two passes, batch2, hidden16 and EMA0.9. Flow interruption after pass1 and
resume to pass2 is bitwise equal in model/optimizer/EMA/RNG/predictions. Final
evidence is `research/implementation_phase/cpu_integration_acceptance.json`.
No model accuracy improvement is claimed. CPU code and bounded checks are
authorized; no GPU work or Kaggle submission is authorized in this phase.
Read `docs/implementation_phase.md` for commands and limitations.

Read `docs/research_priorities.md` before assigning new research work. The user
explicitly gives equal standing to the original dynamic-correspondence,
geometrically consistent interaction and RMSE-aligned uncertainty designs,
alternative modeling algorithms, and engineering integration. Questions about
basic assumptions expand the portfolio; they do not replace those designs.

The current branch is `codex/leading-methods-study`. The earlier correction
commits are included. Work files remain under the course-project workspace;
raw data, caches, checkpoints, wheels and staged Kaggle packages are ignored by
Git. The report-writing goal was withdrawn; the current work concerns
correctness, public-method reproduction and submission preparation.

## Finished work

- Original saved XGBoost arithmetic and full corrected training were verified.
- Public Kaggle source was archived by exact version/hash. Third-party notebook
  bytes are losslessly compressed, with ordinary extracted Python for reading.
- Seven controlled neural runs and one champion source-numerics run completed.
  All validation keys and metrics were independently recomputed.
- Every controlled checkpoint was restored and checked against complete saved
  validation predictions. The source-numerics checkpoint was checked using
  original raw history and labels.
- The final all-label model completed 97 fixed passes on 14,103 retained plays
  in weeks 1–18. It is stored as `out/neural/final_all_data_seed0/final.pt`.
- The staged final bundle is `runtime/kaggle/final_seed0/`. Official local
  gateway inference generated `out/neural/gateway_final_all/submission.parquet`
  for every mock request. It is not an officially scored submission.
- 321 regression checks passed. `requirements-neural.lock` records the training
  environment; `requirements-serving.lock` records all serving/CLI dependencies.

## Files to read first

- `docs/correctness_fixes.md`: original bugs, corrections and full tree baseline.
- `docs/public_solution_findings.md`: available source and writeup evidence.
- `docs/neural_reproduction_protocol.md`: fixed comparison protocol and commands.
- `docs/neural_experiment_results.md`: results, uncertainty and final fit.
- `docs/kaggle_submission.md`: upload/kernel/scoring sequence.
- `research/neural_results/`: tracked result and acceptance evidence.
- `logs/reproduction/`: downloads, installation, tests, runs and gateway checks.

## Remaining external steps

GitHub push failed because the server did not supply HTTPS credentials. The
user chose to configure credentials on the server and notify the agent.
Keep commits local until that notification, then push this branch normally.
`runtime/delivery/public-solution-study.bundle` is an offline alternative and
must be regenerated after subsequent commits.

Kaggle authentication succeeded for `gladiabotz` on November 25, 2026 using the
user-authorized credential file outside the repository. The account had already
joined the competition. Private model dataset version 1 is ready. GPU Notebook
version 2 remained queued, so CPU Notebook version 2 was run instead. It passed
every public mock request on Kaggle and was officially submitted as **58873688**.
This confirms late submissions are accepted for the account. The CPU Notebook
also fixes the current `/kaggle/input/competitions/` data mount and automatic ZIP
extraction. Its 5,837 predictions differ from local verification by at most
0.0000076137 yards. Official scoring completed successfully: **private RMSE
0.47854 yards**. The API public-score field is `0.00000`; this is retained as
returned and is not interpreted as zero prediction error.
Live log: `logs/reproduction/kaggle_cpu_final_submit.log`. Records:
`research/kaggle_submission/20261125_final_seed0/`. The final conditions and
score are in `official_result.json`. Submission used one seed-zero reference
model, 97 fixed passes, no external data and no test-time augmentation. No
training, submission polling or course-project GPU jobs remain active.

## Completed leading-method comparison

The first four-run plan completed, with seed 0 and 120 full passes per model.
On all 62,758 raw validation targets from weeks 17–18, common champion RMSE is
0.4819644462, fourth-place-inspired target interaction is 0.4846130646,
coarse-to-fine is 0.5192092518, and nineteenth-place-inspired spatiotemporal is
0.5242476261 yards. The fixed equal champion/target blend scores 0.4764855331.
Conditions, game bootstrap, source limits and completed forward benchmarks are
in `docs/leading_methods_results.md` and `research/leading_methods/`.
No first-round training remains active. Its preserved root is
`out/neural/leading_round_20261125/`. The common raw-data cache is
`data/cache/leading_reference/`; do not redownload or rebuild it unnecessarily.

The common adapter also restores the earlier champion checkpoint on every
validation row to 0.480041273527, within 8.55e-9 yards of the earlier score.
These are selected temporal-validation results, separate from the official
0.47854-yard private score and not independent-test or multiple-seed evidence.

## Current priority and parallel work

The user now prioritizes first-five source availability and reconstruction
using their pasted writeups and architecture images. The implemented selective
CNN/context method and its six-run plan are preserved but full training is
deferred. No selective performance result exists.

Six existing agents have disjoint responsibilities: second-place raw recurrent
delta model; final-third dual-path/dense-supervision model; fifth-place diagram
model with future RoPE and parallel bidirectional decoders; broader authenticated
Kaggle source search; resource-aware launch/provenance; independent numerical
analysis. The coordinator integrates inputs, explicit objective/optimizer
recipes, smoke verification and training. Task records and new-round protocol
are in `docs/top_places_reproduction.md`.

An independent CLI session was attempted for a champion source audit. It failed
because the configured provider rejected its model with HTTP 404; no completed
audit or findings are claimed. Its prompt and failure log are retained under
`research/leading_methods/` and `logs/reproduction/independent_champion_audit.jsonl`.
No model-provider settings were changed.

## GPU interruption and current CPU work

The user restricted future GPU work to cards0/1, then requested a full pause and
release of our GPU memory. Nineteen verified owned processes were terminated;
other users' processes were untouched. Two first-five-round runs completed:
champion physical Huber, 120 passes / selected113 / RMSE0.477875123557, and the
second-place mechanism reconstruction, 120 passes / selected120 /
RMSE0.561026911179. The other six were interrupted at passes8/17/66/83/100/110.
They have best prediction checkpoints but no full optimization state and cannot
be exactly resumed. Preserved release receipts are under `runtime/control/`;
CPU-phase interruption evidence is in `research/cpu_phase/`.

Latest authorization: continue NON-GPU work, preferably new independent threads.
GPU use is currently unavailable and no training is running. Any later GPU
assignment remains restricted to physical cards0/1. Do not resume the former
six-GPU launcher. The report-writing goal remains withdrawn.

Four new independent Codex exec threads completed CPU-only tasks, each with
empty CUDA_VISIBLE_DEVICES, disjoint files and no model override: Muon numerical
audit, historical reconstruction/acquisition audit, full reflection evaluation,
and reconstruction-gap analysis. Exact prompts, thread IDs, acceptance hashes
and final messages are retained in `research/cpu_phase/`; detailed event logs
remain local. The earlier CLI provider failure is preserved separately and was
not repeated unchanged; the current configured provider worked.

- Muon:90 CPU tests; subnormal normalization, atomic numerical failure handling,
  shared output-module aliases and group-option validation fixed. No GPU or
  full optimizer-factor experiment exists.
- Historical builder/downloader:126 synthetic CPU tests; strict IDs, iterable
  handling, key/array alignment, workspace containment, source/split manifests,
  streaming/range/ZIP/header integrity fixed. Official 2018 downloads still
  returned403; no real historical CSV or training-ready dataset was acquired.
- Reflection:58 CPU tests, complete identity restoration and every validation
  key verified. On the completed champion-Huber checkpoint, identity
  RMSE0.477875143680 and fixed equal four-reflection RMSE0.490024080899. The
  augmentation worsens this used temporal-validation score; no weights fitted.
- Gap audit:the completed recurrent reconstruction is0.083151787623 yards
  worse than champion under shared physical-Huber conditions, with defender
  and later-frame deficits. This is not a measured gap to the unavailable
  original second-author pipeline.

The coordinator added full pass-boundary recovery (live model, optimizer, EMA,
scheduler, scaler, RNG/loader state and selected artifacts). A real-data CPU
four-pass interrupted/resumed smoke is bitwise identical to uninterrupted
training; old interrupted checkpoints remain non-resumable. New CPU integration
has passed1,076 regression checks. Read `docs/training_state_recovery.md`,
`docs/reconstruction_gap_audit.md`, `docs/probabilistic_algorithm_options.md`
and `docs/additional_modeling_hypotheses.md` for limitations and future controls.
