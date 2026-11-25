# Workspace checkpoint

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

Reinspect GPU occupancy before every assignment. All GPUs are authorized, and
idle sharing requires sufficient free memory plus a sustained idle window;
nonzero allocation alone does not mean a GPU is computing or free. The launcher
records this policy and resource changes. Other users' processes are untouched.
Do not mutate pinned model/data/runner sources while their jobs are starting.
