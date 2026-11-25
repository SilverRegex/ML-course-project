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

## Process state

The earlier validation runs, final fit and official submission completed.
The user now requests local reconstruction of other leading methods, an
evidence-based advantages comparison, and then a stronger/simpler original
method. Six existing subagents were reused: three model workers, one original
source search, one GPU-launcher worker and one independent dataset verifier.
The three new modules and common source-numerical runner have passed 146
focused integration checks, 24 launcher checks and real-data CUDA smoke checks.
The shared adapter reloads the old champion checkpoint on all 62,758 validation
rows to RMSE 0.480041273527, within 8.55e-9 yards of the original score.

The first full plan is `research/leading_methods/initial_plan.json`: common
champion baseline, target-specific ball-node interaction, spatio-temporal
attention, and coarse-to-fine GRU, each seed 0 / 120 passes. Protocol is
`docs/leading_methods_protocol.md`; source-faithful claims must be distinguished
from writeup reconstructions. The common raw-data cache is
`data/cache/leading_reference/`. Monitor root is
`out/neural/leading_round_20261125/`, with separate job logs under its `logs/`.
The coordinator launcher log is `logs/reproduction/leading_round_launcher.log`.
Reinspect GPU occupancy before new jobs; all GPUs are authorized, but busy GPUs
are avoided. GPU resource changes and process IDs are saved by the launcher.
Do not mutate launched model/data/runner sources during these runs.
