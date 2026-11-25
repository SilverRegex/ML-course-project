# Workspace checkpoint

The current branch is `codex/public-solution-study`. The earlier correction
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

Kaggle CLI is installed, but no API/OAuth credentials were configured when
checked. The actual account must accept competition rules. Once authenticated,
stage owner-specific metadata, upload the private dataset/notebook, wait for a
successful exact notebook version, submit it, and retain the official receipt.
The late-submission availability and public/private score fields must be
verified against Kaggle, not inferred from older writeups. No official hidden
score exists in the current artifacts.

## Process state

All eight validation runs and the final fit completed. No course-project GPU
training remains running at this checkpoint. GPU availability can change;
reinspect before starting additional jobs. Several completed subagents hit
service usage limits during later reviews; their saved implementations were
integrated and independently tested.
