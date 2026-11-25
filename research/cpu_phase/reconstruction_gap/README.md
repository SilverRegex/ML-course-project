# Saved-prediction reconstruction-gap audit

Human report: [reconstruction_gap_audit.md](../../../docs/reconstruction_gap_audit.md).
All scores concern the selected **seed-0, 120-pass** runs trained on weeks 1–16
and selected on weeks 17–18, with batch64, physical position Huber0.5 yards,
time decay0.03, constant RAdam0.0005 and EMA0.9995 after pass30. These are local
mechanism reconstructions, not scores reproduced from second-author source.

- `evidence.json`: concise exact conditions, scores, paired whole-game
  bootstrap, win counts, tail results, last-20-pass slopes and causal limits.
- `control_plan.json`: five prioritized prospective controls; specification only.
- `games_paired.csv`, `plays_paired.csv`: same-unit error sums and RMSE for both
  selected predictions, with row counts and excess-error shares.
- `roles_paired.csv`, `weeks_paired.csv`, `horizon_frames_paired.csv`,
  `horizon_bands_paired.csv`: corresponding raw-metadata subgroup results.
- `worst_row_tail.csv`: own-model tail rankings and comparisons on identical
  selected rows; tail removal is diagnostic only.
- `worst_rows_by_second.csv`, `worst_rows_by_champion.csv`: twenty full-key
  examples ranked by each model's own squared error, retaining truth and both
  predictions. Row RMSE is `sqrt((error_x²+error_y²)/2)`.
- `curves.csv`: actual EMA/live validation and best-so-far scores for all120
  passes, plus training position loss and selected-pass indicators. Champion
  final predictions were not saved separately; its final score is aggregate only.
- `hashes.json`: inputs/sources/artifacts; document hash is added at final review.
- `analyze_saved.py`: source for scoring and consistency checks. No PyTorch
  import, cache pickle loading, model construction or model execution occurs.
  Checkpoints are read solely to verify SHA-256 coherence.

The script reads raw output weeks17/18 for truth and raw input weeks17/18 for
roles/direction, checks the entire four-column key set, checks the saved run
hashes against completed_comparison, and reproduces the published group CSVs.
It fails on missing keys, duplicate keys, altered inputs, label mismatch or
incoherent completed artifacts. It does not silently subset predictions.

Re-run only from the workspace with CPU limits and GPU visibility disabled:

```bash
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  NUMEXPR_NUM_THREADS=4 ARROW_NUM_THREADS=4 \
  .venv-neural/bin/python -B research/cpu_phase/reconstruction_gap/analyze_saved.py
```

The script rewrites its numeric artifacts and appends command/source/hash
records to [cpu_reconstruction_gap.log](../../../logs/reproduction/cpu_reconstruction_gap.log).
It does not regenerate the human report or control specifications. Creation
timestamps make JSON byte hashes change on rerun; numeric content should agree.
Bootstrap uses 2,000 paired game resamples, seed0, 32 games and percentile95%
limits. It is conditional on selected checkpoints and estimates neither
training-seed uncertainty nor validation-selection uncertainty.
