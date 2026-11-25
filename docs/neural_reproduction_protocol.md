# Controlled reproduction of public NFL solutions

This study follows the public solution investigation and the completed
correctness fixes. It does not resume the withdrawn report-writing goal.

## Evidence and attribution

The source archive records 20 public Kaggle notebooks/scripts, each with a URL,
version number and SHA-256 checksum in
`research/public_solutions/manifest.json`. The champion training reference is
chack3/nfl2026-1st-place-train, version 13, SHA-256
`6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2`.
Its network is adapted in `src/nfl_champion.py`. The GRU model is an independent
implementation inspired by the second/fourth-place writeups, not an exact
reproduction of their unavailable complete training pipelines.

## Data and evaluation

Training uses all retained plays in weeks 1–16; validation uses all plays in
weeks 17–18, matching the corrected XGBoost baseline. Every future key is
validated before any exclusions. The five explicitly documented champion
exclusions are applied to training: two excessively long plays and three
missing-passer plays. No validation plays are removed. The original raw and
consolidated data hashes are retained in cache metadata and run conditions.

This validation set has already been inspected and is used for checkpoint
selection. It is not an independent test set. Public leaderboard results,
grouped cross-validation scores and this temporal validation score must not be
treated as interchangeable. No late submission is performed by this runner.

The metric is pooled coordinate RMSE in yards:
`sqrt(sum((pred_x-x)^2+(pred_y-y)^2)/(2*N))`. Predictions are mapped back to
original field coordinates and independently rescored before saving.

## Controls fixed before training

The first comparison uses seed 0, 60 epochs, batch size 64, constant-rate RAdam
with learning rate 0.0005 and weight decay 0.0001, gradient norm cap 200, and
EMA decay 0.9995 beginning at epoch 6. Each epoch traverses all retained
training plays once. Unlike the original notebook, an epoch does not represent
six repeated traversals. Thus 60 epochs is a shorter training budget than the
original 210 traversals; the reproduction is explicitly a controlled single
model experiment, not the final winning ensemble.

All models use the same 20 historical frames, 10 dynamic inputs and 12 static
inputs, 48 output frames, exact target masks and the same data splits. Fixed
physical scales avoid fitting preprocessing to validation data: positions and
relative offsets use documented field units, displacement targets use four
yards, and auxiliary per-frame displacement/second differences use 0.4/0.04
yards. This differs from the original precomputed feature/target statistics.
Gaussian NLL uses `softplus(raw_variance)+0.001`. The loss is primary plus
0.8 times the independently coordinate-averaged auxiliary loss. The reference
uses 0.2 times primary plus 0.8 times auxiliary, so our primary-to-auxiliary
ratio also differs and is recorded explicitly.

| Experiment | Controlled change from its reference |
|---|---|
| Champion full | Depthwise CNN + player Transformer, Gaussian NLL, all augmentations |
| Champion without frame shift | Disable moving the prediction boundary into history |
| Champion with Huber | Replace Gaussian NLL in both heads with Huber, delta 0.5 |
| Champion without rotation | Disable uniform rotation; retain reflection and frame shift |
| Champion without auxiliary | Disable auxiliary training targets |
| GRU with interaction | Temporal GRU + player attention + cumulative displacement decoder |
| GRU without player attention | Same GRU and decoder, with player attention disabled; receiver/ball inputs retained |

No global translation augmentation, external seasons, pretrained weights,
test-time augmentation or ensemble is included in this comparison. Source
differences are intentional and must be considered when interpreting results.

## Reproducibility and monitoring

`.venv-neural` is a workspace-local environment. PyTorch 2.6.0 with CUDA 12.4
is used with deterministic algorithms, deterministic cuDNN, cuBLAS workspace
configuration and TF32 disabled. The runner records exact dependencies, GPU,
configuration, data/cache/source hashes, Git commit and working-tree state.
Executed source files are copied into each run directory. Augmentations are
seeded by experiment seed, epoch and sample index, independent of worker timing.

The archived notebook payloads use deterministic gzip compression to preserve
their exact source bytes without committing embedded outputs as huge text
diffs. Decompress before comparing each original SHA-256. Third-party files
are marked as vendored in `.gitattributes`; project implementations and tests
remain ordinary reviewable text.

Runs use separate directories under `out/neural/`; large tensors and weights
are ignored by Git. Small results and checks are copied into tracked research
artifacts after completion. Per-epoch progress, ETA and scores are in
`epochs.jsonl`, `status.json` and the launcher `monitor.json`. Individual logs
are retained. The launcher checks GPU occupancy before assigning a pending
job and monitors every 15 seconds. Small resident workloads may share a GPU
when memory and utilization allow; the thresholds are recorded in the launcher
arguments. CUDA experiments must pass a small real-data
smoke run before the full parallel launch.

Bitwise reproducibility is checked on the same hardware/software combination;
it is not promised across PyTorch versions or different GPU architectures.

## Commands

Run from the repository root. Python 3.13.11 and NVIDIA driver 535.274.02 are
used for the recorded A800 runs. Install the lock into a workspace-local
environment; it includes the CUDA 12.4 wheel and complete transitive versions.
Raw/consolidated data follow the existing verified source manifest.

```bash
uv venv .venv-neural --python python3.13
uv pip install --python .venv-neural/bin/python -r requirements-neural.lock
.venv-neural/bin/python -m pytest -q -p no:cacheprovider
.venv-neural/bin/python scripts/build_sequence_cache.py
.venv-neural/bin/python -u scripts/run_neural_experiments.py \
  --root out/neural/controlled_20261125 --epochs 60 --parallel 7 \
  --gpus 0 1 3 4 5 6 7 --max-existing-memory-mib 24000
```

The cache builder refuses overwriting an existing cache. Use `--cache` with a
new path if deliberately rebuilding. Run outputs likewise require fresh
directories. A launcher restart can use `--resume` to adopt verified existing
training processes without restarting their optimization. This is monitor
recovery, not checkpoint-based training continuation.

The original numerical pipeline uses the separate executable and raw CSVs:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 .venv-neural/bin/python -u \
  scripts/train_champion_reference.py --output out/neural/reference_20261125 \
  --epochs 210 --batch-size 64 --workers 2
.venv-neural/bin/python scripts/summarize_neural.py \
  --root out/neural/controlled_20261125 \
  --output research/neural_results/controlled_20261125 --include-running
```

The source-faithful runner changes temporal splitting, execution/compilation,
evaluation frequency and DataLoader traversal details from the competition
notebook. Its exact deviations are recorded in
`docs/champion_reference_reproduction.md`. The temporal validation result is
therefore not a reproduction of the original five-fold leaderboard score.
