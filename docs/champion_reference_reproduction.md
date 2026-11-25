# Champion version 13 reference runner

`scripts/train_champion_reference.py` runs the archived first-place model and
dataset definitions with their original statistics, augmentation and loss.
It complements the controlled fixed-scale runner `scripts/train_neural.py`.
The controlled runner and its modules are unchanged.

The reference is [chack3/nfl2026-1st-place-train](https://www.kaggle.com/code/chack3/nfl2026-1st-place-train),
archived version 13 at
`research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py`, SHA-256
`6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2`.
This reproduces its numerical definitions in a single temporal-split model,
not the winning ensemble or its grouped cross-validation score. The original
precomputed statistics have unknown fitting provenance and are deliberately
retained; they must not be described as fitted only to our training weeks.

## Extraction and dependencies

The runner verifies the complete source checksum before extraction. It
literal-evaluates explicitly named field constants, roles, feature names and
the four statistics dictionaries, and constructs the two corresponding index
maps. It compiles only the allowlisted direction/CSV utilities,
`make_data_dict`, `TrainDataset`, seeding/scoring utilities, seven model classes
and `DictDotNotation`. Configuration keywords and the active ten-feature
selection are read as literals. No notebook imports, top-level calls,
directory creation, cross-validation, compilation or training are executed.
The checksum is the trust boundary; this is not a general Python sandbox.

Use the parent's workspace-local `.venv-neural` with PyTorch 2.6, NumPy, pandas
and scikit-learn installed. No installation is performed by the runner.
Neither `timm` nor `tqdm` is required: the source's progress iterator is an
identity wrapper, and EMA is implemented locally. `--help` works even before
PyTorch is installed. All paths to source/data are relative to this project,
independent of the current shell directory. Output must be a new directory
inside the project. Each process uses one explicitly selected CPU/GPU device;
the parent schedules concurrent jobs and GPU assignments.

## Data and identity checks

The unchanged source `read_csvs(data/raw/train)` reads weekly CSVs, converts
angles with `(90-angle) % 360`, rotates left plays by 180 degrees using field
dimensions `(120, 53.3)`, and merges the last input positions into targets.
Independent raw output reads supply original coordinates and week labels.
One-to-one key coverage is checked before splitting, detecting any target
silently lost by the source's inner merge. Every weekly input/output file is
SHA-256 hashed and recorded.

Training uses weeks before the earliest requested validation week; defaults
are weeks 1–16 and validation weeks 17–18. Games cannot cross splits. Before
any play limits, only training removes these five source exclusions:

| Play | Reason |
|---|---|
| `2023091100_3167` | More than 48 output frames |
| `2023122100_1450` | More than 48 output frames |
| `2023091001_3216` | Missing passer |
| `2023112606_4180` | Missing passer |
| `2023121009_3594` | Missing passer |

Validation is never filtered by these exclusions. Unsupported validation
plays cause an explicit error. Optional play limits take the first sorted
play identities, independently for training and validation, and are for smoke
checks only.

Both input and output tables are explicitly sorted by string play identity,
string player identity and numeric frame. Before `make_data_dict`, the runner
checks unique keys, complete rectangular frame grids, chronological last input
positions, metadata consistency, exactly one passer/receiver, and equality
between predicted input player identities and ordered output identities.
Afterward it checks that the source's target-first player permutation matches
the output prefix and that reshaped targets match their keyed rows. No player
identity is inferred from an incidental CSV row position.

## Numerical behavior

| Component | Reference behavior |
|---|---|
| Inputs | Last 20 frames, 22 player slots, original ten dynamic and twelve static features |
| Normalization | Archived feature/target means and standard deviations; original dtype conversions and `nan_to_num` |
| Model | Exact extracted CNN/player Transformer/48-frame decoder and four output heads |
| Loss | Original masked Gaussian NLL, `eps=0`, variance `softplus(raw)+0.001`, `0.2 * primary + 0.8 * auxiliary` |
| Auxiliary targets | Original per-frame first/second coordinate differences and four source normalization scales |
| Augmentation order | Frame shift, rotation, vertical reflection, global translation |
| Frame shift | Probability 0.675, original rounded/clipped normal shift, maximum 20, at least five retained historical frames |
| Rotation/reflection | Uniform rotation probability 0.5 around final-input player centroid; vertical reflection probability 0.5 |
| Translation | Independent global normal x/y offsets, standard deviations 1.0/1.5 yards |
| Optimizer | RAdam, constant learning rate 0.0005, weight decay 0.0001, **decoupled weight decay enabled** |
| Gradient handling | Norm clipping at 200; CUDA FP16 autocast and GradScaler initial scale 1024 |
| Validation | Full precision, no augmentation, no clipping, no test-time augmentation |

The auxiliary loss preserves the source's `2 / auxiliary_channels` factor,
single-channel broadcast mask and primary two-coordinate mask denominator.
It is calculated inside the unmodified extracted model. Training loss logs
also retain the source's frame-count weighting, which is distinct from the
pooled coordinate metric.

The local EMA matches `timm.utils.ModelEmaV3` defaults for this source call:
copy the current model at the start boundary, then use fixed decay 0.9995
after **every batch**, without decay warmup or step arguments. Floating-point
parameters **and floating-point buffers**, including BatchNorm running means
and variances, are interpolated with `foreach_lerp`; integer buffers such as
`num_batches_tracked` are copied. Updates still occur when GradScaler skips an
optimizer step, as in the source. The archived notebook does not pin a timm
version; this behavior matches the public ModelEmaV3 implementation in timm
1.0.24. No BatchNorm recalibration is added.

## Pass budget and declared orchestration differences

`--epochs` means actual traversals, default **60**. The notebook uses 35
logical epochs with `data_repeat_factor=6`: **210** equivalent traversals.
Thus 60 passes corresponds to ten source logical epochs by exposure budget.
The default EMA starts after **30 completed passes**, before pass 31,
corresponding to the notebook's five logical warmup epochs. Use
`--ema-start-after-passes` to override this explicitly for smoke checks.

Source numerical definitions are retained, but this is not a bitwise replay:

- The temporal holdout replaces the source's grouped five-fold split.
- Each pass shuffles one copy of the training set. The source shuffles six
  virtual copies together. Both drop the last incomplete training batch;
  this runner drops one remainder per pass instead of one per six copies.
- The runner recreates GradScaler per actual pass; the notebook recreates it
  per six-copy logical epoch. Skipped optimizer steps are recorded.
- Validation runs after every pass and chooses the best pooled score. Before
  EMA exists it evaluates the live model, then EMA thereafter. The source
  starts validation at zero-based logical epoch 8 and uses EMA only. Therefore
  an early live checkpoint can win here; `best.json` identifies its kind.
- Eager execution replaces `torch.compile`. Determinism is enforced strictly,
  TF32 is disabled, and CUDA attention uses the math backend. Source training
  switches determinism to warning mode. CPU runs use FP32 for smoke checks;
  CUDA runs retain source FP16 mixed precision. No claim of cross-device or
  cross-version bitwise equality is made.
- Two seeded, nonpersistent workers and the shared seeded loader generator
  match the source defaults. `--workers 0` is useful for debugging but changes
  random-number consumption. Python/NumPy/PyTorch and worker seeds are set;
  the launch examples also set `PYTHONHASHSEED` before interpreter startup.

## Parent run commands and artifacts

From the project root, after the shared environment/tests are ready, a parent
can schedule this tiny CUDA smoke run (the runner does not allocate GPUs on
its own):

```bash
PYTHONHASHSEED=0 .venv-neural/bin/python -B scripts/train_champion_reference.py \
  --output out/neural/champion_reference_smoke --epochs 2 --batch-size 2 \
  --limit-train-plays 8 --limit-val-plays 4 --ema-start-after-passes 1 \
  --device cuda:0 --workers 0
```

For a CPU smoke check, use the same arguments with `--device cpu`. For the
requested default budget, use a fresh output directory:

```bash
PYTHONHASHSEED=0 .venv-neural/bin/python -B scripts/train_champion_reference.py \
  --output out/neural/champion_reference_seed0 --epochs 60 --batch-size 64 \
  --seed 0 --device cuda:0 --validation-weeks 17 18
```

Use `--epochs 210` for the original exposure budget, retaining the declared
batch-order/validation differences. Full runs should be launched in the
parent's background scheduler. The runner prints progress and ETA every 30
seconds during training and writes `events.jsonl`, `epochs.jsonl` and
`status.json` inside `--output`. Preprocessing reports stage transitions and
alignment progress every 1,000 plays. The parent should retain redirected
stdout/stderr in its own scheduled run log.

`conditions.json` records arguments, exact source/extraction, configuration,
dataset hashes, software/device, Git state, numerical policies and play/target
counts. `split.json` records exact play identities and training exclusions.
`source.py` and `runner.py` preserve executed source versions. `best.pt` holds
the selected state; `best.json` identifies pass, live/EMA kind and independently
checked scores. Checkpoint metadata is recursively converted to plain JSON
types; extracted configuration classes are never pickled. These checkpoints
are for evaluation, not training resumption.

`validation_predictions.csv` includes **every target row** for the selected
checkpoint, with game/play/player/frame keys, week, direction, original x/y
truth and original-coordinate predictions. The runner computes pooled
coordinate RMSE in yards:
`sqrt(sum((pred_x-x)^2 + (pred_y-y)^2) / (2*N))`.
It independently compares normalized-direction scoring with scoring against
the separately read original raw coordinates, and rereads the saved CSV to
verify serialization preserves the score. `result.json` records final artifact
hashes. The temporal holdout is used for checkpoint selection and is not an
independent test set; its score is not comparable to the notebook's stated
cross-validation or ensemble leaderboard scores.
