# Leading-method reconstruction and new-method study

The objective is a stronger, simpler trajectory forecasting method supported
by controlled evidence. This phase follows the official single-model private
RMSE of 0.47854 yards. It does not resume the withdrawn report-writing task.
Work is on `codex/leading-methods-study`; the completed submission remains
preserved on `codex/public-solution-study`.

## Parallel responsibilities

Three independent model modules reconstruct complementary public ideas:

| Model | Mechanism to investigate | Source fidelity |
|---|---|---|
| Target-specific interaction | Four GRU/player-attention blocks, ball landing as a separate node, sparse target-dependent pooling, cumulative increments | Fourth-place writeup reconstruction; complete author training code unavailable in the existing archive |
| Spatio-temporal attention | Alternating time/player attention, observed-geometry attention biases, trajectory decoder treating input time as channels | Informed by the archived nineteenth-place inference code, adapted features and parallel player decoding |
| Coarse-to-fine recurrent model | GRU motion history, gated neighbor context, anchored low-resolution path followed by residual refinements | Twenty-third-place writeup reconstruction; shared Gaussian objective differs from its described Cauchy/velocity loss |

Additional agents check original source availability for final second, third,
fourth and fifth place, maintain the resource-aware launcher, and independently
test the common data adapter. The coordinating agent owns shared data/training,
integration, experiment interpretation and final design. Each worker has
disjoint files; no model worker launches training or changes shared code.

## Common architecture comparison

All initial runs use the same raw float64 target labels, weeks 1–16 for
training and weeks 17–18 for selection. Training excludes the five documented
champion anomalies: 12,544 plays / 498,849 original targets. Validation keeps
all 1,559 plays / 62,758 targets. Games do not cross this split. This validation
set has already been inspected and is not an untouched test set. Grouped
cross-validation with multiple seeds is required before claiming a stable
improvement from a newly designed method. Official private scoring remains a
separate result, not the mechanism-selection objective.

The checksum-pinned champion version-13 dataset provides its exact feature and
target scales, last 20 observations, 48-frame forecast capacity, frame shifting,
rotation, reflection and translation. Its precomputed statistics have unknown
fitting provenance; they must not be described as training-only estimates.
Physical position, velocity and orientation tensors and exact observed-frame
masks are supplied alongside normalized features for geometry-based models.
Geometry is captured after the final source augmentation, before features are
constructed. Sample augmentations are seeded by experiment seed, pass and
index, independently of worker timing. This changes the original notebook's
random draw ordering; a champion model must be retrained in this common runner
to distinguish model differences from orchestration differences.

Initial full runs use seed 0, batch 64, 120 complete passes, constant-rate
RAdam at 0.0005 with decoupled weight decay 0.0001, gradient norm cap 200,
FP16 CUDA autocast, and EMA decay 0.9995 after pass 30. The objective is
`0.2 * primary Gaussian NLL + 0.8 * auxiliary Gaussian NLL`, each normalized
by its own valid coordinate count; variance uses `softplus + 0.001`. Four
auxiliary channels represent standardized first and second x/y frame
differences. Reconstructed architectures do not embed a hidden additional loss.
The initial alternative widths are 128; the reference retains its exact
256-width/5,005,452-parameter architecture. Model capacity is therefore
reported explicitly, rather than claimed to be matched.

The metric pools x/y squared errors over every future row in original yards.
Each complete checkpoint is decoded independently against keyed raw labels.
Outputs are finite, masks cover every requested future, no labels or future
masks are passed as model inputs, and validation has no augmentation. Cumulative
decoders accumulate uncentered physical increments and normalize total
displacement once; summing centered displacement targets is incorrect.

## Acceptance and interpretation

Every architecture first passes synthetic mask/geometry/gradient tests and a
two-pass real-data CUDA smoke run with 32 training and eight validation plays.
These runs test execution only; their scores do not estimate generalization.
The common adapter must also restore the existing champion checkpoint on the
entire validation set to its previously recorded RMSE before full training.
The first champion smoke exposed an EMA import initialization issue, which was
fixed before the successful repeat. The coarse-to-fine smoke exposed a mixed
precision scatter dtype mismatch and nondeterministic CUDA interpolation
backward. Both were fixed: scatter explicitly retains its destination dtype,
and a small constant interpolation matrix replaces that CUDA kernel. Failed
smoke logs remain preserved. Every model then passed the real-data CUDA
check with strict determinism and EMA. The focused integration suite passed
146 checks and the resource launcher passed 24 checks.

Accuracy alone is insufficient. Record parameter count, training duration,
peak GPU memory, per-play inference latency, error by forecast horizon and
player role, and whole-game paired uncertainty. Analyze whether different
models fail on the same plays. Only then choose which components justify a
new combined architecture. A more complex decoder or graph is not presumed
superior. Gate, ball-node, geometry-bias and hierarchy controls change one
mechanism at a time; use comparable seeds and budgets. Source-specific losses,
historical data and ensemble/TTA are separate later factors.

All runs use isolated `out/neural/` directories, immutable commands/configs,
code/data hashes and workspace-local dependency locks. The launcher checks
GPU occupancy before assigning each job, uses one job per available GPU and
records status/ETA/resource changes. Busy GPUs are avoided. Logs are under
`logs/reproduction/`; small final evidence is copied to
`research/leading_methods/`. Training remains in the background and progress
is communicated while it runs. Git commits group implementation, validation,
experiment protocol and final results. GitHub push still awaits the user's
notification that credentials are configured.
