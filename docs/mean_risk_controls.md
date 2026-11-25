# Supervised mean-risk controls

`src/nfl_mean_risk.py` supplies two standalone supervised objectives for
champion-like outputs. They implement the mean-risk question in
[research_iteration_protocol.md](research_iteration_protocol.md): can a
variance-dependent regression objective neglect errors that matter to pooled
coordinate RMSE? This is an untested hypothesis. The module adds no model,
trainer dispatch or active-queue change and establishes no performance gain.

The coordinator subsequently registered `loss='beta_nll'` and
`loss='physical_mse_aux'` in the common trainer/launcher. Both require an
explicit `auxiliary_nll_weight`; beta-NLL also requires `beta_nll_beta` in [0,1].
Use explicit `time_decay=0` for the GNLL-parity/unweighted-MSE controls, since
the trainer's default 0.03 intentionally applies a once-weighted numerator.
The source dependency closure pins this module for selected risk objectives.
No active remote source or first-round command was changed.

## Input and loss contract

Both functions accept separate `output` and `batch` mappings and return scalar
`loss`, `primary_loss` and `auxiliary_loss`. The named components are unweighted;
the total applies each configured component weight once. A disabled component
returns a scalar zero and does not read its prediction or target fields. Both
component weights zero is an error.

Active primary means/targets have floating shape `[B,P,H,2]`, with boolean
`target_mask[B,P,H]`; auxiliary means/targets have `[B,P,H,4]`, with an independent
boolean `auxiliary_mask[B,P,H]` that defaults to `target_mask`. Layouts and
devices must match. Valid frames are selected before any arithmetic or FP32
conversion, so poisoned padding contributes no loss or gradient. Enabled
empty masks, nonfinite valid means/labels/raw variances, bad shapes/dtypes,
and arithmetic overflow fail explicitly. No future labels enter a model's
forward; these functions are called afterward by an external training loop.

Each component divides by its own unweighted number of valid coordinates.
Defaults have no time weighting. Optional `time_decay` multiplies coordinate
losses once by `exp(-time_decay*t)`, where `t` is the original forecast index,
including gaps in supervision. It does not normalize by the sum of weights.
Positive decay changes the pooled-frame risk and must be recorded as an
additional control. All active objective arithmetic uses FP32, including when
output heads are bfloat16/float16. Parameters and gradients keep their original
dtypes through ordinary autograd.

## Detached beta-NLL

```python
from nfl_mean_risk import beta_nll_objective

components = beta_nll_objective(
    output, supervised_batch,
    beta=0.5, primary_weight=0.2, auxiliary_weight=0.8,
    min_variance=0.001, time_decay=0.0,
)
```

For source-normalized coordinate error `e = mean - target` and predicted
variance `v = softplus(raw_variance.float()) + min_variance`, the primary term is

```text
primary_loss = sum(stop_gradient(v**beta) * 0.5 * (log(v) + e**2/v)) / N_primary
```

`beta` must lie in `[0,1]`. The complete variance weight is detached. Auxiliary
loss remains ordinary Gaussian negative log likelihood in its own four source
units and receives no beta weight. This is a weighted regression surrogate,
not a newly normalized probability likelihood. Gaussian constants
`0.5*log(2*pi)` are omitted, matching the existing objective. Predicted variance
is in normalized coordinate units; beta weighting does not restore yard scales.

Without time decay, primary mean and variance derivatives per valid coordinate
are

```text
d loss / d mean = primary_weight * e * v**(beta-1) / N_primary
d loss / d raw_variance = primary_weight * v**beta
                         * 0.5 * (1/v - e**2/v**2)
                         * sigmoid(raw_variance) / N_primary
```

The second line excludes the derivative of `v**beta`. With equal errors and
variances 1 and 100, beta zero attenuates the high-variance mean gradient by
100; beta 0.5 attenuates it by 10; beta one gives equal mean gradients in source
units. These are analytic coefficients, not empirical evidence of accuracy.

At beta zero the implementation skips weight arithmetic altogether. With
primary weight one and auxiliary zero, it is bitwise identical on tested CPU
fixtures to `trajectory_loss(..., auxiliary_weight=0)` using the same variance
floor and decay. Its defaults use the exact existing FP32 computation order

```text
loss = 0.2 * (primary_loss + 4.0 * auxiliary_loss)
```

This is mathematically `0.2*primary + 0.8*auxiliary`, and beta zero/default
weights/no decay is bitwise equal in value and gradients to
`leading_objective(..., kind='gaussian')` on the analytic fixtures. Keeping the
source order avoids a needless FP32 rounding difference. Explicit positive
time decay differs from the existing leading Gaussian dispatcher, which
does not forward its `time_decay` argument to that Gaussian branch; it instead
matches the lower-level Gaussian loss with the same explicit decay.

## Physical mean MSE with independent auxiliary learning

```python
from nfl_mean_risk import physical_mse_objective

components = physical_mse_objective(
    output, supervised_batch,
    primary_weight=1.0, auxiliary_weight=0.2,
    min_variance=0.001, time_decay=0.0,
)
```

```text
physical_error = (mean - target) * target_std
primary_loss = sum(physical_error**2) / N_primary
loss = primary_weight * primary_loss + auxiliary_weight * auxiliary_GNLL
d loss / d mean = primary_weight * 2 * e * target_std**2 / N_primary
```

MSE has no factor one half. `target_std[2]` must be fixed, positive, finite and
representable in FP32 on the target device; unequal x/y scales are preserved.
The source displacement center cancels in the error difference and is not
read. The primary term has units yards squared. Auxiliary Gaussian loss remains
in standardized auxiliary units, so its coefficient sets a separate learning
tradeoff rather than a probabilistic unit conversion.

Default auxiliary weight zero gives exactly the existing
`leading_objective(..., kind='physical_mse')` computation on tested fixtures and
requires only primary predictions, labels, masks and coordinate scales. It
does not consume primary variance or auxiliary tensors. Primary variance heads
receive no gradient; after refinement they must not be presented as newly
trained or calibrated uncertainty. When auxiliary weight is positive, both
auxiliary mean and variance continue learning under their Gaussian loss.

Beta one is not physical MSE: it supplies neither the MSE factor two nor
anisotropic squared coordinate scales. For scales `(2,5)`, physical-MSE mean
gradients are `(8,50)` times beta-one mean gradients at matching unit component
weights. A source-unit reparameterization with compensating scale changes
preserves physical MSE, while source-normalized beta weighting depends on the
chosen standardized representation.

## Matched experiments and GNLL-to-MSE refinement

The coordinator owns later integration and all training. First compare complete
from-scratch pairs on the same champion observation encoder, initialization,
features, capacity, augmentation, split, masks, seed, precision, optimizer,
schedule, update count and checkpoint-selection rule. Include beta zero, one
predeclared intermediate beta, beta one, physical MSE alone, and physical MSE
with a separately predeclared auxiliary coefficient. Avoid simultaneously
changing the encoder or auxiliary recipe while attributing results to beta.
Loss values across these differently scaled risks cannot rank accuracy.

For a two-stage GNLL then MSE refinement, specify the phase boundary and
checkpoint source before inspecting results. Use a training-only stage-one
checkpoint at a fixed update boundary. Record its hash, initialization source,
optimizer/scheduler/RNG state, source hashes and preprocessing provenance.
Do not use validation-selected checkpoints to label the initialization
training-only. Preserve the first round and require a new immutable release.

At the phase boundary, create two runs initialized from the **same** checkpoint:
one continues GNLL; the other switches primary supervision to physical MSE.
Keep the auxiliary objective/weight identical unless auxiliary removal is its
own additional paired control. Give both runs equal additional optimizer
updates, the same minibatch order and augmentations, and the same precision,
optimizer, learning-rate schedule and selection rule. Predeclare whether
optimizer moments and scheduler state are restored or both reset; resetting
only the refinement run confounds the objective switch. If the learning rate
changes at the switch, apply that change to the continued-GNLL control too.

Also include a from-scratch physical-MSE run and a from-scratch GNLL run with
the same total update budget as the two-stage runs. These separate the value of
initialization from extra optimization and distinguish fixed-budget objective
scheduling from extra-update fine-tuning. Starting two models from unrelated
best checkpoints or granting only the refined model additional updates does
not satisfy this control.

Keep the initial round's 120-pass budget unless schedule/convergence is a
separately declared experiment. Pooled yard RMSE, paired whole-game uncertainty
and three paired seeds with fixed game-grouped out-of-fold confirmation govern
promotion, following the iteration protocol. This file provides no score,
calibration or performance claim, and does not modify any remote queue.

## CPU acceptance

The tests independently calculate Gaussian/beta losses, detached variance
derivatives, high-variance mean-gradient ratios, anisotropic MSE coefficients,
independent auxiliary-mask denominators, time weights applied once, exact
beta-zero source parity, zero masked gradients, source-unit reparameterization,
failure cases and one tiny synthetic CPU optimizer step. That optimizer step
uses a 3-input/12-output linear layer, two supervised frames, FP32, SGD learning
rate 0.001, physical-MSE primary weight one and Gaussian auxiliary weight 0.2.
It proves mean/auxiliary updates and zero primary-variance updates; it is not
model training or evidence of generalization.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -m pytest -q -x \
  -p no:cacheprovider -o addopts= --basetemp=tests/.tmp/mean_risk \
  tests/test_mean_risk.py
```

Tests use one PyTorch CPU thread and isolated CPU RNG for the tiny optimizer
step. No dataset, checkpoint, GPU, SSH, Git operation or remote job is accessed.
The coordinator needs to add explicit objective dispatch and phase scheduling
in a new release; shared files are untouched by this implementation.

The completed full first run passed 79 cases in 2.21 seconds, including exactly
one tiny optimizer update. After six additional analytic cases were added,
the final run passed **92 cases in 1.47 seconds**: 84 final mean-risk cases
and eight existing leading-objective regressions, with the already-passed
optimizer case deselected. The mean-risk suite now contains 85 cases. Both
runs used Python 3.13.11, PyTorch 2.6.0+cu124, CPU FP32, one PyTorch thread,
empty `CUDA_VISIBLE_DEVICES`, four OpenMP threads and one OpenBLAS thread.
An initial fail-fast run had three passes and one fixture shape failure in
the analytic high-variance ratio assertion; that fixture was corrected before
the successful full run. No implementation failure was hidden or skipped.

The exact final command was:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -m pytest -q -x \
  -p no:cacheprovider -o addopts= --basetemp=tests/.tmp/mean_risk \
  --junitxml=tests/.tmp/mean_risk/final.xml \
  tests/test_mean_risk.py tests/test_leading_objectives.py \
  -k 'not exactly_one_tiny_cpu_update'
```

Final tested implementation SHA-256 values:

| File | SHA-256 |
|---|---|
| `src/nfl_mean_risk.py` | `0d57943a43b90d74cf5823627fd5a68a83601a7dfb28cb64b1f8919c33d61283` |
| `tests/test_mean_risk.py` | `415c714bc892d53dd57ccb36cd18913625e682346dbc23ac78a45f680eabee93` |

Python AST parsing and trailing-whitespace checks passed for the owned files.
The standalone objectives require no model API change. The coordinator must
decide explicit dispatch names and record beta, both component weights, units,
variance floor, any time decay and phase boundaries before later training.
