# Muon–AdamW optimizer control

`src/nfl_muon.py` implements a single-device optimizer for a future fifth-place
optimizer-factor experiment on the existing PyTorch 2.6 environment. It is
an explicit local control based on public Muon, with AdamW for remaining
parameters. It is not the unavailable T0m author optimizer configuration.
No current trainer, model, active run, scheduler or loss is changed. There is
no training result, recommended optimal learning rate, or performance claim.

## Sources and license

The official [PyTorch 2.9 Muon documentation](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html)
was checked after a Context7 documentation lookup. Its actual implementation
is [`torch/optim/_muon.py`](https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/torch/optim/_muon.py),
at PyTorch v2.9.1 commit `d38164a545b4a4e4e0cf73ce67173f70574890b6`,
file SHA-256
`abaa98c693e0ece4f9143a6bdc49496c9c317d81b6af40939c0a197583492097`.
It was consulted for momentum, transpose, scaling and decay behavior. PyTorch
2.6 does not provide `torch.optim.Muon`; this module does not require upgrading.

The local algorithm adapts the MIT-licensed
[KellerJordan/Muon implementation](https://github.com/KellerJordan/Muon/blob/64560829f70a216f8263ea8ae0fefeac8b451d36/muon.py),
commit `64560829f70a216f8263ea8ae0fefeac8b451d36`, file SHA-256
`2479665a90124f62e4df557816665851ca317e42fcfda2af1da02c1f44ab5f3d`.
The [license](https://github.com/KellerJordan/Muon/blob/64560829f70a216f8263ea8ae0fefeac8b451d36/LICENSE)
SHA-256 is
`8c8d17398ecce3dd3fcb1bb77b5d268a427f8250f364ac655c9b38df5b693f6b`.
The complete Keller Jordan copyright and MIT notice are retained in the local
module. Sources and their license were read in memory; no external code is
imported, executed or downloaded at optimizer runtime. `PROVENANCE` exposes
these identifiers for run conditions. Background is Keller Jordan's
[Muon explanation](https://kellerjordan.github.io/posts/muon/).
The independent CPU acceptance review retrieved all three pinned files in
memory and verified their hashes again; it did not execute the external code.

## Numerical contract

Each group requires explicit `lr`, `weight_decay` and `use_muon`. The Muon
defaults are momentum 0.95, Nesterov enabled, five Newton–Schulz steps and
coefficients `(3.4445, -4.7750, 2.0315)`. AdamW defaults are betas
`(0.9, 0.999)` and epsilon `1e-8`; both are configurable. The two learning
rates and two decay values have no implicit defaults. They are separate
experimental choices and must be logged.

The implementation follows the actual pinned code's momentum convention:
`buffer = momentum*buffer + (1-momentum)*gradient`, then
`direction = (1-momentum)*gradient + momentum*buffer` for Nesterov, or
`direction = buffer` otherwise. The documentation's additive SGD pseudocode
uses a different buffer scaling; the pinned executable code is the reference
for this local control. The momentum buffer starts at zero, receives no bias
correction and remains FP32. Gradient tensors are never modified.

Muon applies the quintic polynomial to a 2D update. A higher-dimensional hidden
weight is flattened to `[shape[0], product(shape[1:])]` before orthogonalization
and restored afterward. Convolution kernels use this same explicit flattening.
Recurrent gate matrices remain stacked as stored; no gate-wise split is added.
Tall matrices are transposed while computing the Gram matrix, keeping its size
on the shorter axis. Fan scaling uses the original flattened shape, before
transposition:

- `adjustment='original'`: effective update rate is
  `lr * sqrt(max(1, rows/columns))`.
- `adjustment='match_rms_adamw'`: effective update rate is
  `lr * 0.2 * sqrt(max(rows, columns))`.

Both match the documented PyTorch choices. Decoupled weight decay always uses
the **base group rate**, `parameter *= 1-lr*weight_decay`, not the fan-adjusted
rate. AdamW has ordinary per-parameter bias-corrected first/second moments.
The AdamW branch is independently checked against `torch.optim.AdamW`.

Model parameters must be FP32. Forward FP16/BF16 autocast is compatible because
it leaves parameters and gradients FP32; the parent must unscale gradients
before calling `step`. Orthogonalization defaults to `ns_dtype='float32'` with
autocast disabled. `ns_dtype='bfloat16'` explicitly enables BF16 polynomial
matrix arithmetic; normalization is still performed in FP32. This differs
from the author's BF16-first normalization. The local normalization is
`matrix / max(FrobeniusNorm(matrix), 1e-7)`, evaluated through max-absolute
scaling to avoid norm overflow for finite FP32 values. After scaling and unit
normalization, a Python double-precision scalar applies the epsilon clamp.
This also avoids an FP32 reciprocal overflow that previously zeroed subnormal
inputs: a one-step FP32 update for diagonal values `1e-40` and `2e-40` now keeps
the representable values about `3.44448e-33` and `6.88901e-33`. Zero matrices
return zero. Values genuinely below the output dtype's representable range
can still underflow. These are CPU synthetic conditions, not training results.

The matrix polynomial is evaluated as `b*Gram + c*(Gram@Gram)`, followed by
`a*X + polynomial@X`. The pinned Keller source instead evaluates the second
term as `(c*Gram)@Gram`; the pinned PyTorch source uses fused `addmm`. They
represent the same real polynomial but differ in floating-point rounding.
For a random 7×13 matrix, seed 27, five steps, CPU one thread, and identical
FP32-first normalization, the local and Keller multiplication associations
differ by a maximum absolute element value of `0.0234375` in BF16. The local
association is retained explicitly and checked against independent direct
normalization and spelled-out polynomial arithmetic. The clamp, FP32 default,
association, single-device execution and general flattening of tensors with
at least two axes are declared local choices; they are not bitwise replay of
either pinned implementation. Keller's pinned code also mutates the Nesterov
gradient in place; the local implementation leaves all gradients unchanged.

The optimized five-step polynomial yields **approximate** orthogonalization.
It deliberately does not produce singular values exactly equal to one.
For the test fixture with shape 4×8, equal initial nonzero singular values,
seed 77 and CPU one thread, the resulting FP32 singular values are about
0.76544; BF16 yields about 0.69298–0.91122. The 8×4 transpose behaves likewise.
These are numerical test conditions, not training measurements. Tests check
shape, finiteness, singular range and polar direction rather than demanding
an exact unit Gram. With seed 77, equal nonzero input singular values and shapes
4×8, 8×4, 6×6, 1×5 and 5×1, tests retain the existing BF16 polar-direction and
transpose comparison tolerances `rtol=atol=0.03`. The maximum observed absolute
polar-direction error is about `0.010475`; transpose error is zero for these
rectangular fixtures and `0.0234375` for the square fixture. This is a declared
fixture limit, not a uniform BF16 bound for arbitrary inputs or devices. The
BF16 outputs additionally match an independent polynomial reference exactly
on the checked fixtures; spectra are not accepted merely by widening bounds.
FP32 uses `rtol=atol=2e-5`, including an independent FP64 singular-value
polynomial for rectangular and square matrices with unequal singular values.
No numerical tolerance was increased during the independent acceptance review.

Exact real polynomial arithmetic preserves rank; finite precision, especially
BF16, can perturb tiny singular values and apparent numerical rank. Tests
verify exactly zero and explicitly sparse rank-one examples. Five steps do
not guarantee singular values above 0.5 for arbitrary ill-conditioned inputs;
the 0.5–1.5 spectrum check applies only to the equal-spectrum fixtures.
Cross-device bitwise equality and exact orthogonality are not promised.

`grad=None` skips state, decay and updates. A present zero gradient still
updates momentum and applies decay, matching standard optimizer semantics;
the author's single-device variant instead synthesizes missing zero gradients.
Dense finite gradients are required. Preflight checks reject NaN/Inf/sparse
gradients before any parameter is changed. No clipping, random draws, GradScaler,
learning-rate scheduler, distributed synchronization or data mask is hidden.
All state and candidate parameter updates are staged before committing. NaN,
Inf and sparse gradients, overflowing AdamW moments, and nonfinite final
parameter values leave every parameter and all optimizer state unchanged,
including on a warmed optimizer and with either group order. This local
all-or-nothing behavior requires temporary copies of active parameters and
state tensors; memory/time overhead has not been measured on a model or GPU.
It does not undo user closure side effects or recover from a device failure
during the final copy operations. Large finite gradients that overflow fail
explicitly; this is not an optimizer for repairing upstream numerical failures.

## Explicit matrix selection and future parent integration

`make_muon_groups` assigns every trainable parameter exactly once. It selects
hidden weights with at least two dimensions for Muon and sends all other
weights to AdamW, including:

- All scalar/vector parameters, biases, gains and normalization weights.
- `Embedding`/`EmbeddingBag` weights and parameter names containing `embed`,
  including learned positional tables.
- Descendants of caller-specified output-head modules.

If a tied parameter has any excluded alias, it uses AdamW once. Frozen
parameters are omitted. Output exclusions accept registered module aliases,
including shared output modules, and apply to their descendants. There is no
universal output-head name heuristic:
the caller must pass existing head module names, and a missing/empty exclusion
list fails. The exact names/shapes/algorithms/rates are available through
`optimizer.conditions()` for review. Name-based embedding exclusion is an
explicit conservative policy; review the printed groups for each architecture.
Biases/gains receive the supplied AdamW group decay too; no hidden no-decay
partition is inferred.

For the current `RoPERecurrentModel`, a parent can prepare groups as follows.
The rate/decay values below are **illustrative**, not established settings;
the future plan must set them explicitly and compare against its AdamW control.

```python
from nfl_muon import MuonAdamW, make_muon_groups

groups = make_muon_groups(
    model,
    muon_lr=0.02,
    adamw_lr=0.0005,
    muon_weight_decay=0.0001,
    adamw_weight_decay=0.0001,
    adamw_module_names=(
        'increment_head', 'raw_variance_head',
        'auxiliary_mean_head', 'auxiliary_raw_variance_head',
    ),
)
optimizer = MuonAdamW(groups, ns_dtype='float32', adjustment='original')
conditions['optimizer'] = optimizer.conditions()
# Normal parent flow: scaler.unscale_(optimizer), clip, scaler.step(optimizer).
```

Manual groups with `use_muon=False` and `use_muon=True` also work. Supplying
`param_names` is recommended for strict resume identity checking. No current
trainer imports this module. The parent owns integration in a separate round,
its explicit rates/selection, CUDA smoke, and architecture/loss/seed controls.
Keep split, preprocessing, physical Huber, budget and EMA unchanged when
testing the optimizer factor. Current fifth-place model mechanisms remain
reconstructions, and this hybrid adds a separate local optimizer recipe.

## State and verification

`MuonAdamW` is a normal PyTorch `Optimizer`, with one `zero_grad`, `step`,
`param_groups`, `state_dict` and `load_state_dict` interface. It stores Muon
momentum plus AdamW steps/moments, group settings, names and shapes. Resume
refuses changed group algorithms, shapes or named parameter order. It restores
saved rates, momentum and precision settings; create the matching model/groups
before loading. Optimizer-only resume does not capture model weights, scheduler,
GradScaler, EMA, data position or RNG states; a full training snapshot must
save those separately through the parent runner. Tests verify exact split/resumed
updates on CPU with identical supplied gradients, including BF16 mode.

Synthetic tests also cover matrix selection/tied weights, rectangular shapes,
zero/rank-deficient inputs, approximate spectra, independent polynomial values,
FP32 arithmetic under caller autocast, transpose/fan scaling, nonmutating
momentum, AdamW parity, decay/absent-gradient behavior, invalid gradient rejection,
state serialization with `weights_only=True`, closure execution and RNG
preservation. No GPU, training, data downloads or package installation is needed:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -B -m pytest -q \
  --basetemp=tests/.tmp/cpu_muon_thread -o addopts= \
  -p no:cacheprovider tests/test_muon.py
```

The independent acceptance review on 2026-11-25 uses workspace-local
`.venv-neural/bin/python`, PyTorch `2.6.0+cu124`, and an empty
`CUDA_VISIBLE_DEVICES`. The test fixture sets PyTorch CPU threads to one and
restores the prior count afterward; the launch environment sets OpenMP threads
to four and OpenBLAS threads to one. The initial existing suite passed
45 tests, and the expanded regression suite passed 90 tests. Exact commands,
results, hashes, source verification and numerical evidence are recorded in
`research/cpu_phase/muon_acceptance.json`; full test/probe output is retained
in `logs/reproduction/cpu_muon_tests.log`. Optimizer construction, group
selection, steps, serialization, resume, logging and zeroing gradients were
checked against complete Python, NumPy and PyTorch CPU RNG snapshots.

Before the parent schedules a future optimizer experiment, run its real-model
CUDA smoke and record selected groups, both base/effective learning rates,
orthogonalization precision, update time and peak memory. CPU checks alone do
not certify CUDA integration or improvement on validation/private scoring.
No GPU operation, model training or Kaggle submission was tested or performed.
