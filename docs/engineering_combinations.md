# Champion engineering combinations

`src/nfl_engineered.py` implements `EngineeredTrajectoryModel`: the complete
local champion temporal CNN, player Transformer and learned decoder, followed
by one optional late target-specific context residual before decoding. Its
purpose is a controlled engineering integration of the champion with pooling
and ball-node ideas described in
[Takoi's fourth-place writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814).
The writeup is motivation; this is not Takoi's complete implementation or a
new algorithm claim. No trained validation score, improvement, model latency,
or generalization result is established for this variant.

The hypothesis is that an additional compact target pool can use complementary
player/ball context while retaining the champion's full source information and
three player Transformer layers. Engineering integration has equal standing
with the other directions in [research_priorities.md](research_priorities.md).
Only implementation properties have been checked on synthetic CPU tensors
and a bounded two-play existing-cache batch.
Existing real data, reference sources, checkpoints and completed studies were
not changed. The cached training plays were used for the explicit one-step
optimizer checks below; no checkpoint, full training or GPU operation was used.

## API and source fidelity

```python
from nfl_champion import ChampionModel
from nfl_engineered import EngineeredTrajectoryModel, copy_champion_state

model = EngineeredTrajectoryModel(
    hidden_dim=256, horizon=48, feature_multiplier=64, decoder_dim=32,
    layers=3, heads=8, dropout=0.05,
    player_attention=True, context='entmax', ball_node=True,
    null=True, gate=True, decoder='direct',
)

# Untrained initialization transfer; no checkpoint file is required.
champion = ChampionModel()
report = copy_champion_state(model, champion)
output = model(observation_batch)
```

The model nests an actual `ChampionModel` as `backbone`, preserving its
initialization order and every component. All ten dynamic features and twelve
static features reach the source stems, for every control. The dynamic feature
order is `x, y, ori_sin, ori_cos, ball_land_x_dx, ball_land_y_dy, receiver_dx,
receiver_dy, dir_sin_s, dir_cos_s`, with the archived source definitions and
scales. Static inputs retain all twelve original columns, including source
ball coordinates, role/request information, passer and player coordinates.
No scaler is fitted. The original statistics' fitting provenance remains
unknown. See [champion_boundary_controls.md](champion_boundary_controls.md).

The default has the exact source 640-channel grouped temporal stem, 64-channel
static stem, 256-channel merge, three eight-head player Transformer layers
with 1,024-wide feedforward projections, and 32-channel convolutional decoder
with four learned heads. Seven unpadded kernel-three temporal convolutions
reduce twenty frames to six, with the source residual crops, then select the
last convolution output. The full history is encoded once per player. The
shared small `ObservedPlayEncoder` is deliberately not used: this is a
champion-based architecture, not that common GRU comparison scaffold.

`forward(batch)` first filters its mapping through `observation_inputs` and
never accesses `target`, `target_mask`, `auxiliary_target` or `auxiliary_mask`.
Required observations are source-normalized `dynamic[B,P,20,10]`,
`static[B,P,12]`; boolean `player_mask[B,P]`, `history_mask[B,20]`; canonical
physical `positions/velocities/orientation[B,P,20,2]`; `ball[B,2]`; fixed
unbatched `target_mean/target_std[2]`. Positive nonzero anisotropic scales are
supported. `raw_motion` is an allowed observation field but is not used.
Explicit `forecast_horizon[B]` and `requested_player_mask[B,P]` are required
and checked by the shared `request_mask`. Missing metadata or requests without
an observed real player fail. Holes in the history retain their original CNN
slots; no recurrent clock compaction occurs.

All real observed players and the full forecast capacity are decoded. Request
metadata describes the caller's inference layout; it does not act as a future
label mask or zero context players without public labels. Changing a valid
request leaves predictions unchanged, with source dynamic/static tensors held
fixed. The parent owns adapter, runner, objective and output/request selection.

Returns `mean/raw_variance[B,P,H,2]` and
`auxiliary_mean/auxiliary_raw_variance[B,P,H,4]`. Direct primary means represent
displacement from the final observation in centered source units:
`physical_displacement = mean * target_std + target_mean`. All four auxiliary
channels are separate learned source-scaled first/second frame differences;
they are not numerical derivatives of the primary trajectory. Raw variance
heads remain unconstrained logits for `softplus(raw.float()) + 0.001`, direct
at each forecast horizon even when the mean uses increments. There is no
covariance propagation or increment-variance interpretation.

The parent's Gaussian recipe remains unchanged:
`0.2 * primary_Gaussian_NLL + 0.8 * auxiliary_Gaussian_NLL`, each using its own
valid-coordinate count and independently supplied mask, without extra time
weights. `leading_objective(..., kind='gaussian')` applies this through the
existing shared loss; the engineered module supplies no additional loss.
Masked labels are selected before arithmetic, so missing future labels do not
become zero supervision. Source augmentation, optimizer, EMA, reflection
inference, external historical data and blending remain parent-owned study
choices and are not implemented or evaluated by this variant.

## Pool, null and gate

The pool operates after optional champion player attention. A normalized
target query scores shared normalized encoded player keys; the target's own
player key is excluded. It adds an eight-feature geometry score: relative x/y
position, relative x/y velocity, squared position distance, position along and
across target orientation, and orientation alignment. Fixed position/velocity
scales are 25 yards and 10 yards/second. Only the latest frame selected by the
history mask supplies geometry. This does not model temporal relation changes.

An optional explicit ball landing-point node has a learned encoder for
`(ball - (60, 26.65)) / 25`, zero velocity/orientation, and no history encoder.
Turning that node off retains all original dynamic ball/receiver offsets and
static ball coordinates. This is an extra-node control, not a no-ball control.

The reserved final null column has a learned target-dependent score and an
exactly zero value, with no learned bias, coordinate or history. `null=False`
sets its eligibility and weight to zero. With no eligible neighbors, either
masked softmax or alpha-1.5 Entmax returns finite zero context. For a singleton
without a ball node, null-on assigns weight one to null; null-off returns all
zero weights. Entmax uses the existing `entmax15` primitive; no dependency was
installed. A bias-free context projection is optionally multiplied by a sigmoid
gate on concatenated target/context and added to the target. Gate bias starts
at -2. Zero context is an exact residual identity with either gate setting.

One pool runs per forward, with scores/weights `[B,P,P+ball+null]`, compact
geometry `[B,P,P+ball,8]`, and shared values `[B,P+ball+null,D]`. Full player
histories and hidden-width node values are not replicated per target. Pooling
remains quadratic in player count and adds computation to the full champion.
No runtime advantage is claimed. Player permutation equivariance is checked
in evaluation. Field translation, rotation and reflection equivariance are
not claimed: the source stems use absolute coordinates, the ball encoder uses
a fixed field center, and the geometry MLP sees signed coordinate components.

## Controls, initialization and parity

| Control | What changes in execution |
|---|---|
| `player_attention=False` | Bypass the entire champion player Transformer; keep its registered state and all source features |
| `context='none'` | Bypass pool, extra ball encoder, projection and gate |
| `context='softmax'` | Use masked dense softmax for the single pool |
| `context='entmax'` | Use the existing masked alpha-1.5 Entmax primitive |
| `ball_node=False` | Omit only the extra explicit ball node |
| `null=False` | Mask the zero-value null column; empty neighbor support still returns zero |
| `gate=False` | Add the bias-free context projection without sigmoid attenuation |
| `decoder='increments'` | Accumulate primary physical increments in FP32, then center once |

All modules are constructed regardless of controls, so all state names,
shapes, parameter counts, buffers and initialization draws are identical for
the same dimensions. Resetting the same seed before construction exactly
aligns every state tensor; alternatively copy a whole **untrained** engineered
state with `load_state_dict(state, strict=True)`. Bypassed modules receive no
gradient and their effective used capacity differs, even though registered
parameter counts match. Ball/null/gate switches have no effect when context is
disabled; that is the intended conditional execution of those controls.

`copy_champion_state(engineered, champion)` maps every source `name` to
`backbone.name`, including BatchNorm running means/variances and integer
counters. It checks the complete key set, shapes and dtypes before any
mutation, loads strictly, leaves extras untouched, and returns a JSON-compatible
report with the mapping, copied tensor/element counts and untouched extra
names. Source and destination tensors do not alias. It accepts the local
champion or extracted original `Model` with the same state schema; it does not
read any checkpoint. A dimension/key/dtype mismatch fails before partial copying.

With `context='none', player_attention=True, decoder='direct'`, copying this
state gives **bitwise CPU evaluation parity with the local `ChampionModel` on
all four full output tensors, including padded queries and broadcast static
padding**. Tests cover both the source default width and a small configuration,
nontrivial BatchNorm buffers, right-aligned histories, finite history padding,
and non-prefix player masks. The original reference classes are independently
extracted without executing notebook code, then copied and checked with numeric
tolerance `rtol=1e-5, atol=1e-6` on all output slots. This is implementation
evidence, not a trained-checkpoint or accuracy comparison.

Finite dynamic/history/static padding is preserved numerically to retain the
champion's BatchNorm semantics; masked inputs are detached from autograd. Only
nonfinite padding is replaced by zero. Nonfinite observed values fail before
encoding. Finite source padding may affect **training** BatchNorm statistics;
slot count also matters. A two-pass synthetic source comparison verifies exact
matching outputs and all buffers, and an analytic BatchNorm-moment fixture plus
a finite-padding counterexample verifies this dependence. Poisoned-padding
tests compare against the corresponding zero-sanitized batch, not against
arbitrary finite padding that was deliberately removed.

In no-context/attention-on execution, padded outputs are retained for source
parity and must be excluded by the caller's loss. Other controls zero padded
states and outputs. Cross-control comparisons and extra-slot invariance checks
therefore compare valid players only. No behavior or accuracy is claimed for
padded predictions. The source's static/merge BatchNorm still requires more
than one training element; a one-play/one-slot training batch is unsupported,
although singleton evaluation is checked.

For the increment control, head outputs `u_t` are uncentered coordinate-std-unit
steps, not centered displacement predictions:

```text
physical_step_t = float32(u_t) * float32(target_std)
physical_displacement_t = cumsum(physical_step_t, dtype=float32)
mean_t = (physical_displacement_t - target_mean) / target_std
```

The center is subtracted once. Cumulatively summing centered predictions is
incorrect. A constant-step analytic fixture with nonzero unequal centers and
scales checks this under CPU bfloat16 autocast, proves the repeated-centering
counterexample, and verifies the three other heads are unchanged. Reconstructing
yards from normalized FP32 output is checked within FP32 rounding precision.

## Capacity and selective-model differences

Parameter counts below are registered totals, with horizon 48, feature
multiplier 64, decoder width 32, three Transformer layers and eight heads.
Disabled extras remain registered in the engineered no-context baseline.

| Hidden width | Champion | Engineered | Additional registered parameters |
|---|---:|---:|---:|
| 256, source default | 5,005,452 | 5,401,134 | 395,682 |
| 128, generic parent CLI width | 2,154,764 | 2,254,382 | 99,618 |

The parent runner's generic `hidden_dim=128` is an explicit capacity adaptation;
it is not the original 256-width champion. Record actual dimensions, parameter
count, masks and source hashes for every later run. The module does not override
parent CLI behavior. The shared runner already registers `engineered`; its
factory forwards the generic width and control dictionary to this model.

| Property | Existing selective default | Engineered default |
|---|---|---|
| Dynamic/static feature access | Six dynamic and ten static columns; ball/receiver offsets and static ball coordinates omitted | All ten dynamic and twelve static columns for every control |
| Player Transformer | Removed | Original three layers retained by default |
| Late context | One Entmax pool, ball node, zero-value null, gate | One Entmax pool, ball node, switchable zero-value null, gate |
| Ball node disabled | Restores omitted source feature columns and changes stem/merge shapes | Omits only extra node; all source features and shapes stay fixed |
| Null disabled | No independent toggle | Independent eligibility control with finite empty support |
| No-context baseline | Feature/capacity confounds relative to champion | Complete champion state copy and bitwise local evaluation parity |
| Control initialization | Removing modules changes later random draws or shapes | All registered states match under equal seeds or whole-state copying |

These distinctions isolate mechanisms more clearly but do not establish that
the engineered candidate outperforms either selective pooling or the champion.
The source Gaussian auxiliary objective is retained; comparing different
recipes at the same time would introduce another confound.

## CPU implementation evidence and next work

`tests/test_engineered.py` checks full champion parity and original source
mapping; strict copying with no partial mutation; seeded control initialization;
all-feature gradient access; singleton/null identity; analytic pool weights;
player permutation and RNG-independent repeated evaluation; poison sanitation
and zero masked input/label gradients; extra padded slots; source BatchNorm
moments and two synthetic paired passes; one encode/one pool; actual prediction
changes under identical weights; label filtering and explicit requests; physical
increment normalization; analytic Gaussian weights/independent masks; and one
tiny synthetic CPU optimizer step through all four heads and context modules.
Additional fixtures prove the closed-form two-key Entmax probabilities and
Jacobian, exact sparse support, masked poisoned-key behavior and shift
invariance, plus a known sigmoid gate attenuation and its saturated limits.

The exact command, result counts, failures, CPU environment and source hashes
are recorded in `research/implementation_phase/engineering_acceptance.json`.
The ordinary log is `logs/reproduction/implementation_engineering_tests.log`.
Test temporary files stay under `tests/.tmp/implementation_engineering`. The
acceptance record retains the initial failed FP32 roundoff assertion and its
precision-based correction, rather than claiming an error-free first run.

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD/tests/.tmp/implementation_engineering/runtime" \
  .venv-neural/bin/python -m pytest -q -p no:cacheprovider -o addopts= \
  --basetemp=tests/.tmp/implementation_engineering/pytest tests/test_engineered.py
```

The visible continuation passed **81 tests, zero failures, one deselected in
9.09 seconds** with Python 3.13.11, PyTorch 2.6.0+cu124, CPU FP32 and one
PyTorch thread. The deselected synthetic optimizer test had already passed in
the preserved 70-test run; it was not executed again. This continuation adds
two analytic fixtures and ten opt-in cache checks (one parity, nine controls).
The ordinary synthetic-only command above skips those ten cache checks.

The cache is the existing checksum-pinned
`data/cache/leading_reference/data.pkl`, SHA-256
`755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd`.
Before loading it, the tests verify its digest and the pinned reference source;
after the checks, they recheck both cache and manifest digests. Selection uses
the first two numeric `(game_id, play_id)` identities in the training split:
`2023090700_101` and `2023090700_194`. Source augmentation uses seed 20261125,
epoch zero and index-based frame shift, rotation, reflection and translation.
The resulting batch has 22 slots, 9/13 observed players, 16/20 history frames,
3/5 requested players, requested horizons 31/13, capacity 48 and 158 supervised
player frames. Its retained source displacement center is
`[2.4863889217, -0.00033380347]`, scale `[3.9917733669, 3.7283887863]`.

Default width 256, feature multiplier 64, decoder width 32, three Transformer
layers and eight heads give bitwise champion parity on all four **full**
cached output tensors, including padded slots, after copying 154 state tensors
and using nontrivial BatchNorm buffers. No trained checkpoint is loaded.

Each of the nine documented control configurations receives exactly one
independent RAdam step on this same batch, with identical seeded initial
states, width 16, feature multiplier 2, decoder width 4, three Transformer
layers, four heads, dropout zero and 21,350 registered parameters. Learning
rate is 0.0005, weight decay 0.0001, gradient clip 200, and the objective is the
unchanged 0.2/0.8 masked Gaussian recipe with variance floor 0.001. Labels
outside supervision are poisoned with NaNs. All steps have finite outputs,
losses, gradients and updated stem/four-head weights; enabled context routes
receive gradients and bypassed modules receive none. A single after-update
training-mode forward also checks finiteness. Loss values in the acceptance
record are numerical diagnostics; they are not validation scores or control
rankings. No validation evaluation, epoch loop or checkpoint write occurs.

Reproduce the continuation with the cache checks explicitly enabled:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=1 NFL_ENGINEERING_EXISTING_CACHE=1 \
  TMPDIR="$PWD/tests/.tmp/implementation_engineering/runtime" \
  .venv-neural/bin/python -m pytest -q -p no:cacheprovider -o addopts= \
  --basetemp=tests/.tmp/implementation_engineering/final \
  --junitxml=tests/.tmp/implementation_engineering/final.xml \
  tests/test_engineered.py -k 'not exactly_one_tiny_cpu_optimizer_step'
```

No shared-interface change is required. The existing shared adapter supplies
the observations and explicit request metadata, and its absent
`auxiliary_mask` intentionally falls back to `target_mask` in the shared loss.
The coordinator must retain that Gaussian recipe, preserve request metadata,
exclude padded outputs from loss, and record actual capacity/initialization.
The coordinator reports that the shared trainer now validates the derived
request mask against `target_mask` before optimization; the bounded cache
fixture independently checks that equality on both selected plays.
The existing generic width 128 must be overridden explicitly to 256 for the
source-capacity comparison; the champion factory uses 256 regardless of its
generic width argument. No full training or GPU smoke is authorized. Later
authorized
paired training should compare champion/no-context first, then isolate pool,
Transformer, ball-node, null, gate and decoder choices under matched splits,
seeds, optimization, augmentation, exposure and checkpoint selection. Accuracy,
uncertainty quality, whole-game variation and inference costs remain untested.
