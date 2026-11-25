# Champion source-faithful boundary controls

Plan dated 2026-11-25. This is a proposal for the parent to implement after the
active common round; no runner, model, download, or training was changed while
preparing it. The machine-readable companion is
[champion_ablation_plan.json](../research/leading_sources/champion_ablation_plan.json).

Use the published [chack3 training v13](https://www.kaggle.com/code/chack3/nfl2026-1st-place-train)
as the numerical reference, with archived SHA-256
`6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2`.
It is an original published subset, not the complete winning ensemble. The
[reference runner](../scripts/train_champion_reference.py) already extracts its
dataset/model/statistics definitions and documents orchestration differences
in [champion_reference_reproduction.md](champion_reference_reproduction.md).

## Comparison to run next

Run a full reference and three single-factor variants for each paired seed.
Use **seeds 0, 1, 2**; two seeds are the minimum useful first checkpoint, and
complete the third before claiming a consistent effect. These are training
seeds on the same temporal split, not the notebook's different grouped-fold
split seeds. Keep weeks 1–16 for training, weeks 17–18 for validation, and all
62,758 validation player-frame rows from 1,559 plays. Verify these counts and
the exact split/key hashes at launch rather than assuming future caches match.

| Variant | Exact intervention | Required invariants |
|---|---|---|
| Full published reference | No intervention | Archived ten-feature selection, statistics, architecture, masked Gaussian losses and all enabled augmentations. |
| Frame shift off | Training dataset `frame_shift_rate = 0.0` | Keep `max_shift_size=20`, all 12 static channels, horizon capacity 48, reflection/rotation/translation, and model parameters. Zero-shift feature remains −1. |
| Rotation off | Training dataset `angle_uni_rate = 0.0`, `angle_std_rate = 0.0` | Keep reflection 0.5, x/y translation standard deviations 1.0/1.5, frame shift 0.675, canonicalization, and features. Do not switch to a pass-aligned feature set. |
| Auxiliary Gaussian loss off | Model configuration `aux_loss_weight = 0.0`; multiply the resulting training loss by **0.2** | Keep all four heads, `aux_target_dim=4`, target construction, masks, statistics and parameter shapes. This realizes `0.2 * primary`, removing only the auxiliary term. |

The last intervention requires both settings: original
[loss line 1012](../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:1012)
uses `(1-w)*primary + w*auxiliary`. Changing only `w` from 0.8 to 0 would
increase primary gradients fivefold; that would confound auxiliary removal
with loss scale and clipping. The 0.2 multiplier should be applied to the
training loss returned by the unmodified model. Auxiliary heads still execute
and remain registered; they receive no auxiliary task gradient. Retain their
optimizer/EMA parameter membership. Do not delete heads or resize the network.
Report this variant as **auxiliary supervision removed, primary coefficient
held at 0.2**. A source-native `w=0` with no multiplier is a different,
optional follow-up, not this paired ablation.

Require identical parameter counts and state-dictionary key/shape signatures
for all four conditions. The current published model is recorded as 5,005,452
parameters, but verify from the actual constructed model before scheduling.

## What the boundary augmentation actually does

The original [frame-shift method](../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:515)
uses the **full available input history**, then crops features to the final 20
frames later. Let `T` be that full historical frame count and `H` the original
forecast length. The shift cap is:

```text
maximum_from_history = min(20, max(0, T - 5))
maximum_shift = min(maximum_from_history - 1, 48 - H)
```

With probability 0.675, if `maximum_shift >= 1`, sample
`round(abs(Normal(0, maximum_shift/3)))` and clip to `[0, maximum_shift]`.
Thus 0.675 is the probability of entering the sampling branch, not the
probability of a positive shift. Rounded zero samples and histories without
capacity remain unchanged. The source's compatibility `−1` means the actual
largest shift is **19**, not 20, and any positive shift leaves at least **six**
historical frames despite the variable name `least_input_frame=5`.

| Full history / original future | Maximum shift | Meaning |
|---|---:|---|
| `T=20, H=12` | 14 | At least six frames remain before left padding to 20. |
| `T=30, H=12` | 19 | The source's configured 20 cap is reduced by the compatibility −1. |
| `T=30, H=47` | 1 | Only one future slot remains. |
| Any valid `T`, `H=48` | 0 | No extension can fit. |
| `T<=6` | No positive shift | Keep the original history/future boundary. |

For positive shift `s`, move the final `s` observed coordinates of the
**target-player prefix** into the start of the future, remove those frames
from every player's input history, and use the new last historical position
as the displacement origin. The new forecast length is `H+s`; its first frame
is the next observation after the new boundary, with no duplicate last-history
frame. The original future follows the moved observed frames. This creates
training supervision from an earlier boundary; validation/inference retain
the original boundary. Recompute auxiliary first/second differences across
that boundary from the final two retained history frames and augmented future.
They are coordinate differences per frame, not velocities in yards per second.

Only after augmentation does the source crop the dynamic history to 20 and
left-pad shorter inputs with normalized zero. Player slots are padded to 22,
future slots to 48, and true player/frame counts determine masks. Do not crop
the raw history to 20 before sampling: that would change the intervention.

Static channel 5 is `(s-3)/3`, so it is **−1 when s=0**. Channel 4 encodes the
augmented horizon as `(H+s-11.64147)/5.3315372`. Last-player and passer positions
come from the retained, geometrically augmented last frame. Removing the shift
channel, setting its zero-shift value to 0, or keeping the old origin/horizon
would constitute further interventions. The original passer extraction at
line 588 selects a two-column x/y history; line 669 selects its last frame,
not orientation.

## Geometry, exclusions and archived statistics

Source order is **frame shift → rotation → vertical reflection → global x/y
translation**, inside `is_train=True`. Before dataset augmentation, raw NFL
angles are converted to mathematical angles with `(90-heading) % 360`; left
plays undergo the source's 180-degree canonicalization. Uniform rotation has
probability 0.5 and angle `[0,360)` around the final-input player centroid.
Gaussian rotation probability is 0.0, with inactive `angle_std=1.0` degrees.
Reflection probability is 0.5. Global translations are independent normal
offsets with standard deviations 1.0 and 1.5 yards. Preserve these source
semantics in both the full and single-factor variants.

The active feature set is exactly:

```text
x, y, ori_sin, ori_cos, ball_land_x_dx, ball_land_y_dy,
receiver_dx, receiver_dy, dir_sin_s, dir_cos_s
```

The archived `ori_sin/ori_cos` and velocity feature names are defined after
angle conversion; use the source order and definitions, not a similarly named
fixed-scale tensor. Preserve all four literal statistics dictionaries and
their numeric precision. Representative values that distinguish the pipelines:

| Quantity | Source mean | Source standard deviation |
|---|---:|---:|
| Dynamic x / y | 60.82776974002471 / 26.66586819309761 | 23.479941313323085 / 10.00749618625406 |
| Displacement dx / dy | 2.4863890033680556 / −0.0003338034874301969 | 3.9917733048457364 / 3.728388769750037 |
| Auxiliary sx / sy | 0.24357714 / −0.00259809 | 0.30963882 / 0.42498858 |
| Auxiliary ax / ay | −0.00855656 / 0.00024983 | 0.02965129 / 0.0291162 |

Do not recompute statistics per seed or per ablation. Their original fitting
provenance is unknown, so this preserves source numerics without claiming
training-only fitting or validation independence. Exact dictionaries and their
canonical hashes are copied into the JSON plan by static literal extraction.

Retain these five training exclusions: `2023091100_3167` and
`2023122100_1450` exceed 48 future frames; `2023091001_3216`,
`2023112606_4180`, and `2023121009_3594` lack a passer. The original grouped-fold
helper removes them before splitting. The local temporal protocol deliberately
applies them to training only; remove no validation requests and fail explicitly
if validation grids are unsupported. Verify rectangular histories, one passer
and targeted receiver, and explicit player/frame alignment before tensorizing.

## Budget and evaluation fixed before launch

Use 210 actual dataset traversals, corresponding to source `epoch=35` and
`train_data_repeat_factor=6`. The current local reference orchestration runs one
copy per actual pass; retain that policy consistently for all new conditions
and document its difference from shuffling six virtual copies together. With
12,544 retained training plays and batch size 64, there are 196 optimizer
attempts per actual pass and **41,160 attempts per run**. Record successful and
skipped mixed-precision steps; equal exposure/attempt budgets do not guarantee
equal successful updates when numerical failures differ.

Preserve batch size 64, two seeded nonpersistent workers, RAdam learning rate
0.0005, decoupled weight decay 0.0001, no scheduler, gradient norm cap 200,
CUDA FP16 training with GradScaler initial scale 1024, and FP32 validation.
EMA decay is 0.9995: copy after 30 completed passes, before pass 31, then update
floating parameters/buffers every batch and copy integer buffers, including
source behavior when an optimizer step is skipped. Preserve the local
reference's precision/determinism and GradScaler-reset policy in every arm.

The extracted source loss is `GaussianNLLLoss(eps=0, reduction='none')` with
variance `softplus(raw)+0.001`. Primary reduction divides by the two-coordinate
mask count. Auxiliary loss has the source `2/4` channel factor and one-channel
broadcast mask, giving its four-coordinate mean; the full loss is
`0.2*primary + 0.8*auxiliary`.

Predeclare **best EMA validation score over passes 54–210** as the primary
selection rule. Source `start_valid_epoch=8` is zero-based, so its first
six-copy evaluation completes at pass 54. Evaluate/log every pass for curves,
but do not let an early live checkpoint compete in the primary ablation result.
Also report final EMA score at pass 210 and, as a separately labeled secondary
result, the current runner's best-over-all-passes selection. This local
every-pass selection is finer than the source's six-pass cadence; optionally
report the source-cadence subset `54,60,...,210` from the same logs. If exact
existing-run reuse is needed, only use artifacts with the same seed, split,
budget, numerical definitions and saved-checkpoint selection policy; otherwise
schedule a paired baseline rather than mixing protocols.

Score the unchanged explicit forecast keys in original coordinates using
`sqrt(sum((pred_x-x)^2+(pred_y-y)^2)/(2*N))`. Report each seed, selected pass,
live/EMA kind, final/best scores, training coverage, attempted/successful updates,
and role/horizon errors. Define improvement as `full_reference_rmse -
variant_rmse`; positive means the variant reduced RMSE. Show individual paired
seed differences and their mean/spread. Two or three seeds do not justify a
precise population-confidence claim. Whole-game paired bootstrap can describe
holdout-game sampling uncertainty separately from training-seed variation.

## Future parent implementation boundary

The current reference runner has no ablation CLI overrides. A future addition
can deep-copy the extracted configuration for **training dataset only**:

```python
# Proposed integration, not an existing CLI and not executed by this plan.
train_cfg = copy.deepcopy(source_cfg)
if variant == "frame_shift_off":
    train_cfg.frame_shift_rate = 0.0
elif variant == "rotation_off":
    train_cfg.angle_uni_rate = train_cfg.angle_std_rate = 0.0

train_data = TrainDataset(training, data, train_cfg,
                          data_repeat_factor=1, is_train=True)
val_data = TrainDataset(validation, data, source_cfg, is_train=False)

model_params = copy.deepcopy(source_cfg.model_param)
training_loss_multiplier = 1.0
if variant == "auxiliary_gnll_off":
    model_params.aux_loss_weight = 0.0
    training_loss_multiplier = 0.2
# Construct the unchanged model with model_params, then apply the multiplier
# to model(batch, return_pred=False)["loss"] during training only.
```

Setting augmentation fields after constructing a dataset would not update its
copied attributes; apply overrides before construction or explicitly record
dataset-attribute overrides. Auxiliary weighting belongs to the model, not
`train_data`; a training-dataset override alone cannot disable that loss.
Validation always uses `is_train=False` and the unchanged boundary, horizon,
statistics and zero-shift encoding, regardless of variant. No such code was
added to active scripts in this task.

Before full launch, the parent should verify identical validation tensors and
keys across all arms, unchanged parameter signatures, unchanged cache arrays,
the frame/horizon boundary examples above, and the auxiliary-off scalar loss
against `0.2*primary`. Record the override manifest separately from archived
source configuration so the intervention remains reviewable. Python/NumPy
random draws will diverge when an augmentation branch is disabled; paired seeds
mean matched initialization and loader order, not bitwise identical remaining
augmentation draws. A common-random-stream augmentation redesign would be an
additional study and should not silently replace the source RNG behavior.

## Why the prior scores cannot settle this effect

The earlier fixed-scale 60-pass ablations answer questions about that adapted
pipeline: positions/relative vectors use fixed common scales, targets use
4-yard displacement and 0.4/0.04 auxiliary scales, its full loss is
`primary+0.8*auxiliary`, translations are omitted, and EMA starts at pass 6.
The source reference uses unequal archived coordinate scales, nonzero means,
`0.2*primary+0.8*auxiliary`, global translations and EMA after pass 30.
Differences between a fixed-scale no-shift run and a source-reference full run
cannot be attributed to frame shifting. The current common reconstruction round
likewise provides common-protocol architecture evidence, not this source-faithful
single-factor comparison.

The supplied author revision **0.475 → 0.473** is an approximately **0.002-yard**
reported change under the author's validation setting. It is a useful
small-effect hypothesis, not a locally reproduced causal estimate. Do not
substitute a large commenter claim, including the separately discussed 0.036
figure, as the measured gain from this source mechanism. The new paired study
should establish whether the boundary augmentation helps under the declared
local temporal protocol before claiming an effect size.
