# Selective late interaction trajectory model

`src/nfl_selective.py` implements the experimental `SelectiveTrajectoryModel`.
Its hypothesis is that the champion's efficient temporal convolutions plus a
single target-dependent, optional context path can capture complementary player
interactions without repeated spatial encoding. This is a proposed original
combination for this study, not a claim of architectural novelty across all
literature or a reproduction of a competition winner. It has no trained
accuracy or performance result yet.

## Motivation and limits of existing evidence

The parent reports the following completed temporal-selection results under
[leading_methods_protocol.md](leading_methods_protocol.md): current-season
weeks 1–16 training, weeks 17–18 selection, seed 0, 120 actual passes, batch 64,
the archived scales and augmentations, RAdam learning rate 0.0005 with decoupled
weight decay 0.0001, and EMA after pass 30. The metric is pooled x/y coordinate
RMSE in original yards over all validation target frames.

| Existing prediction | Supplied validation RMSE, yards |
|---|---:|
| Champion CNN with player Transformer | 0.481964 |
| Four-block temporal GRU with target-specific pool | 0.484613 |
| Equal blend of those two predictions | 0.476486 |

The supplied whole-game bootstrap interval for the blend's improvement over
the champion is 0.000225–0.011964 yards. These results are supplied motivation
from the parent comparison, not new experiments conducted by this module.
The validation set selected checkpoints and has already guided design; it is
not an untouched test set. A blend's gain suggests complementary errors but
does not establish that one pooled model can learn the same correction.
Grouped validation, repeated training seeds and controlled mechanism tests
remain necessary before a stable improvement claim.

The target-pooling motivation also draws on
[Takoi's fourth-place description](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814),
whose complete training code is unavailable locally. See
[public_solution_findings.md](public_solution_findings.md) and
[target_interaction_reconstruction.md](target_interaction_reconstruction.md)
for attribution and the earlier reconstruction's limits.

## Architecture and internal dependencies

Defaults are `hidden_dim=256, horizon=48, feature_multiplier=64, decoder_dim=32,
pool='entmax', interaction=True, ball_node=True, decoder='direct', gate=True`.
Each real player is encoded once. There are no player embeddings, GRUs,
player Transformers, repeated spatial blocks, or copies of full histories for
each prediction target.

The model imports the local internal `_SequenceStem`, `_ResBlock`, and `_Head`
from `src/nfl_champion.py`. The stem's seven unpadded kernel-three convolutions
and source residual crops reduce 20 frames to six, then select the latest
convolution output. The source static stem and merge ordering are reproduced:
pointwise convolution, BatchNorm/SiLU static features; merged pointwise
convolution, BatchNorm, two kernel-one residual blocks, BatchNorm. The merge
width is 256 by default. There is no intervening player Transformer.

These underscored classes are local internal dependencies, not stable public
APIs. The parent may later refactor them into shared components. Source and
dependency hashes must be retained in any training run. The existing
`entmax15` function is imported from `src/nfl_target_interaction.py`; this
reuses its tested sparse threshold/backward primitive without instantiating
the four-block interaction architecture or adding a package.

With the ball node enabled, individual dynamic columns `4:8` (ball and receiver
offsets) are omitted, leaving source-scaled x/y, orientation sine/cosine, and
velocity sine/cosine components. Static columns `8:10` (ball coordinates) are
also omitted; role, horizon, shift, passer coordinates and player coordinates
remain. Thus the retained stem has six dynamic inputs and ten static inputs,
with the same source component design and the corresponding reduced width.
Receiver identity and trajectory enter through its role and player token,
not a separate receiver-offset shortcut. No new role-ID or slot embedding is
introduced. A fixed ball landing position supplies its own learned coordinate
node, using field center `(60,26.65)` and a fixed 25-yard scale. The ball has
zero velocity/orientation and no temporal encoder.

One late pool uses every target's encoded query against shared encoded players
and the optional ball. The target's own player node is excluded: its motion
already follows the direct target path. A small geometry MLP biases scores
using eight features: relative x/y position, relative x/y velocity, squared
position distance, position along/across target orientation, and orientation
alignment. Position and velocity differences use fixed 25-yard and 10-yard/s
scales. Physical position, velocity and unit orientation are canonical x/y;
they are used only at the last observed frame. No raw or inferred acceleration
is included.

Every real query has a null token with a target-dependent learned score and
an exactly zero value. It has no learned value, coordinate, or key history.
A singleton with no ball therefore has weight one on null and zero context.
Entmax can also assign all probability to null when neighbor/ball scores are
irrelevant. This choice is learned, not a hand-coded distance threshold.

The pool result supplies a bias-free context projection. A sigmoid gate of
concatenated target and pooled context scales that projection before a residual
addition to the target. Gate bias starts at -2 to favor cautious initial use.
With zero context the residual is an exact identity, including with a gate.
`gate=False` removes only the sigmoid gate; null pooling remains available.

The forecast projection and `_Head` retain the champion convolution decoder,
two residual forecast blocks and four output heads. Direct decoding predicts
centered normalized displacement from the last observed player position.
Only one context pool runs per forward. Feature tensors are `[B,P,T,D]`, pool
scores/weights `[B,P,P+ball+null]`, compact geometry `[B,P,P+ball,8]`, and shared
values `[B,P+ball+null,D]`. No `[B,target,P,T,D]` or target-by-node hidden-value
copies are created. Pooling remains quadratic in player count. Runtime savings
over repeated attention are a hypothesis until measured on restored models.

## Batch, masks, and output units

Inputs match the leading adapter: source-scaled `dynamic[B,P,20,10]` and
`static[B,P,12]`; boolean `player_mask[B,P]` and right-aligned
`history_mask[B,20]`; physical canonical `positions`, `velocities`,
`orientation[B,P,20,2]` in yards, yards/s, and unit x/y; physical `ball[B,2]`;
and unbatched archived `target_mean[2]`, `target_std[2]` in yards.
The custom shared collator preserves scales as `[2]`. Shared normalization,
source augmentation and loss live in the parent adapter/runner; the model
does not fit scalers, consume labels or implement extra losses.

False history frames are zeroed before the fixed 20-frame CNN. They do not
contain poisoned values, but occupy convolution positions exactly as the
baseline's zero-padded history does. Frames are not compacted. The final valid
frame determines physical pooling geometry. Empty histories/plays return zero
masked outputs. Source BatchNorm layers are reused: padding content cannot
contaminate arithmetic or input gradients, while padded-slot count can affect
training statistics. Evaluation is equivariant to player permutation and
excludes padded keys and outputs. Independent training calls are not claimed
invariant to padded-slot count. Source BatchNorm also requires sufficient
training elements; a batch-one, one-slot training input is not supported by its
static/merge BatchNorm. Such a singleton works in evaluation.

Returns `mean/raw_variance[B,P,H,2]` and
`auxiliary_mean/auxiliary_raw_variance[B,P,H,4]`. Direct primary predictions
decode as `physical_displacement=mean*target_std+target_mean`. Auxiliary heads
separately predict the source-scaled first/second per-frame x/y differences;
they are not derivatives computed from the primary path. Raw variances are
per-horizon unconstrained logits for `softplus+0.001`, not accumulated variance.
The parent common objective remains `0.2*primary Gaussian NLL + 0.8*auxiliary
Gaussian NLL`, each normalized by valid coordinate count.

## Independent controls and normalization

| Control | Interpretation |
|---|---|
| `pool='softmax'` | Replace only sparse Entmax normalization by masked softmax; self exclusion, null and gate remain |
| `interaction=False` | Disable the learned pool, ball node, projection and gate; source passer coordinates and retained static features remain |
| `ball_node=False` | Remove the explicit ball and restore all ten dynamic/twelve static features; ball/receiver feature access remains, so this is not a no-ball control |
| `gate=False` | Use an ungated residual context projection; the zero-value null still permits exact identity |
| `decoder='increments'` | Change only primary parameterization to cumulative uncentered std-unit increments; preserve auxiliary and variance heads |

With `interaction=False, ball_node=True`, omitted ball/receiver feature routes
remain omitted; the explicit ball is unused. This deliberate combination holds
individual encoder dimensions fixed, but removes all ball access as well as
learned interaction. It is an execution/no-pool check, not a clean scientific
comparison isolating interaction while preserving ball information.
With `interaction=False, ball_node=False`, source shared passer/receiver/ball
feature routes are present, but encoder dimensions and feature access change
relative to the default. That comparison has a declared feature-access confound.
Neither should be described as having no other player information. Gate off is
the preferred initial control for context attenuation while retaining ball and
neighbor access. Controls change learned mechanisms; no untrained control is
claimed more accurate. The null token remains enabled in every pooled variant;
there is no null-token toggle or null-removal ablation in this implementation.

The parent's proposed first round consists of six independent runs: default
seeds 0/1/2, softmax seed 0, gate-off seed 0, and ball-node-off seed 0. Keep
the same split, loss, optimizer, augmentation, pass budget and checkpoint rule.
The first three measure seed variation of the proposed method. Softmax tests
the final pooling distribution; gate off tests attenuation; ball-node off tests
node-based access versus restored ball/receiver feature routes, with the stated
capacity and feature differences. The increment decoder is a later independent
control. This document does not launch or schedule that round.

Initialization must be accounted for alongside architecture. Entmax/softmax and
direct/increment switches preserve every state-dict name and shape and consume
the same initialization draws. Resetting the same seed before construction
therefore gives exactly equal initial parameters and buffers. Removing the gate
or all interaction modules changes random draw consumption before the forecast
projection/head; equal seeds alone do not guarantee equal shared initial
weights. To isolate such a control, the parent can snapshot an **untrained**
default model and copy shared parameters and buffers by exact name and shape,
including BatchNorm buffers, while recording which entries were copied. No
trained checkpoint is needed for that initialization comparison. Tests verify
an exact common-state copy for gate-off and interaction-off variants.

Ball-node off changes dynamic/static stem and merge shapes; only matching
entries can be copied. Its common state cannot fully match the default, and
using the same seed does not remove this limitation. Independent seed runs
should keep independent initializations. If the parent runner uses only seed
resetting for all variants, report this design explicitly; this module does
not silently modify shared initialization, training or experiment commands.

For the increment control, head output `u_t` is uncentered and measured in
coordinate-standard-deviation units. FP32 accumulation under autocast computes

```text
physical_displacement_t = cumsum(u_t) * target_std
mean_t = (physical_displacement_t - target_mean) / target_std
```

The mean is subtracted once after accumulation. Summing centered normalized
displacements would subtract it repeatedly and is incorrect. Direct decoding
does not accumulate the head output. Both variants decode to displacement
from the last observed position in canonical yards before parent direction
restoration. Archived feature/target statistics retain unknown fitting
provenance; they are not new training-only estimates or fourth-place scalers.

## Verification and next evidence

`tests/test_selective.py` uses synthetic CPU data for component identity,
output shapes, repeated evaluation, symmetric players, player permutation,
poisoned padding/history, extra padded slots, null-only singleton/forced-null
context, one late distinct target pool, neighbor/ball influence, independent
controls, direct/increment physical decoding, and finite common Gaussian-loss
gradients and control initialization. The default has 1,779,630 parameters at
hidden width 256, feature multiplier 64, decoder width 32 and horizon 48; tests
verify that count. The parent reports a successful two-pass CUDA smoke with
32 training and eight validation plays, strict deterministic FP16 training,
the common Gaussian objective, and EMA exercised in its smoke policy. That
check establishes execution, not generalization. The parent owns full training
and further CUDA checks. The model source was unchanged after that smoke.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -m pytest -q \
  -p no:cacheprovider -o addopts= tests/test_selective.py
```

Before claiming a gain, train against the champion in the same common recipe,
record selected checkpoint, source/data hashes and exact masks, compare
parameter count and restored-model latency, and inspect whole-game uncertainty
and role/horizon errors. Separate pool, gate, interaction, ball-node and decoder
changes; the default already changes several champion mechanisms. Single
temporal-selection improvements require later independent grouped evidence.
This implementation changes only its model, focused tests and this note.
