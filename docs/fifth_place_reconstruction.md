# Fifth-place recurrent/rotary reconstruction

`src/nfl_rope_recurrent.py` implements `RoPERecurrentModel` from the supplied
[T0m fifth-place writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/5th-place-solution)
and architecture image [image6.png](../../image6.png). The image was inspected
directly. The source-availability review is
[leading_source_availability.md](leading_source_availability.md), with context
in [public_solution_findings.md](public_solution_findings.md). Complete author
source, dimensions, squeezeFormer internals, normalization artifacts, and
optimizer/stage details were not obtained. This is a writeup/diagram
reconstruction, not the author's full numerical implementation or ensemble.
No accuracy improvement or leaderboard-score reproduction is claimed.

## Named block sequence

The default model preserves the image's sequence and counts:

1. **Temporal projection** of source-scaled dynamic inputs and observed motion.
2. **SpatioTemporalEncoderBlockV1 ×4**: temporal squeezeFormer reconstruction
   on `[B*P,20,D]`, then player Transformer on `[B*20,P,D]`.
3. **Last-observed-frame pooling**, concatenate static/physical geometry,
   spatial projection, and **final-frame player Transformer ×2** with learned
   distance bias.
4. **Future-context projection/repetition**, rotary future-frame encoding,
   and concatenate output phase features.
5. **BiLSTM ×2 and BiGRU ×2 in parallel**, concatenate their outputs, project,
   and add a skip from their common input.
6. **SpatioTemporalEncoderBlockV2 ×2**: future temporal Transformer on
   `[B*P,H,D]`, then player Transformer on `[B*H,P,D]`.
7. **Previous-frame delta head**, cumulative physical displacement, and shared
   normalized mean/variance/auxiliary outputs.

The unknown squeezeFormer internals are replaced specifically by compact
pre-norm temporal attention/FFN plus kernel-three depthwise and pointwise
convolution, with residual connections. There is no squeeze/compression
schedule copied from author code, and no claim that a generic GRU reproduces
the observed temporal block. All attention uses explicit query/key/value
matrix products and FP32 softmax/contraction under autocast, with safe masks;
fused attention kernels are not required.

Defaults: `hidden_dim=128, decoder_dim=64, layers=4, heads=4, horizon=48,
dropout=0.05, final_spatial_layers=2, recurrent_layers=2, future_layers=2,
recurrent_decoder='parallel', rotary=True`. Feedforward width is twice the
attention width. These widths are practical local choices targeting roughly
one to three million parameters, not inferred author dimensions. Each
bidirectional branch has hidden size 64 per direction and two layers by
default, so concatenation gives 256 features before projection to 128.
The supplied source description's 36 historical frames are adapted to the
common last-20-frame dataset. The common forecast capacity is 48.

## Features, masks and physical units

Required inputs are the common leading-adapter fields:

| Field | Shape / units |
|---|---|
| `dynamic` | `[B,P,20,10]`, archived champion feature scales |
| `static` | `[B,P,12]`, archived champion role/horizon/shift/position scales |
| `player_mask` | `[B,P]` bool, True for real players |
| `history_mask` | `[B,20]` bool, True for observed frames; normally right-aligned |
| `positions` | `[B,P,20,2]`, canonical x/y yards |
| `velocities` | `[B,P,20,2]`, canonical x/y yards per second |
| `orientation` | `[B,P,20,2]`, canonical unit x/y vectors |
| `ball` | `[B,2]`, canonical landing coordinates in yards |
| `target_mean/std` | Unbatched `[2]`, archived displacement statistics in yards |

Optional `raw_motion[B,P,20,6]` has source canonical `x,y,s,a,dir,o`, where
`dir/o` are mathematical angles in degrees. If supplied, observed x/y, speed
and mathematical angles reconstruct positions, velocity `(s*cos(dir),
s*sin(dir))` and orientation `(cos(o),sin(o))`. Scalar raw `a` is ignored:
signed x/y acceleration is always derived from adjacent observed velocities
at 10 Hz. Missing observations, initial frames and frames after gaps have
zero derived acceleration. The raw-motion input is an optional adapter route;
this module does not change the shared collator to create it.

Temporal physical features comprise position relative to the last observed
player position divided by 25 yards, velocity divided by 10 yards/s,
acceleration divided by 20 yards/s², unit orientation, observed-time phase
relative to release, and an exponential time-decay feature. These ten physical
features supplement the common ten normalized dynamic features. Final-frame
geometry adds field-centered x/y, ball-relative x/y, velocity and orientation
to the twelve static channels. Distance attention biases use a learned initial
10-yard scale. These formulas and scales are declared reconstruction choices;
the original feature/scaling implementation was not available.

Every masked input is removed before arithmetic. Time/player masks apply
before and after local temporal convolution, attention, and future refinements.
Empty plays or histories give zero outputs. Temporal holes are zeroed, not
packed away; their actual slot positions retain time phase, and acceleration
does not bridge a hole. All players share modules and have no slot embeddings.
Joint permutation of player tensors/masks permutes predictions, including
symmetric players and extra padded slots. There is no global BatchNorm over
padded players. All future slots are decoded from observed data; supervision
masks and future truth are neither read nor used as decoder inputs.

## Rotary and recurrent controls

RoPE rotates adjacent pairs of the repeated future context using future frame
numbers `1..H` and frequencies `exp(-log(10000)*pair_index/D)`. It modulates
future context features as illustrated, not player IDs, raw coordinates, or
query/key rotations in every attention block. It is norm-preserving and
identity at phase zero. Output-phase features are elapsed seconds, normalized
horizon phase, and exponential decay. They remain present with `rotary=False`,
so that control removes only the rotation and preserves the state dictionary
and seeded initialization.

`recurrent_decoder='parallel'` follows the image's parallel two-layer BiLSTM
and two-layer BiGRU concatenation. `'bilstm'` or `'bigru'` retain only that
bidirectional branch; `'none'` removes recurrent decoding but retains phase,
skip and future V2 refinement. Branch controls remove parameters/change
projection shapes and random draw consumption, so equal seeds alone do not
equalize shared later weights. These are architecture controls, not paired
identical-capacity experiments. Named block depths remain independently
configurable for smoke/runtime checks. Defaults preserve the writeup counts.

Bidirectional future recurrence and future attention operate on *predicted
latent future features*, not measured future positions. There is no teacher
forcing or ground-truth previous-frame feed. Each head increment represents
position change from the previous predicted frame; recurrence is latent, not
an explicit autoregressive coordinate-feedback loop.

## Delta normalization and recipe separation

Returns `mean/raw_variance[B,P,H,2]` and
`auxiliary_mean/auxiliary_raw_variance[B,P,H,4]`, including the standard
`[B,22,48,2]` / `[B,22,48,4]` padded layout. The primary head predicts
uncentered increments in units of each coordinate's archived standard
deviation. FP32 accumulation under mixed precision computes

```text
physical_displacement = cumsum(increment_head) * target_std
mean = (physical_displacement - target_mean) / target_std
```

The target mean is subtracted once after cumulative physical displacement,
never once per frame. Parent decoding `mean*std+mean_stat` restores cumulative
canonical yards relative to the last input position, before restoring play
direction. Raw variances are unconstrained standardized-coordinate logits for
the external Gaussian loss, not increment variances. Auxiliary heads separately
predict source-normalized first/second x/y frame differences; they are not
derivatives calculated from this mean path.

The writeup's **Huber/Muon and EMA decay 0.995** are original recipe evidence.
No optimizer, EMA or loss lives in this model. The common comparison's Gaussian
objective, variance `softplus+0.001`, source augmentation/statistics, RAdam and
EMA 0.9995 are a separately tracked parent-runner adaptation. Exact Muon
hyperparameters/stage schedules were not obtained. Archived champion scaler
fitting provenance is unknown; these are not the fifth-place author's scalers
or newly fitted training-only statistics.

Older-competition pretraining, ball-coordinate imputation, pseudo-labeling,
ensembling and winning checkpoint reproduction are not implemented. The
writeup's older 2023 competition edition is distinct from the current dataset's
2023 tracking season. No external-data/pseudo-label benefit is attributed to
this current-data architecture reconstruction.

## Verification

The focused CPU tests verify image block order/counts, default capacity/layout,
parallel concatenation, recurrent/rotary controls, masked padding and short
histories, player permutation/symmetry, optional raw-motion math vectors,
derived acceleration across masks, no-label inputs, neighbor/ball influence,
normalization once with nonzero mean/unequal scales, and repeated deterministic
Gaussian-loss backward in FP32 and CPU BF16 autocast. Attention uses FP32 math;
all primary accumulation is FP32. CUDA deterministic FP16/EMA execution must
still be checked by the parent on its assigned device and source-pinned run.
CPU BF16 evidence is not a claim of CUDA or cross-hardware equality.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -m pytest -q \
  -p no:cacheprovider -o addopts= tests/test_rope_recurrent.py
```

Only the new module, these focused tests and this note are modified. Shared
models/runners, training, installation, network source research and commits
remain outside this task. Existing source availability evidence is reused;
new author-source findings belong to the source agent's coordinated work.
