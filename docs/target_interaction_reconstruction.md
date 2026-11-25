# Target-specific interaction reconstruction

`src/nfl_target_interaction.py` implements `TargetInteractionModel`, inspired by
[Takoi's fourth-place writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814).
The local evidence review is [public_solution_findings.md](public_solution_findings.md).
The writeup describes a single target with all-player context, alternating GRU
and spatial Transformer blocks, sparse Entmax pooling, a separate ball landing
node, and cumulative motion decoding. The author's complete executable and
training artifacts are unavailable here. This module reconstructs those ideas;
it does not reproduce the full winning code, numerical pipeline, ensemble, or
reported leaderboard score. No training result is claimed.

## Input and output contract

Defaults are `hidden_dim=128, layers=4, heads=4, horizon=48, dropout=0.05,
ball_node=True, sparse_pool=True, prediction_horizon=None`. `forward(batch)` predicts every real player
in parallel; the caller's target and horizon masks select supervised frames.
There are no learned player identities or slot-position embeddings.

| Batch field | Shape | Meaning |
|---|---|---|
| `dynamic` | `[B,P,20,10]` | Archived champion feature scales; x/y, orientation sin/cos, ball offsets, receiver offsets, velocity sin/cos components |
| `static` | `[B,P,12]` | Archived champion scales; four roles, horizon, shift, passer x/y, ball x/y, player x/y |
| `player_mask` | `[B,P]` bool | True for real players |
| `history_mask` | `[B,20]` bool | True for observed frames; shared adapter supplies a right-aligned history |
| `positions` | `[B,P,20,2]` | Canonical physical x/y in yards |
| `velocities` | `[B,P,20,2]` | Canonical physical x/y in yards per second |
| `orientation` | `[B,P,20,2]` | Canonical unit direction vector in x/y order |
| `ball` | `[B,2]` | Canonical ball landing coordinates in yards |
| `target_mean`, `target_std` | `[2]` each | Unbatched archived displacement statistics in yards; custom collation preserves this shape |

The adapter performs source normalization and augmentation consistently for
positions, velocities, orientations, ball and targets. The model consumes those
features without refitting statistics. Physical encoder geometry uses field
center `(60,26.65)`, a 25-yard position scale, and a 10-yard/second velocity
scale. These additional fixed choices are reconstruction decisions, not author
constants or replacements for the archived dynamic/static preprocessing.

Returns `mean` and `raw_variance` of shape `[B,P,H,2]`, plus `auxiliary_mean`
and `auxiliary_raw_variance` of shape `[B,P,H,4]`. Padded players and samples
with no observed history return zero in all four tensors. These zeros are
mask placeholders, not valid motion estimates or positive variances.

## Encoder and target-specific context

Player input embeddings combine the retained dynamic features, static features,
and physical position/velocity/orientation. Each of four blocks applies a
one-layer GRU along the player's observed history and a Transformer across
players at each observed frame. Both paths have residual connections and
per-token LayerNorm; there is no BatchNorm over padding. Valid frames are
stably compacted in chronological order before the GRUs. Missing observations
never advance recurrent state. Internal gaps are skipped as well; the model
does not infer the duration of such gaps. The shared adapter's normal input is
a contiguous right-aligned suffix.

With `ball_node=True`, individual dynamic columns `4:8` (ball and receiver
offsets) and static columns `8:10` (ball landing coordinates) are omitted.
The explicit physical ball enters through a separate coordinate encoder and a
ball-only type marker. Its position is fixed across observed frames. The same
learned encoding is inserted into every spatial block and final pooling; the
ball has no GRU, learned player ID, velocity or orientation. Its contextualized
spatial output is discarded, preserving the fixed anchor for the next block.
Receiver context remains available through the receiver's player token, and
the static passer coordinates remain a declared shared feature.

Each target's final observed state generates its own query against the shared
player states and optional ball anchor. A compact eight-feature geometry bias
uses relative x/y position, relative x/y velocity, squared distance, position
along/across the target's orientation, and orientation alignment. These are
explicit reconstruction choices. Exact per-target relative speed/acceleration
features from the author's implementation are unavailable. No dataset raw
acceleration or derived acceleration is used in this version.

The pool uses alpha-1.5 Entmax with an analytic sorted support threshold and
support-aware backward derivative. Masked keys receive exact zero probability;
an entirely masked query returns zeros. `sparse_pool=False` replaces only this
final distribution with masked softmax. Spatial Transformer attention remains
softmax in both settings. Sparse weights are selective; gradients for keys
outside the support can be zero without indicating a numerical failure.

Histories are encoded once as `[B,P,T,D]`, never repeated as target-by-player
histories. Final queries/keys/values use batched matrix products. Only final
weights `[B,P,P+1]` and compact geometry `[B,P,P+1,8]` introduce a target-by-node
axis; the latter uses a fixed 16-wide geometry MLP. Decoder features are
`[B,P,H,D]`. Per-frame spatial attention still has quadratic cost in player
count, with at most the play's players plus one ball node.

## Cumulative displacement and loss

The target state and its own pooled context feed a shared forecast embedding,
two temporal convolutions, and an MLP. The primary increment head predicts
uncentered increments in units of each coordinate's `target_std`, not the
centered normalized displacement targets. For increment prediction `u_t`,
the returned normalized cumulative displacement is exactly

```text
physical_displacement_t = cumsum(u_t) * target_std
mean_t = (physical_displacement_t - target_mean) / target_std
```

The decoder subtracts `target_mean` once, after accumulation. Summing
`u_t - target_mean/target_std` would subtract the mean once per future frame
and is explicitly excluded. Decoding `mean*target_std+target_mean` recovers
physical displacement from the last observed player position. This matters
because the archived means are nonzero and x/y standard deviations differ.

`prediction_horizon=34` implements Takoi's described horizon policy while
`horizon=48` keeps the common output contract. It decodes only the first 34
forecast embeddings, applies the temporal decoder over those 34 frames, and
then repeats frame 34's **position**, not its increment, for frames 35–48.
The capped path casts the increment head output to float32 before accumulation
(float64 stays float64), subtracts the target center once, and repeats the
normalized final displacement. This also repeats the same physical position
after the caller restores coordinates. Forecast embeddings retain their
48-row parameter shape, preserving old checkpoint keys and strict loading.
Unused embedding rows receive no gradients from the capped decoder.

Variance logits and auxiliary heads repeat their frame-34 predictions for the
remaining slots. This is a shared-interface reconstruction choice, not an
author-specified uncertainty or acceleration model beyond frame 34. Repeated
auxiliary predictions are not derivatives of the held position. No target
labels, evaluation keys or supervision masks are shortened: all requested
future rows remain scored, and late labels can train the final held prediction.
The parent controls the loss. A 34-frame prediction with once-weighted physical
TemporalHuber is the source-mechanism control; a 48-frame Gaussian objective is
the shared-recipe comparison. Neither objective is embedded in this model.
`prediction_horizon=None` or `prediction_horizon=horizon` retains the original
full-horizon arithmetic, including its original accumulation dtype. Thus this
patch does not silently change the numerics of the existing 48-frame benchmark.

Four auxiliary channels separately predict the source-normalized per-frame
first x/y differences and second x/y differences. They are supervised
predictions, not numerical derivatives of the predicted displacement. The
dataset's auxiliary means and standard deviations define their units.
Raw variances remain unconstrained per-horizon outputs and are not cumulative
increment variances. The first shared training comparison uses Gaussian
negative log likelihood with `softplus(raw_variance)+0.001`, source masking
and auxiliary reduction, and `0.2*primary + 0.8*auxiliary`. The module does
not implement or change the shared loss, augmentations, optimizer or runner.

## Controls, limits and checks

`ball_node=False` removes the explicit ball node and restores all ten dynamic
and twelve static features. It is a comparison of node-based ball access
versus the existing individual feature routes, not a no-ball experiment or
strictly individual-motion model. `sparse_pool=False` keeps the architecture
and replaces only final Entmax pooling with softmax. Model predictions are
equivariant to player permutation in evaluation, provided all player fields
and masks are permuted together. Training dropout makes independent calls
stochastic, so no equality across separate training draws is claimed.

The common 20-frame history and 48-frame output capacity, four auxiliary
Gaussian heads, encoder/decoder widths, fixed physical scales, and vectorized
multi-target execution are adaptations for this study. Takoi's described
34-frame output plus last-position repetition is an optional control. The
writeup's mixed robust/Gaussian ensemble is not reconstructed. Rotation
equivariance is not guaranteed by a learned scalar geometry MLP.

`tests/test_target_interaction.py` checks default shapes, four blocks, poisoned
player/history padding, short and gapped histories, empty samples, added
padding, evaluation permutation, distinct per-target pools, neighbor and ball
influence, both controls, common Gaussian-loss finite gradients, Entmax
finite-difference gradients, and nonzero-mean cumulative normalization.
Additional checks cover the exact frame-34 boundary, all 48 future rows,
tail-label gradients, unchanged default arithmetic and parameter names, and
capped mixed-precision accumulation with strict deterministic CPU backward.
Run only these synthetic CPU checks from the project root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -m pytest -q \
  -p no:cacheprovider -o addopts= tests/test_target_interaction.py
```

Only this model, its test file, and this reconstruction note belong to this
change. Shared adapters/runners, training, installation and Git commits are
outside this implementation task.
