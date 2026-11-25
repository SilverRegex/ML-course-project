# Final-third NoFreeLunch dual-path reconstruction

`src/nfl_dual_auxiliary.py` reconstructs the **final-third NoFreeLunch** model
described by the supplied [architecture diagram](../../image4.png) and
[team solution writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/3rd-place-solution).
This is distinct from chack3's champion, formerly titled public third, and the
community notebooks bearing that older title. Complete original NoFreeLunch
code/weights were not obtained; see [source availability](leading_source_availability.md)
and [public solution findings](public_solution_findings.md). This is a
diagram/writeup reconstruction, not a claim of reproducing its winning score.

## Architecture correspondence and defaults

`DualAuxiliaryModel(hidden_dim=384, layers=2, heads=8, horizon=48,
interaction_dim=64, interaction_layers=2, dropout=0.0, pair_rank=8)` retains
different interaction/main widths. The parent may select `hidden_dim=128`
for the shared-capacity comparison; width 384 matches the supplied diagram.
Neither choice changes the width-64 interaction path. All Transformer dropout
is zero. The diagram's **36 historical / 64 future frames** are locally adapted
to the common **20 historical / 48 future frame** interface.

| Supplied diagram | Local module |
|---|---|
| First 13 features; residual projection 13→64 | Explicit physical 13-feature basis; `_ResidualProjection(13,64)` |
| Player Transformer ×2, sum and mean | Two masked per-frame player Transformers; concatenate player sum and valid-player mean, then broadcast context to the main path |
| Main projection 13→384 | Separate residual input projection to `hidden_dim`; default 384, common adaptation 128 |
| Extra full projection 26→384 | Separate 26-feature residual projection, then projected concatenation of main, interaction and full-feature paths |
| Temporal and sparse player position encoding | Separate learned 20-slot time embedding and shared role/observed-position player encoding; invalid tokens are masked. No fixed player IDs or slot-order player embeddings. |
| Spatiotemporal block ×2 | Two temporal-then-player attention pairs with residual Transformer projections, pre-norm LayerNorm, GELU and no dropout |
| Four task heads | Direct primary displacement, later-input pairs, input-to-final-output endpoint, and dense input-to-future correspondences |

The source's exact feature list, sparse positional encoding, projection
internals, feedforward expansion and correspondence-head implementation are
unavailable. Those are explicit local choices rather than recovered code.
The local feedforward width is twice its path width. Temporal decoder maps
the 20 historical channels to forecast channels with a linear projection,
then a residual feature projection; it predicts displacement directly and
does not accumulate centered targets or add a constant-velocity baseline.

## Inputs and the explicit 13/26 adaptation

`forward(batch)` needs the common `dynamic[B,P,20,10]`, `static[B,P,12]`,
`positions[B,P,20,2]`, `ball[B,2]`, boolean `player_mask[B,P]` and
`history_mask[B,20]`, and fixed shared `target_mean[2]`, `target_std[2]`.
The parent adds **`raw_motion[B,P,20,6]`**, canonical
`[x,y,s,a,mathematical_direction_degrees,mathematical_orientation_degrees]`.
All physical tensors must reflect the same augmentation/boundary shift;
`positions` and the first two raw-motion coordinates describe the same history.
Statistics are provided by the existing adapter, never estimated here.

The 13 local base features are:

1. Centered x/y divided by 25 yards (2).
2. Physical velocity x/y divided by 10 yards/second (2).
3. Orientation unit x/y (2).
4. Speed and acceleration divided by 10 in their existing physical units (2).
5. Motion-direction unit x/y (2).
6. Ball-relative x/y divided by 25 yards (2).
7. Historical slot time relative to slot 19, in seconds at 10 Hz (1).

Full 26 features concatenate those 13, the shared archived champion static
features (12), and observed-history fraction (1). These are **local feature
definitions**, not the undocumented original 13/26 names. `dynamic` remains
shape-checked and finite-validated for common-adapter compatibility, but its
normalized values are not projected again; physical raw motion supplies the
base features. The already-scaled static features are not restandardized.
The player encoding uses four role channels and masked mean observed position.
Absolute-field coordinates mean rotation equivariance is not guaranteed;
player permutation equivariance is preserved.

Raw NFL headings are clockwise from +y, with x/y vector `(sin(theta),cos(theta))`.
Here directions are already converted by the parent to mathematical degrees;
the module uses `(cos(angle),sin(angle))` once. Ball landing is officially given
context. No future coordinates, future masks, catch outcomes or hidden
label-derived statistics enter model forward. Extra batch label fields are
ignored. Short/gapped histories keep actual slot positions. Padding is erased
before geometry/projection and after attention; entirely empty rows expose a
safe dummy key then erase all queries, avoiding all-masked attention NaNs.

## Output contract and efficient correspondence heads

| Key | Shape | Meaning |
|---|---|---|
| `mean` | `[B,P,H,2]` | Primary physical displacement `d`, normalized once `(d-target_mean)/target_std` |
| `input_pair` | `[B,P,20,20,2]` | Predicted yard delta from input slot t to input slot u; loss accepts only observed `u>t` |
| `endpoint` | `[B,P,20,2]` | Predicted yard delta from each input slot to that player's final supervised output |
| `correspondence` | `[B,P,20,H,2]` | Predicted yard delta from each observed input slot to each future slot |
| `raw_variance` | `[B,P,H,2]` | Zero compatibility placeholder, not learned confidence |
| `auxiliary_mean`, `auxiliary_raw_variance` | `[B,P,H,4]` | Zero compatibility placeholders, not the champion's motion auxiliary tasks |

The four learned tasks above replace champion primary/auxiliary Gaussian
training. Do **not** apply Gaussian loss to the placeholder outputs. Evaluation
can decode the standard `mean` using the existing shared statistics and last
observed position. Parent objective integration computes primary physical
TemporalHuber and invokes `extra_loss(output,batch)` for the remaining tasks.

Pair heads combine separate two-coordinate source/destination projections with
a rank-8 bilinear interaction per coordinate:
`pair(t,u)=source(t)+destination(u)+dot(factor_source(t),factor_destination(u))/sqrt(8)`.
Only the final two-coordinate correspondence tensor is dense. There is no
`[B,P,T,H,hidden_dim]` activation or concatenation. For batch 64, 22 players,
20 input slots, 48 future slots, float32, final correspondences contain
2,703,360 scalars, about **10.31 MiB**; a width-384 pair tensor would be about
**1,980 MiB**. These are individual tensor sizes, not measured peak GPU memory.
Input pairs are about 4.30 MiB under the same conditions. Source/destination
factor tensors and Transformer activations remain additional allocations.

## Auxiliary objective integration

```python
components = extra_loss(output, batch, delta_yards=0.5, chunk_size=4)
# Parent computes primary physical TemporalHuber, weight 1, decay .03.
total = primary_temporal_huber + components['loss']
```

The exact returned mapping is `loss`, `input_pair_loss`, `endpoint_loss`,
`correspondence_loss`; each value is a scalar tensor.
`loss = input_pair_loss + 0.1*endpoint_loss + 0.1*correspondence_loss`.
Together with main weight 1 this gives requested task weights **1,1,0.1,0.1**.
`delta_yards` is optional and can be passed explicitly by the parent dispatcher.
Auxiliaries use physical-coordinate Huber, uniform over their valid pairs:
`huber(e)=0.5*e²` for `|e|<=delta`, else `delta*(|e|-0.5*delta)`.
Each task divides by its own counted valid coordinates, including x and y.
Auxiliary target construction/loss is chunked over input time, default four
slots. No extra auxiliary label tensor or preprocessing statistics are needed.

`extra_loss` uses only existing physical positions, observed/player masks,
normalized future `target[B,P,H,2]`, `target_mask[B,P,H]` and target statistics.
It reconstructs future absolute coordinates as
`target*target_std + target_mean + last_observed_position`. The last observed
slot is selected from `history_mask`, not assumed to be slot 19. The endpoint
is the **last valid forecast slot for that player**, not the padded array end.
Chronological input pairs require both observations and `u>t`. They supervise
all observed players, including players without requested future outputs.
Endpoint/correspondences require future supervision and a real observed player.
Interior forecast gaps are excluded rather than filled. Nonfinite valid targets
or predictions raise; masked NaNs cannot contaminate loss or gradients. An
empty individual task returns differentiable zero; no valid future frames
rejects the batch.

The parent main adapted TemporalHuber must apply `exp(-0.03*h)` once in its
numerator with zero-based forecast h, and divide by the unweighted valid
coordinate count. This is a deliberately biased time weighting, not a weighted
mean or the defective double-weighted public baseline. Auxiliary task means
are uniform here; the main temporal weighting is outside `extra_loss`. Changing
delta, time weighting or auxiliary weights is a separately recorded recipe
choice, not an architecture comparison.

## Fidelity limits and validation

The team's described historical **2018 tracking from the 2021 competition**
pretraining and subsequent fine-tuning are absent. Current competition data,
common archived feature/target scales, 20/48 capacities and parallel player
outputs are local adaptations. The fitting provenance of archived statistics
is unknown; no hidden source-derived label statistics are added. Original
ensemble, feature preprocessing, exact head implementation and training data
schedule are unavailable. No winner-score claim follows from this module.

EMA and optimization remain parent-owned. The original-described EMA decay
**0.999** and common **0.9995** are selectable runner settings, not model
parameters. Parent optional AdamW, attention-specific learning rates, cosine
schedule and clip 1 should be recorded in run conditions when used. No source
optimizer or EMA behavior is silently implemented in this module.

The parent's authorized first third-place comparison fixes **width 384,
AdamW, cosine scheduling, EMA 0.999 and gradient clipping at 1** in both runs:
main-only physical TemporalHuber versus the same architecture plus
`extra_loss`. The main-only control still computes the dense auxiliary heads
but does not supervise them. This isolates auxiliary supervision under matched
architecture/computation, not a head-removal efficiency comparison. Both runs
use the zero Gaussian compatibility fields; neither is a GNLL-trained baseline.

Synthetic CPU tests cover diagram counts/widths, shape/output conventions,
non-target and missing players, short/gapped histories, poisoned padding,
player permutation, future-label exclusion, nonzero-mean physical normalization,
analytic task weights/counts, last-valid endpoint selection, delta override,
chunk equivalence, finite float32/bfloat16 backward, and rejection of
hidden-width pair intermediates. They establish implementation contracts,
not generalization or CUDA behavior; parent owns the real-data smoke and runs.
All **26 focused tests passed** with PyTorch 2.6.0+cu124 on CPU, one CPU thread;
mixed-precision checks use CPU bfloat16 autocast. Model source was frozen for
the parent's subsequent CUDA smoke and full runs.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -B -m pytest -q \
  -o addopts= -p no:cacheprovider tests/test_dual_auxiliary.py
```
