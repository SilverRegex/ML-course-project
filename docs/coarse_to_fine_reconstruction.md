# Coarse-to-fine GRU reconstruction

This model reconstructs architectural ideas from [WOOSUNG YOON's final-23rd GRU writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/gru-solution), including its supplied diagrams. Complete original author code is absent from the local archive; see [public solution findings](public_solution_findings.md). This implementation makes explicit choices where the writeup lacks executable details. It carries no claim to reproduce the author's score.

`src/nfl_coarse_to_fine.py` defines `CoarseToFineModel(hidden_dim=128, layers=2, heads=4, horizon=48, dropout=0.05, neighbor_gate=True, hierarchical=True)`. It uses a projected temporal GRU, target-specific neighbor attention, sigmoid-gated fusion, learned temporal pooling, and four trajectory resolutions. No player positional embeddings are used. Relative neighbor positions, velocities and orientations condition keys and values, so each target can assign different importance to the same neighbor. Self edges and invalid players/frames are excluded. A singleton receives zero neighbor context.

The input mapping requires the following tensors on the model device with a common floating dtype:

| Field | Shape | Meaning |
|---|---|---|
| `dynamic` | `[B,P,20,10]` | Already normalized champion dynamic features; do not standardize again |
| `static` | `[B,P,12]` | Already normalized champion static features |
| `player_mask` | `[B,P]`, bool | Real player slots |
| `history_mask` | `[B,20]`, bool | Observed frames, shared across players of each play |
| `positions` | `[B,P,20,2]` | Canonical physical coordinates in yards, x then y |
| `velocities` | `[B,P,20,2]` | Canonical x/y velocity in yards per second |
| `orientation` | `[B,P,20,2]` | Canonical x/y unit body-orientation vectors |
| `ball` | `[B,2]` | Canonical landing location in yards |
| `target_mean`, `target_std` | `[2]` each | Archived displacement mean and positive standard deviation in yards; original estimation provenance unknown |

These statistics are supplied by the parent pipeline from the archived source. They have not been established as fitted only on the training partition; do not describe them as training-only or infer absence of validation exposure. The model checks shape, finiteness and positive standard deviation, without estimating statistics itself.

Boolean `True` means valid. Invalid player/frame data are masked before arithmetic, including NaN/Inf padding. Observed nonfinite values fail immediately. Observed frames are compacted in chronological order before recurrent packing and then restored to their original slots; leading/trailing padding and interior masked frames do not create fictitious GRU steps. Every nonempty play must contain an observation. Completely empty plays return zero outputs. The physical side path divides relative distances by 20 yards and velocities by 10 yards/second; this does not rescale the provided dynamic/static features. Directions must already have been converted to canonical x/y vectors by preprocessing.

The decoder predicts an anchored physical displacement path at resolutions `ceil(H/8)`, `ceil(H/4)`, `ceil(H/2)`, and `H`. With the default horizon these are 6, 12, 24, and 48 future control points. Each level includes an additional **fixed zero displacement at time 0**, the final observation. Linear interpolation includes both endpoints; finer learned residuals have the same zero anchor. `decode_displacement(context)` exposes the internal `[N,H+1,2]` path in yards. It supports short and non-divisible horizons as well.

Interpolation uses small fixed weight matrices computed once on CPU, with the same source-knot coordinates as `align_corners=True`. Matrix multiplication replaces `F.interpolate` in the decoder, avoiding CUDA's nondeterministic `upsample_linear1d_backward` kernel without disabling strict deterministic algorithms. Endpoint rows are exact selectors, including the two anchored knots when `H=1`. Matrices are non-trainable, nonpersistent buffers that follow the model device/dtype and introduce no checkpoint keys. CPU output/gradient equivalence and repeatable strict-determinism checks are appended to `logs/reproduction/leading_smoke_coarse_to_fine_verified.log`; the parent's failed CUDA smoke remains preserved in that log. Actual-data CUDA reruns belong to the parent.

Returned `mean` contains only future frames `1..H`, normalized **once** as `(displacement_yards - target_mean) / target_std`. No cumulative sum, absolute-position addition, second normalization, constant-velocity baseline or random sampling follows. To restore a trajectory, multiply by `target_std`, add `target_mean`, then add the target player's last observed canonical position. A nonzero target mean means the standardized time-0 anchor would be `-target_mean/target_std`, even though its physical displacement is exactly zero. The first returned future frame is free to move.

Outputs `mean` and `raw_variance` have shape `[B,P,H,2]`; `auxiliary_mean` and `auxiliary_raw_variance` have shape `[B,P,H,4]`. The auxiliary heads directly predict the external runner's standardized first/second frame differences; they are separate predictions, not derivatives of the hierarchical path. Both variance heads are unconstrained values in their corresponding standardized target coordinates. Apply `softplus(raw_variance)+variance_floor` in the external Gaussian negative log likelihood. Do not interpret these values as log variance or variance in physical yards. The model never reads target labels or masks from the prediction horizon; additional label fields are ignored.

`neighbor_gate=False` removes the learned sigmoid gate and uses unit-weight neighbor context; attention remains active. `hierarchical=False` replaces the hierarchy with one full-resolution anchored decoder. Both controls preserve the output contract. They do not change feature availability or the external loss.

Neighbor projection uses the exact linear decomposition `k_ij = A_k*z_j + G_k*r_ij + b_k` and the corresponding value equation, where `z_j` is the neighbor's temporal representation and `r_ij` has six geometry channels. Keys are contracted as `q_i dot (A_k*z_j+b_k) + (G_k^T*q_i) dot r_ij`. Values aggregate as `sum_j a_ij*(A_v*z_j+b_v) + G_v*sum_j a_ij*r_ij`, separately per attention head. Both terms use the same dropout-modified attention weights; the value bias remains inside the weighted sum because dropout weights need not sum to one. Original `key`/`value` parameter names and shapes are retained, preserving checkpoint compatibility. Floating-point summation order changes, but the equations, masks and gradients are equivalent.

There is no `[B,T,P,P,C]` concatenation or key/value intermediate. For batch 64, 20 frames, 22 players, hidden width 128, four heads and float32, one such original tensor holds 79,298,560 elements (302.5 MiB); concatenated 134-channel features hold about 316.7 MiB. The factorization keeps six-channel pair geometry (about 14.2 MiB), per-head pair scores (about 9.5 MiB each), and per-player projections (13.75 MiB each). These are individual tensor sizes, not total peak memory or measured GPU performance; autograd and the remaining model still consume memory.

Under autocast, packed GRU outputs may have lower precision than the input-allocated history buffer. Aligned states are explicitly cast to that buffer's dtype before `index_copy`, preserving gradients and satisfying CUDA's dtype requirement. CPU bfloat16 tests exercise the packed GRU, masked full forward and external Gaussian-loss backward; an explicit dtype-contract check covers CUDA's stricter copy behavior. This validates the regression without launching another actual-data training run. The parent's CUDA smoke failure and appended local verification output are retained in `logs/reproduction/leading_smoke_coarse_to_fine.log`.

The writeup prose describes GRU encoding, gated neighbor cross-attention, coarse-to-fine residual refinements, Cauchy position loss and random-kernel velocity regularization. It does not establish Gaussian decoding or training-time stochastic sampling. The common comparison uses the runner's Gaussian loss; this module embeds **no loss and no sampling**. Attention projections, pooling, control-point interpolation, auxiliary heads, and physical-unit decoder are reconstruction choices rather than recovered original weights or an exact numerical pipeline. Keep the feature/scaling protocol, training budget and evaluation split fixed when comparing these architectures; source-faithful numerical reproduction remains a separate study.

`tests/test_coarse_to_fine.py` checks interpolation against physical trajectories, zero anchors and one-time normalization, closed/open gate intervention, neighbor influence, short-history compaction, poisoned padding, finite Gaussian-loss backward, player permutations, singleton/empty plays and independence from future labels. The factorization is compared with the original explicit pair equations for outputs and temporal/geometry/parameter gradients in float32 and float64, with gate enabled/disabled and attention dropout 0 or 0.25 (matched random seeds). A CPU dispatch check at batch 2, 20 frames, 22 players and width 128 rejects hidden-width pair intermediates through forward/backward. Run without changing shared test temporary directories:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python -B -m pytest -q \
  -o addopts= -p no:cacheprovider tests/test_coarse_to_fine.py
```

These are synthetic CPU implementation checks, not training or generalization measurements. No runner, shared model, data pipeline or environment is modified by this bounded implementation.
