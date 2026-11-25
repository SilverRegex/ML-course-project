# Epsilon-inspired spatiotemporal reconstruction

`src/nfl_spatiotemporal.py` implements `SpatioTemporalModel` as an independent
reconstruction of selected mechanisms in the final-19th epsilon solution. It
is not the original training pipeline or a reproduction of its leaderboard
score. The evidence distinction in [public_solution_findings.md](public_solution_findings.md)
applies: the archive contains substantial inference source, but its original
checkpoints, fitted scalers, training data provenance, and full training recipe
are unavailable locally.

## Inspected source correspondence

The reference is [epsilonnnnnnn/nfl-final](https://www.kaggle.com/code/epsilonnnnnnn/nfl-final),
archived version 5 at
`research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py`.

| Archived source | Correspondence and explicit local change |
|---|---|
| `LearnableDistanceBias`, line 2235 | A learned distance-dependent additive score per attention head. Local proximity is bounded `1/(1+distance/scale)` rather than an inverse-distance power with a near-zero singularity. |
| `LearnableVisionBias`, line 2269 | Visibility combines distance and relative facing direction. Local code uses x/y unit-vector dot products and a sigmoid cone with learned sharpness, avoiding heading-angle conversion and `atan2` derivatives at coincident positions. |
| `OffenseBias`, `DefenseBias`, `OpponentBias`, lines 2336, 2395, 2454 | Separate learned offense-teammate, defense-teammate, and opponent scores. Local teams are inferred from the shared role one-hot channels: Defensive Coverage is defense; Targeted Receiver, Passer, and Other Route Runner are offense. |
| `CollisionRiskBias`, line 2489 | Closest-approach time, closest-approach distance, and bearing-rate kernels. Local code adds a signed closing-speed term, bounds closest time to ten seconds, and uses positive learned time/distance scales and finite denominators. This uses current observed motion, not future labels. |
| `ST2`, line 2984; forward around 3430–3470 | Temporal attention on `[B*P,T,D]`, followed by player attention on `[B*T,P,D]`, repeated. The local `layers` argument counts these temporal/player pairs; default is two. It uses pre-norm attention, a GELU feedforward, and sinusoidal time encoding instead of the source's temporal convolution feedforward, SwiGLU, and optional rotary encoding. |
| `ST2.tpcnns` and `tpcnns_conf`, around 3182–3250 | The source passes `[B,T,P,D]` to **Conv2d with time as channels**. First layer maps `T` channels to `H`; later layers retain `H` and use residual connections. Kernel axes are player slots and latent features, not forecast time. The local two-layer Conv1d branches take `[B*P,T,D]`, map `T=20` channels to `H`, and convolve over `D`. This corresponds to a player-axis kernel of one, preserving player permutation equivariance. |
| `ST2` output, around 3480–3504 | Original trajectory and confidence branches select player slot zero; trajectory increments are cumulatively summed. Local code applies the same shared decoder to **every player's contextual temporal tensor** and cumulatively sums each player's increments. There is no global pooling, fixed player-slot embedding, or ordering-dependent player convolution. |
| `TemporalChannelConv1d`, line 6269; `ResidualTXPCNN`, line 6495 | These later source variants explicitly corroborate time-as-channel convolution over the feature axis and a first channel-changing convolution followed by residual convolutions. The local decoder is a compact version, not the full source U-Net. |
| `GaussianNLL`, line 7452 | Source confidence is log variance: `error²*exp(-confidence)+confidence`, without a factor of one half. Local variance heads instead return raw logits for the existing `trajectory_loss`: `softplus(raw.float())+floor`, with the shared Gaussian-NLL factor and coordinate normalization. No source confidence values are passed to the shared loss. |

## Batch and units

Constructor defaults are `hidden_dim=128, layers=2, heads=4, horizon=48,
dropout=0.05, interaction_bias=True`. The feature width must divide by the
number of heads. Boolean masks use **True for valid**, including history masks;
this differs from source padding masks that use True for padding.

| Batch field | Shape | Meaning |
|---|---|---|
| `dynamic` | `[B,P,20,10]` | Already normalized shared ten-channel historical inputs, in archived champion scales supplied by the caller. No second feature normalization is fitted. |
| `static` | `[B,P,12]` | Already normalized shared static inputs. First four channels retain the shared role one-hot order. |
| `player_mask` | `[B,P]`, bool | Real player slots. Targets need not occupy a prefix. |
| `history_mask` | `[B,20]`, bool | Observed historical slots, shared within each play. One observed frame suffices; internal gaps and empty histories are supported. Slots must stay chronologically ordered. |
| `positions` | `[B,P,20,2]` | Observed canonical x/y in yards. |
| `velocities` | `[B,P,20,2]` | Observed canonical x/y velocity in yards per second. |
| `orientation` | `[B,P,20,2]` | Canonical unit vector in x/y order, not raw NFL heading degrees. |
| `ball` | `[B,2]` | Canonical landing coordinates in yards, embedded with fixed field-center and 25-yard scales. |
| `target_mean`, `target_std` | `[2]` each | Fixed shared displacement normalization metadata; standard deviations must be finite and positive. These are not batch-fitted target statistics. CPU metadata is accepted with GPU inputs. |

Canonical physical geometry must receive the same transformations as features
under left-play canonicalization, rotation, reflection, and frame shifting.
Biases never reconstruct yards from normalized feature channels. Inputs other
than target normalization metadata must share the model's device.

## Targets, masks, and decoder semantics

The trajectory head emits increments in units of `target_std` yards. Summing
them produces displacement from the last observed position. Only then is the
shared affine normalization `(displacement-target_mean)/target_std` applied.
The target offset therefore appears once per forecast displacement, not once
per increment. To reconstruct canonical coordinates, multiply `mean` by
`target_std`, add `target_mean`, and add the player's last observed position.
Undo canonicalization outside this model for the official metric.

`mean` and `raw_variance` have shape `[B,P,H,2]`; `auxiliary_mean` and
`auxiliary_raw_variance` have shape `[B,P,H,4]`. Variance logits parameterize
each complete forecast displacement, not accumulated increment uncertainty.
Auxiliary quantities are separate heads in the shared normalized framewise
first/second-difference units, not derivatives of the trajectory head. This
replaces the source's ball-distance and coverage auxiliary objectives.

All padded player/frame inputs are erased **before** projection or geometry
arithmetic. Invalid keys cannot enter either attention pass, and invalid
queries are erased after each residual block. Entirely empty sequences expose
one safe dummy key and then erase every output; no NaN-repair fallback hides
invalid real inputs. Players with no observed history return zero in all heads.
Nonfinite valid inputs and malformed shapes/statistics raise `ValueError`.
Time encoding is relative to the latest valid slot; its values are masked too.

`interaction_bias=False` disables only physical/team additive attention biases.
Learned player attention remains active. Bias modules stay in the state
dictionary so enabled/disabled models can load exactly the same weights for
interventions. Geometry-only tensors no longer affect forward predictions in
that mode; the already normalized dynamic/static features and ball still do.
Neither mode reads future labels, `target_mask`, or `auxiliary_mask` in forward.
The caller applies the existing masked shared loss to requested forecast rows.

## Scope and validation

The reconstruction retains shared features, scaling metadata, losses, and data
controls rather than original feature/rank embeddings or confidence semantics.
It performs parallel player decoding rather than the source's slot-zero target
selection. It adds no external data, pretrained weights, test-time training,
fine-tuning, smoothing/clipping of predictions, ensemble, or source U-Net.
No training or serving changes accompany this module.

`tests/test_spatiotemporal.py` checks CPU output shapes, shared GNLL backward,
poisoned player/frame padding, empty histories/plays, extra padded players,
player permutation equivariance, isolated geometry interventions with paired
bias toggles, closing/collision/visibility/team meanings, coincident-position
gradients, absence of future-label dependence, and affine target reconstruction.
Validation: all 32 tests passed on CPU with PyTorch 2.6.0+cu124 and one CPU
thread. This verifies implementation contracts, not accuracy or CUDA execution.
Run using `.venv-neural/bin/python -m pytest tests/test_spatiotemporal.py -q`.
When other agents are testing concurrently, isolate pytest's temporary directory
with `-o addopts=--basetemp=tests/.tmp-spatiotemporal -p no:cacheprovider`.
