# Parallel future correspondence on Champion proposals

`src/nfl_parallel_relations.py` implements a new local hypothesis: future player
correspondence may help a Champion trajectory proposal when updated from a full
predicted scene, without an autoregressive horizon rollout. CPU tests establish
implementation contracts only. There is no trained accuracy, improvement,
defensive-assignment recovery, geometric-equivariance or runtime-speed claim.
The existing first-round implementations and remote jobs are untouched.

## Integration API

Exports are `ParallelRelationsModel` and `build_parallel_relations_model`.

```python
model = ParallelRelationsModel(
    hidden_dim=256, horizon=48, feature_multiplier=64, decoder_dim=32,
    layers=3, heads=8, dropout=0.05, relation_dim=32, score_dim=16,
    refinements=1, relation_mode='dynamic', gate=True, frame_seconds=0.1,
)
output = model(observation_batch)
```

The model uses shared `observation_inputs`, `validate_observations`,
`latest_geometry` and `request_mask`. Required observations are normalized
`dynamic[B,P,20,10]`, `static[B,P,12]`, boolean player/history masks, physical
position/velocity/facing histories, ball landing point and fixed unbatched
`target_mean/std[2]`. Explicit integer `forecast_horizon[B]` and boolean
`requested_player_mask[B,P]` are required. Optional nonnegative integer
`forecast_shift[B]` defaults to zero. Raw motion is allowed but unused.
Each play must have a requested observed player; empty histories/requests fail
before the Champion encoder. No target or target mask is read by forward.

Four outputs are `mean`, `raw_variance[B,P,H,2]`, `auxiliary_mean` and
`auxiliary_raw_variance[B,P,H,4]`. All four Champion heads are preserved.
Only primary mean receives a correction. Raw variance and both auxiliary heads
are exactly the proposal heads, even with a nonzero correction. A Gaussian
objective therefore learns variance for the corrected mean through its loss,
without a separately modified variance head. Physical MSE/Huber leave variance
and auxiliary heads unused; do not describe them as trained under those losses.

The coordinator owns model factory/trainer registration, exact loss/request
mask checks, Git and any later CUDA preflight. This module adds no trainer,
dataset, optimizer or implicit extra loss. Existing `leading_objective` can
consume its standard fields. A strict copy into `model.backbone` supports a
Champion initialization; full parallel states load strictly across controls.

## Mechanism and controls

The complete unchanged Champion CNN/player Transformer and its decoder run
once. The implementation exposes its final player contexts alongside the
ordinary full-trajectory proposal. Every observed player produces a proposal,
including unrequested players. Source-normalized primary proposals are restored
to physical displacement as `d = mean * target_std + target_mean`.

Each refinement reads the complete previous displacement tensor. Absolute
positions are final observed positions plus predicted displacement. Future
velocity is the parallel difference between adjacent proposed displacements,
with exact physical zero prepended, divided by frame duration. There is no
velocity-driven forecast rollout and no time-loop recurrence. Facing remains
the observed final facing. The ball is a stationary supplied landing anchor
with zero velocity/facing, not an observed football trajectory.

Scores combine fixed Champion query/key content with 23 compact relative
geometry/role/clock channels. Player keys exclude self; a learned ball value
and learned null score remain available. Null has exactly zero value.
Pair scores pool shared node values made from player context and predicted
position/velocity. A bias-free residual projection predicts a correction in
yards, modulated by a target/time/context sigmoid gate. Its final projection
starts at zero. All players are updated simultaneously only after one whole
scene has been processed, then optionally refined once more with the same
weights. The code loops over **one or two refinements**, never forecast time.

For a current corrected displacement `d` and correction `c`, the next scene
is `d+c`. Output uses `base_mean + total_correction / target_std`; it does not
center the output a second time. This additive formulation preserves exact
initial Champion output, avoiding round-trip normalization error. Known pass
shift affects relation/gate clocks, never displacement elapsed time.

Clock channels, all divided by five seconds, are:

1. elapsed time since forecast origin, with future frame 1 at 0.1 seconds;
2. elapsed time minus `forecast_shift * frame_seconds`, relative to the pass;
3. requested duration minus elapsed time;
4. requested duration since forecast origin;
5. requested duration minus pass offset.

Signed pass time permits pre-pass predicted frames after source boundary
augmentation. Signed remaining time is retained beyond a requested suffix;
all players and the full model capacity are proposed/corrected, while losses
select the actual request. Shortening a request can change correction clocks;
the unmodified Champion proposal does not use those clocks.

| Control | Weights and retained information |
|---|---|
| `dynamic` | Predicted positions/velocities and event clock rescore each time/refinement; all observed players, ball and null |
| `frozen` | Complete origin weights from final observed geometry/time are reused at every future frame and both refinements; shared predicted values still change |
| `no_player` | All player edges masked; dynamic target-to-ball and null remain; Champion itself still contains player attention and source receiver features |
| `no_correction` | Return all four proposal heads directly; correction modules/parameters retained but unused |
| `gate=False` | Same correction, bypassing only sigmoid; gate parameters retained |

All modes/refinement counts share exactly the same parameter/buffer schema.
Defaults contain **5,026,522 parameters**, of which **21,070** are added to the
5,005,452-parameter Champion. Equal schemas do not match active computation or
active capacity. The zero final correction projection gives zero relation/value/
gate gradient on the first backward; that projection has a nonzero gradient,
and its first optimizer update opens the rest of the pathway. This intentional
initial identity should accompany schedule/capacity controls in comparisons.

## Padding and physical precision

Finite masked dynamic/static input values are retained detached for exact
Champion BatchNorm numerics. Nonfinite masked values are replaced by zero;
nonfinite observed values fail. Missing-history geometry is cleared by the
shared contract. This gives finite zero gradients on invalid observations,
but does not make training independent of finite CNN padding or slot count.
Replacing arbitrary finite source padding with NaN changes its replacement
value; tests compare zero padding with poisoned zero-equivalent padding.

All four outputs retain Champion padded-player predictions for full-tensor
initial parity. Padded nodes/queries have zero relation contribution and zero
correction; the objective must mask their base outputs. Request masks do not
select context nodes. Permutation is an evaluation property; source BatchNorm
training and stochastic dropout have their ordinary caveats.

Physical proposals, clocks, differences and correction accumulation use FP32.
The model is tested with the default FP32 CPU parameters/observations. CUDA,
float16/bfloat16 autocast and whole-model double conversion are unverified.
Loss promotion cannot repair overflow in a future lower-precision forward.

Pair features are `[B,H,P,P+1,23]`, scalar weights are `[B,H,P,P+2]`, and
node values are shared `[B,H,P+1,relation_dim]`; there is no pair copy of the
Champion hidden dimension. Pair work is quadratic in player count and linear
in horizon. The default batch64/P22/H48 pair feature tensor alone is about
136 MiB in FP32, before relation activations/autograd; peak memory needs a
fresh bounded CUDA measurement. Parallelism avoids a horizon rollout dependency,
but no speed advantage has been measured.

## CPU acceptance and reproduction

Final suite: **41 passed, zero failures, 3.12 seconds** with Python3.13,
PyTorch2.6.0+cu124, CPU tensors, one PyTorch/OMP/OpenBLAS thread, empty
`CUDA_VISIBLE_DEVICES`, disabled bytecode and `PYTHONPATH=src`.
Most counterexamples use two plays, four slots, horizon5, hidden16, relation8,
score4 and CPU seed251126. One test uses default Champion width/horizon/stems.

The suite checks exact zero-correction/base-head parity, initialization order,
strict control schemas, nonzero synchronous refinement, isolated perturbation
of an unrequested player's proposal, frozen weights, ball/null/singletons,
permutations, poisoned masks and gradients, no label access, deterministic RNG,
known pass timing, analytic pair channels and anisotropic physical correction.

One synthetic SGD update per suite run uses learning rate0.001 and the existing
0.2 primary/0.8 auxiliary Gaussian objective. It checks finite gradients,
nonzero correction-head gradient, zero unsupervised output gradients and an
actual parameter update; it is not model training or a score measurement.
Four complete suite invocations were made, each on fresh synthetic parameters:
28/33 and31/33 initially passed, followed by38/38 and41/41 passes. Initial
failures were fixture issues: comparing grad-enabled attention against its
no-grad numerical path with exact tolerance, duplicate config overrides, and
requiring an observed-velocity gradient in controls using predicted differences.
No failure was hidden by fallback execution. This document and test source
preserve the concrete reproduction; no extra log artifact is added outside
the three-file ownership scope.

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -m pytest tests/test_parallel_relations.py -q -p no:cacheprovider --basetemp=tests/.tmp/parallel_relations/pytest
```

Source/dependency SHA256 at final acceptance:

| File | SHA256 |
|---|---|
| `src/nfl_parallel_relations.py` | `200cbb62d8b241736687d08752cdaafc93c7ac289f6dd940c6e4964d85cbcd4a` |
| `tests/test_parallel_relations.py` | `9a3edcc31f15825521851edc97186095ec0d3b867a1e85875cc2b3704943b67f` |
| `src/nfl_champion.py` | `62c5fee68b6abd4b61edf9d11a232b988e3d05f70508707998fa1ad02104aab7` |
| `src/nfl_exploration_common.py` | `a266a6eb1993171a5b6903952797050abab1159374ec01bc99a09f648a72a2ef` |
| `src/nfl_leading_objectives.py` | `df1e466bfb14226e4835f084e14d0abadf8bdf451e9860fab8c83f72ae167b7a` |

Remaining risks are incorrect proposal geometry, feedback from unsupervised
context players, unconstrained correction magnitude, stationary ball/fixed
facing assumptions, source padding dependence and extra memory/capacity.
One or two refinements do not establish convergence or semantic assignments.
Accuracy evaluation needs matched Champion/control initialization, objective,
augmentation, precision, optimizer and schedule, plus the protocol's paired
seeds/game confirmation. A new immutable deployment and CUDA preflight are
required; the current remote first round is unchanged.
