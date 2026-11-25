# Compact dynamic relations

The hypothesis is that a small chronological target-to-player relation state
can capture interaction changes that a final context pool misses. The new
`src/nfl_dynamic_relations.py` implements that hypothesis using the shared
observational GRU scaffold. There is no trained validation result, evidence of
an improvement, novelty claim, or claim that relation states identify actual
defensive assignments. Acceptance below concerns implementation behavior only.

## Parent integration API

The module exports exactly:

- `DynamicRelationsModel(hidden_dim=128, horizon=48, relation_dim=16,
  score_dim=16, relation_mode='dynamic', decoder='increments', gate=True,
  pool='softmax', frame_seconds=0.1, return_relations=False)`.
- `build_dynamic_relations_model(**kwargs)`, returning that class.
- `dynamic_relations_objective(output, batch, kind='gaussian',
  delta_yards=0.5, time_decay=0.03)`, returning named scalar losses through the
  existing main objective. The keyword arguments are keyword-only.

```python
from nfl_dynamic_relations import (
    build_dynamic_relations_model,
    dynamic_relations_objective,
)

model = build_dynamic_relations_model()
output = model(observation_batch)
loss = dynamic_relations_objective(output, labeled_batch)['loss']
```

Required observations follow `nfl_exploration_common`: source-normalized
`dynamic[B,P,20,10]`, `static[B,P,12]`; boolean `player_mask[B,P]` and
`history_mask[B,20]`; canonical physical `positions`, `velocities`,
`orientation[B,P,20,2]`; landing-point `ball[B,2]`; fixed finite unbatched
`target_mean[2]`, positive `target_std[2]`. Units are yards, yards/second and unit
facing vectors. `raw_motion` is an allowed observation but unused here. Role
columns `static[..., :4]` follow the archived source ordering: Defensive
Coverage, Targeted Receiver, Passer, Other Route Runner. All ten dynamic and
twelve static columns enter the shared encoder in every control.

Optional `forecast_horizon[B]` is the supplied integer request duration in
frames, bounded by model capacity. Event duration is that number times
`frame_seconds`; omission uses capacity. Optional boolean
`requested_player_mask[B,P]` must select observed real players for nonempty
plays, but never changes the node set or decoded players. Empty plays may have
an empty request. Forward reads only the shared observation allowlist, ignoring
additional labels even if accessing them would raise an exception. Requests
must be supplied independently of future coordinates. The parent owns their
adapter, augmentation, factory registration and runner integration; those files
are not modified by this implementation.

Four common output fields are `mean`, `raw_variance[B,P,H,2]` and
`auxiliary_mean`, `auxiliary_raw_variance[B,P,H,4]`. All observed real context
players are forecast jointly over capacity, including unrequested players;
inactive players have exactly zero output. An empty history deactivates that
play's players. The primary mean is total physical displacement normalized once
as `(displacement - target_mean) / target_std`. Raw variances are logits, not
physical variances. Auxiliary means use the existing source-scaled first/second
frame-difference targets; they are independent learned heads, not exact
derivatives of the primary mean.

With `return_relations=True`, diagnostics additionally return:

- `relation_weights[B,P,P+2,H]`: keys are the input player order, ball, then
  zero-value null. Invalid players/self keys have exactly zero weight.
- `observed_relation_state[B,P,P+1,relation_dim]` and
  `final_relation_state[B,P,P+1,relation_dim]`: player keys then ball; no null
  hidden state. These are diagnostic model states, not assignment labels.

The objective requires both request fields and checks `target_mask` exactly
matches their implied player/frame layout. An auxiliary mask, if supplied, may
be a subset of that layout. Existing masked losses select valid frames before
arithmetic, allowing poisoned unsupervised targets. The Gaussian objective is
the existing `0.2 * primary + 0.8 * auxiliary` Gaussian negative log likelihood;
all four heads have demonstrated nonzero gradients in the tiny CPU fixture.
`kind='temporal_huber'` uses physical position only; variance and auxiliary heads
are untrained under that objective and must not be presented as learned
uncertainty. No relation-specific loss or future assignment supervision exists.

## Mechanism and controls

`ObservedPlayEncoder(hidden_dim, spatial=False, heads=1)` projects the full
22-column source features and encodes each player's history once. Its compacted
history GRU skips missing frames. Relations are separate small GRUCell states
with sixteen channels by default, updated in chronological valid frames. For a
missing frame in a particular play, the previous relation state is kept exactly;
a globally missing frame is skipped entirely.

Each pair receives 22 compact channels: relative x/y position and velocity,
distance, closing speed, position along/across the target facing direction,
facing alignment, each node's four source roles, role agreement, ball flag and
three event-clock channels. Position and velocity scales are fixed 25 yards and
10 yards/second; clocks use a fixed five-second scale. Closing is positive for
approaching nodes. Historical clocks are zero, so a missing slot does not
fabricate a time evolution. The source has no per-player history availability
mask beyond its play-level history mask; this implementation makes no extra
per-player observation assumption.

Queries and keys computed from final observed shared states supply compact
content scores. Those content scores remain fixed during all forecasts;
dynamic changes come from relation-state scores. Weighted values are shared
`[B,P+1,hidden_dim]` player/ball values computed from evolving motion states.
Null has a learned target-dependent score and an exactly zero value, including
when the value projection is trained. Self is excluded because own motion
already has a separate path. Softmax is the default. Optional `pool='entmax'`
reuses the existing local `entmax15` primitive, with no added package; it can
choose null with exactly unit probability.

The first forecast uses final observed relations and weights. Subsequent
dynamic relation updates use only the previous jointly predicted positions and
displacement-derived velocities, original observed facing, and elapsed,
remaining and total event seconds derived from the request. Remaining seconds
are signed beyond the requested suffix: the model still decodes full capacity,
while the objective supervises only the requested prefix. The ball represents
the supplied landing location with zero velocity/facing throughout; no moving
football trajectory is inferred from labels. Values and own motion evolve in
all modes, and a bias-free context residual is gated with sigmoid bias initially
`-2`. Exact zero pooled value gives exact identity. No dropout or sampling is
used by forward.

| Control | Relations and weights | Motion and retained information |
|---|---|---|
| `dynamic` | Observed pair recurrence, then predicted-geometry/time updates; relation scores change weights | All source features, explicit ball, evolving shared player values and own motion |
| `frozen` | Same observed recurrence; final observed relation hidden states **and complete weights** fixed for every forecast step | Same evolving node values and own-motion decoder; no future geometry can change weights |
| `none` | Pair recurrence bypassed; only ball/null content pooling, with fixed observed weights; relation parameters retained but unused | All source features, explicit ball value and own motion; no learned player-to-player pool |
| `gate=False` | Same chosen relation mode and weights | Bypasses sigmoid only, retaining its parameters; same bias-free residual and decoder |
| `decoder='direct'` | Same relation machinery and feedback schedule | Same recurrent decoder and heads, interpreting its two mean channels as total physical residual displacement rather than per-step residual |

`none` preserves observed receiver/ball offsets already present in the ten
source dynamic features. It tests removal of the learned player relation path;
it is not an experiment eliminating all neighbor information. `frozen` freezes
future correspondence, not model parameters or gradients: observation-side
relation parameters still train through their reused weights. Strict
`state_dict` loading succeeds across relation, gate and decoder controls.
Parameter retention matches nominal capacity, but inactive relation parameters
in `none` and inactive gate parameters with `gate=False` reduce effective
capacity and computation. These differences must accompany any later score.

With final observed velocity `v`, frame duration `dt` and learned physical
two-channel residual `r[k]`, increment decoding uses
`step[k] = v * dt + r[k]`. Joint feedback accumulates those physical steps;
output explicitly computes FP32 `cumsum` before a single source normalization.
Direct decoding instead uses `displacement[k] = v * (k+1) * dt + r[k]` and
differences consecutive displacements for the same velocity feedback path.
Changing normalization metadata leaves predicted physical dynamics unchanged.
Both controls have exactly the same decoder weights and parameter count.

Defaults have **295,918 parameters** for width 128, relation width 16, score
width 16 and capacity 48. There is no explicit tensor of shape
`[B,P,P,T,hidden_dim]`: per-step pair features/state are
`[B,P,P+1,22]` / `[B,P,P+1,16]`, scores are scalar per pair, and values are
shared across queries. Historical per-player GRU states retain their ordinary
`[B,P,20,hidden_dim]` storage. Pair work remains quadratic in player count and
autograd retains compact recurrent activations across steps. No runtime speed
advantage over existing models has been measured.

## Acceptance evidence and remaining risks

Final acceptance: **55 passed, zero failures**, 3.45 seconds reported by pytest,
using Python 3.13.11 / PyTorch 2.6.0+cu124 installed in `.venv-neural`, CPU tensors
only, one PyTorch compute thread, `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, empty `CUDA_VISIBLE_DEVICES`, and disabled bytecode
writes. The CUDA-built package version does not indicate GPU execution. No
CUDA query/initialization or GPU task was performed. The suite tests the
default 128-width/48-frame capacity and a 22-player compact-shape fixture;
most counterexamples use width 16, relation/score width 4, two synthetic plays,
four slots and five-frame capacity.

The suite includes analytic relative geometry and its translation/rotation
laws, reordered history with identical mean and endpoint, fixed-centroid
neighbor rearrangements, missing-slot relocation, joint predicted geometry and
supplied event time, actual dynamic/frozen divergence, permutation equivalence,
poisoned padding, empty/singleton plays, exact null context, explicit ball in
controls, differentiable access to every retained source feature, physical
normalization with nonzero center and unequal scales, CPU bfloat16 autocast,
label-access rejection, analytic Gaussian/Huber losses and zero unsupervised
output gradients. Geometry-channel transformation checks do **not** establish
rotation/translation equivariance of the entire learned model: source-scaled
absolute inputs, coordinate heads and explicit field context remain.

One SGD update per complete suite run uses the synthetic two-play fixture,
learning rate 0.001 and the existing Gaussian objective. It checks repeatable
forward/backward without global CPU RNG consumption, finite nonzero relation
and output-head gradients, a changed parameter, and finite post-update loss.
There were two complete suite runs, so two separate fresh-fixture updates in
total, not a continuing training run. The first run had 54 passes and one
failure because the chronological fixture's cautiously gated random forecast
difference fell below tolerance despite distinct states/weights. The fixture
was changed to the ungated control to exercise context fully; the model was
unchanged. Both runs and source hashes are preserved in the acceptance record.

Reproduce from the repository root:

```bash
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD/tests/.tmp/implementation_dynamic_relations" .venv-neural/bin/python -m pytest tests/test_dynamic_relations.py -q -p no:cacheprovider --basetemp=tests/.tmp/implementation_dynamic_relations/pytest --junitxml=tests/.tmp/implementation_dynamic_relations/junit.xml
```

Exact executed logging commands, counts, failures, dependency/implementation
SHA256 hashes and CPU environment are in
`research/implementation_phase/dynamic_relations_acceptance.json`; ordinary
output is in `logs/reproduction/implementation_dynamic_relations_tests.log`.
All test temporary files are under
`tests/.tmp/implementation_dynamic_relations`. No data, reference source,
checkpoint, shared adapter/runner, global configuration or Git commit was
changed by this thread.

Remaining untested risks are autoregressive accumulation error, feedback from
unrequested and unsupervised context players, fixed future facing, stationary
landing-point approximation, limited sixteen-channel relation capacity, and
control differences in effective active parameters. Direct and increment
parameterizations impose different horizon behavior despite equal schemas.
Gaussian variance is diagonal and is not a decomposition of observation versus
behavior uncertainty. Compact interaction states have no semantic assignment
guarantee. Controlled real-data training, repeated seeds/game splits and
score/cost comparisons remain required, subject to explicit GPU authorization.
