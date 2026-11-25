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
  existing main objective. Supported kinds are `gaussian`, `temporal_huber`
  and `physical_mse`; the keyword arguments are keyword-only.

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
`kind='temporal_huber'` and `kind='physical_mse'` use physical position only;
variance and auxiliary heads
are untrained under that objective and must not be presented as learned
uncertainty. Physical MSE averages squared yard errors over all requested
coordinates without temporal weights, matching the pooled RMSE point target
before its square root. No relation-specific loss or future assignment
supervision exists.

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

Independent review continued from commit `1f9de80` on 2026-11-25. The saved
55-pass acceptance and its original failed chronological fixture remain in the
JSON record; they were produced by the earlier CLI thread. This continuation
first ran 54 checks, deselecting the old optimizer test, with zero failures in
2.72 seconds. The current complete acceptance passed **70 checks, zero failures,
one skipped optimizer check**, in 9.50 seconds. This includes 58 synthetic
checks and 12 bounded existing-cache cases. No parameter was updated in this
continuation. The legacy synthetic optimizer check remains available behind
`NFL_DYNAMIC_RELATIONS_OPTIMIZER_ACCEPTANCE=1`; do not enable it without separate
training authorization.

CPU conditions: Python 3.13.11, PyTorch 2.6.0+cu124 installed in `.venv-neural`,
CPU tensors only, one PyTorch compute thread, `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, `PYTHONPATH=src`, empty `CUDA_VISIBLE_DEVICES`, and
disabled bytecode writes. The CUDA-built package version does not indicate GPU
execution; there was no CUDA query or initialization. Default models have width
128, relation/score width 16, 22 slots and capacity 48. Most synthetic
counterexamples use width 16, relation/score width 4, two plays, four slots and
five-frame capacity. CPU bfloat16 autocast is checked separately.

The suite covers relative-geometry transformation laws, chronological changes
with the same mean/endpoint, fixed-centroid neighbor rearrangements, missing
slots, predicted joint geometry and supplied event time, dynamic/frozen
divergence, permutation equivalence, null identity, singleton/empty plays,
ball access in controls, all retained source features, nonzero anisotropic
normalization and poisoned-label access rejection. New backward counterexamples
verify finite zero gradients at poisoned missing observations for both softmax
and entmax. Analytic Gaussian, Huber and physical MSE checks establish units,
request-layout validation and zero unsupervised output gradients. Geometry
channel laws do **not** establish whole-model equivariance.

The existing-cache fixture verifies the local 199,476,094-byte `data.pkl` SHA256
against its manifest before unpickling, verifies source SHA256/configuration,
and uses the existing checksum-verifying AST loader. It never imports or runs
the archived notebook's training entry point. Only the first two plays of each
existing split are sampled, preserving source statistics whose original fitting
provenance is unknown. The training-split fixture applies the pinned source
augmentations at seed 3107 and pass index 1; validation is unaugmented. Repeated
sample reads are exactly equal. Models are initialized at CPU seed 3107.

| Fixture | Game/play IDs | Observed players | Requested players | Requested frames | Valid player/frame pairs |
|---|---|---|---|---|---|
| Validation | `2023122800_1094`, `2023122800_1141` | 13, 13 | 4, 1 | 7, 5 | 33 |
| Training with source augmentation | `2023090700_1001`, `2023090700_101` | 13, 9 | 5, 3 | 26, 21 | 193 |

For each fixture, all three relation modes and both decoders run one forward
and Gaussian backward at default capacity. Every common output/gradient is
finite, padded-player output is zero, and output gradients outside the exact
request mask are zero. Relation gradients are nonzero for dynamic/frozen and
absent for none. All model parameters and the CPU random-generator state remain
exactly unchanged. A corrupted supervision mask raises immediately. Loss values
are recorded solely to reproduce implementation behavior; they are neither
forecast scores nor grounds for ranking controls. There is no optimizer,
checkpoint creation, full training, new data acquisition or submission.

Reproduce the current complete acceptance from the repository root, using a
new timestamped directory so earlier output remains intact:

```bash
review_dir="$PWD/tests/.tmp/implementation_dynamic_relations/$(date -u +%Y%m%dT%H%M%S%N)"
mkdir -p "$review_dir"
set -o pipefail
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NFL_DYNAMIC_RELATIONS_CACHE_ACCEPTANCE=1 NFL_DYNAMIC_RELATIONS_OPTIMIZER_ACCEPTANCE=0 TMPDIR="$PWD/tests/.tmp/implementation_dynamic_relations" .venv-neural/bin/python -m pytest tests/test_dynamic_relations.py -q -p no:cacheprovider -o junit_family=xunit1 --basetemp="$review_dir/pytest" --junitxml="$review_dir/junit.xml" 2>&1 | tee "$review_dir/pytest.log"
```

The exact executed argument vector, environment, full stdout, counts, fixture
metadata, dependency SHA256 hashes and CPU conditions are durably embedded in
`research/implementation_phase/dynamic_relations_acceptance.json`, under
`independent_review`. The local log and JUnit file are
`tests/.tmp/implementation_dynamic_relations/20261125T112225247029Z/pytest.log`
and `junit.xml` in the same directory. The original
`logs/reproduction/implementation_dynamic_relations_tests.log` remains untouched.
No shared file, global configuration, data, reference source, checkpoint or Git
state was mutated by this continuation. Only the coordinator commits.

## Written coordinator handoff

Owned deliverables are `src/nfl_dynamic_relations.py`,
`tests/test_dynamic_relations.py`, `docs/dynamic_relations.md` and
`research/implementation_phase/dynamic_relations_acceptance.json`. Class/factory
exports, parameter schema and forward outputs remain compatible. The substantive
API correction is support for the shared `physical_mse` loss in the model's
request-validating objective wrapper. No dynamic recurrence defect was reproduced
in the inspected mask/history/feedback/units controls or the bounded cache cases.

The coordinator reports that the shared trainer now validates exact
request/supervision layout for all six exploration families and supports the
physical/distribution objectives. That resolves the earlier concern about
bypassing this wrapper's mask validation. No shared trainer edit was made here;
its final end-to-end CLI acceptance belongs to the coordinator after these files
stabilize. Nothing in this continuation authorizes training or GPU use.

One existing contract distinction remains: forward permits an empty play with
an empty request and returns exact zeros, whereas shared `request_mask` rejects
empty requests and both current losses require nonempty supervision. Thus the
objective rejects a mixed batch containing an empty play, even if another play
is supervised. Current cached samples are nonempty, so this is not a blocker.
If empty plays are later expected in training, the coordinator should define
that shared behavior explicitly; this thread does not change shared contracts.
Under physical MSE/Huber the variance/auxiliary heads are unused and must be
reported as untrained. Preserve the 295,918-parameter nominal schema while
labelling different active capacity in the none/gate-disabled controls.

Remaining untested risks are autoregressive accumulation error, feedback from
unrequested and unsupervised context players, fixed future facing, stationary
landing-point approximation, limited sixteen-channel relation capacity, and
control differences in effective active parameters. Direct and increment
parameterizations impose different horizon behavior despite equal schemas.
Gaussian variance is diagonal and is not a decomposition of observation versus
behavior uncertainty. Compact interaction states have no semantic assignment
guarantee. Controlled real-data training, repeated seeds/game splits and
score/cost comparisons remain required, subject to explicit GPU authorization.
