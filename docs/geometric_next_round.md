# Geometric next-round design

Status: two falsifiable designs, not implementations or accuracy evidence.
Prepared from existing local sources under the CPU-only design assignment.
No current code, queued run, training plan, or existing acceptance record is
changed. The governing protocol is `docs/research_iteration_protocol.md`;
machine-readable specifications and source hashes are in
`research/next_iteration/geometric_design.json`.

## What the current comparison does and does not identify

The existing pure `GeometricTrajectoryModel` has 154,897 parameters at width
128. Its scalar encoder consumes eight motion/geometry invariants, four roles,
two source request scalars and three explicit request scalars. It excludes all
ten source dynamic values and static columns 6–11. The champion consumes those
dynamic values and all twelve static values through a temporal CNN and player
Transformer; its default architecture has 5,005,452 parameters. Those values
include absolute player, passer and ball positions, fixed-axis vector components,
receiver offsets, and field location. A total-score difference therefore mixes
information, encoder, capacity, precision, loss and decoder differences.
The field-aware design below restores field-relative information, but does not
claim to reproduce the champion's encoder or every champion feature route.

At a particular step the pure correction lies in the span of latest velocity,
facing direction, ball-relative position and eligible neighbor position/velocity
differences. If every vector is collinear, their scalar-weighted sum cannot
produce a lateral component. Zero motion, coincident nodes and no facing vector
give an exactly zero correction. These are real structural limits, not proof
that geometry cannot turn: noncollinear facing or neighbor vectors already allow
turns, and evolving positions change the available span. In a genuinely
reflection-symmetric observation, a deterministic equivariant conditional mean
also cannot choose an unsupported left/right branch. Removing that restriction
is not automatically a statistically correct forecast.

Measurement assumptions remain explicit. Speed times the mathematical motion
heading supplies velocity; facing supplies a separate unit orientation. Raw
scalar acceleration is an observed scalar, not a full acceleration vector and
not reconstructed by multiplying it by facing. Position differences and supplied
speed/heading can disagree through rounding, measurement or different estimation
procedures. Future coordinate differences have 0.1-second spacing, but the
source auxiliary speed/acceleration targets are frame differences with their own
normalization, not automatically derivatives in yards/second. No collision,
curvature, conserved-speed or ball-flight law is established by the current
model. Ball context is the supplied landing point, not a moving ball state or
a mandatory player endpoint.

## Common observation, time and objective contract

Use existing `dynamic[B,P,20,10]`, `static[B,P,12]`, physical positions,
velocities and orientation `[B,P,20,2]`, raw motion `[B,P,20,6]`, ball `[B,2]`,
boolean player/history masks, requested-player mask, integer horizon `[B]` and
optional source shift `S[B]`. Keep P≤22, horizon≤48 and dt=0.1 seconds.
Requests derive from task metadata, never targets. Unrequested observed players
remain context, never zero-label future supervision. Forward never reads future
labels. Time k starts one frame after the supplied latest observation:
`elapsed=k*dt`, `pass_time=(k-S)*dt`. S never extends displacement time.

Both main comparisons use physical coordinate MSE on the identical requested
layout, no auxiliary loss and no learned uncertainty objective. Convert final
physical displacement d once using `mean=(d-mu)/std`; source statistics retain
their existing provenance limitation. All point-only variance/auxiliary outputs
must be declared unused compatibility fields. Future objective variants need
separate paired experiments. Match augmentation, batch64, 120 full passes,
optimizer, EMA, selection and precision within each pair. Start FP32 pairs;
existing FP16 champion results do not isolate a geometry effect.

## Variant 1: field-frame-aware equivariant vector messages

Hypothesis: field-relative location and an explicit two-dimensional field basis
reduce sideline/goal-line errors and permit observed-context-supported turns
without abandoning covariance under changes of coordinates. This concerns
jointly transformed motion **and field context**, not rotating a play relative
to a stationary physical field.

New observation-only inputs are `field_center[B,2]`,
`field_axes[B,2,2]` (ordered polar vectors e_attack, e_lateral), and positive
field length/width `[B,2]`. Canonical unaugmented values are center
(60,26.65) yards, axes (+x,+y), length120 and width53.3; goal lines lie ten
yards inside either end. Use the existing observed play-direction
canonicalization. e_lateral labels the lower-to-upper canonical sideline; it
does not imply a player-specific preferred cut direction. Require unit,
orthogonal axes but allow either determinant after reflection. Do not recreate
e_lateral using a fixed 90-degree rotation of e_attack.

For each player position q define `X=(q-c)·e_attack+L/2`,
`Y=(q-c)·e_lateral+W/2`, ell=20 yards, V=10 yards/second. The twelve extra
scalar features are `(X-L/2)/ell`, `(Y-W/2)/ell`, the two projections each of
`v/V`, orientation and `(ball-q)/ell`, and four signed distances
`(X-10, L-10-X, Y, W-Y)/ell`. Negative distances remain negative; no clipping,
forced endpoint or hard boundary projection is introduced. Compute them at
each valid history step for the invariant encoder and at current q for self
messages. The edge extension has twelve scalars: r and relative-velocity
projections on both axes (four), plus four query and four source signed boundary
distances. The ball edge uses the ball's distances and zero ball velocity.

The scalar history projection grows from 17 to29 inputs; width128, the existing
GRU, LayerNorm, masks and three clock scalars stay fixed. Using dimensionless
`r=(q_j-q_i)/ell`, `dv=(v_j-v_i)/V`, logits and coefficients come from invariant
MLPs. The self MLP returns five tanh coefficients beta and a sigmoid gate g;
the relation MLP returns one logit and two tanh coefficients a,b. With a masked
softmax over eligible players, ball and an exact zero-vector null node:

```
c_i = g_i [ beta0*v_i + beta1*V*o_i + beta2*V*(ball-q_i)/ell
            + beta3*V*e_attack + beta4*V*e_lateral
            + sum_j weight_ij * V*(a_ij*r_ij + b_ij*dv_ij) ]
q_0 = x_latest
q_k = q_(k-1) + dt*(v_latest + c(q_(k-1)))
```

Retain the direct control `q_k=x_latest+k*dt*(v_latest+c(q_(k-1)))`.
This changes the vector basis and information, not the fixed observed velocity
update law. Under `q'=Qq+t`, `c_field'=Qc_field+t`, `e'=Qe`, `v'=Qv` and
transformed ball/orientation, all scalar inputs stay invariant and the physical
displacement transforms by Q for any orthogonal Q, including reflections.
Translation cancels relative to the field center. Holding the field fixed while
moving players changes the inputs and is intentionally not this invariance.

The augmentation adapter must record the realized source transforms without new
RNG draws: rotate field center about the same observed-player centroid, rotate
both axes, reflect field points by the same `y -> W-y`, and apply the same
translation to field center. Existing source augmentation currently transforms
players/ball, not field descriptors. Simply adding fixed canonical axes after
augmentation would invalidate the claimed property. Field dimensions remain
scalars. Do not infer attacking direction from future coordinates.

Minimum comparison set, with identical allocated modules and initialization:

1. **Matched pure geometry:** zero the new scalar features and field vector
   contributions; preserve self/ball/null and original player messages. Also
   retain the unchanged existing pure model as the independent first-round path.
2. **Field scalars only:** supply all twelve field scalars but suppress only the
   two field-axis self vectors. This separates information from expanded span.
3. **Full field messages without player edges:** retain field, self, ball and
   null; disable only other-player edges. Full field messages are the candidate.
4. **Same-input unconstrained residual:** keep all scalar MLP sizes and outputs,
   but replace the last two field basis vectors with fixed global x/y vectors.
   It has the same parameter count and canonical information, but no O(2)
   guarantee. Include direct versus increment decoding only as a declared
   paired extension, not a simultaneous hidden change.

On the canonical unaugmented field the fixed-axis and field-axis bases coincide.
Their difference tests how coordinate covariance constrains learning under
augmentation, rather than a larger output dimension at inference.

Minimum CPU gates: (a) rotation/reflection/translation of motion and field,
anisotropic normalization, invariant weights and transformed input/parameter
gradients; a fixed-field or fixed-perpendicular negative fixture must fail the
claimed transform check; (b) a collinear pure scene has zero lateral correction,
while setting beta4 supplies the exact field-lateral response, including under
reflection; (c) NaN padding, permutations on both edge axes, empty plays,
request masks, zero masked gradients, S=3 time/source-origin fixtures and zero
correction constant velocity; (d) signed boundary distances at/on/outside each
sideline and goal line, and equivalent field-label exchange in which the
corresponding axes/labels are consistently exchanged. No exchange symmetry is
asserted for arbitrary trained parameters; test coordinate covariance only.

Proposed parameter count is **159,775**, conditional on exactly these dimensions:
154,897 +12*128 history inputs +12*128 self inputs +2*(128+1) self outputs
+12 null inputs +12*128 edge inputs. The budget is ≤200,000. Controls match
allocated parameters; report effectively unused capacity as well. Both basis
and scalar controls have the same dense computational graph where practical.
Pair-edge MLP evaluation remains O(B*H*P²*D²); field features add O(B*H*P).
No wide encoder is introduced in this first test. A later champion-width
comparison requires new capacity and observation controls rather than calling
the compact/full champion score gap causal evidence.

## Variant 2: champion trajectory proposal plus geometric residual

Hypothesis: invariant scalar gates acting on proposed physical trajectories
correct a champion's errors more effectively than an equal-capacity unrestricted
correction. The full predictor is **not equivariant**: the champion consumes
absolute/fixed-axis inputs and its learned proposal does not obey that law.

Use the default `ChampionModel` with all original dynamic/static inputs and
all-player proposals, without future labels or dropping champion ball/receiver
routes. Decode `d0_k=std*champion_mean_k+mu`, set `d0_0=0`,
`q0_k=x_latest+d0_k` and `w0_k=(d0_k-d0_(k-1))/dt`. The all-player proposal
includes unrequested observed context; do not mask it to requested players
before constructing edges. None of those predicted context paths receives
fabricated direct supervision. Reuse a separate width128 invariant history
encoder with the current pure 17-scalar input, plus the current geometric
self/player/ball/null interaction dimensions. Do not pass champion hidden
states to its scalar gate network.

Compute one conditional correction per step from the **uncorrected** proposal:

```
c_k = interaction(h_invariant, q0_(k-1), w0_k, observed_orientation,
                  observed_ball, active_players, pass_clock_k)
R_k = dt * sum_(l=1..k) c_l
d_k = d0_k + R_k
```

This is a proposed batched conditional integration; it is not exact replay of
the existing recursive forward. Corrections never feed back into q0. Chunk
future steps if needed; future proposal coordinates are model outputs, not
future ground truth. Joint training backpropagates through proposal positions
and velocities. Initialize only correction coefficient output rows to zero,
leaving logits and gates ordinarily initialized: initial R is zero and the
base forecast is exactly preserved; coefficient gradients can become nonzero.
The residual is conditionally equivariant when physical proposal paths and all
observed geometric inputs are transformed together. That statement does not
imply covariance of `champion(observations)+residual` when recomputed on
transformed observations.

Minimum comparison set:

1. **Same champion, no correction:** same initialization, observation routes,
   physical loss, precision and updates. Use a zero residual, with no extra loss.
2. **Frozen observed relation geometry:** retain identical correction parameters
   and clock; evaluate every step at x_latest, v_latest rather than q0,w0. This
   tests the usefulness of the predicted paths rather than extra parameters.
3. **No player-edge residual:** retain the same proposal/self/ball/null routes
   and modules. This tests whether other-player messages matter.
4. **Equal-capacity unrestricted residual:** replace orientation and ball-self
   basis vectors by fixed x/y vectors; retain current velocity/self/player
   computations, coefficient rows and all scalar inputs. No covariance claim.
   A conventional direct correction head with measured parameters within 1% of
   the sidecar is an additional capacity check if this vector control wins.

Run the same correction/control set on a compact direct proposal from the
existing shared encoder, with physical MSE and the same observation access
within that compact pair. Treat compact versus champion transfer as a separate
representation experiment; their encoders have different observations and
capacity. The unchanged pure geometric model remains another independent path.

Minimum CPU gates: (a) zero residual gives exact champion valid-coordinate
parity after state copy, with identical BatchNorm buffers/eval mode; (b) jointly
transformed proposal/observation yields Q*R and invariant weights, while a
fixed-axis non-equivariant proposal fixture disproves a whole-model guarantee;
(c) constant analytic correction integrates as k*dt*c independently of S,
and normalized means are decoded/recentered once; (d) all context-player paths
are preserved, poisoned residual padding is sanitized before arithmetic,
player permutation and request masks are correct, masked labels have zero
gradients, proposal-path gradients are finite/nonzero, and coefficients train
from a zero residual in one tiny CPU step. Do not claim source champion
training BatchNorm is invariant to padding count; preserve its 22-slot
padding recipe in both champion controls. Sidecar masking guarantees apply
to the sidecar, not to unsanitized source champion internals.

The sidecar has **154,897** proposed parameters; default combined allocation is
**5,160,349** before any adapter changes. Exact counts must be verified after
implementation. No additional all-player proposal head is needed because the
champion already outputs all22 slots. Supervision remains requested-only.
The champion runs once, invariant history is encoded once, and future-edge
evaluation adds O(B*H*P²*D²). Parallel correction eliminates sequential feedback,
not the number of edges. Report measured median/p95 latency, peak memory,
parameters, epoch time and batch64 FLOPs or profiler operations; simultaneous
H-edge materialization can use more memory than recursive evaluation. An
eight-frame chunk is the initial bounded implementation setting, not a claim
of speed improvement. Hold chunking fixed across the paired controls.

## Decisions once the queued evidence is complete

Preserve all36 first-round jobs in `research/remote_a800/admission/training_plan.json`.
The relevant queued controls are `geometric_interaction`,
`geometric_no_interaction`, `geometric_direct`, `dynamic_relations_frozen`,
`dynamic_relations_no_player`, and the champion/engineering references. The
protocol's completed-run snapshot is historical, not a newly checked status.
Verify immutable source hashes, corrected S semantics, full-key saved predictions,
selected checkpoint provenance and exact conditions before interpreting scores.
Invalid origin semantics warrants a separately labeled corrected rerun; it does
not warrant suppressing the old artifact or dropping geometry.

Predeclare decisions: pure geometry improving over its no-player control
supports retaining player edges but cannot establish superiority to the
champion. Sideline/late-horizon failures motivate the field comparison; scalar
only matching full field messages rejects the need for expanded field span.
Full field messages improving only over pure geometry but matching the
unconstrained control supports recovered information, not a geometric mechanism
advantage. A hybrid must beat both the matched champion and equal-capacity
residual control to support promotion on accuracy. Frozen-proposal or no-player
parity rejects the corresponding future-geometry or interaction hypothesis.
Negative standalone scores with fixed equal-blend or paired-error
complementarity justify a hybrid test, not a claimed improvement or ensemble
promotion. These designs are specified now, not selected after subgroup scores.

Use roles, horizon bins 1–12/13–24/25–48, and observed latest-position distance
≤5 yards to a sideline/goal line for diagnostics; keep outside-field observations
as a separate bin. Report valid player-frame and game counts. Cut bins use the
unsigned angle between observed latest velocity and the first observed-to-target
or successive target coordinate velocity, with bins <15°, 15–45° and >45°.
Exclude either vector below 0.5 yards/second. These future-derived bins are
evaluation diagnostics, never model inputs or evidence of measured intention.
Report the excluded count, and use paired whole-game uncertainty rather than
independent-frame intervals. Float64 analytic geometry gates use absolute and
relative tolerance 2e-10 for outputs/weights and 3e-9 for gradients; FP32
post-optimizer transform gates use 2e-4 for physical displacement and 2e-5 for
weights. Masked zeros are exact. The practical
promotion target is ≥0.005 yards over a champion trained with the same
data/recipe on the already-inspected development split. Require three paired
seeds and newly fixed game-grouped out-of-fold confirmation before claiming
improvement; development thresholds alone are not statistical proof. Full
120-pass training and any remote launch need coordinator integration and a new
immutable release. A pretrained hybrid would additionally need a control from
the identical training-only checkpoint with equal added updates. None of those
experiments, CPU optimizer gates, or performance measurements is executed by
this design assignment. Novelty is not presumed.
