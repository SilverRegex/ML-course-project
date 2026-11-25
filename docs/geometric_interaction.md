# Geometric interaction implementation

## Scientific scope

The untested hypothesis is that scalar invariant relation gates acting on
physical relative vectors provide a useful player-interaction correction to
trajectory forecasting. This implementation preserves an explicit geometric
transformation law. It establishes neither a validation-score improvement nor
an algorithmic novelty claim. Bounded optimizer checks use two existing cached
training plays; no training epochs, validation scoring, GPU work, or submission
were performed by this thread.

The guarantee concerns transformed observed motion geometry with fixed player
roles and forecast requests. Rotation compliance is not a claim that an NFL
play's semantics are invariant under arbitrary rotations. Field boundaries,
sidelines, end zones, attacking direction, and absolute field location are
excluded. Their information is sacrificed by this version. A later field-aware
version would need explicitly transformed boundary/attacking-direction vectors
and invariant contractions with them; feeding their coordinate components into
the scalar network would invalidate the present guarantee.

Implementation: `src/nfl_geometric.py`. Analytic and synthetic tests:
`tests/test_geometric.py`. Commands, implementation/shared-source SHA-256 hashes,
per-run failures/counts, and CPU environment:
`research/implementation_phase/geometric_acceptance.json`. Ordinary logs:
`logs/reproduction/implementation_geometric_tests.log`. Temporary test artifacts
remain in `tests/.tmp/implementation_geometric`.

## Inputs and API

`GeometricTrajectoryModel(hidden_dim=128, horizon=48, interaction=True,
decoder='increments', temporal=True, dt=0.1, geometry_scale=20.0,
velocity_scale=10.0, acceleration_scale=10.0)` uses the shared leading shapes:
20 history frames, player slots with a boolean mask, physical geometry, raw
motion, roles, normalization metadata, and explicit request metadata. All
consumed observation tensors must share the input dtype/device; normalization
metadata are fixed finite two-vectors with positive standard deviations.

Only these values enter learned scalar computations:

- Raw speed and actual raw scalar acceleration from `raw_motion[...,2:4]`, in
  yards/second and yards/second squared. Scalar acceleration may have either
  sign; it is neither reconstructed from speed differences nor multiplied by
  an assumed facing direction. Canonical velocities come from the adapter's
  motion direction, and orientation comes from its separate facing angle.
- Norm-squared values and dot products of scaled velocities, orientation, and
  ball-relative positions; six invariant source columns `static[...,0:6]`
  (four role indicators plus source horizon and boundary-shift scalars).
- `forecast_horizon`, `requested_player_mask`, and optional `forecast_shift[B]`.
  The latter is the source augmentation's known nonnegative boundary shift S,
  defaulting to zero. The supplied latest observation is S frames before the
  original last input/pass boundary. S is timing context, never additional
  displacement time or a gap to extrapolate before the first requested frame.

The 17-scalar history projection consists of eight motion/geometric invariants,
six invariant source scalars, and three request scalars. Its optional GRU compacts observed history
slots in their original chronological order; it does not infer the durations of
missing internal history gaps. `temporal=False` uses masked mean pooling.

`dynamic` supplies shape/dtype/device metadata only. Its values never enter the
network. Static columns 6–11 and raw x/y and angle columns never enter a scalar
network. Physical canonical positions, velocities, orientation, and the true
supplied ball point are used independently. The adapter's `ball` is its known
landing-point context. This version treats it as a fixed reference node and
assigns its node velocity zero; it does not estimate a moving ball trajectory.

`ObservedPlayEncoder` is intentionally unused: its linear projection concatenates
all ten dynamic and twelve static columns, including absolute/field geometry.
Tests poison all excluded columns with NaNs and show unchanged predictions,
while raw acceleration changes affect invariant inputs and predictions. This
provides an executable counterexample to assuming the shared context is
invariant simply because it has a generic hidden-state shape.

`forward(batch)` never reads `target`, `target_mask`, or `auxiliary_target`.
Requested players may be a strict subset of observed players; unrequested
players remain physical interaction context. Outputs outside the requested
player/horizon layout are exactly zero. Empty plays may request no players and
also yield zeros. Nonempty plays must request at least one observed player.

| Output | Shape and meaning |
| --- | --- |
| `mean` | `[B,P,H,2]`, physical displacement normalized once |
| `raw_variance` | `[B,P,H,2]`, zero compatibility placeholder |
| `auxiliary_mean`, `auxiliary_raw_variance` | `[B,P,H,4]`, zero compatibility placeholders |
| `physical_displacement` | `[B,P,H,2]`, unnormalized yard displacement |
| `request_mask` | Boolean `[B,P,H]`, derived from request metadata |
| `scalar_weights` | `[B,P,H,P+2]`, player nodes, ball node, then null node |
| `self_coefficients`, `gate` | `[B,P,H,3]` and `[B,P,H,1]`, invariant diagnostics |

The guarantee is mean-only. A generic Gaussian consumer would turn zero raw
variance into a constant normalized variance; with anisotropic source scales
that is not an isotropic physical uncertainty model. Do not describe these
fields as trained uncertainty or auxiliary forecasts. Use the separate
`geometric_objective(output,batch)` when training this mean model: it returns
`loss` and `physical_mse`, the same coordinate-pooled physical MSE scalar. It
requires `target_mask == request_mask`, sanitizes padded labels before arithmetic,
and gives zero gradients to masked supervision. It ignores compatibility fields.

## Invariant weights and physical decoding

`EquivariantInteraction(hidden_dim=128, interaction=True, geometry_scale=20.0,
velocity_scale=10.0)` is reusable. Its forward arguments are invariant
`context[B,P,D]`, physical `positions`, `velocities`, `orientation[B,P,2]`,
`ball[B,2]`, boolean `player_mask[B,P]`, and optional invariant `clock[B,P,3]`.
Its `correction[B,P,2]` is a velocity correction in yards/second. External callers
must supply invariant context. It cannot detect absolute-coordinate information
encoded inside arbitrary context values.

Self scalar coefficients multiply latest velocity, orientation times a fixed
velocity scale, and ball-relative position times the ratio of velocity to
geometry scales. Relation weights use target/source invariant context plus a
compact set of relative position/velocity dot products and a ball-node flag.
Two relation coefficients multiply scaled relative position and relative
velocity. The weights form a masked softmax with a null node whose physical
vector is identically zero. A scalar sigmoid gate acts on the resulting sum.
Self player edges and padded nodes have zero relation mass. Disabling
`interaction` removes other-player edges while retaining the same self, ball,
and null computations and identical parameter layout. Softmax renormalization
can change ball/null mass when player edges are removed.

Let `c(q)` denote that correction using evolving predicted positions `q`, but
the latest observed velocity/orientation. With latest position `x`, velocity
`v`, source boundary shift `s`, and physical frame duration `dt`, initialize
`q_0 = x`. For requested frame index `k` starting at one:

- Increment decoder: `q_k = q_(k-1) + dt*(v + c(q_(k-1)))`.
- Direct decoder: `q_k = x + k*dt*(v + c(q_(k-1)))`.

The three invariant clock channels are `((k-s)*dt/10, horizon*dt/10,
s*dt/10)`: pass-relative time, requested duration, and boundary shift, each
scaled by ten seconds. The original source `__frame_shift__` removes the last
`s` input frames and prepends them to the output. Its `target_xy = o_data -
last_xy` then subtracts the **new** last input position. Consequently frame one
is one `dt` after `x`, frame `s` reaches the original last input boundary, and
frame `s+1` is the first original output. Adding `s` to displacement time would
double-count the shifted frames. S may affect learned scalar context while the
constant-velocity baseline always equals `k*dt*v`.

Weights therefore evolve on previous predictions in both modes. These updates
are research parameterizations, not a fitted physical simulator: velocities and
orientations are held fixed, no physical collision constraints are imposed, and
recursive/direct feedback stability has not been established on real plays.
Once an individual play reaches its requested horizon, its physical state and
interaction diagnostics are disabled before further updates. Unrequested
observed players remain context until that horizon. This prevents unused
recursive geometry from overflowing, rejecting an otherwise valid short
request, or contaminating valid-frame gradients;
it does not impose stability on the requested physical trajectory.
The physical displacement is `q_k-x`, then `mean=(displacement-target_mean)/
target_std`. Masked entries are zeroed after normalization. Never cumulatively
sum centered normalized displacement increments.

`model.geometric_residual(batch,predicted_paths,return_diagnostics=False)` accepts
physical yard displacements `[B,P,H,2]` from the latest observation, for every
observed player including unrequested context players. It evaluates interaction
geometry at each supplied path position. It returns an additive physical residual
on the requested layout: cumulative `dt*c` for increments, or `k*dt*c` for
direct decoding. With diagnostics it returns `physical_residual` and
`scalar_weights`. It preserves gradients to valid supplied paths, sanitizes
padded players and beyond-horizon path frames, and never mutates inputs. It is a
conditional residual operation, not an exact replay of recursive `forward`.
Parent integration must decode any normalized base forecast into physical
displacements first, supply context-player paths, add this residual in yards,
and normalize the combined displacement once.

The coordinator's shared observation helper preserves optional `forecast_shift`
and the source adapter records the exact source augmentation shift while
preserving RNG behavior. Original unshifted inference has S=0. The shared request
helper requires a requested observed player even for an empty play; local
validation permits empty plays without modifying shared files. Reusable
residuals require physical paths for unrequested observed context as well.

## Transformation argument and checks

For an orthogonal matrix `Q` with determinant either +1 (rotation) or −1
(reflection), transform positions and ball points by `Q*x+t`, velocities and
orientation by `Q*v`, and raw mathematical angles by transforming their unit
vectors and reconstructing the angles. Speed, scalar acceleration, role codes,
and request metadata remain scalars. Every relative position cancels `t`.
Norms and dot products are unchanged because `Q^T*Q=I`. Thus the history context,
relation logits, softmax weights, coefficients, and gates are invariant. Every
physical vector basis transforms by `Q`, and their scalar-weighted sum does too.
No handed cross product or fixed perpendicular rotation is used. The recursive
updates preserve this law by induction, as does conditional residual integration.

With source mean `mu` and diagonal source standard deviation matrix `D`, the
correct normalized transformed output is `D^-1*(Q*(D*mean+mu)-mu)` on valid
entries. Simply rotating a normalized forecast would fail for nonzero centering
and anisotropic scales. Tests reconstruct physical coordinates and compare this
full expression, along with transformed analytic targets and physical losses.

Tests cover both decoder and interaction controls, rotations/reflections plus
translation, invariant weights, transformed input and parameter gradients,
player permutation including relation-node axes, poisoned padding and exactly
zero masked gradients, null-vector cancellation, unrequested context, empty
plays, raw acceleration/facing counterexamples, constant-velocity physical
decoding, RNG isolation, and fail-fast invalid observations/request metadata.
They include one small synthetic SGD step per full test-suite run; later targeted
checks need not repeat it. A nonzero analytic ball pull distinguishes direct
feedback from accumulated increments, and a deliberately unstable short request
checks finite backward gradients when unused capacity is disabled.
Pinned-source analytic fixtures execute actual frame shifting and target
construction on a constant-velocity trajectory with S=3. They verify both
decoders against the newly shifted origin, pass-relative time on either side of
the original boundary, and shift-independent physical residual scaling when
scalar corrections are held constant.
Float64 geometric checks use tight numerical
tolerances; the default-capacity float32 check permits ordinary rounding error.
The exact final counts and timings are in the acceptance JSON and log, rather
than treated as evidence of NFL forecasting quality.

Existing-cache acceptance is opt-in using `NFL_GEOMETRIC_EXISTING_CACHE=1` and
`-k existing_cache_bounded_optimizer_controls`. It verifies the pinned cache and
original source hashes, then uses the first two training-split plays with the
original augmented adapter (`train=True`, seed 731, epoch 0). A fresh float32
model with 12 hidden units and 48-frame capacity takes one SGD step at learning
rate 0.0001 for each direct/increment and interaction enabled/disabled control.
Each control checks matching request/supervision masks, finite nonzero gradients,
parameter updates, post-update reflection plus translation, and exact padded
zeros. The numerical before/after loss is an optimizer smoke diagnostic, not a
comparison of forecasting quality. No validation plays or additional data are
used. The acceptance JSON retains exact commands, conditions, and reports.

The coordinator's shared trainer now checks request/supervision mask equality
before the common physical point objective and rejects placeholder Gaussian
losses for this model. The common physical MSE equals `geometric_objective` on
that validated layout. Standalone callers should use `geometric_objective`,
which also handles empty supervision. Shared metadata now preserves
`forecast_shift` as pass timing only. Context-player residual paths remain a
coordinator-owned integration need. This thread does not edit the shared
runner or contracts; end-to-end CLI acceptance belongs to the coordinator.

Next scientific work, when separately authorized, is matched real-data
regression evaluation against the same-ball/self `interaction=False` control,
direct/increment controls, and compatible field-context alternatives. Seed/game
variation, prediction stability, runtime, and geometric residual combinations
remain unmeasured. Existing reference statistics, data, sources, and checkpoints
remain untouched.
