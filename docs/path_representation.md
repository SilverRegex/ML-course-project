# Path functions and latent switching dynamics

This is an implemented research hypothesis with CPU correctness evidence and a
separate label-informed representation diagnostic. There is no trained model,
forecast validation score, demonstrated improvement, or novelty claim. The
shared `ObservedPlayEncoder` is a comparison scaffold rather than a faithful
reconstruction of an existing champion architecture. The coordinator owns
adapter, trainer and launcher integration; this implementation edits none of
those shared files or any reference sources, data or checkpoints.

## Public interface and observations

`src/nfl_path_models.py` exports:

```python
PathTrajectoryModel(
    hidden_dim=128, horizon=48, representation='direct',
    num_controls=10, num_modes=3, phase='physical_time',
    known_forecast_horizon=False, local_residual=0.,
    max_acceleration=12., spatial=True, heads=4, encoder_kind='gru',
)
model.parameter_counts()  # encoder, conditioner, head, optional residual, total
path_objective(output, batch)  # {'loss', 'position_mse_yards2'}
cubic_bspline_basis(time, num_controls, duration=4.8, derivative=0)
decode_bspline(controls, basis)
decode_endpoint_bridge(endpoint, shape_controls, time, duration)
integrate_accelerations(initial_velocity, accelerations, dt=0.1)
```

`forward(batch)` filters its input through `observation_inputs`, consumes
observed dynamic/static features and masks, and uses the common encoder.
Switching additionally reads the last valid observed physical velocity.
`requested_player_mask` and `forecast_horizon` validate the inference request
and determine `forecast_mask`. Forward cannot consume `target`, `target_mask`,
future coordinates or tactic labels. Non-target real players remain observed
context; they never receive invented zero future supervision.

For batch size `B`, player slots `P` and forecast capacity `H`, physical
displacements and `mean` have shape `[B,P,H,2]`. Here displacement is canonical
future x/y minus the last observed x/y, measured in yards. The public mean is
standardized exactly once as `(displacement - target_mean) / target_std` with
the existing fixed source statistics. Those statistics' fitting provenance
remains unknown; this module estimates no new statistics. Predictions outside
the request encode physical zero, so their standardized means can be nonzero.

`raw_variance[B,P,H,2]`, `auxiliary_mean[B,P,H,4]`, and
`auxiliary_raw_variance[B,P,H,4]` are declared untrained compatibility zeros.
They provide no uncertainty or motion-supervision claim. `path_objective`
calculates pooled physical coordinate mean squared error in yards squared,
using the explicit supervision mask and restoring anisotropic scales once.
It permits missing supervision within the request but rejects labels outside
the request. It removes poisoned padding before arithmetic; masked target and
prediction gradients are zero. Forecast masks must have the exact boolean
layout, and coordinate scales must be floating point. Mixed/half precision
losses accumulate in float32; float64 callers retain float64. Overflow fails
explicitly. There is no auxiliary, switching, spline,
smoothness or other hidden objective. Integration must call this objective or
an equivalent physical point loss, not infer a Gaussian objective from dummy
variance fields.

## Representations and clocks

`direct` predicts all `H` physical x/y displacements independently through one
linear head from the encoded context. At `H=48`, that is 96 scalar outputs per
player. It is the larger unconstrained representation control.

`bspline` predicts `K-1` free physical x/y control points, where `K` means
`num_controls` **including** the first control. The first control is an exact
physical zero, not a standardized zero or an estimated release position. The
linear decoder uses a clamped uniform cubic B-spline with four repeated knots
at each endpoint and `K-4` uniformly spaced interior knots. It preserves the
partition of unity, constant controls and linear trajectories represented at
Greville abscissae (each control's three following knot locations averaged).
Anchoring excludes a nonzero constant displacement at release. Future frames
1–48 are evaluated at 0.1–4.8 physical seconds, computed from integer frame
indices in the model dtype so double precision does not inherit a rounded
single-precision clock; the release frame at zero is
implicit and exact. Derivative orders 1 and 2 return basis derivatives per
second and per second squared, respectively. Beyond a supplied arrival
duration, the spline holds its endpoint; derivative helpers return zero there.
Only requested frames are scored. Smooth cubic paths cannot exactly reproduce
an arbitrary sharp velocity corner, as the analytic counterexample checks.

`local_residual=0` disables residual parameters entirely. A positive value
adds a scalar-weighted direct head over every future frame. That option is a
larger representation and must be reported separately; it is not a same-capacity
spline comparison. Its implicit release residual is zero, and its first
predicted residual occurs at 0.1 seconds.

`switching` predicts a small number of context-dependent acceleration vectors
in yards per second squared. A learned context-and-phase network produces
softmax probabilities for those latent modes at every future frame. Their
weighted acceleration is integrated using
`d_next = d + v*0.1 + 0.5*a*0.1**2` and `v_next = v + a*0.1`, starting at
physical displacement zero and the last valid observed velocity. These steps
are exact for piecewise-constant acceleration. Each acceleration component is
bounded by `max_acceleration*tanh(raw)`; the default 12 is a declared modeling
choice with no empirical selection evidence. The default is three modes, with
one mode providing a fixed-acceleration control. There are no observed tactic
labels, sampled discrete states, hidden Markov transitions, or state-dependent
feedback. Mode probabilities describe a deterministic soft acceleration path;
they do not establish uncertainty calibration or a mixture of complete paths.

The default `phase='physical_time'`, `known_forecast_horizon=False` uses a
fixed **4.8-second** spline basis even with a shorter model capacity or request.
Changing requested length changes masking alone and cannot change overlapping
predictions. `phase='arrival_progress'` uses physical time divided by the known
arrival duration, equivalently frame index divided by requested horizon. It
requires `known_forecast_horizon=True`; absent metadata fails. That flag adds
explicit horizon conditioning to every representation. For direct prediction,
arrival conditioning supplies the length to the context, while the head still
returns one output per physical future frame. Switching may condition its mode
probabilities on arrival progress, but integration always uses 0.1 **physical
seconds**. No horizon is inferred from labels or label masks.

Diagnostic output fields include `physical_displacement`, `forecast_mask`,
`physical_time`, and `phase_values`; splines also expose `controls_physical`
and `basis`; switching exposes `mode_probabilities`, `mode_accelerations`,
`accelerations`, and `velocities`. Physical trajectories, velocities and
accelerations are masked by the request. Basis and mode parameters are
observation-derived diagnostics; they are not supervision masks.

## CPU implementation acceptance

The exact launch commands, source SHA-256 hashes, environment and outcomes are
in `research/implementation_phase/path_models_acceptance.json`; ordinary output
is `logs/reproduction/implementation_path_models_tests.log`. The focused suite
uses `.venv-neural/bin/python`, empty `CUDA_VISIBLE_DEVICES`, disabled bytecode,
four OpenMP threads, one OpenBLAS thread and **one torch thread**. Temporary
test files are restricted to `tests/.tmp/implementation_path_models`.

The final suite checks analytic Bernstein values and derivatives, partition
and endpoints, constant/linear reproduction, a sharp-turn representation
counterexample, exact inertial and accelerated paths, last-valid velocity,
switching versus the best fixed acceleration, poisoned missing history,
permutation equivariance, anisotropic normalization, supervision gaps and zero
masked gradients, known-request-only phase conditioning, and raw float64
label rebasing. Five tiny synthetic configurations each take one CPU optimizer
step, including the optional residual and arrival-conditioned variants. These
steps test autograd and parameter updates only; there is no full training.

## Continuation acceptance and coordinator integration

Continuation of checkpoint `1f9de80` preserves the completed oracle artifacts.
The focused suite now contains 42 path checks, adding exact double-precision
arrival endpoints (1/7/12/48 frames), fixed 4.8-second behavior at reduced
capacity, an independent two-interval acceleration solution, malformed forecast
mask rejection, and half-precision loss/overflow checks. The ordinary continuation
log is `logs/reproduction/implementation_path_models_continuation_tests.log`.
The acceptance JSON retains the exact final command, source hashes and outcomes.
The final path/shared-observation/shared-dataset command passes 75 tests
(42 path tests plus 33 shared checks) in 3.21 seconds with empty CUDA visibility,
four OpenMP threads, one OpenBLAS thread and one torch thread in path tests.
Four warnings come from the existing shared dataset test forking a
multithreaded process. The final eight-configuration cache check takes
4.93 seconds with one torch thread; all checks complete.

The opt-in `--optimizer-check-output` mode of
`scripts/audit_path_representation.py` checksum-verifies the existing cache,
verifies hashes/conditions/counts of the completed oracle, and skips oracle
fitting. It uses `LeadingPlayDataset`/`leading_collate` with unchanged source
statistics. Within each split it selects the minimum and maximum given request
horizons, breaking ties in sorted game/play order; coordinates/errors do not
select plays. Seed 531 supplies the original source augmentation for training.
The two training requests become 12 and 41 frames, with 2 and 7 targets: 311
rows before one deliberately omitted supervision row, 310 after it. The two
unaugmented validation requests have 5 and 32 frames with 1 and 5 targets,
respectively: 165 rows. These validation plays are forward-only.

Eight hidden-width-16 configurations each take three CPU SGD updates at learning
rate 0.0001: direct with/without arrival conditioning; spline with/without
arrival conditioning; spline with residual weight 0.2; switching with three
modes; switching with one mode; arrival-conditioned three-mode switching.
All 24 updates verify finite parameter gradients/updates, zero padded input and
masked-label gradients, changed parameters, label-independent forward, and
agreement with the shared physical MSE. This is an interface/autograd check,
not an optimization comparison or forecasting score. The fixed one-mode
switching run has substantially larger gradients and nonmonotonic step losses;
three updates establish no convergence guarantee. Scaling/gradient clipping and
matched optimizer controls require future authorized experiments.

The rerunnable command is recorded in the acceptance JSON. Detailed intermediate
evidence is `tests/.tmp/implementation_path_models/cache_optimizer_check.json`;
its content is embedded in the persistent acceptance JSON because pytest can
clean the temporary directory. Progress is logged to
`logs/reproduction/implementation_path_models_cache_optimizer.log`. No worker,
checkpoint, new cache, full training or GPU operation is launched by this check.
Original oracle source hashes and current hashes remain distinct: the decoder's
fixed cubic knots/float64 oracle basis are unchanged, while the model clock and
objective validation were repaired. Original artifact hashes are preserved.

The coordinator reports that its shared trainer now validates exact request
versus supervision masks, dispatches physical objectives, and rejects
placeholder/unsupported objectives before allocation. This thread changes no
shared files. Integration should use `model='path'`, physical MSE, and explicit
representation/clock controls. If supervision gaps are intentionally supported,
`path_objective` allows them within the request, whereas the reported shared
trainer policy requires equality. Dummy variance/auxiliary fields remain
untrained. Registered clock state is now `frame_indices` (integer), replacing
`physical_time`; older implementation state dicts would require coordinator
migration before strict loading. No trained path checkpoint is produced here.

## Oracle diagnostic and evidence

`scripts/audit_path_representation.py` checksum-verifies
`data/cache/leading_reference/data.pkl` before trusted local pickle loading.
It fits each target path's coefficients against that path's future labels
**only as a representation diagnostic**. Knots are fixed, not learned from
training or validation. It reports all predeclared `K=[6,10,16]` configurations
on both clocks, selects no hyperparameter, and keeps training weeks 1–16
separate from validation weeks 17–18. Validation is the existing temporal
selection set, not an untouched test set.

The authoritative split contains 12,544 training plays, 240 games, 40,981
target trajectories and 498,849 target rows; validation contains 1,559 plays,
32 games, 5,038 target trajectories and 62,758 rows. Together these are
561,607 rows. Context players with no labels are omitted. The diagnostic uses
raw float64 `o_df[x,y] - o_df[x_last,y_last]` and checks alignment with the
reference absolute `o_data - last i_data` convention. It never defines its
floor from stored float32 labels or anchors. The maximum raw-versus-stored
displacement difference was 0.000007324219 yards.

Pooled coordinate oracle reconstruction RMSE, in physical yards:

| Clock | Controls including zero anchor | Training weeks 1–16 | Validation weeks 17–18 |
|---|---:|---:|---:|
| Fixed 4.8-second physical time | 6 | 0.01517261 | 0.01381906 |
| Fixed 4.8-second physical time | 10 | 0.00657035 | 0.00448186 |
| Fixed 4.8-second physical time | 16 | 0.00431468 | 0.00302742 |
| Known arrival progress | 6 | 0.00674080 | 0.00505705 |
| Known arrival progress | 10 | 0.00329202 | 0.00221457 |
| Known arrival progress | 16 | 0.00201893 | 0.00118738 |

These numbers come from per-path float64 least squares with a pseudoinverse
relative cutoff of `1e-12`, fixed cubic knots, an exact release anchor, 0.1-second
frames, four CPU torch threads and one OpenBLAS thread. The completed audit
took 51.36 seconds. A direct oracle has zero reconstruction error by allocating
two independent parameters per supplied future row; that is only a capacity
reference. A low spline floor does not show that an observation-conditioned
model can predict the required coefficients.

Arrival scaling places all knots within each request; fixed-time paths use a
prefix of the 48-frame basis. Thus equal control counts can differ in effective
rank, knot resolution and available parameters on short paths. The audit
records effective design ranks for every horizon. These curves are not a
matched effective-capacity or horizon-information experiment.

The sharp-turn slice is predeclared as at least 45 degrees between adjacent
future displacement steps, with both speeds at least 1 yard/second, including
the zero release anchor. It contains only **76 training paths / 877 rows** and
**3 validation paths / 28 rows**, so its estimates are sparse. For the fixed
clock and 10 controls, validation sharp-turn RMSE is 0.01480623 yards versus
0.00448186 overall. The worst 1% of validation row errors (628 rows, selected
separately for this configuration) have coordinate RMSE 0.01753934 yards.
The 16-control arrival representation interpolates the three short validation
sharp-turn paths to numerical precision because it has enough effective
capacity; this is not evidence of forecasting sharp turns.

`research/implementation_phase/path_representation_audit/result.json` includes
each week, horizon, sharp-turn and other-path slice with exact target/row
counts, 1%/5%/10% row and trajectory tails, design ranks, split/key hashes,
cache/source provenance and CPU environment. `predeclaration.json` records
conditions; `summary.md` is the compact table; `artifacts.json` hashes these
artifacts; `audit.log` preserves progress. No large cache is created.

Observation-conditioned training, seed/game variation, matched encoder and
head-capacity controls, realistic velocity/turn behavior, computational cost,
and eventual physical forecast RMSE remain untested for these path candidates.
Local implementation work is CPU-only; authorized first-round remote jobs are
owned by the coordinator and remain active/pending under their existing release.

## Endpoint bridge and paired encoder iteration

This extension follows `docs/research_iteration_protocol.md`. Defaults remain
the original direct head, GRU encoder, unknown-horizon conditioning disabled,
physical-time phase and no local residual. Existing first-round jobs are not
modified. No validation labels, oracle fit, hyperparameter selection, cache
experiment or trained checkpoint was used in this extension.

`encoder_kind='gru'|'champion'` selects the shared observation encoder.
`'gru'` retains `ObservedPlayEncoder`. `'champion'` constructs coordinator-owned
`ChampionObservationEncoder(hidden_dim=hidden_dim, spatial=spatial, heads=heads)`.
The latter retains the source CNN, static/merge blocks and optional player
attention; its forecast heads are not registered. Path heads consume only its
`context` and `active` fields. `history=None` is respected: the compressed
Champion representation supplies no causal per-frame history, and this module
adds no second spatial layer. Finite masked source padding remains numerically
present with detached gradients; nonfinite padding is sanitized. Training
BatchNorm can depend on finite padding/slot layout, so paired runs must keep
the same 22-player layout and augmentation. Permutation checks use evaluation
mode. `copy_champion_encoder_state` from `nfl_champion_context` supports strict
transfer from a live `ChampionModel`; this thread loads no checkpoint.

`representation='endpoint_bridge'` requires `known_forecast_horizon=True`,
regardless of the phase setting. At known arrival duration `T`, it predicts
one physical displacement endpoint `e` and `K-2` interior shape controls:

```text
u = clip(t/T, 0, 1)
shape_controls = [exact_zero, predicted_interior_controls, exact_zero]
displacement(t) = u * e + cubic_spline(shape_controls, t, duration=T)
```

Thus `displacement(0)=0` and `displacement(T)=e` exactly, for all shape controls.
The endpoint is learned from observation context and request metadata, never
forced to the ball landing point. Values beyond arrival hold `e` in the decoder
and are excluded by the request mask in forward. `phase_values` still reports
the selected physical-time/arrival-progress phase; separate `arrival_progress`
always describes bridge decoding. Diagnostics expose `endpoint_physical`,
`shape_controls_physical`, `shape_displacement`, `basis`, `arrival_duration`
and `arrival_progress`. Endpoint and shape controls are zero for inactive
players, while valid unrequested players may retain observation-derived
diagnostics; scoring uses `forecast_mask`.

The new origin is always the last supplied input, including source boundary
augmentation. Frame `j` has physical elapsed time `0.1*j`; optional integer
`forecast_shift` gives `time_relative_to_pass=0.1*(j-forecast_shift)` and is
validated, but is never added to elapsed time or endpoint duration. This first
bridge does not condition its parameters on shift. Direct/spline/bridge paired
controls therefore share the same horizon conditioner without extra bridge
metadata features. Physical clock, basis and bridge decoding retain float32
under encoder autocast and float64 for double callers. This is CPU precision
evidence; CUDA preflight belongs to the coordinator before a new remote release.

`local_residual>0` is an explicitly enlarged bridge variant. A full direct
residual head adds `local_residual * 4*u*(1-u) * residual_frame`; the envelope
preserves both anchors and peaks at the midpoint. Its implicit origin residual
is zero, and the arrival residual is zero. `direct_residual_physical` exposes
the requested contribution. It is not the base bridge and must be listed
separately with its added parameters. The existing spline residual semantics
remain unchanged.

The matched representation comparison should use identical encoder states,
known-horizon conditioning, `phase='arrival_progress'`, controls, observations,
objective, augmentation, precision, optimizer and initialization rules. For
`K=10`, spline and bridge both predict 18 scalars through an identically shaped
linear `path_head`, while direct predicts 96. Their endpoint/ramp decomposition
is a change of coordinates in the same anchored cubic function space: subtract
the endpoint times each control's Greville progress from spline interior
controls to obtain bridge shape controls. An analytic test proves equality.
There is no increased smooth-path expressiveness from the base bridge alone;
the hypothesis is whether separating endpoint and shape improves estimation or
optimization. Equal head shapes alone do not make randomly copied head values
equivalent functions, so report the initialization rule.

Actual parameter counts for horizon 48, `K=10`, known horizon, arrival progress,
no residual and spatial attention enabled:

| Encoder configuration | Encoder | Horizon conditioner | Direct head / total | Spline or bridge head / total |
|---|---:|---:|---:|---:|
| GRU width 128, heads 4 | 168,576 | 16,640 | 12,384 / 197,600 | 2,322 / 187,538 |
| Champion width 256, heads 8 | 4,597,760 | 66,048 | 24,672 / 4,688,480 | 4,626 / 4,668,434 |

The Champion row uses coordinator encoder defaults for feature multiplier,
layers and dropout. Width 256/heads 8 are explicit controls; selecting Champion
alone does not change `PathTrajectoryModel`'s width-128/heads-4 defaults.
`parameter_counts()` reports each live configuration. A positive local residual
adds `(hidden_dim+1)*2*H` parameters. Direct is a larger head; same-encoder
comparisons must not claim fully matched head capacity.

CPU acceptance for this extension: **76 tests passed in 3.69 seconds**, comprising
70 path tests and six shared Champion encoder tests. Conditions: torch
2.6.0+cu124 package, CPU tensors only, path tests use one torch thread, empty
CUDA visibility, four OpenMP threads, one OpenBLAS thread, disabled bytecode.
Four new bridge variants (GRU/Champion, residual 0/0.2) each take one synthetic
SGD step at learning rate 0.0001, in addition to the five retained prior synthetic
steps. Checks prove origin/arrival/held endpoints at 1/7/12/48 frames, endpoint
gradients and zero arrival shape gradients, spline-space equality, strict live
encoder copy, no fabricated history, matched shared encoder states and head
capacity, poisoned masks/zero padding gradients, permutation, forward label
independence, shift clocks, both head branches' nonzero gradients, finite
updates, and float32 bridge anchors under CPU bfloat16 autocast.

Exact command (stdout retained by the Codex tool transcript; ownership permits
only this document, model and tests, so prior acceptance/log files are untouched):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=tests/.tmp/implementation_path_models_bridge tests/test_path_models.py tests/test_champion_context.py
```

Temporary pytest files stay in the project. Prior acceptance JSON and oracle
artifacts describe their original source snapshot and are not rewritten for
this extension. The coordinator owns persistent integrated acceptance, trainer
controls, future CUDA preflight and Git; no Git operation, SSH, agent, GPU query,
job launch/cancellation or package install occurs in this worker task.
