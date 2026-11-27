# Sixteen direction implementation and execution contract

The user requests sixteen substantive high-risk directions, grounded in prior
exploration, with eight current-host A800 GPUs available. Two champion baselines
are additional references, not counted among sixteen directions. Implementations
are not launched or accepted merely because listed. Do not rename old controls
as new contributions. Read `docs/next_iteration_results.md` and
`docs/innovation_plan_20261127.md` for evidence and failure modes.

## Shared worker rules

Latest steering prioritizes historical encoders. Initial16 now replaces
energy_refinement6, mean_residual_diffusion9 and mean_scale_separation14 with
early historical interaction, dual-timescale history and multi-token history.
Those three former directions remain reserve implementations if already built.
Coordinator owns `src/nfl_discovery_encoder.py` and its tests. Historical
supervision15/16 remains a separate future task; it is not yet assigned to a
live worker. Existing six model agents: normalization Dalton, relations Nietzsche,
geometry Dirac, generation Russell, paths Volta, intent Curie. Independent
thread requests timed out without confirmation; do not assume they started.

Repository: `/DATA/disk0/zuocy/workspace/ml/ML-course-project`, branch
`codex/leading-methods-study`. Workers edit only the files assigned below and
their new tests. No commits, checkout, trainer/common changes, GPU allocation,
remote queries, package installs, dataset downloads or credentials. Other tasks
share this checkout. CPU tests use empty CUDA_VISIBLE_DEVICES, one math thread.
Stop after bounded implementation/tests and report the exact public interfaces,
required trainer dispatch, limitations and evidence. Failed hypotheses are valid.

Each family exports one model class taking `hidden_dim=256`, `horizon=48` and
`direction=<listed name>` plus documented controls. `forward(batch)` returns
`mean[B,P,H,2]` in source-normalized displacement and compatibility auxiliary/
variance fields (explicitly dummy if untrained). Forward reads observations only
through `observation_inputs`; it must accept evaluation requests without labels.
Use `ChampionObservationEncoder` or full `ChampionModel` where sensible; do not
replace a strong stem with a weaker compact GRU without justification. Physical
decoding subtracts target_mean and divides target_std exactly once. Forecast time
is frame*0.1; shift is time until pass, never additional displacement time.

Each family also exports `model.training_objective(batch, generator=None)`:
return finite scalar tensors including `loss` and named components. Supervision
must exactly match request masks. Report primary physical-coordinate MSE (or
explicit Huber recipe), every auxiliary coefficient, and actual active objective.
Prefer physical MSE plus weight0.1 times declared auxiliary initial defaults,
but use a scientifically justified explicit recipe per family; never hide terms.
Use no future data in forward, no missing-player zero labels, no best-of-K/oracle
selection at evaluation. Noise is drawn from isolated supplied CPU generator,
then transferred; sampler extra state must survive EMA/checkpoint. Expose local
imports at module scope for source hashing. Bound all loops and allocation sizes.

Tests must meaningfully check finite backward, request/label separation, masks,
physical units and each mechanism's nontrivial behavior. Use reduced widths and
source stem feature_multiplier/layers controls for fast CPU tests where possible.
Provide at least one deliberately small model config for CUDA preflight.
No literature novelty or forecasting gain is claimed from implementation tests.

## Family ownership and substantive directions

### Dynamic relations owner

Own `src/nfl_discovery_relations.py`, `tests/test_discovery_relations.py`.
Class `DiscoveryRelationsModel`:

1. `reliable_future`: proposal-conditioned synchronous correction with learned
   reliability/history-informed gating; distinguish unlabeled player proposals
   from physically validated futures. Start from `nfl_parallel_relations.py`.
2. `temporal_assignment`: use historical target-neighbor relation evolution to
   condition future relation states, not another final-frame pool. No fake
   one-to-one coverage labels; bounded time/state representation.
3. `latent_geometry`: treat context-player future proposals as latent messages
   with an explicit reliability-independent learned representation, to test the
   alternative to assuming context geometry is trustworthy. Describe honestly.

Earlier dynamic/frozen physical results0.533521/0.533256 do not support dynamics
alone. The new hypotheses must change that bottleneck, not add iterations only.

### Geometry owner

Own `src/nfl_discovery_geometry.py`, `tests/test_discovery_geometry.py`.
Class `DiscoveryGeometryModel`:

4. `field_residual`: strong proposal plus physical vector interactions and field
   descriptors. Read actual observations: canonical field orientation may be
   available but augmentation transforms are NOT presently supplied. Do not
   invent transformed boundaries; request required metadata explicitly or use
   only valid observed geometry and flag field integration as blocked.
5. `inertial_control`: learned acceleration/turning control with evolving motion
   state, rather than fixed observed velocity/orientation at every decoder step.
6. `energy_refinement`: learned soft trajectory energy and a bounded unrolled
   differentiable correction procedure; no hard collision avoidance for football
   or ground-truth future neighbors. Ensure evaluation works under no_grad.

Earlier full/no-player geometry0.590516/0.640104 motivates interactions but the
model drops field information. Whole champion hybrid is not globally equivariant.

### Generative owner

Own `src/nfl_discovery_generative.py`, `tests/test_discovery_generative.py`.
Class `DiscoveryGenerativeModel`:

7. `mean_residual_flow`: separately supervised physical conditional mean and
   flow-matched residual distribution using a strong shared encoder. Explicitly
   distinguish conditional centering from an unproven residual-mean assumption.
8. `latent_path_flow`: flow in a fixed low-dimensional trajectory basis with
   known zero-origin convention, mean-risk supervision and trajectory decoding.
9. `mean_residual_diffusion`: retain diffusion but change the noise/mean-learning
   bottleneck: explicit mean head and stable residual denoising/declared schedule.

Old flow0.540120 at120, diffusion best0.698786 at50 then0.918950 final. All
were8samples/8steps, weak shared encoder, no explicit point-mean supervision.
Inference must return the declared conditional mean estimate, not best sample.

### Path owner

Own `src/nfl_discovery_paths.py`, `tests/test_discovery_paths.py`.
Class `DiscoveryPathModel`:

10. `adaptive_segments`: learn ordered soft change-point times and segment
    displacement/velocity; not just fixed-knot spline relabeling.
11. `endpoint_shape`: strong-encoder learned endpoint and route-shape bridge,
    retaining sharp-turn residual capacity. Never force player endpoint to ball.
12. `multiscale_path`: coupled coarse trajectory and fine turn residual decoder,
    with explicit scale supervision and physical-mean output.

Compact spline0.544568 beat direct0.555202; arrival spline0.562007 and
switching0.579471 failed to improve. Preserve this counterevidence.

### Probability owner

Own `src/nfl_discovery_intent.py`, `tests/test_discovery_intent.py`.
Class `DiscoveryIntentModel`:

13. `scene_intents`: scene-conditioned latent route alternatives with joint
    player context and weighted conditional-mean readout plus mean-risk loss.
14. `mean_scale_separation`: independently controlled behavior/observation scale
    paths and mean-risk gradients; do NOT claim statistical identifiability from
    one observed future per play. Introduce useful representation/objective,
    not a renamed diagonal/Student-t/mixture rerun.

Old diagonal0.510189 beat Student-t0.515053, mixture0.520455, lowrank0.539817;
likelihood-only0.522758. Prioritize mean risk rather than distribution complexity.

### Historical supervision owner

Own `src/nfl_discovery_history.py`, `tests/test_discovery_history.py`.
Class `DiscoveryHistoryModel`:

15. `masked_history`: all-observed-player masked historical motion objective
    alongside strong forecasting, based only on available input history. Main
    prediction never gets masked labels as input. Use a separate masked auxiliary
    encoder route if rebuilding source features consistently is not feasible.
16. `multiorigin_history`: all-player causal earlier-origin prediction of later
    observed coordinates, expanding supervision beyond source frame-shift's
    requested players. Respect historical cut for every consumed coordinate/
    static last position/velocity; no original-boundary features leaking into
    the auxiliary earlier-origin model.

Dense post-pass labels do not exist for every context player. Historical labels
are actual observations, not pseudo future ground truth. Prefer joint tasks for
initial discovery; standalone pretraining/fine-tuning is later explicit budget.

## Separate operational ownership

Runtime owner: only `scripts/discovery_runtime.py`,
`tests/test_discovery_runtime.py`. Implement a small external watchdog accepting
explicit PID+creation+command identities and state paths, atomic heartbeat and
alerts, no auto restart/no external messaging. A scheduler command-read race
must not take down monitoring of independent healthy jobs. Provide CLI with
bounded poll intervals and durable output logs. Do not edit existing launchers.

Normalization owner: only `scripts/fit_leading_normalization.py`,
`tests/test_leading_normalization.py`, and a compact new
`research/discovery_20261127_normalization.json` if useful. Inspect pinned source
normalization and verified cache; design train-only deterministic fit or fixed
physical scales for a new independent cache manifest. No overwrite, no CUDA.
Report required coordinator trainer/dataset integration. No unverified claim
that original statistics were fitted training-only. Keep old immutable cache.

Coordinator owns trainer dispatch, launcher, Git, family integration, immutable
source releases, resource admission and actual CUDA experiments. Sixteen
directions plus two references enter a rolling queue; concurrency may reach16
only after per-family memory and throughput measurements. Eight idle cards
alone do not justify blindly oversubscribing slow compute-bound models.
