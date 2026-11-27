# Research plan: a useful improvement over the champion architecture

Decision date: 2026-11-27. This is a planning artifact, not a launched experiment
or evidence of novelty. It supersedes the priority order of the prepared
22-job plan, without modifying that plan, frozen releases or old results.

## Objective and present evidence

Develop one accurate, economical trajectory model with a defensible mechanism.
First establish an improvement over the champion architecture under matched
conditions; historical competition-winning ensemble performance is a separate
target. Ensembling can support analysis but cannot establish a better single
architecture. Existing engineering, relationship, geometry, uncertainty,
generation and path-function directions remain in scope.

The 33 complete experiments were verified in
`research/remote_a800/progress/20261127T0604Z.json`. All use weeks1–16 training,
weeks17–18 development validation, batch64 and120passes; seed0 unless named.
The latter contains1,559plays,32games and62,758 coordinate pairs. Local scores
are pooled coordinate RMSE in yards. Validation has been repeatedly inspected;
the archived normalization statistics have unknown fitting provenance.

* Champion Huber:0.477875; champion plus late softmax context, Gaussian:0.476200.
  The apparent gain0.001675 has a paired-game95% interval[-0.010191,0.011753].
  Losses differ and the no-context Gaussian control remains unstarted.
* Dynamic/frozen/no-player relationships with physical MSE:
  0.533521/0.533256/0.560763. Player context helps this seed; changing
  relationships is not demonstrated to help.
* Geometry with/without player interaction:0.590516/0.640104.
  Useful interaction signal coexists with a large overall accuracy deficit.
* Compact direct/spline/arrival-spline/switching paths:
  0.555202/0.544568/0.562007/0.579471. Smooth representation is promising;
  arrival parametrization and switching have not helped these configurations.
* Diagonal Gaussian with/without mean MSE:0.510189/0.522758.
  Student-t, mixture and low-rank:0.515053/0.520455/0.539817.
  The present evidence favors mean-risk alignment over added distribution
  complexity; it does not establish that Gaussian uncertainty is correct.
* Flow matching0.540120 atpass120; diffusion best0.698786 atpass50 and
  final0.918950. Both use eight samples and eight solver steps. Neither
  family has a sample-budget or matched-encoder attribution yet.

## First restore trustworthy execution and finish attribution

There are currently no live owned trainers. The recovery controller exited at
2026-11-26 09:38 UTC with a process-command identity exception. Its children
completed independently. Exact cause is unproven; do not bypass identity checks.

Before launching anything:

1. Preserve the controller's stale state, traceback and process receipts.
   Test process-exit/command-read races and PID reuse. Distinguish a dead
   recorded process from a live mismatched process; reconcile validated complete
   artifacts before deciding a job failed. Genuine identity changes fail the
   affected job visibly, never authorize duplicate scheduling.
2. Add a separate freshness watchdog outside the scheduler. It records missed
   heartbeats or unexpected exits and exposes a local alert artifact. It must
   not silently relaunch experiments or send external messages.
3. Recover the interrupted selective-softmax control using its committed state;
   launch the unstarted no-context Gaussian engineering control. Keep the Muon
   incident explicitly failed; its replacement is a new experiment.
4. Replace the old all-success predecessor gate with a reviewed disposition:
   verified complete33, recoverone, launchone, stoppedMuonone. Preserve the
   original36-job manifest and owner records. A new controller adopts ownership
   only after verifying no prior owned process survives.
5. Resolve normalization provenance for new folds by fitting statistics only
   on training games. Retrain champion under that same preprocessing. Do not
   silently compare the new protocol with old cached scores.

Do not let Muon remediation block every scientific direction. First run a
bounded native-recurrent FP32 Muon/RAdam stability pair in a new release; admit
longer optimizer comparisons only after finite updates and exact small CUDA
continuation pass. Preserve the original failure. Optimizer improvement alone
is not the research contribution.

## Primary design: predicted-scene correction with reliable context

Question: does a target benefit from a neighbor's predicted future when that
neighbor's motion is uncertain or not supervised after the pass?

Start with the champion's complete trajectory proposal. Score target-to-player,
target-to-ball and null-context relationships over proposed future scenes.
Predict a bounded additive correction to all requested trajectories
synchronously, with one or two refinement stages. Zero correction preserves
the base prediction. This avoids a new frame-by-frame autoregressive rollout.

`src/nfl_parallel_relations.py` already implements basic proposal/refinement
and frozen/no-player/no-correction controls. It has no accuracy evidence yet.
The next contribution to investigate is reliability-aware context selection,
not merely attaching another attention layer.

Critical issue: source output labels cover only some players. A proposal for
every observed player is not thereby a supervised or reliable forecast.
The existing model decodes all observed players; its attention to their
proposals must be audited before claiming useful future reasoning.

Minimal sequence:

1. Compare frozen, future-dependent and no-player relations on the same champion
   proposal, objective and compute budget. First establish that future-scene
   correction beats both a static pool and a capacity-matched residual MLP.
2. Add an optional reliability predictor trained from **observed-history
   reconstruction tasks**, with held-out history segments and explicit
   forecast-origin/remaining-pass-time metadata. All real players may supply
   historical labels, but missing post-pass labels remain masked.
3. Use reliability to choose between future-proposal context, observed context
   and a null route. Retain target identity/role and horizon information. Do
   not force defensive one-to-one assignments, assign players to ground-truth
   future neighbors, or interpret attention weights as true man coverage.
4. Compare reliability weighting with no weighting and shuffled reliability
   at evaluation as diagnostics. A gate must improve error, not just produce
   attractive visualizations. Reconstruction reliability may not transfer to
   post-pass decisions; that is a falsifiable hypothesis.

If future relations fail against frozen relations after matched confirmation,
retain the useful static interaction mechanism and change the research claim.
Do not keep increasing refinement depth to rescue a preferred hypothesis.

## Independent paths and their decisive tests

| Path | Specific experiment | What supports continuation |
|---|---|---|
| Mean-risk learning | Same encoder/head: ordinary Gaussian, detached beta-NLL, physical mean MSE; auxiliary weights explicit and matched | Mean accuracy improves across seeds/horizons without simply discarding difficult examples |
| Path representation | Same encoder, information and objective: direct head, spline, endpoint/shape bridge; comparable-capacity direct control | Better route shape and RMSE; endpoint gain does not erase sharp turns |
| Geometry | Co-transformed field axes/boundaries, then geometric correction of a strong proposal; compare without field context and unconstrained correction | Field context closes a measurable deficit and structured correction transfers beyond a weak baseline |
| Generation | Fixed checkpoint nested samples1/8/32/128 and solver steps8/32, followed by same-encoder regression versus generation | Sampling error or learned distribution explains a useful, measurable part of the gap |
| Engineering | Softmax versus entmax, null/gate controls, source auxiliary supervision, boundary augmentation, stable optimization | Matched isolated gain or lower compute; no automatic assumption that sparse attention or more heads is better |

For geometry, represent field corners and attack axes in the same transformed
coordinates as players. Do not clamp predictions to the field or invent hard
collision/endpoint constraints. A champion-plus-geometric residual is not
globally equivariant unless the complete backbone is. Separate claims about the
residual from claims about the whole model.

For generation, produce nested samples with stable per-play noise identities,
unchanged masks and inverse normalization. Never select the closest sample to
the label. Measure finite-sample mean variance separately from solver error.
First use a deterministic training-key subset for resource profiling; any
validation subset must be fixed by keys, not model error. Full validation
decides accuracy. The existing `scripts/audit_generative_mean.py` consumes
precomputed samples only; checkpoint sampling/export remains implementation work.

If a128-sample/32-step mean remains far behind matched direct regression, stop
scaling that configuration for point accuracy. Investigate a conditional mean
plus centered stochastic residual or mean distillation only if distribution
evidence justifies it. Preserve direct supervised-only and equal-extra-update
controls; never call a plausible sample a better RMSE prediction.

## Adaptive experiment budget

Complete ongoing attribution first; do not launch the stale22-job batch blindly.
Use immutable new releases and measured CUDA admission on `t_a800` only.
One owned full-training job per available device; use up to eight concurrent
arms when current authorization and shared-server resource policy permit.
Long jobs leave one or two completely free cards when more than half are idle,
unless the user explicitly authorizes overriding that standing policy.

The initial scientific screen has a **maximum16 full runs**, seed0:

* Four loss/architecture cells: champion versus late softmax context crossed
  with Huber versus Gaussian. Match precision, source inputs, auxiliary policy,
  initialization where possible and augmentation streams.
* Four future-relation controls on the Huber champion: frozen, dynamic with
  one refinement, dynamic with two refinements, and no-player. No-correction
  is a verified identity to the matching champion; do not duplicate an
  equivalent training run unnecessarily.
* Three risk controls: beta0, beta0.5 and physical mean MSE, with the same
  separately specified auxiliary coefficient. Beta0 only reuses the Gaussian
  cell if **all** reduction/time/auxiliary settings are identical.
* Three matched path heads: direct, spline and endpoint/shape bridge.
* Two geometry arms: with/without co-transformed field context, same structured
  model. Geometric hybrid/capacity controls enter a later gate if justified.

These are a budget/order specification, not executable configs or admission
acceptance. Some modules exist; geometry field context and reliability learning
need implementation. Freeze exact configs before observing their scores.
Sampler diagnostics have a separate logged inference budget. Do not reduce
training budgets mid-run based on an unpromising intermediate validation score.

Then promote at most **two mechanisms**, each compared with its exact control
at additional seeds1 and2: at most eight further full runs, with compatible
completed controls reused. Reliability extension and justified two-mechanism
integration receive at most four additional screening runs, contingent on the
earlier results. Record any budget expansion and reason before launching.

Do not promise wall-clock dates from old timings. Profile120-pass durations
and inference memory on each admitted family, then report measured ETA and
GPU-hours. Low-rank/Gaussian-mixture runs already show that equal pass budgets
can have very different costs.

## Confirmation and claims

Primary development criterion: paired improvement over matched champion in
pooled physical coordinate RMSE; practical promotion target0.005yards.
Smaller coherent improvements may justify seed confirmation but do not count as
success. Report all predeclared seeds, selected and final-pass errors, whole-game
paired intervals, role/horizon bins and largest-error contributions. Never
promote a method by its most favorable seed or subgroup.

Freeze game-grouped three-fold assignments before confirming the finalist.
Train champion and at most one finalist per fold: six fits, followed by another
paired seed if results warrant it. Fit all preprocessing inside each fold.
Prefer newly declared fixed-budget/final-EMA predictions for scoring; if checkpoint
selection or early stopping is used, create an inner training-only development
split. The outer fold never selects checkpoints. These folds reuse the existing
season and are confirmation after development, not an untouched new dataset.

Only after that confirmation: freeze one candidate and training recipe, fit
all eligible training data, and compare a matched all-data champion through
the official API if late submission remains available. Official scores are a
separate external measurement; do not use repeated submissions as the search
loop. Record submission/model/data IDs and keep ensemble size/inference compute
matched when comparing with a competition system.

The scientific claim must name the winning mechanism, its matched alternatives,
its failure modes and measured cost. A0.001675 selected development fluctuation
is not a publishable innovation by itself.

## Related-work boundary

GameFormer (Huang et al., arXiv:2303.05760) already studies iterative interactive
prediction with hierarchical reasoning. MotionDiffuser (Jiang et al.,
arXiv:2306.03083) already studies joint multi-agent diffusion and trajectory
compression. These prior directions prevent claiming that iterative trajectory
interaction or applying diffusion alone is new. Abstracts/search records were
checked during planning; a full recent related-work review is still required
before any novelty claim. Potential distinct contribution here is how reliable,
partially supervised future context and mean-risk learning are formulated and
validated for this problem, if the experiments support it.

Relevant code: `src/nfl_engineered.py`, `src/nfl_parallel_relations.py`,
`src/nfl_mean_risk.py`, `src/nfl_path_models.py`, `src/nfl_geometric.py`,
`src/nfl_generative.py`, `scripts/audit_generative_mean.py`.

This planning turn launches no GPU task. Local Git records are authoritative;
remote GitHub synchronization still awaits the user's credential notification.
