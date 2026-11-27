# Research plan: a useful improvement over the champion architecture

Decision date: 2026-11-27. This is a planning artifact, not a launched experiment
or evidence of novelty. It supersedes the priority order of the prepared
22-job plan, without modifying that plan, frozen releases or old results.

User steering: prioritize risky, potentially substantial improvements over
secondary explanatory experiments. The eight-device allocation below supersedes
the previous attribution-first16-run screen. Required correctness checks remain;
extensive ablations follow a promising candidate rather than precede discovery.

Latest execution specification: sixteen research directions plus two champion
references are implemented in `research/discovery_20261127_plan.json`.
Historical encoders receive three priority slots: early interaction, separate
time scales and multiple historical tokens. Energy refinement, the standalone
new diffusion variant and mean-scale separation are reserve directions rather
than initial full-run slots. Full-training launch is blocked by persistent
workspace capacity (about1.4GB free); the storage question is pending. All18
configs passed two actual CUDA optimizer updates at batch64 across8local GPUs;
this is execution acceptance, not forecasting evidence. The earlier eight-row
table below records the original proposal, not the current18-job manifest.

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

Before launching anything, restore operational safety. Items3–5 can proceed
alongside candidate implementation; they do not gate all new research:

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

## Eight device discovery allocation

**Deployment update:** The original local allocation below was superseded by the remote-only `t_a800` instruction. The [remote discovery record](../research/discovery_remote_20261127/README.md) records the actual 18-job queue.

The user reports all eight GPUs on the current machine available. Read-only
inventory confirms eight idle A80080GB devices on host10-0-2-233. This updates
the previous local-GPU restriction for this planning allocation; `t_a800` is a
different host whose cards are currently occupied by other work. Do not confuse
their indices, migrate old resume states to different UUIDs, or launch anything
merely because this plan exists. Use new immutable releases and CUDA admission
on the selected host; record host/UUID and environment for every run. The explicit
eight-device request permits planning all eight cards for the following wave.

| GPU | Discovery candidate | High-upside hypothesis and implementation boundary |
|---|---|---|
| 0 | Champion Huber baseline | Current-host baseline and complete training identity; reference recipe, not a new claim |
| 1 | Champion Gaussian baseline | Alternative strong supervision recipe; auxiliary differences remain explicit |
| 2 | Reliable predicted-scene refinement | Learn when uncertain context-player futures should be used, replaced with observed context or ignored; basic refinement exists, reliability/supervision extension does not |
| 3 | All-player historical motion pretraining | Reconstruct hidden trajectory suffixes for every observed player, then fine-tune champion forecasting; no fabricated post-pass labels or validation-game pretraining |
| 4 | Conditional mean plus stochastic trajectory residual | Champion observation encoder and direct mean; train flow/diffusion in low-dimensional trajectory residual coordinates, with a separately supervised physical mean |
| 5 | Learned turning events and adaptive path segments | Predict soft change-point times and segment motion jointly rather than fixing uniformly spaced spline knots; endpoints remain learned player positions |
| 6 | Field-aware geometric interaction dynamics | Learn vector corrections conditioned on co-transformed field axes/boundaries and evolving motion, using a strong proposal to avoid rebuilding all forecasting from restricted invariants |
| 7 | Latent intent experts with conditional-mean readout | Jointly learn a small set of scene-conditioned route alternatives and probabilities; output their weighted mean, train with mean risk plus a declared distribution objective |

GPU numbers are planned assignments, not evidence of active work. All six
research candidates require new code or substantial integration before CUDA
acceptance. Do not describe their full implementations as already complete.
The last candidate is a hypothesis beyond the existing compact Gaussian mixture:
it needs the strong encoder and route-level latent conditioning, not a renamed
rerun of the0.520455 mixture experiment.

Start with **eight full runs**, not sixteen mostly explanatory controls. Use
the same raw training split, train-only preprocessing,120-pass forecasting
budget and primary scoring protocol. Every candidate declares its closest
baseline recipe before launch. Pretraining receives an explicit additional
budget; a gain at higher compute is a discovery result until an equal-compute
champion control follows. All pipelines expose masks, units, sample RNG,
train/inference feature access and complete states before long training.

For the stochastic-residual candidate, subtract the learned residual sample
mean when constructing its centered residual distribution; merely initializing
residuals at zero does not guarantee centering. If the final predictor is the
direct mean, any improvement must arise from shared representation/training,
not a supposed contribution from adding exactly zero-mean sampled residuals.
Compare eventually with an equal-capacity deterministic mean head. This path
retains generation without treating plausible samples as lower point error.

Learned change points may collapse, intent experts may become identical, and
historical reliability may fail after the pass. Record these as failure modes
and instrument them; avoid hard heuristic constraints that conceal collapse.
No winning novelty claim follows from using these established families alone.

Keep the existing sampler-budget audit and interrupted controls as bounded
background work rather than prerequisites for every discovery run. Muon
stability work remains bounded and cannot occupy a full discovery slot until
it passes the already specified acceptance checks.

After the first wave, choose at most two candidates for confirmation. Initially
allocate eight follow-up slots as two additional seeds of each candidate and
its exact control (eight full runs); compatible baseline runs can be reused.
Capacity, supervision and equal-compute ablations concentrate on those finalists.
Nonpromising directions receive design review or a specific justified revision,
not an automatic family-wide parameter sweep. Record any new discovery wave's
six candidate hypotheses and budgets before launching it.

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
