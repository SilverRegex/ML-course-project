# Additional modeling hypotheses and controlled priorities

These alternatives complement the original architecture and engineering agenda.
See `research_priorities.md`: dynamic player correspondence, geometric interaction,
RMSE-aligned uncertainty and engineering combinations retain equal standing.

These are untrained hypotheses for the next algorithm study. Current GPU work
is unavailable. Novelty is not established by listing existing method families.
The completed CPU audits and raw-key score evidence provide the starting point.

## Assumptions worth isolating

| Assumption | Alternative and useful mechanism | Principal risk / first control |
|---|---|---|
| Future path requires independent per-frame coordinate outputs | Predict spline/control coefficients, endpoint plus shape, or low-rank trajectory functions | Sharp cuts can be smoothed away; compare identical encoder/objective with direct48-frame and coefficient heads, report representation error using training-only basis fits |
| Physical frame index is sufficient future time context | Condition on elapsed seconds, time until supplied ball arrival, and normalized event progress t/H; let action mode change near arrival | Flight duration is already supplied; adding t/H alone is a feature control, not a new algorithm; isolate phase-conditioned transition from extra context |
| Every player uses one shared motion rule | Shared backbone with latent role/behavior-dependent transition functions and soft routing | Roles do not label actual intent, specialized models may lose data or collapse; compare shared versus role-conditioned versus latent routing at matched capacity |
| Only requested post-release players provide useful supervision | Train masked historical dynamics/relation consistency for all observed players, with multiple virtual boundaries | Champion/third already exploit boundary or auxiliary tasks; a new contribution requires a specific task/alignment result, not generic pretraining |
| Noisy tracked x/y, speed and direction are exact observations | Latent clean-state inference with a separate observation-noise model and motion process noise | Identifiability and over-smoothing; jointly fit train-only smoothing/forecasting and inspect sharp legitimate cuts; no smoothing through unseen future |
| Forecast from scratch is best use of motion regularity | Predict deviations from an explicit velocity/inertial path, or use a conditional physical bridge | CV is a poor long forecast but can parameterize the same hypothesis class; changing output coordinates alone is not evidence of a new method |
| Every context player needs joint future generation | Query-target prediction with observed other-player context versus full joint future dynamics | Joint rollouts lack labels for many context players; targets-only models may miss future interactions; compare masked objectives without fabricating zero labels |
| Every difficult future is an independent uncertain sample | Retrieval-conditioned local dynamics or a conditional process over trajectories | Nearest training histories must exclude validation/game leakage; geometry, roles, horizon and year shifts affect matches |

## Algorithms that merit bounded tests

1. **Switching latent dynamics:** physical/interaction state evolves under a
   small set of latent transitions. This expresses changes of response/intent
   instead of a single smooth extrapolator. Modes are latent, not verified
   tactical labels. Include a direct full-sequence decoding control to separate
   state modeling from autoregressive error accumulation.
2. **Conditional path-function models:** basis coefficients or conditional
   neural processes represent the entire path as a function of time/event
   context. Correlated trajectory uncertainty may be easier in a small
   coefficient space. Training-only basis estimation and sharp-turn capacity
   must be verified before a generative coefficient model is meaningful.
3. **Observation/process-noise state inference:** separate noisy measurement
   from uncertainty in future behavior. A differentiable filter or nonlinear
   state-space posterior can be useful if actual measurement inconsistency is
   evidenced. Raw speed/direction channels are measurements, not necessarily
   exact derivatives of rounded positions. Noise decomposition can be poorly
   identified with one observed path per play.
4. **Retrieval-conditioned forecasting:** retrieve geometrically aligned
   training histories and use their future variation as a conditional prior,
   followed by learned correction. This offers a low-cost diagnostic of data
   support and uncommon scenarios. It is not an automatic replacement for
   interaction learning, and raw nearest-neighbor similarity is not calibrated
   probability. Report training-only retrieval boundaries and held-out-game
   performance explicitly.
5. **Neural differential dynamics/controlled differential equations:** continuous
   time can integrate observed paths and generate arbitrary future times.
   The data are regular10Hz, so irregular sampling is not currently a compelling
   advantage. Smooth ODE dynamics alone can fail on abrupt behavior transitions;
   solver choice and time discretization are independent compute confounds.

Conditional flow/diffusion, correlated/mixture/heavy-tail likelihoods and
Bayesian parameter uncertainty are discussed separately in
`probabilistic_algorithm_options.md`. A Gaussian base noise does not imply a
Gaussian generated trajectory. A good generated sample is not a good estimate
of the conditional mean required by pooled coordinate RMSE.

## Evidence-informed order

The completed seed0/120-pass recurrent-versus-champion physical-Huber audit uses
weeks1-16 for training and all62,758 week17-18 targets for validation. Its
excess squared error is86.30% defensive and65.68% frames16-32. This prioritizes
target-dependent relations and later path shape, not a claim that a particular
new dynamics algorithm solves them. Every forecast frame favors champion in
pooled error, so a few anomalous long examples do not explain the whole gap.

Start with a trajectory representation control, event-phase control and
observed all-player supervision while preserving an adequate source anchor.
Then choose one switching-dynamics or conditional path-distribution algorithm
with a stated falsifiable mechanism. Capacity, objective, scaling, external
data, ensemble and solver changes must not be silently bundled.

Do not prioritize a new backbone solely because it is fashionable (GRU,
Transformer, Mamba or ODE). Supervised prediction has no observed actions or
reward objective, so reinforcement learning has no present advantage without
a separately justified decision problem. Hard physical endpoints for every
defender and blanket smoothing/outlier removal can contradict legitimate play
behavior. Prefer measured violations and soft, conditioned constraints.

The whole used temporal split cannot establish independent generalization;
paired seeds/game-grouped validation and official final scoring remain later
steps. No proposed algorithm has a measured probability of beating the final
winning ensemble. Literature/CPU contracts can proceed now without GPU use.
