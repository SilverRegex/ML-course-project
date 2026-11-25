# Core algorithm options for NFL trajectory forecasting

This is one part of the broader portfolio in `research_priorities.md`. Original
interaction/uncertainty designs and engineering integration remain equally valid
research routes; replacing a base algorithm is optional.

This research roadmap separates disclosed champion mechanics, mathematical
claims and untested alternatives. No generated-model NFL score is available.

## Current champion and the evaluation target

The published champion subset is conditional supervised regression. A temporal
CNN encodes each history; player Transformer layers exchange context; a
convolutional decoder predicts all future displacements in one forward pass.
Per-coordinate Gaussian means and positive variances are trained with a
factorized Gaussian negative log likelihood, plus first/second-difference
auxiliary supervision. RAdam is its optimizer, not its forecasting model class.
It is not a state-space rollout, diffusion model or Bayesian parameter posterior.
All players influence mean/variance predictions through the encoder; the loss
factorization does not imply that the mean network ignores interactions.

Let X contain observed history, allowed roles, given ball landing coordinates
and requested horizon, and Y contain the requested future x/y coordinates.
For pooled coordinate squared error, the Bayes-optimal point predictor is
E[Y|X]. The official reported RMSE is the square root of the same pooled error;
minimizing that pooled squared error gives the same sample ranking. Under a
fully flexible correctly optimized Gaussian likelihood, the mean can still
recover E[Y|X] even if the true conditional distribution is multimodal.
Gaussian misspecification is therefore not proof of a suboptimal point mean.
Finite representation, joint variance/mean optimization, regularization and
limited observations can nevertheless make the training objective matter.

## Different levels of change

- Distribution assumptions: diagonal Gaussian, correlated/low-rank trajectory
  Gaussian, mixtures or heavy-tailed likelihoods. Nonzero/unequal target affine
  scales must be handled consistently. Student-t concerns heavy tails; a mixture
  concerns distinct modes. Neither automatically improves pooled RMSE.
- State-space dynamics: latent physical state and interaction/mode evolve over
  physical time, z[t+1]=f(z[t],X)+process_noise; positions are observations of
  that state. Linear Gaussian variants lead to Kalman filtering; nonlinear,
  switching or learned stochastic variants have other inference algorithms.
  This is not synonymous with a state-space neural sequence backbone such as
  Mamba. A useful NFL hypothesis is a switching interaction mode, not smooth
  extrapolation alone.
- Differentiable planning: infer latent intent and predict paths as solutions
  of a learned objective over motion, selected neighbors, boundary and event
  context. Gradients pass through the solver. Ball landing is allowed context,
  not an imposed endpoint for every defender. Unknown utility, absent intent
  labels and noncooperative behavior are substantial model risks.
- Generative distribution learning: conditional diffusion and conditional flow
  matching learn p(Y|X). Their samples must be converted to a point mean for the
  competition rather than selected using future truth.
- Bayesian inference: represent parameter/model uncertainty (epistemic) and/or
  latent dynamical uncertainty. It can coexist with Gaussian likelihoods or
  generative models. Trajectory-mode uncertainty is not automatically parameter
  uncertainty. Ordinary seed ensembles are not a verified Bayesian posterior.

## Prioritized generative experiment

Conditional flow matching is a useful independent algorithm candidate. Encode
the observed play once and learn a vector field transporting noise to a joint
future trajectory representation. Low-dimensional path coefficients are an
optional controlled representation, not a guaranteed superior choice. Separate
physical trajectory time t from transport/noise time s in every equation and
implementation. A Gaussian base-noise distribution does not impose a Gaussian
output trajectory distribution after a nonlinear transport.

Compare a compact conditional flow to a conditional denoising diffusion model
with the same observations, trajectory representation, supervised player keys,
encoder capacity and evaluation metric. Full-sequence future generation can
jointly express time/player correlations without requiring observed future
tokens. Missing labels for context players cannot be treated as zeros or clean
supervision; define observed-coordinate masks and the generative objective for
the labelled marginal explicitly before coding.

Inference outputs the mean of a predeclared number of conditional samples.
Even for a correct model, K independent samples add Monte Carlo variance
Cov(Y|X)/K to the estimated conditional mean; increasing realism or best-of-K
accuracy does not prove improved single-output RMSE. Measure mean convergence
and cost separately, without selecting samples against validation truth.
Distilling the conditional mean may lower serving cost later; distillation alone
does not establish a new forecasting mechanism.

Diffusion Forcing independently varies token noise levels in a causal sequence
model. Its variable-horizon rollout and subsequence capabilities are relevant
to long sequential generation, but our fixed known observation boundary and
short <=48-frame forecast do not yet justify it over ordinary conditional
full-sequence diffusion. Unknown future never needs to be causally available
to the prediction encoder. Consider Diffusion Forcing only after an experiment
shows that variable boundaries/rollout training are the actual bottleneck.

## Acceptance and scientific scope

First keep a mean-regression anchor and test a correlated or multimodal output
under matched conditions. Then compare conditional flow and diffusion. Examine
single-output RMSE, horizon/role errors, calibration and sample-mean convergence;
separate extra history, external data, encoder and optimizer interventions.
Use multiple seeds/grouped games before claims of stability. The temporal
validation has already been inspected; private scoring remains separate.

Novelty requires a focused mechanism or learning formulation justified by
football interactions or partial supervision, not merely substituting an
existing generative algorithm. No probability of beating the winning ensemble
is established by these proposals. Current GPU unavailability permits literature,
CPU objective/mask tests and reproducibility design only; no full generated
trajectory model has been trained in this phase.

## Verified primary references

Fetched arXiv abstracts on 2026-11-25 (HTTP200, title/abstract verified):

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747):
  simulation-free conditional vector-field training for continuous normalizing
  flows; Gaussian probability paths include diffusion paths, and other transport
  paths are possible. ImageNet evidence is not NFL forecasting evidence.
- Chen et al., [Diffusion Forcing: Next-token Prediction Meets Full-Sequence
  Diffusion](https://arxiv.org/abs/2407.01392): independently noised tokens,
  causal variable-length generation and subsequence likelihood lower bounds.
- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239):
  iterative denoising probabilistic generation and its training objective.
