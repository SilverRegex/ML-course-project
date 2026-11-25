# Compact trajectory architectures: hypotheses before implementation

Current priority ledger: `research_priorities.md`. These original mechanisms
remain active alongside newer algorithm proposals and engineering integration.
The below pre-implementation freeze refers to the earlier comparison stage;
the selective CNN/late-pool implementation is now preserved and awaits full
training when GPU work is authorized.

Research sidecar, 2026-11-25, on `codex/leading-methods-study`. The objective is
stronger forecasting with fewer mechanisms that are easier to understand and
verify. **Elegance** means shared small encoders, explicit masking, appropriate
symmetry, interpretable interaction routes, and efficient training/inference.
It does not mean the fewest parameters at any cost. These are untested local
design proposals, not claims of guaranteed gains or publication originality.
Keep current models/tests frozen. Implement nothing until the coordinating
agent completes the comparative analysis and chooses a hypothesis to test.

## What the existing mechanisms actually establish

Read sources: [champion](../src/nfl_champion.py),
[target interaction](../src/nfl_target_interaction.py),
[spatiotemporal](../src/nfl_spatiotemporal.py),
[coarse-to-fine](../src/nfl_coarse_to_fine.py), their reconstruction notes,
[common adapter](../src/nfl_leading_dataset.py), and
[leading-method protocol](leading_methods_protocol.md). The mechanisms below
are code observations, not explanations of measured score differences.

| Model | Useful structure | Unresolved design question |
|---|---|---|
| Champion | Depthwise temporal convolutions compress history; three player-attention layers; shared forecast decoder. | Is repeated latent interaction needed after history compression? Training BatchNorm includes padded slots; ordinary x/y channels do not guarantee geometric equivariance. |
| Target interaction | Four GRU/player-attention pairs; ball node; final target-specific Entmax pool; cumulative increments. | Does final sparsity identify interactions, or merely summarize information already mixed by four dense spatial passes? A sparse final pool does not make the entire model sparse. |
| Spatiotemporal | Two temporal/player-attention pairs; per-head physical/team biases; input-time channels mapped to horizon channels; cumulative increments. | Geometry biases alter attention weights, but arbitrary latent values and coordinate heads remain non-equivariant. Is geometry as an output vector more useful than geometry as a score? |
| Coarse-to-fine | GRU; gated, relative-geometry neighbor context at each frame; temporal pool; four anchored trajectory resolutions. | Can one sparse interaction at the observation boundary and one small anchored curve replace repeated context and four refinements? Separate uncertainty heads are not explicitly coupled to curve difficulty. |

The running configurations in
`out/neural/leading_round_20261125/runs/*/conditions.json` report the following
parameter counts. Conditions: champion retains its exact default architecture;
alternatives use width 128 and their default module depths, horizon 48. All
use 12,544 training plays / 498,849 original target rows and 1,559 validation
plays / 62,758 target rows, seed 0 and the common 120-pass protocol.

| Running architecture | Parameters |
|---|---:|
| Champion | 5,005,452 |
| Target interaction | 1,400,109 |
| Spatiotemporal | 818,916 |
| Coarse-to-fine | 481,854 |

Only conditions/plan metadata were used here; no interim score ranking is
inferred. Early passes, pre-EMA scores, different convergence rates, and
selected checkpoints cannot establish which mechanism generalizes best.

## Complementary, falsifiable hypotheses

**Physical vector messages may use geometry more directly.** All three
reconstructions contain relative geometry, but none guarantees equivariant
physical predictions. If the important signal is an approaching defender or a
ball-relative turn, invariant scalar gates multiplying physical vectors may
transfer better across orientations than an unconstrained x/y MLP. This is
falsified if symmetry compliance improves but held-out accuracy or turning
behavior degrades against a matched-capacity unconstrained control.

**Selection and trajectory shape may need fewer stages.** Target pooling
offers selective context; anchored coarse paths offer a simple temporal prior.
These are complementary axes, not evidence that all encoders should be merged.
A single sparse target pool with an explicit no-interaction option, followed by
one anchored curve, may preserve useful context while reducing drift and memory.
Failure on sharp cuts or long-horizon residuals would reject the coarse prior;
failure only without dense spatial passes would reject the late-selection idea.

**Uncertainty may need structural regularization before more interaction.**
Every model predicts a separate variance at each horizon. Gaussian NLL has mean
gradient `(prediction-target)/variance`, so variance changes which targets
drive fitting. A small, smooth, context-dependent variance schedule may improve
calibration or stabilize fitting without enlarging the trajectory encoder.
Calibration improvement alone does not establish a stronger point predictor;
an RMSE gain must be shown independently. This is a separate hypothesis from
geometry and sparsity and must not silently change the common loss.

## Shared task restrictions and notation

Let `i` denote a player and `j` a different observed player, `t <= 0` an observed
time, and `tau = 0.1*h` seconds the requested forecast frame `h`. At the last
observed time, `p_i` is position in yards, `v_i` velocity in yards/second,
`o_i` the x/y unit body-orientation vector, and `b` the supplied ball landing
point. Player and history masks use True for valid. All proposed paths satisfy
`d_i(0)=0` for displacement `d`; absolute predictions are `p_i+d_i(tau)`.

Only officially supplied pre-boundary history, roles/static metadata, landing
point and forecast horizon may enter forward. **Ball landing is officially
given**, so using it is allowed; inferred catch outcome, future player
positions, future player velocities, future masks and labels are not inputs.
The landing point is context, not an endpoint constraint for every player.
Targets may supervise a loss after forward. No external seasons, pseudo-labels,
test-time training, ensemble or augmentation change is included initially.

Raw NFL heading `theta` is clockwise from +y: velocity is
`s*(sin(theta),cos(theta))`, and orientation uses the same x/y convention.
The pinned adapter first converts angles to mathematical orientation; its
physical side tensors are already canonical x/y. Do not convert them again.
Transform positions, velocity/orientation vectors, ball and target geometry
together under left-play canonicalization, rotation, reflection and shifting.
Keep actual time gaps if masked internal frames occur; compaction alone must
not imply that two separated observations are adjacent in physical time.

Mask inputs before differences, norms, normalization or projection. Pair masks
require both endpoints observed; self edges are excluded from neighbor context.
An empty neighbor set produces zero context; empty attention rows use a finite
null/dummy route and erase invalid queries. Singleton/short-history and poisoned
NaN/Inf padding must have finite outputs/gradients. Never invent player IDs or
slot embeddings. Permuting all player tensors must permute physical outputs.

Build geometric constraints in **physical yards**: archived x/y target scales
are different and their means are nonzero. Normalize displacement only once,
`mean=(d-target_mean)/target_std`; never accumulate centered targets. For a
covariance `Sigma` in square yards, normalized covariance is
`S^-1 Sigma S^-1`, where `S=diag(target_std)`. Archive statistics have unknown
fitting provenance; no proposal calls them training-only estimates. Any newly
estimated feature statistics must use training folds only.

## Candidate 1: relative scalar gates with vector motion messages

Test the symmetry hypothesis alone. Use one shared two-layer, width-96 GRU
over approximately 32 invariant scalar history features: speed, time gaps,
dot products of displacements/velocities/orientations, relative ball distance,
roles and allowed horizon metadata. Compute features from masked physical
vectors, rather than feeding standardized x/y to the invariant branch. Retain
simple observed vector summaries separately. There is no player Transformer.

Define `r_ij=p_j-p_i`, `u_ij=v_j-v_i`. An edge MLP takes scalar states `z_i,z_j`
and invariant features such as `||r||^2`, `r dot u`, `||u||^2`, facing dot
products and team relation. It returns a score and scalar coefficients. One
masked softmax pool supplies vector messages in yards:

```text
alpha_ij = masked_softmax_j(score(z_i,z_j,invariants_ij))
M_position_i = sum_j alpha_ij * a_ij * r_ij
M_velocity_i = sum_j alpha_ij * c_ij * tau0 * u_ij
tau0 = 1 second; L = 1 yard
d_i(tau) = tau*v_i + (tau/tau_max)^2 * sum_k q_ik(tau)*V_ik
V_i = [tau0*v_i, L*o_i, b-p_i, M_position_i, M_velocity_i]
```

The shared decoder predicts five scalar coefficients `q` from invariant context
and scalar time, with bounded coefficients if needed for stability. The anchor
and initial velocity are explicit; whether anchoring the initial derivative is
too restrictive must be tested. Do not extrapolate observed acceleration as a
hard constraint. First prototype uses dense eligible neighbors; sparsity is not
added until the vector-message hypothesis is resolved.

If a scene transforms as `p -> R*p+a`, `v,o -> R*v,R*o`, `b -> R*b+a` for an
orthogonal `R`, invariants/weights are unchanged and `d -> R*d`. Thus physical
predictions transform equivariantly, including reflection; using an unpaired
signed cross product as a scalar would break reflection equivariance. Field
boundaries are real geometry, so NFL distributions are not freely rotation
invariant. Initially the local vector branch omits absolute boundary features;
later boundary vectors must transform with the field too. Compare that omission
separately before claiming task-level symmetry. Diagonal learned x/y variances
are not rotation-equivariant: use isotropic physical variance for the first
symmetry test, held fixed across its comparator, and make no full-distribution
equivariance claim for a later diagonal-head variant.

**Budget:** about 0.12–0.18 million trainable parameters, width 96, one edge MLP
with hidden width 64 and one small time-conditioned coefficient decoder; the
GRU alone is about 93,312 parameters for input width 32. Pair tensors contain
only invariant scalars/vector bases, not a hidden-width tensor per edge.
History encoding is `O(B*P*T*d^2)`; boundary interaction is `O(B*P^2*d)`;
decoding is `O(B*P*H*d)`. These are estimates, not measured speed or memory.

**One-factor controls:** vector messages versus invariant-score/unconstrained
two-coordinate messages at matched input access and parameter budget; then
learned interaction versus zero interaction with the same velocity-anchored
decoder; then derivative anchoring versus only position anchoring. All use the
same variance representation/loss. Check transformed physical predictions,
turning errors, near-opponent interventions, and role/horizon errors. An
attention weight is a diagnostic, not a causal explanation by itself.

## Candidate 2: sparse target context with one anchored coarse curve

Test selection and temporal structure without importing all spatial encoders.
Use a shared two-layer width-96 per-player GRU, one target query against last
observed player states, and a single six-future-knot curve head. Ball-relative
features enter the target context directly, without a second ball-node route.
No repeated player attention, four-level hierarchy or learned trajectory
sampling is present. A null context token has fixed zero value and a shared
learned scalar score; it can absorb attention mass when neighbors are unhelpful.

With eligible neighbors plus the null option `E_i`, use alpha-1.5 Entmax:

```text
w_i = argmax_{w >= 0, sum_E w=1} [sum_j w_j*s_ij + H_alpha(w)]
H_alpha(w) = (1-sum_j w_j^alpha)/(alpha*(alpha-1)); alpha=1.5
c_i = sum_{j != null} w_ij * value(z_j, relative_geometry_ij)
knot_i0 = 0; knot_ik = curve_head(z_i,c_i,b-p_i)_k, k=1..6
d_i(tau) = linear_interpolation(knots_i, fixed_physical_knot_times, tau)
```

The null probability supplies a gate without a separate sigmoid fusion network.
One convex distribution chooses neighbors; six knots describe the path. Use
fixed interpolation matrices so forward/backward remain deterministic on CUDA.
Do not compute a target-by-neighbor hidden-width concatenation; project scalar
states once and contract compact pair geometry, as in the current factorized
coarse model. This candidate preserves player permutation but does not promise
rotation equivariance. Knot count is fixed before testing, not tuned repeatedly
against the existing temporal validation split.

**Budget:** approximately 0.14–0.20 million parameters, width 96; two-layer GRU
with ten input features about 86,976 parameters, three width-96 query/key/value
projections about 27,936, plus static, six-knot and shared auxiliary/variance
heads. Six knots are a local proposal, not an author constant. Only boundary
pair scores `O(B*P^2*d)` remain after history encoding; no `T` multiplier on
spatial attention. Exact zero attention does not automatically speed dense
kernels, so claim selectivity before claiming sparse execution savings.

**One-factor controls:** Entmax versus softmax with the same null token and
scores; learned null score versus null disabled with the same neighbor pool;
six-knot interpolation versus a single full-resolution anchored head, with
capacity reported/matched by head widths; boundary pool versus per-frame pool
using the same shared GRU. Compare long-horizon drift and sharp-turn residuals,
support size and null mass by role, and neighbor removal versus sham removal.
The release anchor remains zero in every decoder control.

## Candidate 3: compact mean curve with adaptive smooth uncertainty

Test uncertainty separately from geometry/sparsity. A two-layer width-64 GRU,
one ordinary player-attention pool and one six-knot anchored mean head produce
the trajectory. Use no hierarchy, Entmax or learned physical attention bias.
Primary uncertainty is an isotropic physical variance schedule conditioned on
player context and scalar forecast time. A six-coefficient variance head can
adapt its shape smoothly without an independent latent forecast branch:

```text
rho_i(tau) = sum_k B_k(tau)*a_ik
s_i^2(tau) = variance_floor_yards2 + softplus(rho_i(tau))
Sigma_i(tau) = s_i^2(tau)*I_2
variance_normalized_ic(tau) = s_i^2(tau)/target_std_c^2
L_ic = 0.5*[log(variance_ic) + error_ic^2/variance_ic]
```

`B_k` are fixed piecewise-linear basis functions; coefficients depend only on
observed context. Adaptive means input-dependent variance, not a calibrated
estimate of epistemic/model uncertainty. Positivity is enforced, but monotonic
growth is **not** assumed: given landing context, uncertainty can contract near
a known event. With the common normalized variance floor `f=0.001`, choose
physical floor `f*max(target_std^2)` so every normalized coordinate variance is
strictly above `f`. The unchanged raw-logit API can encode a desired normalized
variance `v` as `inverse_softplus(v-f)`, evaluated stably; the desired variance
must exceed `f`. This is an eventual implementation detail, not a loss change.

**Budget:** about 0.07–0.12 million parameters at width 64. The two-layer GRU
with ten inputs is about 39,936 parameters; one width-64 attention block without
a large feedforward is about 16,640, plus context/curve and small variance/
auxiliary heads. The final assembled count must be recorded. The six variance
coefficients replace a separate trajectory-length confidence branch; compute
fixed basis weights once and evaluate in `O(B*P*H*6)` after encoding.

**One-factor controls:** input-dependent schedule versus horizon-only schedule
at identical mean architecture; smooth basis versus unrestricted per-horizon
variance from the same context; isotropic physical variance versus independent
x/y schedules (a distribution-family control, not symmetry proof). First compare
with common GNLL unchanged. Only if final diagnostics show high-variance samples
receiving weak mean updates, test detached-variance beta-NLL as a **separate
objective-only** experiment, holding the mean/variance architecture fixed:
`L_beta=stop_gradient(v^beta)*L`, with `beta=0` as the control. Keep coordinate
counts and all weights explicit; never apply the variance weight twice.
The cited paper motivates this check, not a claim that our models have its
failure mode. Record RMSE alongside coverage, residual/variance calibration and
NLL in common physical units; variance inflation can improve an objective while
mean accuracy stagnates. Freeze the mean path for an additional calibration-only
fit to distinguish prediction changes from uncertainty fitting.

## Comparative decision and evidence needed

All first candidates retain the shared four auxiliary output channels and
`0.2*primary + 0.8*auxiliary` objective unless testing a separately named loss
control. No new velocity penalty, Cauchy loss, sampling or extra auxiliary task
is bundled with an architecture. Nominal budgets above are hand-derived from
`Linear`, GRU and head dimensions, not measured implementations. For a two-layer
PyTorch-style GRU, use `3*d*f+3*d^2+6*d` for layer one and `6*d^2+6*d` for layer
two; `Linear(a,b)` contributes `a*b+b`. Final counts include every active head
and exclude nontrainable interpolation bases. Compare both a compact budget
and a width-adjusted baseline; fewer parameters are not evidence of a better
inductive bias.

| Candidate | Main question | Main failure risk | Elegance criterion |
|---|---|---|---|
| Relative vector messages | Does geometric structure transfer through physical output vectors? | Restrictive vector basis or missing field-boundary context underfits. | One invariant gate and a physical vector sum, exact mask/symmetry tests. |
| Sparse anchored curve | Can late selection and a small path replace repeated dense context/refinement? | Pool loses interaction history; coarse knots miss cuts. | One null-aware pool, one anchored interpolation, small pair tensors. |
| Smooth adaptive uncertainty | Can a simpler confidence model improve fitting/calibration? | Variance hides mean errors; isotropy limits uncertainty shape. | Shared small encoder and an inspectable variance schedule. |

Wait for completed checkpoint comparisons, identical raw-key/target alignment,
whole-game paired error differences, role/horizon slices and controlled
mechanism removals. Analyze complementary residuals only after completion:
low residual correlation can motivate another hypothesis but does not establish
that combining components will help. The already-inspected weeks 17–18 split
selects models; repeated seed/fold or reserved-data confirmation is required
before a stability claim. Match splits, masks, feature access, augmentation
draws, passes/update counts, EMA, precision and checkpoint-selection rules.
Measure median/p95 per-play inference latency, training wall time, peak memory,
and parameter count at the same batch, player/horizon distributions and device.

Prefer the first candidate whose final diagnostics directly support its
hypothesis. If there is no clear support, start with the sparse anchored curve
as a simplicity comparison, not as a predicted winner. Promote a design only
if it improves accuracy reproducibly or meets a predeclared accuracy/efficiency
tradeoff while reducing mechanisms. No combination of all three is authorized
by this note. The coordinating agent owns final comparative analysis, model
selection, implementation scheduling and training.

## Relevant papers and exact mechanism provenance

1. Satorras, Hoogeboom and Welling (ICML 2021),
   [E(n) Equivariant Graph Neural Networks](https://proceedings.mlr.press/v139/satorras21a.html),
   [paper](https://proceedings.mlr.press/v139/satorras21a/satorras21a.pdf),
   [verified equation text](https://ar5iv.labs.arxiv.org/html/2102.09844).
   Equations 3–4 use invariant edge messages
   `m_ij=phi_e(h_i,h_j,||x_i-x_j||^2,a_ij)` and coordinate update
   `x_i'=x_i+C*sum_{j!=i}(x_i-x_j)*phi_x(m_ij)`. Candidate 1 borrows the scalar
   weight times relative vector principle and adds observed velocity/orientation
   bases; it is not the paper's model or a new theorem about NFL performance.
2. Peters, Niculae and Martins (ACL 2019),
   [Sparse Sequence-to-Sequence Models](https://aclanthology.org/P19-1146/),
   [paper](https://aclanthology.org/P19-1146.pdf),
   [verified equation text](https://ar5iv.labs.arxiv.org/html/1905.05702).
   Alpha-Entmax maximizes a linear score plus Tsallis entropy over a simplex;
   the formula above uses their entropy normalization for `alpha>1`.
   Alpha 1.5 and a null token are explicit local choices. Sparse language-model
   alignments are motivation, not evidence of a football accuracy gain.
3. Seitzer, Tavakoli, Antic and Martius (ICLR 2022),
   [On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks](https://arxiv.org/abs/2203.09168),
   [authors' explanation and implementation](https://martius-lab.github.io/research/beta-nll/),
   [code](https://github.com/martius-lab/beta-nll).
   Their implementation multiplies per-point Gaussian NLL by
   `variance.detach()**beta`. It motivates examining the variance-weighted
   optimization effect; beta-NLL is reserved for an objective-only control.

Citation verification completed on 2026-11-25: publication pages and PDF links
were reachable; EGNN equations 3–4 and Entmax entropy equation 9 were checked
against the linked paper HTML, and detached-variance weighting against the
authors' displayed beta-NLL implementation. No paper's reported benchmark
numbers are transferred to this task, and no new training/GPU work was run.
