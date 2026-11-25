# Conditional distribution controls

Scientific status: these files implement four research hypotheses and bounded
CPU correctness checks, including one optimizer update per family on two cached
training plays. No full training, validation RMSE, held-out likelihood,
calibration measurement or improvement result exists for them. They
do not establish a novel method. Their role is to test distribution assumptions
under the uncertainty research direction without displacing the dynamic,
geometric or engineering directions in `research_priorities.md`.

## Files and integration API

- `src/nfl_probabilistic.py`: `ProbabilisticTrajectoryModel`,
  `probabilistic_objective`, and analytic low-rank/mixture likelihood helpers.
- `tests/test_probabilistic.py`: synthetic CPU implementation checks, one tiny
  synthetic optimizer step, and opt-in existing-cache checks for all four heads.
  These are mathematical and software evidence only.
- `research/implementation_phase/probabilistic_acceptance.json`: historical CPU
  acceptance commands, outcomes, source SHA-256 hashes and parameter counts.
  The optional-encoder iteration is recorded separately below.
- `logs/reproduction/implementation_probabilistic_tests.log`: all test attempts.
- `tests/.tmp/implementation_probabilistic`: bounded pytest cache and XML report.

```python
from nfl_probabilistic import ProbabilisticTrajectoryModel, probabilistic_objective

model = ProbabilisticTrajectoryModel(
    hidden_dim=128, horizon=48, distribution='low_rank_gaussian', rank=4,
)
output = model(observation_batch)
losses = probabilistic_objective(output, training_batch)
losses['loss'].backward()
```

The constructor accepts `distribution` equal to `diagonal_gaussian`,
`low_rank_gaussian`, `student_t` or `mixture`; defaults are diagonal Gaussian,
rank 4, three components, `min_variance=1e-3`, `student_df_margin=0.01`, four
attention heads, and spatial attention enabled. Rank must lie in 1..4.

Forward filters inputs through the common `observation_inputs` and uses the
shared `ObservedPlayEncoder` by default (`encoder_kind='gru'`). The optional
`encoder_kind='champion'` uses `ChampionObservationEncoder` from the
coordinator-owned `src/nfl_champion_context.py`. Select the paired champion
configuration explicitly as follows; changing encoder kind alone does not
change the constructor's existing hidden-width/head defaults.

```python
model = ProbabilisticTrajectoryModel(
    hidden_dim=256, heads=8, encoder_kind='champion',
    distribution='low_rank_gaussian', rank=4,
)
```

That shared encoder retains the champion's source CNN stems, merge and three
player Transformer layers (feature multiplier 64, dropout 0.05). The probability
model adds no spatial attention around its context. It returns `history=None`:
the temporal CNN compresses history and does not provide causal per-frame
states. This model uses `context` and `active` only, and fabricates no history.
Finite masked source padding remains numerically present in the encoder's
CNN/BatchNorm; its input gradients are detached, and nonfinite padding is
sanitized. Champion training is therefore not independent of finite padding,
and its dropout consumes RNG during training. The original deterministic GRU
forward claim below applies to the GRU scaffold. Champion label-access and
paired-output checks use evaluation mode, where dropout is disabled.

Dynamic/static inputs and all required physical
geometry/masks/scales follow `exploration_implementation_contract.md`. This
pair of encoders uses dynamic/static histories and player attention;
additional physical geometry is validated by the common helper but is not an
extra learned conditioning path. There is no player identity embedding, so
player permutation equivariance is retained.

Optional `forecast_horizon[B]` and `requested_player_mask[B,P]` must be supplied
together. Their absence requests every active player for full forecast
capacity. A supplied request is validated by the shared `request_mask`. Missing
label players remain observation context, while unrequested coordinates are
zeroed in returned outputs. Forward never reads `target` or `target_mask`.

All variants return `mean/raw_variance/variance[B,P,H,2]`,
`auxiliary_mean/auxiliary_raw_variance[B,P,H,4]`, `forecast_mask[B,P,H]`, and
explicit metadata. `auxiliary_placeholders=True` declares both auxiliary
tensors as untrained zeros. The extra `variance` is the true marginal variance
of the represented distribution, while `raw_variance` encodes it as
`softplus(raw_variance) + min_variance`. Neither structured head should be
trained with an ordinary diagonal Gaussian loss: `probabilistic_objective`
uses the distribution fields below. In Student t forward, degrees of freedom
and marginal-variance arithmetic are float64 to preserve a strict gap above 2;
the common mean remains in the input model precision. Source centers/scales in
the returned metadata are snapshots, so the objective detects even in-place
changes to the input scale tensors after forward.

`probabilistic_objective(output, batch, *, mean_mse_weight=0.0,
likelihood_space='normalized', mean_mse_space='normalized',
include_normalizing_constant=True, min_variance=None)` returns only named
scalars: `loss`, `likelihood_nll`, `normalized_nll`, `physical_nll`,
`log_jacobian`, `mean_mse`, `mean_mse_term`, `mean_mse_weight`,
`valid_coordinate_count`, `valid_player_trajectory_count`, and
`includes_normalizing_constant`. The optional floor must equal the model
floor. Labels are consumed only here. The label mask must exactly match both
the explicit inference request (or documented full-capacity fallback) and the
forward mask; sparse or inconsistent supervision fails immediately. Such
layouts require a coordinator-owned request/API change, not silent worker
inference from targets.

The existing shared dataset supplies a compatible explicit request layout,
including coherent source training augmentation. This worker changed no shared
adapter, runner, launcher or registry. Coordinator integration must dispatch to
`probabilistic_objective` for every distribution; a shared Gaussian/Huber
objective does not implement the structured likelihoods. The coordinator has
confirmed that the shared trainer explicitly passes `mean_mse_space='physical'`
for the declared yard-MSE combination. Direct calls retain normalized MSE as
the default, so record the space whenever enabling the optional mean penalty.
Expose `likelihood_space` if physical density should drive training; the fixed
Jacobian already remains available in diagnostics.

## Matched scaffold and conditional means

Within either encoder configuration, every family shares the same observation
encoder, decoder, future time input and two-channel base physical mean head.
Switching from the compact GRU to the champion encoder changes representation
and capacity, so compare distributions within each encoder before assessing
transfer between them. Decoder time is the physical
forecast time `(frame_index + 1) / 10` seconds. There is no sampling clock, no
future label input, and no sampling needed to compute a mean or a likelihood.
The source-normalized point forecast is the analytic conditional mean:

```text
normalized_mean = (physical_displacement_mean - source_center) / source_std
```

The source center is applied once. Normalized targets are the existing dataset
targets; no new source statistics are fitted. Fixed nonzero centers and
anisotropic positive scales are checked explicitly. Recover physical yard
displacement with `mean * target_std + target_mean`, then add the observed
anchor using the existing adapter.

The mixture adds component mean offsets to the shared base physical mean before
normalizing. Its evaluated mean is the probability-weighted component mean,
including modes with small probability. It never returns an argmax mode, a
sample, or the component closest to the target. A single Gaussian already has
enough output form to represent a conditional mean; mixture learning does not
automatically improve pooled RMSE. Component capacity and likelihood learning
can change optimization and must be controlled empirically.

Actual trainable parameter counts at hidden width 128, forecast capacity 48,
four heads, spatial attention, rank 4 and three components:

| Distribution | Common encoder/decoder/base mean | Additional distribution heads | Total |
|---|---:|---:|---:|
| Diagonal Gaussian | 201,986 | 258 | 202,244 |
| Low-rank Gaussian | 201,986 | 1,290 | 203,276 |
| Student t | 201,986 | 516 | 202,502 |
| Mixture | 201,986 | 1,935 | 203,921 |

`model.parameter_counts()` reports disjoint `encoder`, `mean`, and
`distribution` counts summing to `total`. `mean` includes the common decoder,
base mean head, and any mixture component-mean offsets. Separate
`mean_decoder`, `base_mean_head`, and `component_mean_head` expose that addition.
`distribution` includes variance/scale/covariance/degrees-of-freedom heads and
the mixture logits. Mixture logits also affect its conditional mean, so this
parameter accounting is not a claim that they influence uncertainty alone.
The retained `common_encoder_decoder_mean` and `distribution_heads` keys have
their original meanings; the latter includes mixture mean offsets.

Paired capacities with forecast capacity 48, spatial attention, rank 4, and
three mixture components; GRU uses width 128/four heads and champion uses width
256/eight heads:

| Encoder | Distribution | Encoder parameters | Mean decoder and heads | Distribution parameters | Total |
|---|---|---:|---:|---:|---:|
| GRU | Diagonal Gaussian | 168,576 | 33,410 | 258 | 202,244 |
| GRU | Low-rank Gaussian | 168,576 | 33,410 | 1,290 | 203,276 |
| GRU | Student t | 168,576 | 33,410 | 516 | 202,502 |
| GRU | Mixture | 168,576 | 34,184 | 1,161 | 203,921 |
| Champion | Diagonal Gaussian | 4,597,760 | 132,354 | 514 | 4,730,628 |
| Champion | Low-rank Gaussian | 4,597,760 | 132,354 | 2,570 | 4,732,684 |
| Champion | Student t | 4,597,760 | 132,354 | 1,028 | 4,731,142 |
| Champion | Mixture | 4,597,760 | 133,896 | 2,313 | 4,733,969 |

The mixture adds 774 component-mean parameters on the GRU scaffold and 1,542
on the champion scaffold. Equal encoder capacity is not equal total capacity.
Later comparisons need a matched point-regression control and must report this
difference. Reusing the champion encoder with this time-conditioned decoder
does not reproduce the complete champion forecast architecture or imply a
pretrained checkpoint. All copied-parameter tests transfer live initialized
modules and buffers; no checkpoints are read.

## Distribution definitions and masking

Diagonal Gaussian uses normalized variance `softplus(raw) + 1e-3` independently
for each x/y coordinate and future time. The prior
`nfl_losses.trajectory_loss(kind='gnll', auxiliary_weight=0)` uses the same floor
but omits `0.5*log(2*pi)` per coordinate. Full likelihood includes that constant
by default; `include_normalizing_constant=False` gives prior GNLL parity within
float32 reference precision. Objective arithmetic itself is float64.

Low-rank Gaussian uses a full vector of `2H` future coordinates for each player
(time-major x,y), covariance `D + U U^T`, positive diagonal `D`, and at most four
columns in `U`. Its extra fields are `diagonal_raw_variance[B,P,H,2]` and
`covariance_factor[B,P,2H,R]`. Marginal output variance is `diag(D) + rownorm(U)^2`.
This correlates future times and x/y within one player's trajectory; it is not
a full cross-player joint covariance. Player contexts interact in the encoder,
but players' residual trajectories factorize given that context.

For each valid player trajectory, valid coordinates are selected from `D`, `U`,
mean and target **before** forming `I + U^T D^-1 U`. This computes the marginal
distribution of the observed subvector. Keeping the full capacitance matrix,
or conditioning on unobserved coordinates, yields a different density.
Thin QR of the augmented matrix `[D^-1/2 U; I]` produces a rank-sized triangular
factor whose Gram matrix is `I + U^T D^-1 U`. This supplies the same Cholesky
determinant algebra without directly forming that Gram matrix: large redundant
columns otherwise erase its identity term in floating point and can make a
mathematically positive-definite Cholesky fail. The augmented least-squares
solve through QR computes the Woodbury latent variable. The quadratic is
evaluated as
`sum((error-U*latent)^2/D) + sum(latent^2)` with
`latent=(I+U^T D^-1 U)^-1 U^T D^-1 error`, avoiding subtractive cancellation.
This is exact algebra without an added jitter approximation or a dense
`2H`-by-`2H` covariance. Analytic compound-symmetry tests check values and
gradients for rank 2/4 redundant columns of magnitude `1e8`. Total joint
negative log likelihood is divided by the **coordinate count**, separately
recorded from the number of player trajectories.

Student t is independent per future coordinate. Extra fields are
`raw_scale_squared`, `scale_squared`, and `degrees_of_freedom[B,P,H,2]`.
`scale_squared=softplus(raw)+1e-3` is not variance: finite variance is
`scale_squared * df/(df-2)`. The model enforces
`df=2+student_df_margin+softplus(raw_df)` in float64; the objective rejects df
at or below 2. The heavy-tail likelihood computes
`log1p(error^2/(df*scale_squared))` through stable log-space softplus rather
than squaring extreme errors. Exact zero errors are handled before taking
logs. Above one million degrees of freedom, a gamma-ratio asymptotic with
error of order `df^-3` avoids cancellation and approaches the normal density.
The Student t normalizing constant depends on trainable df and cannot be
disabled.

Mixture component weights are `[B,P,K]` for the whole player trajectory;
component means/raw variances are `[B,P,K,H,2]`. Each component has diagonal
future-coordinate covariance. Masked coordinate log probabilities are summed
within each component, then combined with log weights using `logsumexp`.
Per-frame mixing would instead let the component change at every frame and is
a different hypothesis. Total marginal variance includes the within-component
variance and the variance of component means. Mixture assignments can induce
temporal dependence despite diagonal covariance within each component.
Component collapse, redundant components and nonidentifiable labeling remain
unresolved risks; there is no entropy penalty, mode balancing or selection of
the best component against a target.

All losses select valid coordinates before nonlinear parameter transforms and
target arithmetic. NaN/Inf padded observations are removed by the shared
encoder contract; padded prediction/distribution/label values never enter the
selected loss and have exact zero gradients in the tests. Nonfinite valid
values, impossible requests, inconsistent normalization metadata, empty
supervision and nonfinite objectives raise errors instead of being hidden.

## Density units and point-loss controls

Distribution parameters describe source-normalized displacement. For the
coordinate transform `physical = normalized * source_std + source_center`,
the physical negative log likelihood is:

```text
physical_nll = normalized_nll + sum_valid(log(source_std_coordinate)) / coordinate_count
```

Each valid frame includes x and y, so the recorded average Jacobian is
`mean(log(source_std))`. It is included in `physical_nll` even when optimizing
normalized likelihood. The two spaces have identical parameter gradients for
fixed source scales. Independent physical-density tests scale diagonal
variance by `std^2`, factor rows by `std`, Student t scales by `std`, and mixture
means/variances by the same transform; the resulting likelihoods agree.

Default training is likelihood only, with explicit scalar zeros for the
optional mean MSE and its weight. A positive `mean_mse_weight` adds
`weight * mean_mse` using the same mask and coordinate denominator. Normalized
MSE preserves the existing source-scaling convention; `mean_mse_space='physical'`
uses squared yard errors with anisotropic scales and is the direct control for
physical pooled RMSE. No auxiliary likelihood or time weighting is added.
Huber-only training would provide no variance calibration evidence. These
heads currently provide no empirical calibration evidence under any objective.

## Acceptance evidence and limits

The final bounded suite checks default `B=1,P=22,history=20,H=48` shapes for all
four families; small double-precision dense Gaussian marginal value/gradient
parity; counterexamples to conditioning on missing coordinates and per-frame
mixtures; mixture mean and joint likelihood; Student t value/gradient parity,
valid df, heavy tails, large-df limit and scale/variance distinction; prior
GNLL floor/constant parity; direct physical density transforms; finite positive
variance transforms; poisoned padding with zero gradients; source scale and
request mismatch errors; player permutation; label-access rejection; unchanged
CPU RNG on forward; deterministic repeated outputs; redundant large low-rank
factors; and identical physical/normalized density gradients for all families.

One synthetic optimizer step per suite invocation uses SGD at `lr=1e-3` with
`B=1,P=2,history=20,H=2,hidden=8,components=2`, mixture likelihood only, and
one CPU torch thread. It checks finite autograd and a changed mean parameter;
it is not an accuracy or convergence experiment. The acceptance record reports
suite reruns and their aggregate step count.

The final opt-in suite passed **90 tests, zero failures/skips**, in 6.935 seconds
with one CPU torch thread. Existing-cache checks use exactly the first two
lexicographically sorted training play IDs, `2023090700_1001` and
`2023090700_101`, from checksum-pinned `data/cache/leading_reference/data.pkl`.
The cache checksum is verified before deserialization and the archived source
and configuration are also checked. The shared source augmentation runs with
`train=True, seed=731, epoch=0`, yielding horizons 24/29, requested player counts
5/3, and 414 valid x/y coordinates across eight player trajectories. Every
family uses default hidden width 128, capacity 48, rank 4 or three components
where applicable, and one AdamW step at `lr=1e-4, weight_decay=0`. Physical
likelihood only is used, with explicit zero optional MSE weight. All model
gradients, parameters, and subsequent likelihoods are finite; both mean and
distribution heads update. Before/after likelihood diagnostics are retained
in acceptance JSON and are not a model ranking or generalization measurement.

Run that bounded acceptance from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD/tests/.tmp/implementation_probabilistic" \
NFL_PROBABILISTIC_CACHE_CHECKS=1 .venv-neural/bin/python -m pytest \
  tests/test_probabilistic.py -q \
  --override-ini cache_dir=tests/.tmp/implementation_probabilistic/pytest_cache \
  --override-ini junit_family=legacy \
  --basetemp=tests/.tmp/implementation_probabilistic/pytest_temp \
  --junitxml=tests/.tmp/implementation_probabilistic/continuation_junit.xml \
  >> logs/reproduction/implementation_probabilistic_tests.log 2>&1
```

Without `NFL_PROBABILISTIC_CACHE_CHECKS=1`, four cache checks are skipped and the
remaining suite uses synthetic data only. No cache rebuild, new data, checkpoint
changes, full training jobs, GPU queries, CUDA initialization, package
installation, submission, shared-file integration or Git mutations were
performed by this continuation.

The acceptance JSON is the authoritative record of exact commands, test
counts/failures, durations, tested source hashes and CPU environment. Initial
fixture failures are retained there and in the ordinary log; final success
does not erase them. Future trained controls should separately measure
game/seed variation, pooled physical RMSE, held-out proper likelihood,
calibration and costs before making any performance or uncertainty claim.

## Optional encoder iteration acceptance

Coordinator integration also permits an explicitly named `loss='physical_mse'`
mean-only control on this exact model, with `mean_mse_weight=0`. It retains the
same allocated mean/distribution heads, trains the physical mean and leaves
variance/distribution heads unused. This is separate from likelihood plus a
mean penalty. The old `loss='probabilistic'` recipes remain unchanged.

This local iteration follows `docs/research_iteration_protocol.md`. The active
remote first-round release remains immutable; this worker used no GPU, SSH,
Git commands or agents. Only the probability implementation, its tests and
this control note were edited. Historical acceptance JSON remains unchanged.

The following bounded synthetic-only CPU run passed **101 tests**, with four
existing-cache cases deselected, in **3.60 seconds**. It used `.venv-neural`,
PyTorch 2.6.0+cu124 with CPU execution, `CUDA_VISIBLE_DEVICES=''`, and one torch
thread inside tests. The original synthetic GRU mixture test performs one SGD
step at `lr=1e-3, hidden=8, B=1, P=2, H=2`; the four new champion distribution
tests each perform exactly one SGD step at `lr=1e-4, hidden=256, heads=8, B=1,
P=2, H=2`, normalized likelihood only. No data cache or checkpoint was loaded.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD/tests/.tmp/implementation_probabilistic" \
.venv-neural/bin/python -m pytest tests/test_probabilistic.py -q \
  -k 'not bounded_existing_cache' -p no:cacheprovider \
  --override-ini junit_family=legacy \
  --basetemp=tests/.tmp/implementation_probabilistic/encoder_iteration_temp \
  --junitxml=tests/.tmp/implementation_probabilistic/encoder_iteration_junit.xml
```

The console reported `101 passed, 4 deselected in 3.60s`. The XML was requested
by this command, but the shared `tests/.tmp` tree disappeared before artifact
inspection; that XML is not a preserved evidence file. The command and console
outcome above retain the local result without rerunning completed optimizer
steps. New assertions verify identical
default/explicit-GRU initialization and outputs for all families; copied common
encoder/decoder/base-mean parameters produce identical non-mixture means for
both encoders; a mixture's known weighted component offset changes its mean
by exactly that normalized offset, and zero offsets recover the common mean;
champion source modules have no extra decoder attention; guarded future labels
are never accessed; and all tiny update gradients and parameters remain finite.
These are implementation checks, with no forecasting improvement claim.

SHA-256 of sources in that run:

| File | SHA-256 |
|---|---|
| `src/nfl_probabilistic.py` | `6b44cb34736057f84d04a4135c70fc9c99d0582168d278b3a1fb4dc7b4f6e1f3` |
| `tests/test_probabilistic.py` | `7902252b6f9b0c853324c9ce5a321a75de80da2a82639ec15f75fd689ee11a90` |
| `src/nfl_champion_context.py` (shared dependency, not edited) | `ceea2a1e3033420c96378705d69c7547ada88256babb3c89c282eda105060b23` |
