# Conditional trajectory transport implementation

This file describes an untrained research candidate and bounded CPU correctness
checks. It provides no forecasting-score evidence, novel-method claim, calibrated
uncertainty, or demonstrated improvement over the regression controls. Its scope
follows `research_priorities.md` and `exploration_implementation_contract.md`.
The original uncertainty/conditional-mean direction remains the motivation;
changing the model family alone does not establish a better conditional mean.

## Files and coordinator integration

- `src/nfl_generative.py` exports the exact factory class
  `GenerativeTrajectoryModel`, task function `training_objective`, and analytic
  helper `ddim_step`.
- `tests/test_generative.py` contains synthetic analytic, masking, RNG,
  permutation, checkpoint and optimizer checks, plus opt-in existing-cache
  optimizer continuation checks.
- `research/implementation_phase/generative_acceptance.json` records the exact
  commands, source SHA-256 hashes, CPU environment and outcomes, including the
  first run's float64 tolerance failure.
- `logs/reproduction/implementation_generative_tests.log` retains the original
  test output; `implementation_generative_handoff_tests.log` and
  `implementation_generative_cache_checks.log` in the same directory retain
  continuation evidence. Checkpoints use a dedicated temporary-directory
  fixture under `tests/.tmp/implementation_generative`, independent of pytest's
  caller-chosen workspace base directory. JUnit output uses that directory too.

The coordinator owns registration, adapters, dataset metadata, trainer and
launcher integration. No shared module or existing source/data/checkpoint was
edited here. Required dataset fields are `forecast_horizon[B]` (integer in
`1..horizon`) and `requested_player_mask[B,P]` (boolean); missing metadata raises
an error. Every requested player must have valid observed history. Training
requires the explicit request-derived mask to equal `target_mask[B,P,H]`
exactly. This module never supplies metadata by inspecting labels. Requests with
holes or differing per-player horizons require a future shared contract change;
the current contract expresses one prefix horizon per play.

The existing `LeadingPlayDataset` supplies both request fields from source
request counts, and `leading_collate` retains normalization metadata as `[2]`.
The coordinator has repaired `ReferenceEma` to handle dictionary-valued root
and nested `_extra_state`; this module retains its sampler metadata rather
than removing checkpoint configuration to accommodate a tensor-only EMA loop.
The model now supports matching CPU or CUDA model/data devices. Shared integration must dispatch
`training_objective` with an isolated CPU generator and keep `forward` for
evaluation; its compatibility output fields cannot train the transport.
For Muon–AdamW, explicitly route `transport.output` to AdamW. Full trainer,
EMA and training-state acceptance remains coordinator-owned.

```python
from nfl_generative import GenerativeTrajectoryModel, training_objective
import torch

model = GenerativeTrajectoryModel(
    hidden_dim=128, horizon=48, algorithm='flow_matching',
    sample_count=8, sampling_steps=8,
)
training_generator = torch.Generator(device='cpu').manual_seed(101)
components = training_objective(model, batch, generator=training_generator)
components['loss'].backward()

sampling_generator = torch.Generator(device='cpu').manual_seed(202)
samples = model.sample(batch, num_samples=8, steps=8,
                       generator=sampling_generator)  # [K,B,P,H,2]
mean = model.predict_mean(batch, num_samples=8, steps=8,
                          generator=torch.Generator(device='cpu').manual_seed(202))
common_output = model(batch)  # fresh seed-0 local generator, declared K average
```

Use `algorithm='diffusion'` for the second implemented algorithm. Model methods
are `training_objective(batch, generator=...)`,
`sample(batch, num_samples=None, steps=None, generator=None, initial_noise=None)`,
`predict_mean(...)` with the same sampling arguments, and `forward(batch)`.
The module task function has signature
`training_objective(model, batch, generator=None)`. Loss components are `loss`
and either `flow_matching_loss` or `diffusion_loss`, all scalar tensors.

## Observation, conditioning and normalization

The model filters the batch using shared `observation_inputs`, validates the
known request using `request_mask`, then encodes context with the shared
`ObservedPlayEncoder`. That comparison scaffold uses source-normalized dynamic
features and static features with historical GRU and final player attention.
All observed players remain context, including those without future labels.
Canonical geometry is validated by the shared contract; this transport does not
add a separate geometry or ball encoder. It is not a champion-architecture clone.

The generated joint path grid is `[B,P,H,2]` with valid coordinates only for
requested players and their known frame prefixes. No unlabelled future player
receives a zero trajectory target. Gaussian noise is drawn only at requested
coordinates. Invalid supplied noise, observations and labels may contain NaN or
Inf and are zeroed before use; nonfinite valid values fail. Before every
transport step and every temporal/spatial block, invalid path features are
zeroed. Player attention masks invalid keys. Fully padded suffix frames receive
one zero placeholder key solely to avoid undefined all-key softmax; their
outputs are discarded.

Each transport call conditions on noisy normalized path, historical context,
physical future time `(frame_index + 1) * frame_seconds`, normalized transport
time, and known request duration. Default `frame_seconds=0.1` uses a 10 Hz clock;
the coordinator must configure a different physical frame period if needed.
Temporal convolutions mix neighboring future frames; spatial attention mixes
requested players at each frame. The two clocks are distinct: physical seconds
never stand in for flow/noise time. No player-index embedding is used.

Targets already follow `z=(displacement_yards-target_mean)/target_std`. Training
does not rescale or center them again. Samples and means use the same normalized
coordinates; recover valid physical displacement with
`mean * target_std + target_mean`. Invalid zeros are placeholders outside the
request, not physical zero displacements. Nonzero centers and anisotropic scales
are covered by analytic checks. The loss weights normalized coordinates equally;
this alone does not prove alignment with pooled RMSE in yards.

## Algorithms

For flow matching, draw one independent time `s ~ Uniform[0,1)` per play and
requested-coordinate noise `epsilon ~ N(0,I)`. Use the linear interpolation
`z_s=(1-s)*epsilon+s*truth` and supervised velocity `truth-epsilon`. Loss is the
sum of squared velocity errors divided by twice the count of valid
player/frame positions. Sampling starts from noise and uses explicit Euler with
`steps` uniform intervals from `s=0` to `s=1`. It performs no stochastic draws
after initialization. Integration error depends on the learned vector field
and chosen step count; eight steps is an implementation default, not a validated
accuracy setting.

For diffusion, `T=diffusion_steps` defaults to 1000 and
`beta_t=linspace(beta_start,beta_end,T)` defaults to `[0.0001,0.02]`.
`alpha_bar[0]=1` and `alpha_bar[t]=product_{j=1..t}(1-beta_j)`.
Construction enforces `0 < beta_start <= beta_end < 1` and rejects schedules
whose cumulative coefficients degenerate in float32. Buffers are constructed
in float64 and cast to the path dtype when used; the default net is float32.
One uniform integer `t` in `1..T` is drawn per play. Train epsilon prediction on
`z_t=sqrt(alpha_bar[t])*truth+sqrt(1-alpha_bar[t])*epsilon` with the same masked
coordinate MSE. The transport network receives `t/T`, independently of physical
future seconds.

Sampling uses deterministic DDIM with `eta=0`. Round a uniform descending index
grid from `T` to 0 into `steps+1` indices; require `1 <= steps <= T`. For each
pair `(t,previous)`, compute
`clean=(z_t-sqrt(1-alpha_bar[t])*predicted_epsilon)/sqrt(alpha_bar[t])` and then
`z_previous=sqrt(alpha_bar[previous])*clean+sqrt(1-alpha_bar[previous])*predicted_epsilon`.
The endpoint at index zero returns the clean estimate. No clipping, classifier
free guidance or extra denoising noise is applied. Pure Gaussian initial noise
approximates the terminal training marginal when cumulative signal is small;
this does not guarantee that the untrained or finitely sampled model matches
the data distribution.

Diffusion Forcing is not implemented. It remains a lower-priority original
candidate requiring its own causal/noise-level design and controlled evidence;
these two algorithms are the first implementation scope.

## RNG, checkpoint and common output policy

Execution supports CPU and CUDA with float32/float64 model parameters and
observations. Model parameters, buffers and observation/request tensors must
share one device; observation/model dtypes must match. Targets must also match
for training. Float16/bfloat16 parameters are rejected. Encoder and transport
explicitly disable outer autocast so repeated flow/DDIM steps keep the model
dtype; the coordinator can use FP32 CUDA without changing the RNG policy.

Sampling requires exactly one of an isolated CPU `torch.Generator` or supplied
`initial_noise[K,B,P,H,2]` on the model device/dtype. The global CPU generator
and CUDA generators are explicitly rejected. Requested-coordinate noise,
per-play flow times and diffusion indices always draw on CPU before transfer
to the model device. CPU mask ordering and draw counts are preserved, including
generator continuation across CPU/CUDA device changes. Physical/transport
clocks and indexed diffusion coefficients use the path device; the fixed DDIM
index grid is calculated on CPU. No CUDA random draws occur inside the model.
Sampling and loss calls leave global RNG states unchanged after construction;
ordinary learned-module initialization uses PyTorch's CPU initialization RNG.
See the [PyTorch reproducibility documentation](https://github.com/pytorch/pytorch/blob/v2.6.0/docs/source/notes/randomness.rst)
for explicit generator control.

Checkpoint `model.state_dict()` retains schedule buffers, evaluation seed zero,
structural configuration, sample count and sampling steps. Incompatible
structural configuration raises on load. Save each caller-owned
`generator.get_state()` alongside the model; restore using `set_state` to
continue the sequence exactly. CPU continuation and model roundtrips are tested
in workspace-only temporary files. CUDA tests require deterministic algorithms,
disabled TF32 and `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before CUDA initialization
for exact same-device replay. Random-stream continuation is device independent;
bitwise CPU/CUDA trajectory agreement and cross-platform reproducibility are
not promised because floating-point kernels differ. Remote CUDA execution
acceptance is pending; CPU regression passes do not establish CUDA correctness.

`predict_mean` computes the arithmetic mean of exactly the requested sample
count, defaulting to the constructor's `sample_count`. `forward` creates a fresh
local seed-0 CPU generator each call, uses the declared count/steps, and returns
`mean[B,P,H,2]`, `raw_variance[B,P,H,2]`,
`auxiliary_mean[B,P,H,4]`, and `auxiliary_raw_variance[B,P,H,4]`.
The last three are explicitly zero compatibility dummies, exposed in
`dummy_output_fields`; they must not be interpreted as trained Gaussian
uncertainty or auxiliary forecasts. Use the separate transport objective for
training; common `forward` sampling disables autograd.

Player permutation equivariance is tested with the corresponding initial-noise
permutation. Equal unpaired random seeds do not assign identical noise to
corresponding players after a slot permutation, so finite-sample seed-0 forward
is deterministic but is not claimed to be exactly permutation equivariant.
Similarly, changing requested duration changes legitimate conditioning;
capacity-only padding invariance does not assert identical means for different
forecast requests.

## Cost and evidence limits

The default shared encoder has 168,576 parameters; transport has 398,722, for
567,298 total at hidden width 128, two transport blocks and four attention heads.
Encoder context is computed once per sample call, then repeated across the
sample batch. With `sample_count=8` and `sampling_steps=8`, forward uses eight
transport calls with batch size `8*B`, equivalent to 64 per-path evaluations.
Leading transport compute per block is proportional to
`K*B*H*(P*hidden_dim^2 + P^2*hidden_dim)` per step; activation storage grows
with `K*B*P*H*hidden_dim`. Padded capacity is still allocated and processed.
This is substantially more repeated decoding than a one-pass regression head;
no inference throughput benefit is claimed.

Acceptance uses Python 3.13.11 and PyTorch 2.6.0 with CPU execution, empty
`CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, and one
Torch intra-op/inter-op thread in the recorded processes. The module fixture
sets and restores only intra-op threads; the entry command sets inter-op threads
once before testing, avoiding conflicts in combined suites. The installed Torch package's CUDA
build suffix is package metadata, not GPU use. Final checks cover analytic
constant and linear flow integration, exact noise/interpolation/MSE transforms,
explicit diffusion schedule and DDIM identities, fixed-count mean arithmetic,
deterministic paired quadrature, isolated RNG and continuation, label-read
guards, poisoned padding and zero masked gradients, unlabelled-player context
counterexamples, paired-noise permutations, empty/invalid requests, one-frame
prefixes, extra player/capacity padding, checkpoint continuation, and finite
float32/float64 CPU autograd. Each algorithm receives one tiny SGD step on
`B=2,P=4,H=7`, width 16, one block, learning rate 0.001 per test run. A bounded
default-size check samples two paths over two steps at `B=1,P=22,H=48`.

Opt-in cache checks use `RUN_GENERATIVE_CACHE_CHECKS=1`. They verify the existing
`data/cache/leading_reference/data.pkl` against its manifest before loading,
then verify pinned source configuration. Each case uses the same first two
training plays sorted lexically by `game_play_id`, width 16, one transport block,
22 player slots and 48-frame capacity. Both flow matching and diffusion run
with AdamW and Muon–AdamW, each with source augmentation disabled/enabled:
eight cases, no validation-data sampling. Each takes two main optimizer steps
and replays the second from a checkpoint containing model, optimizer and
generator states. Exact loss, parameter, RNG and sampled-path continuation is
required; masked target gradients are exactly zero despite poisoned padding.
The sampler checkpoint test also restores a non-default evaluation seed 314.

These checks use initialization seed 57, isolated training generator seed 101,
dataset seed 101 at epoch 3, learning rate 0.001 and weight decay 0.0001. The
transport uses two samples/two sampling steps; diffusion uses 16 noise steps
and beta endpoints 0.01/0.08. Muon uses five Newton–Schulz iterations in float32,
the existing original matrix-size adjustment and AdamW for `transport.output`.
Exact play identities, observed horizons, scalar objective values and command
timings are retained in the acceptance JSON and cache log. Objective values
are implementation diagnostics, not forecasting scores or optimizer rankings.

CUDA support continues commit `9ac4b83`. No local GPU use is authorized. The
coordinator owns deployment and execution on SSH host `t_a800`; this worker
implements support and runs CPU checks only. Opt-in CUDA tests cover both
algorithms with CPU/CUDA analytic noise/time replay, device-aware clocks,
isolated global RNG, masked label/history gradients, poisoned path padding,
one AdamW step followed by checkpointed exact optimizer/sampler continuation,
non-default sampler metadata, and an outer FP16 autocast counterexample using
initial values 70000 (outside FP16's finite range). Ordinary CPU runs skip the
CUDA fixture before any availability query or initialization. A separate CPU
test patches CUDA queries/initialization to fail and checks loss/backward,
sampling and forward without touching CUDA.

On the authorized remote host, set `RUN_GENERATIVE_CUDA_CHECKS=1`,
`GENERATIVE_CUDA_DEVICE=cuda:0` (the allocated visible device), and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before running the following. Preserve
workspace-local `TMPDIR` and base/JUnit paths.

```bash
.venv-neural/bin/python -m pytest -q -ra --tb=short -p no:cacheprovider \
  tests/test_generative.py -k cuda
```

The CUDA cases are synthetic `B=2,P=4,H=7`, width 16,
one transport block, with no remote training or dataset acquisition.

The acceptance JSON and ordinary log are the authoritative counts/durations and
exact source hashes. The initial failure was a one-unit float64 rounding
difference in a schedule literal, corrected by a two-unit absolute tolerance.
There was no full training, forecasting validation, Monte Carlo performance
study, Kaggle submission, package installation, global configuration change or
Git commit. Temporal mixing and joint generation do not prove a smooth-path
prior, realistic samples, calibration, or a superior conditional mean. Matched
regression controls, trained held-out scores, game/seed variation and inference
cost measurements remain necessary before any adoption claim.
