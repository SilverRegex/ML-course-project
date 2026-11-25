# Remote CUDA review of six exploration candidates

This is a source review for coordinator deployment to `t_a800`, plus bounded
CPU precision probes. No local GPU was queried or initialized, no training or
optimizer step ran, and no existing model/shared/evidence file was modified.
The companion `research/implementation_phase/remote_cuda_review.json` records
source hashes, commands, probe outputs, requirements and prior CPU evidence
hashes. Source files are changing concurrently; findings apply to the recorded
snapshot, not every later deployment. CUDA execution is **not validated** by
this review. Earlier CPU-only research instructions remain historical evidence;
the new authorization applies to coordinator experiments on `t_a800` only.

The current trainer moves all batch tensors and the model to its selected device,
requires exact request/supervision masks, runs model forward inside CUDA float16
autocast, then computes non-generative losses outside autocast. Evaluation uses
float32. During review the coordinator added `--precision` with float16, bfloat16
and float32 choices, and removed the stale generative CPU-only guard. Use
`--precision float32` for geometric/path/probabilistic initial remote checks.
FP32 means float32; FP16 means
float16; FP64 means float64. CPU autocast probes cannot certify CUDA kernels.

| Candidate | Device-local state | Precision finding | Requirement before remote experiments |
|---|---|---|---|
| Dynamic correspondence | Tensor factories use input device; historical packed-GRU lengths intentionally move to CPU | Physical displacement/velocity accumulation is FP32; recurrent states, query/key products and relation features can be FP16 | Check CUDA GRU/GRUCell forward/backward, coincident nodes, large feedback velocities and both pooling choices; monitor score and gradient overflow |
| Geometric interaction | Geometry/masks/clocks use observation device; packed-GRU lengths are CPU metadata | Strict context/geometry dtype equality can reject autocast context; reproduced with CPU FP16 and bfloat16, for temporal on/off | Coordinator should disable autocast for the complete geometric forward, or owner must supply a tested context/geometry precision boundary |
| Probabilistic output | Heads and QR identity are device-local | Objective selects valid coordinates then uses FP64; low-rank marginal variance still squares factors in the forward head dtype | Protect marginal variance/expectation transforms in FP32 or FP64; retain FP64 structured likelihood and test all four heads on CUDA |
| Conditional flow/diffusion | Current owner changes support CPU/CUDA; random draws intentionally use an isolated CPU generator then transfer | Encoder/transport disable autocast and require FP32/FP64 model/input agreement | CPU-only trainer guard was removed during review; keep CPU generator policy, obtain owner acceptance, and record actual FP32 transport |
| Path functions/switching | Integer frame buffer follows model device; knots/anchors use input factories | Clock/basis inherit encoder dtype; spline decode and switching acceleration cumsum can be FP16 | Use an explicit FP32 decoder/clock/integration boundary, or temporarily disable autocast for path forward |
| Engineering combinations | CNN/Transformer/pool factories follow inputs | Increment accumulation and losses are FP32; query/key matrix product can overflow before entmax's FP32 threshold calculation | Check CUDA attention/pool backward and source BatchNorm behavior; finite scores are required before either pool |

## Precision failure and policy follow-up

**Geometric context/geometry mismatch.**
`nfl_geometric.py:_clean_tensor` requires each geometry tensor to match the
context dtype. `_context` applies autocast-eligible projection and returns its
context without promoting it to physical-input precision. `forward` passes that
context with unchanged FP32 positions to `EquivariantInteraction`. A CPU-only
probe, torch 2.6.0+cu124, one torch thread, hidden width 12, horizon 2, FP32 model
and observations, produces `ValueError: positions must be floating (2, 4, 2)
with the observation dtype/device` under both FP16 and bfloat16 autocast, with
temporal GRU enabled and disabled. CUDA GRU output precision is backend-specific;
this is a demonstrated mixed-dtype failure path, not a CUDA execution result.
Do not resolve it by downcasting physical geometry to FP16: recursive position
updates and geometric transformation checks need a stable physical precision.
A complete FP32 forward is the straightforward coordinator-level mitigation.

**Generative trainer policy was repaired during review.** The owner implementation
accepts CPU/CUDA observations, validates all parameter/buffer/metadata devices,
disables autocast in encoder and transport, and transfers CPU noise to the model
device. An earlier source snapshot rejected the `cuda:0` device string in
`train_leading.py:validate_training_family`; a CPU-only probe reproduced that
rejection. The coordinator subsequently removed the guard, and a follow-up
CPU-only call now accepts the CUDA string without allocation. The earlier probe
is retained as historical evidence, not a current blocker. Deployment still
requires the generative owner's acceptance and accurate effective precision
metadata: an outer float16/bfloat16 option does not change its FP32 transport.
Keeping a CPU noise generator is correct for the current model contract;
replacing it with a CUDA generator would cause rejection and change draw order.

## Forward precision that loss promotion does not repair

The path loss promotes mixed/half outputs to FP32, and the shared physical loss
selects valid coordinates before FP32 arithmetic. This does not repair an
already rounded spline basis or overflowed decoder output. In the path forward,
`frame_indices` become `context.dtype`; duration and cubic knots follow that
dtype. With ten controls, half-precision CPU basis evaluation versus FP64 has
maximum absolute basis differences 0.00126139 at a seven-frame arrival and
0.00308039 at 12/48-frame arrivals. Maximum partition errors are 0.000488281 and
0.000976562, respectively. At 48 frames the FP16 clock reads 4.80078125 seconds.
These are deterministic precision fixtures, not prediction errors. Construct
physical clocks and the cubic basis in FP32, promote controls, and keep the
linear decoder outside autocast (einsum is autocast-eligible). For switching,
promote accelerations before cumsum and integrate in FP32; adding FP32 initial
velocity after a half-precision cumulative sum does not undo that rounding.
Keep the exact zero anchor and the declared physical/arrival clock policies.

The probabilistic objective already computes variance transforms and masked
likelihood in FP64 outside the trainer's autocast region. Its low-rank solver
uses FP64 thin QR/triangular solve, and whole-trajectory mixtures use FP64
log-softmax/logsumexp. Those are device-local CUDA-capable operations in source,
but CUDA forward/backward and actual cost remain untested. The per-player
`.nonzero().tolist()` loops create host synchronization and many tiny solver
launches; FP64 work on an A800 needs measurement before promising throughput.
Do not replace this algebra with FP16 or cancellation-prone Woodbury subtraction
solely for speed.

Low-rank **forward diagnostics** still calculate `factor.square().sum(-1)` in
the head dtype. A finite FP16 factor of 300 yields an infinite squared factor
and infinite inverse-softplus marginal logit in a CPU analytic fixture. The
structured objective uses the factor and separate diagonal directly, so this
diagnostic overflow need not make its loss infinite; it violates finite output
expectations nonetheless. Preserve finite marginal fields by promoting before
squaring/softplus/inverse-softplus. Mixture component mean additions and weights
also begin in head precision; accumulate expectation and total variance in FP32
or FP64. Student degrees of freedom are constrained in FP64, which should stay
unchanged. Model `.half()` is not a substitute for autocast.

Small CPU FP16-autocast probes for all four probabilistic heads (width 8, horizon
4, two batches, three players, seed 531, one torch thread) produced finite output
variances and finite FP64 losses. This covers ordinary values only, with no
backward or optimizer step. It does not contradict the adversarial factor
overflow, or demonstrate CUDA compatibility.

Dynamic and engineered pooling use FP16-eligible query/key products before the
normalizer. Entmax promotes finite FP16/bfloat16 logits to FP32 for sorted
thresholds and backward moments, with explicit empty-support handling. It cannot
repair an upstream infinite score: the fixture logits `[inf, 0]` return nonfinite
probabilities. If remote tests expose score overflow, compute query/key products
and score combination in a disabled-autocast FP32 region; protect subsequent
pooled products as needed. Arbitrary clipping would change the model and needs a
declared experiment. Dynamic correspondence retains all observed players during
feedback, including unrequested context players; preserve that mechanism.

## Masks, metadata and intentional host work

All six families filter forward inputs through observation allowlists; targets
remain in objectives. The common trainer supplies fixed unbatched anisotropic
`target_mean/std[2]`, boolean player/history/request masks, integer horizons and
optional integer `forecast_shift` on the selected device. Transfer every tensor,
including request metadata and scales. Do not regenerate masks from predictions.
Retain shift timing relative to the known pass without adding it to elapsed
displacement time. Existing strict validation intentionally synchronizes CUDA
through tensor truth values and finite checks; these are costs, not CPU-only
execution restrictions. Packed sequence lengths belong on CPU even when GRU
data are on CUDA.

Common/transport attention supplies one safe placeholder key for empty support
and clears its output with the true mask. Geometric pooling has a finite null
logit; dynamic/engineered pools handle empty support explicitly. Remote checks
must cover a singleton, short suffix, poisoned padding, and unrequested real
context players. Dynamic and engineered outputs cover active players/full
capacity rather than zeroing every unrequested coordinate; the objective mask
controls supervision. Do not impose a blanket zero-output policy on those
architectures. Engineered source BatchNorm deliberately retains detached finite
padding values: batch/slot layout affects training statistics. Use the existing
22-player layout and a valid training batch, and compare permutation in eval
mode only. Existing CPU acceptance provides no CUDA poison-mask gradient result.

Generative schedule buffers start FP64 and move with `.to(device)`; calling
`.float()` on the whole module downcasts those buffers too. Preserve schedule
precision when moving the default FP32 model. Noise/transport time draws and the
DDIM index grid are intentionally on CPU; paths, attention, clocks and schedule
arithmetic run on the observation device. Sampling expands contexts by declared
sample count, and default forward uses eight paths/eight steps: evaluation
memory/cost can exceed a single training transport call. Persist sampler extra
state, evaluation seed and external generator continuation; CPU noise identity
does not imply bitwise CPU/CUDA model outputs.

## Coordinator requirements and remote acceptance

1. Freeze and hash the deployed source snapshot after the generative owner
   stabilizes it. The new `--precision float32` supplies a complete-forward
   mitigation for geometric/path/probabilistic initial runs. Keep the generative
   owner acceptance and removed CPU guard in the deployed snapshot. Record
   actual precision, including the generative internal FP32 override.
2. On `t_a800`, run bounded forward/backward/update checks through the shared
   objective for all six families before large experiments. Include FP32 and
   chosen autocast policy, P=22/H=48, shorter mixed requests, poison padding,
   anisotropic scales, source augmentation/shift, and all probability heads and
   flow/diffusion. Compare geometric transformations and paired-noise sampling
   within declared tolerances. This review launches none of these checks.
3. Check unscaled gradients before clipping, actual optimizer update counts,
   scale reductions and skipped updates. Initial GradScaler scale is 1024; a
   finite FP64 likelihood does not prevent FP16 head backward overflow. The
   updated trainer rejects nonfinite norms for CPU and non-FP16 modes, but
   FP16 CUDA relies on scale reductions and still updates EMA after skipped
   optimizer steps. Define
   a fail-fast sustained-skip policy and update EMA only on successful steps, or
   explicitly document the intended alternative before scientific comparisons.
4. Keep objective dispatch: geometric/path use physical MSE or temporal Huber;
   probabilistic/generative use declared objectives; dynamic/engineered have
   learned auxiliary/variance heads and can use their supported shared losses.
   Do not train dummy Gaussian/auxiliary fields. Validate exact request masks.
5. Measure memory, per-step and evaluation latency, especially per-player FP64
   likelihood loops, recurrent pair updates and multi-sample generative forward.
   Validate the actual CUDA/PyTorch/cuDNN versions and deterministic attention
   settings on the remote host; this review inspected no host resources or driver.

The previously completed CPU test/optimizer/oracle artifacts remain unchanged by
this review. They establish their original conditions only; remote CUDA evidence
must be recorded separately by the coordinator.
