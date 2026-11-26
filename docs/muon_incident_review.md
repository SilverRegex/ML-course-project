# Muon incident review, 2026-11-26

The coordinator reports `fifth_muon_huber` at pass 14: pooled coordinate RMSE
89.455396 yards, training temporal Huber 13.838, and 24 skipped scaler updates
in that pass. Only the verified owned Muon process was stopped; other jobs
continue. These incident numbers were supplied by the coordinator, not fetched
by this review. No remote/GPU operation or commit occurred. After the initial
diagnosis, the coordinator authorized the Muon-only trainer repair below.
The fifth-place author's optimizer recipe is unknown.

**Finding:** no Muon update/sign/normalization correctness defect was exposed by
the reviewed source and CPU checks. There is a concrete shared-trainer scaler
state bug (repaired for new Muon runs), plus plausible step-size, gate-coupling
and precision risks. The
evidence does **not** prove that learning rate 0.02 caused the remote failure.

## Actual configuration and correctness

`research/remote_a800/admission/training_plan.json` declares width-128
`RoPERecurrentModel`, temporal Huber, seed 0, 120 passes, FP16 forward,
Muon base rate 0.02, AdamW rate 0.0005, BF16 Newton–Schulz and EMA decay 0.995.
The four output modules use AdamW. Defaults supply batch 64, constant schedule,
weight decay 0.0001, clip norm 200, Huber delta 0.5, time decay 0.03 and EMA start
30. Thus EMA starts at pass 31; its skip policy cannot explain a pass-14 result
under these conditions. The full training split has 12,544 plays: 196 batches
per pass with drop-last, making 24 skips about 12.2% if those defaults hold in
the deployed run. Verify actual immutable run conditions before final attribution.

Muon momentum, Nesterov, gradient sign, original-shape fan scaling, base-rate
decoupled decay, FP32 parameter/state requirements and pre-update unscaling are
consistent with the declared implementation. All trainable parameters are
assigned once; stacked recurrent matrices and flattened convolution kernels
are explicitly documented choices. The temporal Huber objective uses only the
mean, so six output-head parameters have no gradient and correctly receive
neither decay nor an update. The unused variance/auxiliary heads are not missing
supervision bugs in this objective. Approximate singular values differing from
one are expected from the five-step polynomial, not evidence of incorrect Muon.

**Confirmed pre-repair trainer state bug:** `train_leading.py` restored saved scaler state
into `scaler_for_restore`, then discarded it by creating a new GradScaler at
scale 1024 inside every pass. This also resets adaptive scale/growth state
between uninterrupted passes. It breaks FP16 scaler continuity on resume and
can repeat avoidable overflow skips each pass. Reuse one scaler outside the
pass loop, restoring into that same instance. This is an implementation defect;
its quantitative contribution to pass 14 remains unmeasured.

**Confirmed policy, not the pass-14 explanation:** EMA updates after a skipped
optimizer step. The original conditions explicitly label this reference policy;
it must not be presented as successful-update-only EMA. A changed policy needs
its own release/control and a forced-skip regression. CPU/non-FP16 modes reject
nonfinite unscaled norms; FP16 relies on GradScaler skips. Log preclip norm,
scale and actual updates to distinguish finite-loss instability from overflow.

## Mechanisms that could destabilize this model

Fan adjustment makes 0.02 different from every matrix's update coefficient:

| Default model matrix | Stored/flattened shape | Effective coefficient |
|---|---|---:|
| Depthwise temporal convolution | `[128,1,3]` → `[128,3]` | 0.13063945 |
| LSTM gate recurrent/first-input weight | `[256,64]` | 0.04000000 |
| GRU gate recurrent/first-input weight | `[192,64]` | 0.03464102 |
| LSTM/GRU second-layer input weight | `[256,128]` / `[192,128]` | 0.02828427 / 0.02449490 |

These are coefficients multiplying approximate orthogonal updates, not observed
parameter changes. Depthwise flattening couples independently applied filters;
stacking GRU/LSTM gates couples gate updates through one polar transform. In a
CPU FP32 synthetic fixture (seed 731, three 8×8 gate gradients, scales
1/0.01/10), increasing only the third gate by 10 changed the first stacked-gate
update norm by 1.01238; the separately transformed first gate changed by zero.
This demonstrates coupling, not that coupling is inherently wrong or caused
the incident. Routing recurrent/depthwise modules to AdamW is a declared
grouping control; silently splitting gates would change the algorithm.

Global clipping is not a reliable Muon step-size cap: normalization removes
most gradient magnitude dependence above the epsilon floor. For the real-batch
GRU recurrent gradient below, scaling it by 0.001 changed the FP32 transformed
update by at most 0.00000210106. Lower the actual rate to reduce Muon movement;
do not expect lowering clip norm alone to do so. BF16 orthogonalization also
changed that fixture's update by 11.41% in relative Frobenius norm versus FP32.
This is device/gradient-specific precision evidence, not a uniform error bound.

The source mean intentionally cumulatively sums predicted std-unit increments
before physical scaling/centering, in FP32. No repeated-centering bug was found.
However a constant increment bias accumulates: at H=48, std `[2,3]`, per-frame
increments `[1,-1]` give endpoint displacement `[96,-144]` yards and bias
derivatives `[96,144]` for the sum of physical endpoint coordinates. Long-path
gradients and correlated head errors can therefore be large even when each
frame output is modest. Head/RNN saturation, increment drift and norm changes
must be measured; altering cumsum or clipping outputs is not a neutral fix.

## Bounded CPU evidence

The existing Muon/RoPE suites pass **117 tests in 3.44 seconds**, on torch
2.6.0+cu124, CPU only, one torch thread, four OpenMP/one OpenBLAS threads:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=tests/.tmp/muon_incident_review tests/test_muon.py tests/test_rope_recurrent.py
```

A separate checksum-verified existing-cache probe used the first two training
plays sorted by game/play: `2023090700_1001`, `2023090700_101`, week 1.
`LeadingPlayDataset(train=True,seed=0,epoch=1)` supplied source augmentation;
effective horizons 12/24, 132 supervised rows. Default RoPE model, CPU FP32,
seed 0, eval mode (dropout off), initial Huber 8.24641228, preclip gradient norm
167.93655396, clip cap 200. Five independent model copies took one update each
from the **same frozen initial gradient**, AdamW rate 0.0005 and decay 0.0001:

| Muon base rate / orthogonalization / grouping | Post-update batch Huber | GRU recurrent relative update |
|---|---:|---:|
| 0.02 / BF16 / original | 22.21690178 | 0.02728828 |
| 0.02 / FP32 / original | 22.22694206 | 0.02722250 |
| 0.002 / FP32 / original | 5.39178658 | 0.00272225 |
| 0.002 / FP32 / RNN modules on AdamW | 5.33681965 | 0.00688409 |
| All AdamW 0.0005 | 23.68163109 | 0.00688409 |

All parameters remained finite. The AdamW overshoot is a counterexample to
assuming optimizer replacement alone cures the problem. This is one local
batch/initialization, five diagnostic updates, no validation selection or
convergence experiment; it supports testing reduced rates, not choosing a
winner. Grouping had 86 Muon and 169 AdamW tensors; six inactive head tensors
had no gradient. The full cache is deserialized by pickle only after SHA-256
verification; validation plays/labels were not selected or evaluated.

## Controlled recovery and meaningful validation

1. Preserve the stopped original run and last complete state. Reproduce its
   immutable source/conditions first. Any rate, grouping, precision or scaler
   fix starts a separately named run/release; do not silently resume with changed
   hyperparameters. A warm-start test needs identical source checkpoint and
   additional updates for every arm, separately labelled from fresh training.
2. Fix scaler persistence in coordinator code with uninterrupted versus resumed
   FP16 scale/growth/actual-update tests, including forced overflow. Run new
   baseline/control from the same initialization after that common fix. Suggested
   minimal rate/orthogonalization grid, all FP32 forward: Muon rates 0.02/0.002
   crossed with BF16/FP32 Newton–Schulz; other settings unchanged. Include a
   same-model RAdam 0.0005 control matching the existing RoPE baseline. These
   values are proposed tests, not established recovery settings. If budget is
   tight, begin 0.02 versus 0.002 with FP32 orthogonalization, then isolate BF16
   at a fixed rate. Compare forward FP16 versus FP32 at one fixed configuration
   separately; changing rate and both precisions at once cannot identify cause.
3. Only if instability remains, add one grouping control at fixed rate/precision:
   append `bilstm`, `bigru` to the four explicit AdamW head exclusions. A separate
   depthwise control can additionally exclude
   `v1_blocks.{0,1,2,3}.squeeze_former.local_convolution.0`; keep full module
   names in the actual JSON list. Do not silently change matrix fan adjustment,
   gate splitting, cumsum, clipping, schedule and objective together.
4. Before full jobs, use 2–4 fixed training plays spanning request lengths, with
   the same predeclared augmentation seeds and 16–32 bounded updates. Inspect
   train/eval Huber and physical MSE, per-frame increment/endpoint magnitudes,
   cumulative drift, per-matrix update-to-weight ratios, gradient norms before
   clipping, RNN gate preactivation saturation, scaler/skip counts and parameter
   finiteness. Preserve actual-data masks/scales; synthetic gate/cumsum fixtures
   supplement rather than replace this check. CPU probes cannot certify cuDNN
   recurrent backward or FP16 overflow on the remote runtime; coordinator CUDA
   preflight must exercise both recurrent branches and actual objective/scaler.
5. A passing stability smoke just permits full matched 120-pass experiments.
   Compare complete saved predictions against the same-condition control on all
   62,758 week-17/18 rows, plus horizon/role, large-error tails and whole-game
   paired differences. Inspect seed variation and protocol-defined fresh folds
   before promotion. Do not tune rates on oracle reconstructions or treat these
   repeatedly inspected weeks as untouched final testing.

Pre-repair diagnosis source SHA-256 (coordinator must compare the deployed
immutable source; the authorized trainer repair has a new hash below):

```text
src/nfl_muon.py: 3feff08fb15799f440028cc67c0f90fa11f584a8ab1b7807a2e4f25ea8d78b99
src/nfl_rope_recurrent.py: c2c707d0178617de15a138b2af0a278457b29882829dcfba835991d29a587bec
scripts/train_leading.py: 5f47b45eaf747ab76806d66b61623344da6ce521fb177c5076aa1499afe0c261
tests/test_muon.py: 6a96ae154a6cfc640c991c37caa9cdf1b6c29475791c5f691eeecfa3c77eba8a
admission/training_plan.json: ec29e302560b5429ca8fb3a4eee99930ce090f1d5b51c29098dfb2f800783513
data/cache/leading_reference/data.pkl: 755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd
```

Probe/test output is retained in the Codex transcript. Model/optimizer code,
old run artifacts, plans and prior acceptance records remain untouched. The
authorized extension modifies only the trainer and adds its policy tests.

## Authorized Muon-only policy repair

`train_leading.py:pass_grad_scaler` retains the same scaler for Muon through
passes and restores a full training snapshot into that instance. RAdam/AdamW
keep their original per-pass construction and resume/reset behavior.
`apply_optimizer_update` unscales Muon gradients and checks every present
gradient for finite values before clipping; it also rejects a nonfinite global
norm before an optimizer update. Any unexpected skipped Muon scaler step raises
instead of continuing or updating EMA. Legacy finite/overflow update ordering
and skipped-step EMA policy remain exactly as before. The loss, momentum,
matrix selection, rates, schedule and model are unchanged. New Muon run
conditions record this distinct persistence/fail-fast policy. Source identity
checks prevent loading old source states silently; deploy as a new release,
never rewrite/resume the stopped incident with different hidden semantics.

New `tests/test_muon_training_policy.py` uses active **CPU** GradScaler state
with CPU model tensors; CUDA strings choose policy branches without GPU
allocation. Tests exercise scale growth across passes, full checkpoint save/
load and exact subsequent model/optimizer/scaler/EMA continuation, warmed-state
NaN/Inf failure before clipping/update, overflowing global norm, unexpected
skip rejection, and original RAdam/AdamW finite and forced-overflow numerical
sequences (parameters, optimizer, scaler and EMA compared exactly). No remote
FP16 behavior is claimed from these CPU policy tests.

Final policy/optimizer/model/state suite: **152 tests passed in 4.02 seconds**,
including 17 new policy tests. Same CPU package/thread/environment conditions
as above; active scaler operations ran on CPU, no GPU queries/allocation.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=tests/.tmp/muon_incident_review_policy tests/test_muon_training_policy.py tests/test_muon.py tests/test_rope_recurrent.py tests/test_training_state.py
```

New source hashes:

```text
scripts/train_leading.py: 05eb98fc57a1674e8625055585ad44381bf1e392d773168693391a54f1b2bc7e
tests/test_muon_training_policy.py: 7871b4920877fb09430c76568334003e9a478e1f0eb264b999a3264932b7c73b
```

Coordinator integration also pins optimizer/loss/conditional encoder sources in
the trainer identity using the actual optimizer, loss and controls. Earlier
identity construction omitted these conditional roots, although immutable
launch snapshots already recorded them. The updated identity applies only to
new releases; old resumed jobs retain original source bytes.

## CUDA integration evidence and remaining backend issue

On the immutable `fa85ffb` release, three sequential GPU1 diagnostics used
16 training / 4 validation plays, batch4, seed0, four passes, FP32 forward,
EMA0.9 from pass1. Muon0.002/0.02 (FP32 Newton–Schulz) and RAdam0.0005 all
completed with no skipped steps. This is execution evidence, not full-data
stability or accuracy evidence.

A CUDA stop2/resume4 comparison against uninterrupted4 **failed exact replay**.
At the endpoint, the maximum parameter difference was 0.0107666, CUDA RNG
state differed, and maximum saved coordinate difference was 5.62578 yards on
this tiny validation subset. Identity matched and scaler states agreed. Do
not certify this configuration as exactly resumable. cuDNN recurrent dropout
has backend-specific opaque random state not represented by the saved global
Torch CUDA RNG; this is the leading backend explanation, pending isolation.

A new explicit `cudnn_recurrent=False` model control disables cuDNN only around
the LSTM/GRU branches. This is a declared backend change in new runs, never an
in-place patch to the active source. CPU parity of outputs and consumed RNG
is tested. CUDA stop/resume must pass before claiming exact replay.

The explicit native-recurrent CUDA replay **passed** on release `3243ec9`:
16 training /4 validation plays, batch4, seed0, FP32 forward and orthogonalization,
Muon0.002/AdamW0.0005, EMA0.9 from pass1, four uninterrupted passes versus
stop2/resume4. Model/optimizer/scheduler/scaler/EMA states, all saved RNGs,
selection score/pass, training identity, and saved prediction table agreed
exactly. The acceptance and exact commands are retained under
`research/remote_a800/recovery_20261126/cuda_diagnostics/`. This certifies this
small configuration/device experiment only, not full-data convergence,
FP16 continuation, general CUDA equality, or an improvement over the champion.
The backend comparison isolates a reproducibility problem; it does not prove
the original large learning rate caused its full-data training instability.
