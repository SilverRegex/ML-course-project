# Fixed-prefix conditional-mean diagnostics

`scripts/audit_generative_mean.py` audits precomputed conditional sample
artifacts on CPU. It never constructs a model, generates trajectories, trains,
selects checkpoints, or ranks samples using labels. Existing flow matching and
diffusion jobs retain their queued/running status. This audit follows
`research_iteration_protocol.md`; it supplies no forecasting improvement claim.

The question is whether conditional generation learns a useful mean at an
acceptable inference cost. Compare it with a deterministic physical-mean head
using the same observation encoder, observations, training data/augmentation,
masks, objective controls, optimizer, precision, budget, paired seeds and
selection protocol. Match head capacity when possible and report added
parameters. Run controls with both the compact scaffold and champion encoder;
a complete-system comparison alone cannot isolate the generation mechanism.

## Artifact contract

Provide a complete manifest and independent original-coordinate raw truth.
All artifact paths, output and temporary files must stay in the project
workspace. Inputs are read-only and checksummed; output must be a new directory.
The supported coordinate space is **original absolute x/y in physical yards**.
Decode source-normalized displacement with the original nonzero center,
anisotropic scale, last observed anchor and play-direction transform before
export. This script rejects normalized or canonical-displacement declarations
rather than guessing a conversion. For the current development split, export
every requested key from the full weeks 17–18 raw outputs; repeated inspection
means this remains development evidence, not an untouched final test.

The manifest format is:

```json
{
  "schema_version": 1,
  "status": "complete",
  "units": "yards",
  "coordinate_space": "original_absolute",
  "sample_order": "saved_axis0_prefix",
  "sample_dependence": "conditionally_iid",
  "sample_selection": "none",
  "raw_truth": {
    "path": "raw_truth.csv",
    "sha256": "SHA-256 of independent raw CSV bytes",
    "origin": "independent_raw_output_coordinates",
    "universe": "Complete predeclared evaluation split and requested layout",
    "expected_rows": 62758,
    "complete_key_sha256": "Canonical complete-key digest"
  },
  "samples": {"path": "samples.npz", "sha256": "SHA-256 of NPZ bytes"},
  "model_metadata": {},
  "sampling_metadata": {},
  "cost_metadata": {"measurement_status": "not_measured"}
}
```

The example row count describes the existing complete development split; it
is not hardcoded. Freeze the universe, count and key digest from independent
raw truth before sampling. `key_digest(keys)` hashes sorted positive int64
`[game_id,play_id,nfl_id,frame_id]` rows as little-endian int64 bytes. The script
verifies these declarations and exact sample/reference coverage. A manifest
cannot prove that its publisher exported every intended raw row or avoided
label-informed selection; the coordinator must verify that provenance against
the raw split and generation commands. Matching a deliberately reduced raw
universe is not full-development acceptance.

Raw CSV requires the four key columns plus `x,y`; float64 round-trip parsing
retains raw precision. NPZ requires `keys[rows,4]`, floating
`samples[K,rows,2]` with at least 128 samples, and unique
`sample_ids[K]` in saved axis order. Samples are entire conditionally independent
joint paths; coordinates within a path may be correlated. Keys accept positive
integer arrays or decimal-string arrays; floating IDs, booleans, overflow,
duplicates and partial key joins fail. Optional `valid_mask[rows]` is boolean,
shared across all samples and may remove only padding. Masked keys/coordinates
may be poisoned. Every unmasked sample must contain the full raw-truth key set
and finite coordinates; differing per-sample masks are rejected.

Optional `deterministic_reference` points to a checksummed NPZ with `keys`,
`mean[rows,2]`, and optional `valid_mask`. It also requires separate
`model_metadata`, `cost_metadata` and `matched_conditions` objects. Record the
encoder, head capacity, data/split, seeds, losses, optimizer, schedule and
selection differences rather than calling an unmatched reference a control.
The audit requires full reference keys and reports its RMSE beside every
prefix; it does not select a winning prefix or reference.

Keep checkpoint/source hashes, model/loss/seed, selected pass, split and source
statistics provenance in `model_metadata`; generator seed/state provenance,
transport steps and precision in `sampling_metadata`. Put measured latency,
peak memory, hardware, batch layout and timing procedure in `cost_metadata`.
Unknown costs should be explicitly `not_measured`. These objects are preserved
separately. CPU artifact-audit elapsed time is reported separately and is not
generation latency. The script neither extrapolates cost from sample count nor
benchmarks the sampler.

## Calculations and interpretation

Counts **1, 8, 32, 128** are fixed nested prefixes of the saved sample axis.
Sample IDs are never sorted or shuffled. Additional samples are unused and
reported as such. An online float64 mean and second moment process the first
128 samples without truth; scoring then uses the independently aligned raw
coordinates. For N valid player/frame rows, pooled coordinate RMSE is
`sqrt(sum((mean_x-x)^2 + (mean_y-y)^2)/(2*N))` yards. It is not an average of
player, play, game or row RMSEs.

For every prefix, report RMSE, MSE, squared-error sum, the pooled root mean
square change from the previous mean, change to the 128-sample mean, and signed
RMSE change. Worsening values remain visible. A small mean change shows only
stability of this saved sequence. The 128-sample mean is a finite reference,
shares samples with smaller prefixes, and is not the exact conditional mean.
The change-to-128 statistic is not an independent error estimate or confidence
interval.

For K>1, estimate each coordinate's variance of the mean as unbiased sample
variance divided by K. Report its pooled coordinate average, separate x/y
averages and the square root of the pooled average in yards. K=1 reports null.
This estimates Monte Carlo mean uncertainty under **conditionally independent
and identically distributed** saved paths. It does not estimate observation
noise, calibration, forecast error, model uncertainty or game/seed uncertainty.
Antithetic, quadrature, correlated-chain or label-filtered sample artifacts
cannot use this estimator and are rejected by the declared contract.

## Use and next decision

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-neural/bin/python -B scripts/audit_generative_mean.py \
  --manifest research/GENERATIVE_ARTIFACT/manifest.json \
  --output research/GENERATIVE_ARTIFACT/mean_audit
```

`result.json` contains all four prefixes, complete-key/count checks,
sample-order IDs, optional deterministic reference, separate conditions/costs,
input hashes and script hash. No threshold-based promotion is built in.

Residual transport is a candidate only if matched results identify a useful
generation contribution beyond a deterministic proposal. Give it a same-base
residual-regression control, equal additional parameters/updates, and no
truth-dependent residual at inference. Mean distillation is justified only if
the conditional sample mean first demonstrates a reproducible accuracy/cost
tradeoff: train the student on training-only teacher means with fixed sampling,
compare against the same student trained directly on raw targets, and account
for teacher-generation cost. Neither is implemented or adopted by this audit.
Promotion still needs paired seeds and new predeclared game-grouped confirmation
against a champion under matching conditions.

## CPU verification

`tests/test_generative_mean.py` covers analytic means/variance, exact pooled
denominators, fixed-order worsening and label independence of convergence,
numeric-string alignment, poisoned padding, missing/extra/duplicate keys,
incomplete raw truth, bad units/dependence/selection, checksums, reference
alignment, raw precision, no-overwrite behavior and the executable CLI.
Synthetic counterexamples verify arithmetic; their numbers are not model scores.
No flow/diffusion job, sampler or existing source was modified.

Final acceptance: **46 passed, zero failures/skips**, Python 3.13.11,
NumPy 2.5.5 and pandas 2.3.3, CPU only with empty `CUDA_VISIBLE_DEVICES`,
one OpenMP/OpenBLAS thread; final process duration 1.068 seconds. Reproduce with:

```bash
mkdir -p tests/.tmp_generative_mean
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TMPDIR="$PWD/tests/.tmp_generative_mean" \
  .venv-neural/bin/python -m pytest -q -ra --tb=short -p no:cacheprovider \
  --basetemp=tests/.tmp_generative_mean/pytest \
  --junitxml=tests/.tmp_generative_mean/junit.xml tests/test_generative_mean.py
```

`logs/reproduction/generative_mean_acceptance.json` retains the exact command,
source hashes, environment and counts; `generative_mean_tests.log` in the same
directory retains final output. The initial temporary evidence was removed by
another suite's shared pytest-base cleanup; the test fixture now uses
`tests/.tmp_generative_mean` independently of that shared base. No empirical
sample artifact was scored.
