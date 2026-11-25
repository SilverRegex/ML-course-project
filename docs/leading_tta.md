# Fixed four-reflection leading-model inference

`src/nfl_leading_tta.py` implements observation-only reflections inspired by
[Takoi’s fourth-place writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814).
The completed physical-Huber champion was evaluated on all 1,559 already-used
temporal validation plays. The fixed equal four-reflection mean worsened RMSE
from 0.4778751437 to 0.4900240809 yards. This is a controlled reconstruction,
not an exact author implementation, official/private score or independent-test
result. Reflection weights and subsets were not selected from these results.

## Source geometry and normalization

`apply_reflection(batch, metadata, flip_x=False, flip_y=False)` accepts
`dynamic[B,P,20,10]`, `static[B,P,12]`, physical
`positions/velocities/orientation[B,P,20,2]`, `ball[B,2]`, boolean
`player_mask[B,P]` and `history_mask[B,20]`, and
`raw_motion[B,P,20,6]=[x,y,s,a,math_dir_degrees,math_o_degrees]`.

Metadata supplies the exact ordered `ext_feat_names`, source `feature_mean`
and `feature_std` mappings, and `target_mean/std` as `[2]` vectors or mappings
with `dx/dy` keys. Dynamic names must match the pinned ten-feature order below;
static statistics must include `passer_last_x/y`, `ball_land_x/y` and
`player_last_x/y`. Scales must be positive. The helper neither fits statistics
nor guesses feature variants. Statistics are the existing constants from the
[pinned source](../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py);
their fitting provenance remains unknown.

| Column | Feature | x reflection | y reflection |
|---|---|---|---|
| 0,1 | `x`, `y` | `120-x` | `53.3-y` |
| 2,3 | `ori_sin`, `ori_cos` | cosine sign flips | sine sign flips |
| 4,5 | `ball_land_x_dx`, `ball_land_y_dy` | x offset sign flips | y offset sign flips |
| 6,7 | `receiver_dx`, `receiver_dy` | x offset sign flips | y offset sign flips |
| 8,9 | `dir_sin_s`, `dir_cos_s` | x/cosine velocity sign flips | y/sine velocity sign flips |

Each affected normalized feature `z` is denormalized as `f=z*std+mean`,
reflected, then normalized as `(f'-mean)/std`. Negating normalized values is
incorrect for nonzero source centers. Untouched channels are copied without
arithmetic; identity avoids every normalization round trip. Static coordinate
pairs at columns `6:8` (passer), `8:10` (ball), `10:12` (player) use their own
source affine transforms. Role one-hots, requested horizon and shift in
columns `0:6` are unchanged.

Positions and ball reflect about x=60/y=26.65. Velocity and orientation vectors
receive coordinate signs; scalar speed/acceleration remain unchanged. Angles
are **mathematical degrees**: x reflection is `180-theta`, y reflection is
`-theta`, modulo 360, for both motion/facing angles. Raw NFL headings are
clockwise from +y; the adapter already converts them before this helper. The
source dynamic order stores sine before cosine, while physical vectors store
x before y.

## Padding, identity and model inputs

Finite padding is copied exactly, including the source broadcasts of requested
horizon, shift, passer and ball in padded static player slots. The champion
passes padding through its convolution/BatchNorm stems, so erasing finite
padding would alter the identity input contract. Reflections transform only
valid players/observed frames, retaining finite padded slots. This is valid
for the champion in evaluation mode: BatchNorm uses fixed running statistics
and attention masks padded players. No training-mode equivalence is claimed.

NaN/Inf padding is erased before arithmetic and has finite zero gradients;
nonfinite valid observations are rejected. Ball transforms only for plays
with observed players. Fully poisoned empty plays return zero tensors. Masks
are copied. All finite FP32 identity observation inputs are bitwise equal.

The returned mapping includes only the named observations, fixed target
statistics and a documented request/identity allowlist (IDs, roles, original
play direction, requested counts, week/index and shift). Future targets,
auxiliary targets, future masks and arbitrary extra fields are excluded
without reading their contents. Inputs are copied, not mutated.

`invert_reflection_mean` restores normalized displacement by
`(sign*(mean*target_std+target_mean)-target_mean)/target_std`. Field translation
cancels between future and release coordinates; displacement inversion has no
120/53.3 offset. Nonzero centers and unequal scales are handled once. Identity
and unflipped axes are direct copies. Optional observed `player_mask` zeroes
padded predictions; future masks are not used. Float64 is retained; synthetic
FP16/bfloat16 inputs promote to FP32. Only primary means are inverted.

## Evaluation safeguards

`scripts/evaluate_leading_tta.py` accepts completed champion checkpoints only,
requires `--device cpu`, caps PyTorch intra-operation threads at 8 and uses one
inter-operation thread, zero DataLoader workers, deterministic math attention,
no autocast/TF32, and CUDA hidden before numerical imports. The model,
reflections and equal normalized-displacement mean use FP32. Raw decoding,
original play-direction restoration and RMSE use float64 yards.

Preparation supplies observed histories/landing information plus stationary
dummy futures for request count/horizon. Current inputs are compared exactly
to the checkpoint’s checksum-verified recorded adapter. Actual future truth
is used only through a separate scoring view, never a source dataset for
inference or the model. Raw week17-18 output CSVs are loaded independently and
checksum-verified. Every output must match all raw game/play/player/frame keys
one-to-one, exact raw truth and weeks. RMSE is independently recomputed.

A complete identity pass must finish and pass before any reflected forward.
The saved checkpoint score is 0.4778751235568051 yards; restored CPU identity
is 0.4778751436796699 (absolute difference 2.01228648e-8). Maximum saved prediction
coordinate difference is 9.51712920e-6 yards. Input identity and observed-player
inverse identity are bitwise equal. Original tolerances were retained unchanged:
2e-6 yards for RMSE and 1e-3 yards for coordinates.

All **58 targeted CPU tests passed**: 34 helper and 24 evaluator tests, final
pre-evaluation run 1.99 s, PyTorch 2.6.0+cu124, NumPy 2.5.5, pandas 2.3.3. Tests
extract only literal source statistics via AST, independently reconstruct
geometry/features, verify angles/vectors/double reflection/inverse displacement,
nonzero/anisotropic transforms, masks/no labels, poisoned padding/gradients,
bitwise FP32 identity/untouched channels, source static broadcasts, full raw
keys/truth/weeks, fixed equal means, identity gates, completed status and CPU
limits. Low-precision tests use synthetic inverse inputs only.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
  .venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider \
  --basetemp=tests/.tmp/cpu_reflection_thread \
  tests/test_leading_tta.py tests/test_leading_tta_evaluation.py
```

## Completed checkpoint results

Checkpoint: `out/neural/top_places_round_20261125/runs/champion_physical_huber_seed0`.
Training: weeks 1–16, seed 0, batch 64, 120 completed passes, physical Huber delta
0.5 yards/time decay 0.03, RAdam learning rate 0.0005, EMA decay 0.9995 after 30.
Selected checkpoint is EMA pass 113, not the final live pass 120.

| Inference | Raw-coordinate RMSE, yards |
|---|---:|
| Identity | 0.4778751436796699 |
| x reflection | 0.5136804061724829 |
| y reflection | 0.4798225044425231 |
| Both reflections | 0.5185032718050517 |
| Fixed equal mean, four weights 0.25 | 0.4900240808992751 |

The equal mean increased RMSE by 0.0121489372 yards (2.5423%). This does not
support replacing identity with fixed four-reflection inference for this
checkpoint. The coordinator handles paired statistical analysis separately.
Coverage: week 17 has 809 plays / 33,076 targets; week 18 has 750 / 29,682; total 1,559
plays/62,758 targets, with no missing, extra or duplicate targets.

CPU runtime was 50.47032934 seconds for verification, preparation, four full
forwards, decoding, scoring and writes, excluding interpreter/import startup.
Accumulated full forward times were 7.7956/7.2832/7.6604/8.1827 s for
identity/x/y/both at batch 64, 8 CPU threads. These are single-run totals without
a separate warmup, not latency distributions. All compatible prediction heads
are computed, although only primary means are averaged; this is not an
optimized primary-only serving benchmark. Successful process PID 4189375
exited with code 0. No background evaluation or blocker remains.

The post-run artifact audit reloads every Parquet/raw CSV and independently
uses float64 `math.fsum` to confirm RMSE, exact keys/truth and hashes. The equal
mean of already-decoded coordinates differs from saved TTA by at most
2.37928229e-6 yards due to FP32 averaging before float64 decoding. An initial
configuration check failed before any forward because a source tuple was
compared to its JSON list; the successful run uses the trainer’s serialization.
That diagnostic is preserved under
`out/neural/cpu_reflection_20261125/diagnostics/configuration_check`.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
  .venv-neural/bin/python -B -u scripts/evaluate_leading_tta.py \
  --run out/neural/top_places_round_20261125/runs/champion_physical_huber_seed0 \
  --output out/neural/cpu_reflection_20261125/champion_physical_huber_seed0 \
  --device cpu --batch-size 64 --threads 8 \
  >> logs/reproduction/cpu_reflection_champion.log 2>&1
```

Output must be a new directory; completed artifacts cannot be overwritten.
For a rerun use a fresh directory under the assigned reflection artifact root.

Artifacts under `out/neural/cpu_reflection_20261125/champion_physical_huber_seed0/`:

- `result.json`: conditions, coverage, scores, timings and full hashes.
- `identity_restoration.json`, `artifact_audit.json`, `status.json`: gate,
  independent post-run audit and completion. `audit_artifacts.py` reproduces
  the independent audit without importing models.
- `identity_predictions.parquet`, `tta_predictions.parquet`: keyed raw truth
  and predictions for paired analysis.
- `x_predictions.parquet`, `y_predictions.parquet`, `both_predictions.parquet`:
  individual reflected results in the same raw key space.

Logs: `logs/reproduction/cpu_reflection_tests.log` and
`logs/reproduction/cpu_reflection_champion.log` (includes initial failure and
successful completion). Coordinator evidence:
`research/cpu_phase/reflection_acceptance.json` and `reflection_results.md`.

| Source/artifact | SHA-256 |
|---|---|
| Selected checkpoint | `1007d9e2aad1a0ccad18d41197d58d15ee03eb72317f18ec94480660f802bdbf` |
| Evaluator | `307559875f2f4f2771706fcf43c86d5e4bc54bdd9f7de22e0800eb14fd65468b` |
| Reflection helper | `ad3f008989706acacbd76588a60c8faab0a0474bf1bf7ac9061dd5b5651a3a37` |
| Pinned source | `6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2` |
| Identity Parquet | `5243b3cad722027224cb12bd1655b1a1a8372e1b447f9d36ec14ee5cfa732caa` |
| Equal-mean Parquet | `382765332039d5de440920ce4fe8a3d9ea86e17ed805c45c5c40a3c1c5aee7ee` |

Additional restored-source/cache/raw-CSV hashes are in `result.json`. No source
changed during the successful run. No trainer, model, benchmark, common adapter,
cache or checkpoint was edited by this thread.
