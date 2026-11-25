# Completed fixed four-reflection CPU evaluation

The implementation and full identity restoration passed. Fixed equal
identity/x/y/both inference **worsened** raw-coordinate RMSE by 0.0121489372
yards (2.5423%) relative to restored identity. These results do not support
replacing identity for this checkpoint. No reflection weights/subsets were
fitted. This is already-used temporal validation, not official/private score
or independent-test evidence. Paired statistical analysis remains with the
coordinator.

| Fixed inference | RMSE, yards |
|---|---:|
| Identity | 0.4778751436796699 |
| x | 0.5136804061724829 |
| y | 0.4798225044425231 |
| Both | 0.5185032718050517 |
| Equal mean, 0.25 each | 0.4900240808992751 |

Checkpoint `out/neural/top_places_round_20261125/runs/champion_physical_huber_seed0`
is complete at 120/120 passes; selected EMA pass 113 had recorded RMSE
0.4778751235568051. Training used weeks 1–16, seed 0, batch 64, physical Huber
delta 0.5 yards/time decay 0.03, RAdam learning rate 0.0005, EMA decay 0.9995
after 30. Full validation has 1,559 plays / 62,758 targets: week 17 has 809 / 33,076;
week 18 has 750 / 29,682. Every Parquet has exact one-to-one raw CSV
game/play/player/frame keys, raw coordinates and weeks.

The padding audit was resolved by copying finite source padding and avoiding
normalization arithmetic in identity/unflipped channels. Reflections transform
valid observed players/frames, preserve finite padding, and erase only
nonfinite padding. Nonzero centers/anisotropic scales come from the pinned
source; mathematical headings, vectors, offsets and inverse displacement are
consistent. No future label/mask reaches the model. The source dataset receives
stationary dummy futures for request shape only; real truth is separately
loaded for scoring.

Full identity inputs were bitwise equal, including padded static broadcasts.
Observed-player inverse identity was bitwise equal. Restored identity RMSE
differed from the recorded score by 2.01228648e-8 yards; maximum saved prediction
coordinate difference was 9.51712920e-6 yards. Original tolerances were unchanged:
2e-6 yards for RMSE/1e-3 for coordinates. Independent raw-CSV scoring and a
post-run Parquet audit using float64 `math.fsum` confirmed every score/key/hash.
The separately averaged decoded coordinates differ from saved TTA by at most
2.37928229e-6 yards due to FP32 averaging before float64 decoding.

All 58 targeted CPU tests passed (34 helper/24 evaluator), final run 1.99 s,
PyTorch 2.6.0+cu124, NumPy 2.5.5, pandas 2.3.3, CUDA hidden. Evaluation used
`--device cpu --batch-size 64 --threads 8`, one inter-operation thread,
zero DataLoader workers, deterministic math attention, FP32 inference/
reflection/equal mean, no autocast/TF32, float64 decoding/scoring.
Runtime 50.47032934 s excludes interpreter/import startup and includes
preparation/verification/scoring/writes. Four full forward totals were
7.7956/7.2832/7.6604/8.1827 s for identity/x/y/both. These are single-run batch 64
totals, including all compatible heads, without separate warmup.

Successful process PID 4189375 exited with code 0. No background evaluation or blocker
remains. The earlier configuration serialization failure happened before any
forward and is retained as a diagnostic, not performance evidence.

Artifacts under `out/neural/cpu_reflection_20261125/champion_physical_huber_seed0/`:

- `identity_predictions.parquet`, `tta_predictions.parquet` for paired analysis.
- `x_predictions.parquet`, `y_predictions.parquet`, `both_predictions.parquet`.
- `result.json`, `identity_restoration.json`, `artifact_audit.json`, `status.json`.
- `audit_artifacts.py` reproduces the independent audit without model imports.

Tests: `logs/reproduction/cpu_reflection_tests.log`.
Progress/completion: `logs/reproduction/cpu_reflection_champion.log`.
Implementation/reproduction: `docs/leading_tta.md`.
Machine-readable acceptance: `research/cpu_phase/reflection_acceptance.json`.

| Source/artifact | SHA-256 |
|---|---|
| Selected checkpoint | `1007d9e2aad1a0ccad18d41197d58d15ee03eb72317f18ec94480660f802bdbf` |
| Evaluator | `307559875f2f4f2771706fcf43c86d5e4bc54bdd9f7de22e0800eb14fd65468b` |
| Reflection helper | `ad3f008989706acacbd76588a60c8faab0a0474bf1bf7ac9061dd5b5651a3a37` |
| Pinned source | `6be46a4a8beccf14a65bbe3a18fd233cd00fc7d2281b1f396c08e5ba7e6f0fc2` |
| Identity Parquet | `5243b3cad722027224cb12bd1655b1a1a8372e1b447f9d36ec14ee5cfa732caa` |
| Equal-mean Parquet | `382765332039d5de440920ce4fe8a3d9ea86e17ed805c45c5c40a3c1c5aee7ee` |

Full restored-source/cache/raw-CSV/artifact hashes are in `result.json`.
