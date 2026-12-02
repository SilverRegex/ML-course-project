# Longer Gaussian landmark histories on complementary games

The fixed question is whether the single Gaussian champion benefits from a longer observed history for four receiver/ball offsets. The time-sampled history improved the development ensemble, but the sign differed between weeks and did not transfer to the role-specialized architecture. This experiment tests three paired native/long models on the original 240 training games, each forecast by a model fitted on the complementary 160 games. These games have been studied previously. This is not a new untouched season. See `protocol.md` for the pre-fit decision rule.

## Completed result

All three paired fits and sealed raw-input replays completed on November 28,
2026. Across 498,849 requests in 12,544 plays and 240 held games from weeks
1–16, the native Gaussian scored **0.484176104 yards RMSE** and longer history
scored **0.484829865**. Native minus longer-history improvement was
**−0.000653761 yards**, with 95% interval **[−0.002649961, +0.001527850]**
from 2,000 whole-game draws stratified by held fold, seed 0. Two folds improved,
but the pooled gain and positive-lower-bound gates failed; the 0.45-yard target
was not met. Keep this negative result distinct from the repeatedly selected
32-game development result.

Each arm used seed 0 and 120 fixed passes on the complementary 160 games,
with fitting-only normalization. Optimizer/EMA updates per arm were
15,600/11,700, 15,720/11,790 and 15,480/11,610 for folds 1–3 respectively.
[`acceptance/scored/result.json`](acceptance/scored/result.json) retains all
registered slices and decisions; [`acceptance/scored/games.csv`](acceptance/scored/games.csv)
retains game sums for independent reconstruction. The acceptance directory
also preserves the source seal, gate receipts, each fold's identity,
normalization, final-weight and prediction hashes, and remote storage receipts.
Bulky predictions, weights and execution logs remain in the ignored runtime
directory. Full optimizer states were archived to the remote paths recorded in
each fold's `storage_archive.json`; those paths require separate access.

## Implementation and reproduction

`experiment.py` computes both views from the same augmented batch, restores the same dropout random stream for each arm, and changes only four input channels. Every fold has its own fitting-only normalization. Each pair starts with identical weights, trains for 120 passes in FP32, uses RAdam at 0.0005 and EMA 0.9995 after pass 30, and exports only the final EMA. Complete states are kept every ten passes. Manual `--resume` is available only for matching paired checkpoints; the controller never retries a failed fit. A manual continuation must also reconcile any later uncommitted epoch-log lines before scientific acceptance.

`launch.py` copies the CPU-gated dependency closure into `runtime/held_game_landmarks/source`, records every source digest, and gives one paired fold process to each of local GPUs 2, 4 and 6. There is one CUDA admission and raw replay before full training. Each process runs the two arms sequentially on a shared augmented batch; the three folds run concurrently. The controller checks physical GPU UUIDs, occupancy and disk before admission. `runtime/held_game_landmarks/status.json` and `monitor.jsonl` show states and alerts every 30 seconds. Per-fold logs are `fold_1.log`, `fold_2.log` and `fold_3.log` in the same runtime directory. No existing release, cache or model is edited.

Raw inference rebuilds each held play from input CSV observations, with a separate implementation of the uniform-time interpolation. It seals exact original request keys and both forecasts before `score.py` opens output CSV coordinates. The scorer checks all three final states and EMA exports, their source, cohort, normalization and complete key coverage. It reports pooled coordinate RMSE in yards, per-fold/week/role/late-defender results, and 2,000 whole-game bootstrap draws stratified by held fold. Promotion requires at least 0.003 yards of pooled gain, a positive lower bound and positive direction in at least two folds. The absolute 0.45-yard target is reported separately.

The CPU execution gate used 128 fitting plays, four held plays, batch 64, two passes and four actual optimizer/EMA updates per arm. Both raw encodings matched exactly; final EMA reload and input-only raw forecasts covered 101 original requests. These tiny-run results establish execution, not predictive performance. `test_study.py` covers independent interpolation across short and long clocks, padding, exactly four changed channels, fold partitioning, smoke rejection and coordinate-pooled, fold-stratified statistics.

From the project root, run the tests with `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-neural/bin/python -B -m pytest -p no:cacheprovider -q research/held_game_landmarks/test_study.py`. In a fresh runtime, start the logged background controller with `.venv-neural/bin/python -B -u research/held_game_landmarks/launch.py`. It refuses an existing campaign, source mismatch or occupied device. On this machine the campaign is already complete; the tracked acceptance results can be inspected without relaunching it. No Kaggle submission is part of this study.
