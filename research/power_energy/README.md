# Intermediate distance power for four possible trajectories

With the model, initial weights and update budget fixed, training with distance to the power **1.5** gave the lowest observed coordinate RMSE in each of the three held-game populations. Across all 240 games the score was **0.497203 yards**, compared with **0.498271** for training the mean by squared error and **0.497608** for the original first-power energy score. The gain over squared error was **0.001068 yards** (paired 95% interval **[0.000115, 0.002006]**, 158/240 games won). The gain over first-power energy was **0.000405** (**[−0.000479, +0.001217]**, 117/240). All three fold-level point estimates favored the intermediate power, but the size of that difference was uncertain. The [registered rule](protocol.md) required both lower bounds to be positive and at least 0.005 yards of improvement over the native teacher. Neither the joint requirement nor the absolute 0.450000-yard target was met. Keep the integrated candidate unchanged; do not sweep additional powers on these games.

| Training objective for the four-path head | Point RMSE, all | Point RMSE, late defenders | Marginal energy evaluated at power 1 |
|---|---:|---:|---:|
| Unmodified teacher, one path | 0.499173 | 1.015465 | 0.326296 |
| Squared error of the mean (power 2) | 0.498271 | 1.014138 | 0.262420 |
| First-power marginal energy | 0.497608 | 1.013377 | **0.247166** |
| Fixed power 1.5 | **0.497203** | **1.012628** | 0.248598 |

The [loss](objective.py) compares the observed track to each forecast path, then subtracts the probability-weighted pairwise separation of the forecast paths. Raising distance to a higher power increases the relative penalty for large errors. At power 2 the separation term cancels the distribution's variance, so the loss and gradient are exactly those of the mean trajectory's squared error. All three models submit the same kind of probability-weighted coordinate mean. This experiment changed only the training score; the distributional comparison above evaluates every forecast with the **same** first-power score in yards.

Each fixed seed-0, pass-120 Huber backbone and its two reference heads had already been verified on [games excluded from all fitting and normalization](../held_game_energy/README.md). Each new head reused the same fold, 19,620 parameters, seed 37, shuffled play batches, eight passes and 1,048 / 1,056 / 1,040 updates. The three folds ran simultaneously on four local CPU cores each. The held forecasts were sealed from observation-only inputs before any outcome comparison. The pooled score covers all 498,849 weeks 1–16 player-frames (12,544 plays, 40,981 tracks, 240 games). The head did not see its scoring games; these games had informed the design of this follow-up. No weeks 17–18 data or official leaderboard score was used. [Full results](fixed_final/result.json) · [Game-level coordinate totals](fixed_final/point_games.csv) · [Game-level distribution scores](fixed_final/energy_games.csv) · [Independent verification](fixed_final/verification.json).

Reproduce from the project root with the pinned [fold weights and receipts](../crossfit_champion/production_merge.json), the original weeks 1–16 data and the [first-power comparator releases](../../runtime/held_game_energy/production). `run_fold.py` publishes only into `runtime/power_energy/fold_N`; start fresh in a separate workspace for refitting. Existing output directories are rejected. For a score-only replay without retraining:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=1 PYTHONHASHSEED=0
taskset -c 64-67 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/power_energy/test_objective.py
# In a fresh workspace, run once for each fold N=1,2,3, using disjoint four-core sets:
# taskset -c "$CPUSET" .venv-neural/bin/python -u research/power_energy/run_fold.py fit "$N"
# taskset -c "$CPUSET" .venv-neural/bin/python -u research/power_energy/run_fold.py forecast "$N"
taskset -c 64-65 .venv-neural/bin/python research/power_energy/score.py runtime/power_energy/reproduced
taskset -c 64-65 .venv-neural/bin/python research/power_energy/verify.py runtime/power_energy/reproduced runtime/power_energy/verified.json
```

The independent implementation recomputed the common marginal energy from the four flattened paths of every held player track, and coordinate errors from raw weekly labels. All 33 paired intervals and reported scores agreed within 2.23e−16 yards. [Fold 1 log](../../runtime/power_energy/fold_1.log) · [Fold 2 log](../../runtime/power_energy/fold_2.log) · [Fold 3 log](../../runtime/power_energy/fold_3.log).
