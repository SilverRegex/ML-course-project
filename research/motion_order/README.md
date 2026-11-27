# Did the defender or the runner move first?

Adding the order of pre-release movements made the forecast worse in all three held-game teacher populations. Over the 498,849 original weeks 1–16 targets, the ordinary geometry correction scored **0.502700 yards**; adding the signed cross-player movement areas scored **0.504695**. The incremental gain was **−0.001996 yards**, with a 95% paired whole-game interval of **[−0.003047, −0.000949]** and wins in 85/240 games. The unmodified teachers scored **0.499173**. This order descriptor failed the registered screen. No week-17 or week-18 observations, labels or forecasts were opened by the experiment.

| Population | Unmodified teacher | Geometry correction | Geometry and movement order |
|---|---:|---:|---:|
| First teacher's 80 held games | 0.514653 | 0.517069 | 0.519311 |
| Second teacher's 80 held games | 0.485487 | 0.488744 | 0.490309 |
| Third teacher's 80 held games | 0.497012 | 0.501941 | 0.504104 |
| Defenders after 1 s, all teachers (93,563 rows) | 1.015465 | 1.024699 | 1.029917 |

For example, a receiver moving laterally first and a defender following later produces a different signed area from simultaneous moves to the same endpoints. The area is computed on interpolated linear segments between observed player coordinates; it does not assume a true man-coverage assignment. The [protocol](protocol.md) fixes the designated receiver and nearest observed runner as the two candidate partners. The baseline includes their release geometry, chord velocities and displacements. The treatment adds only 16 signed areas across partner, observation window and axis pairs. Both correct only defender coordinates after one second; the other 405,286 rows were unchanged. A regression can use these descriptors without being able to infer why a player moved. This finding does not rule out a learned interaction encoder.

The fixed seed-0, pass-120 Huber teachers trained on 160 games and each forecast 80 disjoint games. Within each held group, four fits kept 20 games for scoring and used the other 60 for feature scaling and ridge coefficients. No held game trained its own supplying backbone or its correction. Each score pools x/y squared errors in original yards. Intervals resample 240 whole games with replacement (2,000 draws, seed 0) while keeping the trained predictors fixed. [Scores, 12 fitting partitions and file hashes](fixed_final/result.json) · [Per-game error totals](fixed_final/games.csv) · [Execution log](../../runtime/motion_order/screen.log).

From the project root, with the [verified three-fold production merge](../crossfit_champion/production_merge.json) and original training CSVs available:

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
taskset -c 68-71 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/motion_order/test_screen.py
taskset -c 68-71 .venv-neural/bin/python -u research/motion_order/screen.py runtime/motion_order/replay
```
