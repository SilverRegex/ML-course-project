# Passer movement before release and held-game forecast error

Adding the passer's observed retreat, lateral movement and turns improved on the matched release-geometry control by **0.000577 yards** across all requests. The paired 95% interval was **−0.000627 to +0.001829 yards**, below the preregistered useful gain of 0.003 yards even at its upper endpoint. The path correction also **increased RMSE by 0.002136 yards** against the unmodified Huber teacher (95% interval +0.000541 to +0.003868). The study stopped at training weeks 1–16 under its frozen rule. [Protocol](protocol.md) · [All scores and nested game assignments](fixed/result.json) · [Whole-game error sums](fixed/games.csv)

| Original request population | Player-frames | Native Huber RMSE | Duration and final geometry RMSE | With passer path RMSE | Gain over duration and geometry, yards (95% interval) |
|---|---:|---:|---:|---:|---:|
| All requests | 498,849 | 0.499173 | 0.501886 | 0.501309 | +0.000577 [−0.000627, +0.001829] |
| Targeted receivers | 142,203 | 0.368852 | 0.372412 | 0.373254 | −0.000842 [−0.002928, +0.001268] |
| Defenders | 356,646 | 0.542474 | 0.544999 | 0.544026 | +0.000974 [−0.000486, +0.002445] |
| Defenders after 1 second | 93,563 | 1.015465 | 1.020135 | 1.017993 | +0.002142 [−0.000776, +0.005069] |
| At least 3 seconds observed before release | 188,530 | 0.577161 | 0.580664 | 0.580038 | +0.000626 [−0.001530, +0.002912] |

Each of the three seed-0 fixed-pass-120 teachers and its normalizer excluded the 80 games it predicted. Four inner splits fitted identical 64-tree corrections on 60 of those games and scored the other 20. Each of the 240 games appeared once in the pooled held-game results, spanning 12,544 plays and 40,981 requested tracks. We resampled whole games 2,000 times with seed 0 and computed row-weighted, per-coordinate RMSE in field yards. The path won against control in 122 games. Its gains by teacher were −0.000048, −0.000020 and +0.001801 yards. Intervals condition on the fitted models and use the held games as the sampling units. [Teacher provenance](../crossfit_champion/production_merge.json) · [Fit log](fit.log)

Both arms had access to observed duration, passer release position, landing point, final receiver geometry, and recent focal-player and targeted-receiver motion. The added path features measured movement relative to the first observed passer location and the receiver at release. The data provide neither a validated snap time nor a label for designed versus improvised play. The fixed residual model can express one smooth time profile per coordinate and track. The experiment tests predictive value beyond these teachers and controls. A development result at the 0.45 target would require separate evidence. [Release features](features.py) · [Fitting code](study.py)

The independent raw-input replay reconstructed all 498,849 forecasts from the three registered EMA states. The release-only inference process was denied reads of weekly outputs, the future-containing cache, week 17 input and the archived teacher predictions. The two correction coefficients per track and arm reproduced byte-for-byte. The largest absolute native coordinate difference versus the archived forecast was 0.000003824 yards. Separate aggregation of raw weekly labels reproduced the primary gain at 0.000577220159 yards [−0.000627168000, +0.001828514814]. Across 24 comparisons, the largest discrepancy in any reported RMSE, gain or interval endpoint was 1.06 × 10⁻⁹ yards. Fitting took 23.7 s and the full raw replay took 137.3 s. Four focused CPU tests passed, including known passer turns and the invariance of the control to changes in the earlier passer path. [Verification receipt](fixed/verification.json) · [Replay log](replay.log) · [Tests](test_features.py)

From the project root, reproduce in a fresh directory. The commands below use the same six-core affinity as the recorded run. Per-frame forecasts are regenerated in memory.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
taskset -c 98-103 .venv-neural/bin/python -Bm pytest -q -o addopts='' -p no:cacheprovider research/pocket_clock/test_features.py
taskset -c 98-103 .venv-neural/bin/python -Bu research/pocket_clock/study.py --out research/pocket_clock/reproduction
taskset -c 98-103 .venv-neural/bin/python -Bu research/pocket_clock/replay.py --out research/pocket_clock/reproduction
```
