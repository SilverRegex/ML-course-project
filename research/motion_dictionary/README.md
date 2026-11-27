# Predicting a distribution over learned motion shapes

**Keep the integrated model unchanged.** Fitting a classifier for realized motion shapes and a conditional path for each shape scored **0.522318 yards** on all 62,758 raw target rows from weeks 17–18 (1,559 plays, 32 games). Its matched expected-coordinate MSE head scored **0.491899** and its unchanged integrated parent **0.472960**. The estimated gain of class supervision over MSE was **−0.030419** (paired whole-game 95% interval **[−0.044701, −0.015784]**, 6/32 games improved). Both weeks favored the parent, as did late defenders (1.029830 vs 0.950905 yards). No class was empty: the 16 receiver classes contained 410–1,255 tracks apiece; the 16 defender classes contained 1,232–2,251. There was no evidence for producing a different number of clusters or selecting a path with hindsight on this development split.

The [registered method](protocol.md) fits motion shapes on 40,981 real training tracks after subtracting inertial motion and normalizing for duration. A shape describes four physical displacement knots in the player's release velocity frame. At release the parent supplies an initial class distribution; the correction is exactly zero before learning. Both 42,096-parameter heads used all 498,849 retained training rows in weeks 1–16, the same classifier and conditional readouts, six passes, seed 37, 64 plays per batch and 1,176 optimizer updates. Only the objective changes. A fresh process reloaded the final states, saw no realized development classes and scored the probability-weighted expectation. Its 125,516 native coordinates matched the archived integrated forecast bit-for-bit. [Results, class counts and state hashes](fixed_final/result.json) · [Per-game error sums](fixed_final/games.csv) · [Dictionary and fit artifacts](../../runtime/motion_dictionary/fixed) · [Run log](../../runtime/motion_dictionary/fit_predict.log).

The [training forecasts](../route_timing/extraction.json), [input feature files](../late_defender_specialist/inputs.json) and [release anchors](../role_corridor/proposals.json) are pinned. From the repository root:

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
taskset -c 64-67 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/motion_dictionary/test_model.py
taskset -c 64-67 .venv-neural/bin/python research/motion_dictionary/study.py fit runtime/motion_dictionary/reproduction
taskset -c 64-67 .venv-neural/bin/python research/motion_dictionary/study.py predict runtime/motion_dictionary/reproduction
taskset -c 64-65 .venv-neural/bin/python research/motion_dictionary/score.py runtime/motion_dictionary/reproduction runtime/motion_dictionary/reproduction_score
```
