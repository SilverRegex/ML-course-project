# Passer orientation history did not improve held-game defender forecasts

Using the passer’s observed orientation sequence scored **0.504139 yards** on all 498,849 original weeks 1–16 targets. Holding the final facing direction fixed throughout the lookback scored **0.504148**; using just defender–runner geometry scored **0.504232**. The unmodified Huber teacher scored **0.499173**. The full sequence gained only **0.000009 yards** over final facing (paired 95% interval **[−0.001292, +0.001108]**); against the teacher its gain was **−0.004966** (**[−0.007289, −0.002884]**). It did not pass the preregistered screen. No weeks 17–18 observations, forecasts or outcomes entered the fit or score.

The unit of the test was an entire game. Each seed-0/pass-120 teacher predicted 80 games absent from its own 160-game training and normalization sets. Within those 80 games the matched correction heads trained on 60 and forecast the other 20, four times. Each scored game was excluded from both stages. The correction only changed the 93,563 defender coordinates pairs after one second; the remaining 405,286 rows kept the teacher forecast. The late-defender RMSEs were 1.015465 for the teacher and 1.028462 for the historical facing estimate. The metric averages both coordinates over all requested rows; each interval resamples 240 whole games 2,000 times, seed 0.

The [protocol](protocol.md) considers competing receivers, the passer’s measured body direction, and the distance between the defender and each runner. A change in estimated intent based on orientation is not an observed change of intended receiver. The negative result applies to this estimator and these controls. An independent join to the original weekly labels and the immutable teacher table reproduced all 15 paired comparisons within 2.23e−16 yards. [Results and excluded game IDs](fixed_final/result.json) · [Game totals](fixed_final/games.csv) · [Full fitting log](../../runtime/passer_reveal/screen.log).

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
taskset -c 64-71 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/passer_reveal/test_features.py
taskset -c 64-71 .venv-neural/bin/python research/passer_reveal/run.py runtime/passer_reveal/reproduction runtime/passer_reveal/reproduction.parquet --workers 6
```
