# Learning the remaining error of the two-model average

The correction trained on the deployed average increased RMSE from **0.470690 to 0.478001 yards**. It lost to the unmodified ensemble in both weeks and 22 of 32 games. The estimated increase was 0.007311 yards (paired 95% whole-game interval +0.001383 to +0.015915). Training the same correction on Gaussian member error instead scored 0.471858. Joint fitting therefore did not improve this two-member system or reach the 0.450000 goal.

| Equal-weight forecast | All | Week 17 | Week 18 | Receivers | Late defenders |
|---|---:|---:|---:|---:|---:|
| Original role/energy + Gaussian | **0.470690** | 0.464603 | **0.477382** | **0.316378** | 0.947056 |
| Fit Gaussian's own error | 0.471858 | **0.464421** | 0.480009 | 0.323903 | **0.945676** |
| Fit error of deployed mean | 0.478001 | 0.476240 | 0.479957 | 0.346483 | 0.949219 |

Let Y be the label, I the integrated forecast, G the Gaussian forecast and C the fitted change to G. Training C against `2Y−I−G` minimizes squared error of `(I+G+C)/2` up to a constant scale. Both fits used the same ridge penalty on C, role-specific features, temporal basis and float64 linear system. The two frozen models saw all the correction's fitting games; a correct training objective does not guarantee a correction generalizes. The receiver deterioration was particularly large. We did not tune the penalty or route a subset after scoring.

Both seed-0 parents used fixed pass-120 EMA. Corrections used all 498,849 weeks 1–16 requests from 12,544 plays; all 62,758 weeks 17–18 requests from 1,559 plays and 32 games were scored against raw field coordinates after sealing predictions. These games are a reused development set. [Protocol](protocol.md) · [Scores and paired intervals](fixed_final/result.json) · [Game totals](fixed_final/games.csv) · [Fitted coefficients](fixed_final/state.npz)

From the repository root with the pinned native releases and training shards, set `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1` and `OPENBLAS_NUM_THREADS=4`. Run `research/joint_mean_training/study.py` with `.venv-neural/bin/python`: `fit NEW_RUN`, then `predict NEW_RUN`, then `score NEW_RUN --dest NEW_SCORES`. The arithmetic tests compare the grouped sufficient statistics with an explicitly expanded matrix and check attack direction, horizon clamping, inference layout and the physical objective identity.
