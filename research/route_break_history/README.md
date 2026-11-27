# Earlier route-break tokens in the champion history encoder

Selecting an early scene by the targeted receiver's strongest observed velocity change did not improve the two-member trajectory estimate. On the whole development set the equal mean with the Gaussian event-token model scored **0.471356 yards**, versus **0.471175** for the fixed earlier clock and **0.470690** for the unmodified ensemble. The gain over the matched earlier-time view was −0.000182 yards (14/32 game wins, 95% whole-game interval −0.000490 to +0.000113). It missed both the promotion screen and the absolute 0.450000 goal. This test concerns one frozen encoder and one observed event rule; it does not rule out learning temporal selection from scratch.

| Physical coordinate RMSE | Original Gaussian or blend | Fixed early time | Receiver-event time |
|---|---:|---:|---:|
| Gaussian member, all requests | 0.479873 | 0.480514 | 0.480996 |
| Equal blend with fixed integrated member | 0.470690 | 0.471175 | 0.471356 |
| Equal blend, only eligible plays | 0.528945 | 0.529709 | 0.529995 |

Both arms added exactly 8,464 trainable weights (network initialized with seed 37) to the same frozen seed-0 pass-120 Gaussian EMA. Each made 588 updates across three passes on 12,544 original weeks 1–16 plays and 498,849 requested player-frames per pass. 6,218 training plays had an eligible earlier window. At test time the second view was available on 763/1,559 plays and 35,413/62,758 requested frames in weeks 17–18; all predictions on the other 27,345 frames matched the original member exactly. The added computation earns no point-accuracy advantage here. These are reused development games, not private leaderboard forecasts. [Frozen experiment](protocol.md) · [All comparisons, timings and digests](fixed_final/result.json) · [Per-game error sums](fixed_final/games.csv)

From the repository root with the pinned native weights and weekly CSVs, set `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1`. Use `.venv-neural/bin/python` limited to six CPU cores. Run `research/route_break_history/study.py fit NEW_RUN`, then `forecast NEW_RUN`, then `score NEW_RUN --output NEW_SCORES`. [Training log](../../runtime/route_break_history/train.log). The gradient and clock tests verify the exact fallback, order of observed frames and that the last 20 frames cannot influence the event selector.
