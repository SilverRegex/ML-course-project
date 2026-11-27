# Combining objective diversity with a specialized forecast

**The fixed two-backbone average scored 0.470690 yards**, compared with 0.472960 for the integrated single backbone and 0.475183 for the equal average of the two plain champions. This was the predeclared secondary comparator. Its gain against the integrated model was **0.002270 yards** (27/32 games won; whole-game 95% interval **[−0.006977, +0.009110]**). It won more games than the interval alone might suggest because the metric pools coordinate errors: a large loss in one game can outweigh several small wins. Week 17 favored the single integrated model (0.461131 vs 0.464603); week 18 favored the two-model average (0.477383 vs 0.485803).

The registered primary transfer added half the Gaussian–Huber change to the integrated forecast, preserving its full architectural correction. It scored 0.472786, a gain of only 0.000174 yards over the integrated forecast (95% interval −0.003442 to +0.003795). It missed the 0.005-yard replication screen. Against the full Huber reference, the simpler two-member mean gained 0.008343 (22/32 games, interval +0.001649 to +0.016455). This does not establish a single-model or unseen-leaderboard win. All contrasts use the same 32 repeatedly inspected development games. **Neither candidate reached 0.450000 yards.**

| Forecast in physical field coordinates | Backbone passes per play | Full RMSE | Defenders after one second |
|---|---:|---:|---:|
| Plain Huber champion | 1 | 0.479033 | 0.957043 |
| Plain Gaussian champion | 1 | 0.479873 | 0.963945 |
| Role/corridor/energy model | 1 | 0.472960 | 0.950905 |
| Mean of plain Huber and Gaussian | 2 | 0.475183 | 0.952242 |
| Role/corridor/energy plus half the Gaussian-minus-Huber change | 3 | 0.472786 | 0.953557 |
| Equal mean of role/corridor/energy and Gaussian | 2 | **0.470690** | **0.947055** |

All constituent backbones used seed 0, training-only normalization, weeks 1–16 (12,544 retained plays / 498,849 labels), and the fixed pass-120 EMA. The integrated readouts are the previously fitted moving corridor and energy head. There is no fit or model selection in the blend itself. All 62,758 requests in weeks 17–18 contribute both axes, 1,559 plays and 32 games. [Protocol](protocol.md) · [All scores and 2,000-draw paired game intervals](fixed_final/result.json) · [Per-game squared errors](fixed_final/games.csv).

[Actual two-model callback](gateway.py) · [Raw-input replay](raw_release.json). A separate four-worker CPU replay loaded both model states and ran one inference per member per play. We shuffled histories and requests independently and denied access to raw outputs and archived predictions at the OS level. Recomputing from original releases gave **0.470690300989 yards** against 0.470690301343 from the archived coordinates. No individual blended coordinate differed by more than 5.04e−7 yards. These are local development scores, not a Kaggle submission.

From the repo root, set `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Run `.venv-neural/bin/python research/objective_transport/study.py build <new-run>` then `study.py score <new-run> --output <new-scores>` with the same interpreter. To reproduce the raw callback, run `raw_replay.py produce <new-replay> --week W --part P` for the four combinations of `W=17,18` and `P=0,1`. After all four seals exist, run `raw_replay.py audit <new-replay> --output <new-receipt.json>`. The audit restores the original raw weekly labels and checks individual members as well as the blend.
