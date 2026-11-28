# The existing four paths have geometric room for a better mean

Keep all four model-generated paths fixed. On each play choose, with access to every true future coordinate, one convex combination of the four paths shared by all requested players and frames. In the ordinary equal-Gaussian pair, this gives a pooled RMSE of **0.413624 yards**, versus the actual release forecast of **0.470690**. Allowing a separate weight vector for each player's whole path gives **0.365796**. Both numbers use the answers and are **not deployable forecasts**. To reach 0.45 with just the shared play-level weights would require recovering **37.75%** of this hindsight improvement in mean squared error. These bounds concern weights within the four-path head with the Gaussian partner held fixed; the [previous two-member interpolation bound](../member_reliability/README.md) restricted weights to the line between two already-averaged model means.

| Frozen geometry | Learned release weights | Weights chosen after the play | Weights chosen after each player's path |
|---|---:|---:|---:|
| Role/corridor/energy alone | 0.472960 | 0.389237 | 0.289943 |
| Equal average with the seed-0 Gaussian | 0.470690 | 0.413624 | 0.365796 |

All cells cover the same original 62,758 frames, 1,559 plays, 5,038 requested tracks and 32 games in weeks 17–18, in field yards. The seed-0 role model and Gaussian use pass-120 EMA. The four-path head used eight training passes and 1,568 updates. Projection enumerates all 15 nonempty faces of the simplex, including the boundary. First-order optimality held on every group (largest relative violation under 6e−13); test cases include identical atoms, collinear paths and exact vertices, with validation against a separate constrained optimizer. We checked source hashes and reproduced both operating means before looking at projections. Only group totals and aggregate counts were retained. Hindsight weights did not enter any fitted model. [Protocol](protocol.md) · [Results](fixed_final/result.json) · [Per-game squared errors](fixed_final/games.csv).

Reproduce with `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python research/path_support/project.py NEW_DIRECTORY`. The continuous-law [matched test](../continuous_path_law/README.md) estimates a different question: how well the conditional means can actually be learned.
