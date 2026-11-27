# Does the correct release-to-trajectory assignment improve the point forecast?

**No material gain in the registered two-model forecast.** Adding a two-assignment likelihood to the same coordinate loss gave 0.471642 yards, versus 0.471650 for coordinate loss alone. The difference was +0.000008 yards (95% paired whole-game interval −0.000171 to +0.000140; 16/32 games won). Both corrections lost to the unmodified role/corridor/energy plus Gaussian mean, 0.470690, and neither reached 0.450000.

Both fits used seed 37 and the same 19,142-parameter correction on the frozen seed-0, pass-120 integrated predictor. Each saw 498,849 requested player-frames per pass in weeks 1–16, for six passes and 966 updates. The 16,631 real trajectory pairs came from different games, matching requested role, horizon and release geometry. The loss considered both possible assignments in physical, release-relative coordinates. It required no donor trajectories or extra backbone at inference. During the last training pass the matched point-only arm already ranked the correct assignment for 16,116/16,631 pairs; assignment loss did so for 16,123. These are training diagnostics, not independent discrimination scores.

| Full development forecast (yards) | Original | Point-only fit | Assignment + point fit |
|---|---:|---:|---:|
| Integrated member | 0.472960 | 0.476200 | 0.476064 |
| With the unchanged Gaussian member, equal weights | **0.470690** | 0.471650 | 0.471642 |

Scores cover all 62,758 original targets from 1,559 plays and 32 games in weeks 17–18. A separate scoring process opened those raw labels after the coordinate files were sealed. [Pre-fit protocol](protocol.md) · [Scores and receipts](fixed_final/result.json) · [Whole-game error sums](fixed_final/games.csv) · [Training log](../../runtime/paired_trajectory_risk/train.log)

From the repository root, limit `.venv-neural/bin/python` to four CPU cores, set `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.` and run `research/paired_trajectory_risk/study.py fit NEW_RUN`, `forecast NEW_RUN`, then `score NEW_RUN --output NEW_SCORES`. The two tests compare the optimized loss and its gradients with the explicit swapped-cost formula and check the complete-pair minibatch contract.
