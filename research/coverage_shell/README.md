# Does early defender–receiver movement reveal coverage assignments?

**The evidence favors release formation. Deprioritize a new model based on this coverage-assignment proxy.** On 10,947 late defender endpoints from 2023 training weeks 1–16, adding release formation to a 195-feature baseline reduced coordinate RMSE by 0.03339 yards, with positive gains in all five held-out game folds. Adding assignment evolution to the same formation model increased error by 0.01158 yards. The prespecified decision required an incremental 0.015-yard improvement from assignment dynamics. [Protocol frozen before fitting](protocol.md) · [Paired results](result.json)

## What the official gateway provides

The gateway reads `test.csv` and `test_input.csv`, returning their rows for one play at a time. The public sample comprises 143 plays from three games, 49,753 tracking rows and 5,837 requested player-frame rows. Every tracking row has a positive NFL player ID, an offensive or defensive side, and one of four roles. There are zero football rows. The ball fields, `ball_land_x` and `ball_land_y`, are exactly constant within each of the 143 plays. They locate the supplied destination. The sample and published schema contain no moving ball coordinates, ball height, ball velocity, event flag or independent timestamp for the throw. Private test games were unavailable for inspection. The gateway and sample also matched their archived Git blob digests. [Input audit with column names and source hashes](input_audit.json) · [Gateway implementation](../../data/raw/kaggle_evaluation/nfl_gateway.py)

Tracking histories share a final observed frame within each play. The 10 Hz frame index gives elapsed history and the forecast boundary. Histories in the public sample span 15–60 frames. Requested future frame indices restart at 1 and agree exactly with the supplied player horizons of 5–30 frames. This provides pass-relative timing at frame resolution. An independent measurement of the release instant within that 0.1-second interval is unavailable. Treating the passer's position as the football's position would introduce a modeling assumption. [Audit procedure](audit.py)

All 4,035 passer rows and 27,240 defensive-coverage rows have finite field coordinates, speed, acceleration, motion direction and body orientation (`x`, `y`, `s`, `a`, `dir`, `o`). The public plays have 7–14 observed players each. The archived champion receives the last 20 frames of **all observed players**, including the passer and defenders. Its ten dynamic channels contain player xy, two orientation components, two velocity components and two offsets each to the targeted receiver and ball landing point. Its twelve static channels contain four role flags, requested horizon, the fixed inference frame-shift value, passer release xy, ball landing xy and each player's release xy. The raw acceleration field, full observation count beyond 20, player identity and explicit defender–runner assignments are absent from those channel lists. Fine position and roster/body fields are supplied by the gateway but omitted from these channels. Request identities select output players. [Champion inference feature builder](../../research/public_solutions/code/nfl2026-1st-place-inference/source.py) · [Active dynamic channel list](../../data/cache/leading_reference/manifest.json)

## Training-game endpoint results

| Held-out forecast | 1.5 s RMSE (7,485 rows) | 2.0 s RMSE (3,462 rows) | Pooled RMSE (10,947 rows) |
|---|---:|---:|---:|
| Defender chord at constant velocity | 3.10954 | 4.38918 | 3.56425 |
| 195-feature defender/targeted-receiver control | 1.41700 | 2.17172 | 1.69247 |
| Control + 22 release-formation features | **1.39241** | **2.12412** | **1.65908** |
| Formation + 52 pre-release assignment features | 1.40900 | 2.12918 | 1.67067 |

| Paired reduction in pooled RMSE, yards | Estimate | Game-clustered 95% interval | Games improved | Folds improved |
|---|---:|---:|---:|---:|
| Formation vs. 195 features | +0.03339 | [+0.02083, +0.04602] | 152/240 | 5/5 |
| Formation and assignment vs. 195 features | +0.02181 | [+0.00661, +0.03756] | 123/240 | 5/5 |
| Increment from assignment given formation | −0.01158 | [−0.02365, +0.00024] | 104/240 | 1/5 |

The dynamic increment was −0.01659 yards at 1.5 seconds (95% interval −0.02616 to −0.00737) and −0.00505 at 2.0 seconds (−0.02790 to +0.01831). Both endpoints have a negative point estimate. The stronger static result motivates retaining formation as a control for future information tests. Many of its ingredients already reach the champion through player positions and attention, so the 0.03339-yard gain in this endpoint regressor cannot be carried over to a champion forecast.

The pilot used the earlier screen's five disjoint 48-game folds of the 240 training games. In 2,398 eligible plays the new features used 15,838 observed defender tracks and 10,586 route-runner tracks, including unrequested players. The formation features summarize spacing, depth, local help and the focal defender's leverage. Assignment features match all tracked defenders to eligible runners or area coverage in three successive pre-release windows. The pair costs use distance, variation in separation and centered velocity correlation. A one-to-one assignment, soft multiple-defender support and changes in the target's assigned defender summarize the evolution. The proposed assignments are proxies without ground-truth tactical labels. A defender eligible for both endpoints contributes once to each. [Feature construction and feature names](coverage.py) · [Feature receipt and weekly coverage](features.json)

Both axes and endpoints used the same 180-iteration histogram gradient boosting recipe in every arm. The raw-coordinate target is the correction to the release-position plus 0.3-second chord-velocity extrapolation. Confidence intervals use 3,000 paired whole-game bootstrap draws with seed 427. The refitted control matched every archived held-out coordinate exactly. A raw training CSV replay matched every label and reproduced the scores and confidence bounds within 6.7e−16 yards. Six synthetic checks covered co-motion, exclusive runner capacity, player order, field symmetry, an early perturbation of a non-target runner and stationary defenders. [Verification](verification.json)

## Related experiments

The older-history study used focal-defender and targeted-receiver pre-release paths, including older alignment and separation. The request-context experiment included other defenders' release geometry. Earlier completed neural runs included same-frame player interactions and recurrent target-neighbor relation states before temporal compression. The latter uses learned soft edges. Among the reviewed local experiments, this pilot adds a distinct explicit test of all-runner co-movement, competing area assignments and target handoffs against a matched whole-formation control. [Older-history control](../older_history/README.md) · [Release-context features](../request_context/screen.py) · [Temporal relation implementation](../../src/nfl_discovery_relations.py) · [Completed run inventory](../discovery_remote_20261127/fixed_pass_20261127T140856Z.json)

## Reproduce

From the project root, use the existing `research/older_history` endpoint table, recent feature table and archived out-of-fold forecasts. The input audit reads only public test inputs and source metadata. Feature construction reads weeks 1–16 tracking and identity/clock columns from the training cohort. The fit and replay read only training endpoints. With eight local CPU workers the feature build took 3.23 seconds. The 60 fits and paired scoring took 12.37 seconds using 12 workers with one math thread each. Derived features, keyed forecasts and the run log live in `runtime/coverage_shell/`.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python research/coverage_shell/audit.py
.venv-neural/bin/python -u research/coverage_shell/coverage.py
.venv-neural/bin/python -u research/coverage_shell/fit.py
.venv-neural/bin/python research/coverage_shell/verify.py
```
