# Does the defender request imply a constraint on its endpoint?

**Release geometry nearly determines which observed defenders are requested. None of the five tested endpoint regions justified correcting the frozen champion.** The distinction is visible even among the closest defenders. All 3,420 defenders within five yards of the supplied landing point at release were selected. Only 2,399 of those defenders (70.1%) finished within five yards, and one finished 16.42 yards away. Among all selected defenders, the 95th percentile of endpoint distance to landing was 17.07 yards and the maximum was 44.59. [Conditional support](conditional_support.csv)

The population consists of **83,937 observed defensive player-tracks** in all 12,548 plays with defenders in the original weeks 1–16 CSVs. Exactly 28,458 were requested, and 1,005 plays requested zero defenders. Each play had one targeted receiver and synchronized release frames. Every observed player on the play shared the same known request horizon. We used all tracks for selection fitting, including four plays outside the champion archive. Five disjoint folds each held out 48 of the 240 games. This measures how well geometry predicts the focal defender's own request flag. The previous `request_context` experiment tested whether the other requested players improved a trajectory predictor. [Protocol](protocol.md) · [Previous experiment](../request_context/protocol.md)

| Selection rule on held-out games | Recall | Specificity | False positives | False negatives | Exact defender set per play |
|---|---:|---:|---:|---:|---:|
| Distance to landing, training-fold cutoff 13.04–13.25 yd | 76.30% | 87.03% | 7,198 | 6,745 | 38.63% |
| Three closest to landing | 89.46% | 78.03% | 12,186 | 3,000 | 21.92% |
| Distance to release receiver | 83.22% | 85.37% | 8,119 | 4,776 | 34.36% |
| Distance to release receiver–landing segment | 87.93% | 87.65% | 6,849 | 3,435 | 43.82% |
| Combined geometry, ranks and horizon | 98.59% | 99.20% | 446 | 400 | 93.44% |
| Combined plus release-velocity projections | 99.16% | 99.50% | 280 | 239 | 95.96% |

The two combined models passed the preregistered requirement of 98% recall and specificity **in each fold**. For geometry alone, fold recall ranged from 98.42% to 98.71% and specificity from 99.01% to 99.39%. This is predictive evidence for the recorded population. The precise rule used by the publisher remains unknown. For example, on game 2023120309, play 1224, defender 54026 ranked closest to both landing (5.84 yards) and receiver (2.49 yards), yet was unrequested. Conversely, 333 of 11,993 defenders more than 30 yards from landing were selected. Full rank, distance, horizon and fold profiles are saved with keyed examples of both kinds of errors. [Profiles](profiles.csv) · [Results](result.json)

**Endpoint test.** Each radius was the 99.5th percentile of selected terminal distances in the four training folds, rounded up to a half yard. We then evaluated the radius on the held-out fold. The correction screen also required the boundary to be substantially more concentrated at the endpoint than at release, to affect at least 1% of the champion forecasts, and to reduce squared error in every fold. The champion was the fixed seed-0 pass-120 Huber model fitted on these training weeks. Its 28,437 defender endpoints form the frozen-forecast check. The raw selected-outcome summaries cover all 28,458 endpoints, except for distances requiring a champion receiver forecast, which cover 28,437. [Fold-specific results](result.json)

| Release-available region | Radius across folds, yd | Selected true endpoints outside | Champion endpoints outside (of 28,437) | Increase in terminal x/y squared-error sum after projection, yd² |
|---|---:|---:|---:|---:|
| Landing point | 28.5–29.0 | 134 | 122 | 3,201 |
| Release receiver–landing segment | 22.0 | 126 | 111 | 2,309 |
| Receiver at release | 28.5 | 134 | 113 | 1,747 |
| Receiver projected at release velocity | 30.0–30.5 | 139 | 108 | 3,353 |
| Champion receiver endpoint | 28.5–29.0 | 136 | 111 | 3,306 |

Every projection increased terminal squared error in every fold. Even a perfect repair confined to the 122 champion endpoints outside the landing radius could recover only their original 983.3 yd² of summed terminal x/y error on these training plays. For the segment the corresponding budget was 619.0 yd² on 111 endpoints. These budgets concern terminal coordinates only. Observed closest approach also differs from terminal position: selected defenders' median distance to landing was 8.89 yards at release, 5.75 at their closest recorded future frame, and 6.20 at the terminal frame. Even the privileged true receiver endpoint had a 95th-percentile separation of 17.07 yards from the selected defender at arrival.

**Missing outcomes.** The raw outputs contain all 28,458 selected terminal coordinates and 357,784 selected future player-frames. Among the 55,479 unrequested defenders there are **zero future rows**. Their endpoint distribution, endpoint error and between-group terminal contrast cannot be estimated empirically from these CSVs alone. Selection probabilities describe the observation process. Any inference about unrequested endpoints would require extra outcome data or unverified assumptions. The prespecified stopping rule ended this trial at weeks 1–16, before development scoring.

The local CPU screen took 15.3 seconds with two OpenMP threads and four weekly-file readers. Independent replay reconstructed all release selections, both five-fold confusion matrices, raw outcome coverage and 25 held-out region tests. A secondary explanatory check fit axis-aligned boxes using only training-fold release geometry. Even the best of the three pooled box results, a receiver-to-landing box, achieved only 87.71% recall and 88.15% specificity. It played no part in the endpoint decision. [Verification](verification.json)

From the project root, reproduce with:

```bash
mkdir -p runtime/request_selection_process
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
.venv-neural/bin/python -u research/request_selection_process/screen.py > runtime/request_selection_process/run.log
.venv-neural/bin/python research/request_selection_process/verify.py > runtime/request_selection_process/verify.log
```
