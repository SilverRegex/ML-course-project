# Retrieving trajectories from similar training plays

**Deprioritize learned retrieval as a champion-improvement experiment.** On all 62,758 original requested rows from weeks 17–18, transferring observed motion from comparable, athlete-disjoint training plays improved on constant velocity in all 32 games. The fixed 10% retrieval blend worsened the historical physical-Huber champion in 27 games. The prespecified decision required both evidence of a standalone signal and a positive point estimate for the blend.

| Comparison | Baseline RMSE (yd) | Candidate RMSE (yd) | Improvement (yd) | Paired 95% interval (yd) | Games improved |
|---|---:|---:|---:|---:|---:|
| Retrieval against constant velocity | 1.645346 | 1.041214 | +0.604132 | [+0.522836, +0.674650] | 32/32 |
| 90% historical champion + 10% retrieval against champion | 0.477875 | 0.489864 | −0.011989 | [−0.019814, −0.005892] | 5/32 |

RMSE pools both coordinates of every requested row with equal weight. Positive improvement means a reduction in RMSE. Each of 2,000 paired bootstrap draws sampled 32 whole games with replacement, using seed 0. The diagnostic blend worsened the role-specific point estimate for both defensive coverage (0.526752 to 0.539971 yards across 44,792 rows) and targeted receivers (0.325488 to 0.333640 across 17,966 rows).

## What each neighbor contributes

One query represents a designated forecast player at pass release. The local coordinate frame follows that player's motion, with the lateral axis oriented toward the supplied ball landing spot. For each query, exact same-role matching takes the 24 closest distinct training plays by scaled Euclidean distance. The eleven components describe the requested duration, release and recent velocity, the motion needed to reach the supplied landing spot, and the relative receiver position and velocity. The play count, metric, scales, transfer rule, blend weight and decision rule were frozen in [protocol.json](protocol.json) before scoring.

Each neighbor supplies its observed displacement beyond a constant-velocity extrapolation. The forecast interpolates that correction at the same fraction of the neighbor's flight duration, scales it by the ratio of the durations, averages across neighbors using inverse-distance weights, and transfers the correction into the query player's field coordinates. One set of neighbors supplies the whole trajectory. The constant-velocity control uses the same release anchor and velocity at 0.1-second tracking intervals.

## Population and interpretation

The retained weeks 1–16 training split contains 12,544 plays from 240 games. The memory excludes all 893 athletes seen anywhere in the weeks 17–18 release inputs. This exclusion applies to both the forecast player and the receiver who supplies context. After exclusion, 2,520 of 40,981 requested training trajectories remain, covering 1,770 plays and 204 games. Of these, 1,770 are targeted-receiver trajectories and 750 are defensive-coverage trajectories. The 234 athletes supplying forecast-player or receiver context in memory have zero overlap with validation, and the training and validation games are disjoint.

The 5,038 query trajectories cover 1,559 plays and 714 requested athletes. Only roster membership from the holdout enters the training exclusion. The descriptor reads release-history fields and supplied request metadata. IDs serve eligibility and row alignment. The forecast phase reads labeled displacements only from training weeks and writes a keyed prediction file. A separate scoring process reads the original weeks 17–18 targets, checks the complete key set and compares the saved predictions. Source and forecast digests are in [forecast_receipt.json](forecast_receipt.json) and [results.json](results.json).

The historical champion used its archived temporal split, seed 0, batch size 64 and 120 passes. Its selected checkpoint was pass 113 on these same development weeks. Its training roster followed the original historical setup. The athlete purge applies to the retrieval memory. These intervals quantify game variation on a repeatedly inspected development split. The small donor pool, particularly for defenders, limits what this probe establishes about a learned distance function or a larger independent memory.

## Reproduce locally

Run from the repository root using the existing `.venv-neural` environment, cached release features and archived predictions. Identical outputs verify the published files. The full rerun took 2.34 seconds for forecasting and 0.87 seconds for scoring with CPU math threads limited to one.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python scripts/probe_route_memory.py forecast
.venv-neural/bin/python scripts/probe_route_memory.py score
.venv-neural/bin/python -m pytest -p no:cacheprovider -q tests/test_route_memory_probe.py
```

The 10 probe cases cover athlete exclusions, receiver integrity, coordinate transformations, descriptor invariance to identifiers and extra future columns, same-role distinct-play selection, split overlap, horizon transfer and full validation-play coverage. Together with `tests/test_boundary_velocity_probe.py` and `tests/test_leading_analysis.py`, 63 CPU checks passed in 4.02 seconds. Independent recalculation from the 32 per-game row counts and squared-error sums reproduced all four pooled scores and both interval endpoints to within 1e-12 yards. [Test log](tests.log) · [CPU reproduction log](reproduction.log) · [Per-game error sums](per_game_error_sums.csv)
