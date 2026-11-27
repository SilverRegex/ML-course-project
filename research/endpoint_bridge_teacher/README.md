# Endpoint information helped the interior oracle. Integrating predicted endpoints did not beat the point control.

The preregistered sigma-point forecast scored **0.477746 yards** pooled per-coordinate RMSE on 62,758 development frames from weeks 17–18. The matched point bridge scored **0.477606** and the unchanged champion scored **0.479033**. The primary candidate gained 0.001288 yards over the champion, below the 0.005-yard promotion threshold. It also missed the 0.450000-yard absolute target.

| Release-time model | Full RMSE (yd) | Gain vs champion (yd) | 95% paired whole-game interval for gain |
|---|---:|---:|---:|
| Frozen Huber champion | 0.479033 | — | — |
| Bridge trained with cross-fitted endpoint means | 0.477606 | +0.001428 | [+0.000049, +0.002820] |
| Observed-endpoint teacher evaluated at the predicted mean | 0.477535 | +0.001498 | [+0.000271, +0.002781] |
| Same teacher averaged over four predicted sigma points | 0.477746 | +0.001288 | [+0.000235, +0.002447] |

The primary arm's gain over the point control was **−0.000140 yards**, with a 95% interval of **[−0.000824, +0.000590]** and 14 wins in 32 games. Evaluating the same teacher at its mean isolates the effect of integration. Against that forecast the four-point average gained **−0.000211 yards**, interval **[−0.000535, +0.000154]**, with 11 wins. The intervals use 2,000 paired resamples of whole games with seed 0. This single-seed development comparison supplies no promotion evidence for endpoint marginalization.

**Privileged diagnostic.** On the 57,720 strictly interior frames, providing the teacher with the realized terminal residual produced 0.130816-yard RMSE. On those same frames, release-only sigma-point inference scored 0.447146 and the champion scored 0.448186. The 5,038 final frames are excluded from the entire oracle comparison. The teacher can interpolate a player's path much more accurately when supplied the actual endpoint. The predicted endpoint law covered 93.97% of terminal observations inside its nominal 95% ellipse, with mean squared Mahalanobis distance 2.024. These pooled calibration measures do not establish conditional Gaussianity or sufficient accuracy for nonlinear quadrature.

The existing `src/nfl_discovery_paths.py` endpoint-shape model predicts endpoint and shape coefficients jointly from a release encoder. Here a separate endpoint model learns a conditional mean and full two-dimensional covariance from terminal residuals. A nonlinear bridge learns interior trajectories with each player's realized terminal residual as a training input. Each branch has zero correction at release and exactly its supplied residual at arrival. Four positive-weight sigma points from the endpoint law furnish the inference conditions. The point control uses the same architecture and cross-fitted predicted means during training. The training set comprised 498,849 rows and 40,981 endpoints from 240 games in weeks 1–16. The frozen champion's training predictions were in-sample. Endpoint correction cross-fitting used four game-disjoint folds within those weeks.

Each bridge had 2,150 parameters and used 1,932 identical-order updates in 12 passes. The shared deployed endpoint law had 901 parameters. The experiment took 26.41 seconds wall time and 52.84 process CPU seconds with two Torch threads, reusing the champion extraction. Peak RSS was 1.14 GiB. The combined checkpoint load and development inference for the three bridge modes took 0.048 seconds after loading release context. Source hashes, exact affinities of data splits, dependencies, timings and state hashes are in `result.json` and its embedded extraction manifest. Retained files across both directories occupy under 6 MB.

`protocol.md` records the pre-fit choices. `bridge.py` defines the release-only inputs, endpoint law, nonlinear bridge and quadrature. `pilot.py` fits and locks keyed predictions before reading development labels. `games.csv` holds per-game counts and squared errors. `verify.py` independently reloaded the states, explicitly averaged full physical paths, and replayed every raw CSV key and all six game-bootstrap intervals. Explicit averaging agreed within 2.13e-7 yards, and every tested branch had exact release and terminal anchors. `verification.json` records the verification. Model states, the label-free keyed parquet and the log are under `runtime/endpoint_bridge_teacher/`.

Reproduce the independent verification from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
TMPDIR="$PWD/runtime/endpoint_bridge_teacher/tmp" .venv-neural/bin/python research/endpoint_bridge_teacher/verify.py
```

The fitting run used the same environment with `.venv-neural/bin/python -u research/endpoint_bridge_teacher/pilot.py > runtime/endpoint_bridge_teacher/run.log 2>&1`. Running it again writes the named states and scores. Use a separate workspace copy to retain the published artifacts.
