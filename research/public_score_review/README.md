# What the public 0.4552-yard figure measures

The [pinned notebook](https://github.com/PatelRis/NFL-Big-Data-Bowl-2026-Player-Trajectory-Prediction/blob/b4a0504c7795de45ef55f1b3d978dfccc7694da6/nfl-big-data-bowl-2026-player-trajectory-predict.ipynb) prints **0.4552** on an average in which four of five model forecasts for *each* sequence came from models fitted on that game. The pooled coordinate RMSE formula is correct. The forecast cohort is not independent. This output supplies neither an out-of-game result nor an official leaderboard score. Actual held-out performance cannot be inferred by adjusting 0.4552 numerically.

Cell numbers here are zero-based JSON cell indices. Cell 4 specifies five folds. Cell 24 uses `GroupKFold` by game and fits the per-fold scaler and predictor on the training indices. Cell 40 passes the same sequences and displacement labels first to training and then to evaluation. Cell 36 applies all five trained models to every sequence, averages coordinates, and divides the total squared error by twice the number of player-frames. The notebook output lists 46,021 scored sequences: 184,084 of 230,105 member–sequence forecasts were made for a fitting game. For a clean group-fold estimate one must also fit learned feature transforms inside each training fold: cell 18 fits the route clustering before these splits. Short histories and unresolved missing feature values may be skipped in training-mode feature construction. Cell 16 constructs geometric endpoint *features*; cell 18 defines the training targets as displacement from the last observed position.

The published constant-velocity baseline reads indices 14 and 15 (cell 34). These correspond to `velocity_y` and `acceleration_x`; the velocity pair is at 13 and 14. Independently reading the 18 raw weeks and requiring at least ten history frames yields **4.45677 yards** for the notebook's formula versus **1.70583 yards** for physical velocity on the same 562,748 target frames. The first rounds to its printed 4.4568. This raw baseline check does not recreate the full feature pipeline or assert that every retained key is identical. On all 62,758 weeks 17–18 requests, the same formulas score 4.38833 and 1.64535 respectively.

[Audit code](audit.py) · [Machine-readable results](result.json). From the repository root, place the pinned notebook in `runtime/public_score_review/` (SHA-256 checked by the script), then run:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-neural/bin/python -B research/public_score_review/audit.py
```

This reads, but never executes, the public notebook. It also verifies all 36 weekly CSVs against the local source manifest. No third-party model was trained, and no correction to this notebook has been submitted upstream.
