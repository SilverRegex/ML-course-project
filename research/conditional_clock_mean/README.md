# Averaging possible route timings did not improve the forecast at release

The energy model's original timing scored **0.424489 yards** on the training cohort. Selecting a single clock using release information gave **0.424927**; averaging all 25 candidate trajectories by estimated squared risk gave **0.424949**. Relative to keeping the original clock, averaging increased RMSE by 0.000460 yards (paired 95% whole-game interval for the increase: 0.000167 to 0.000765). In each of the five folds the original clock had lower pooled error. We therefore stopped before opening development outcomes, as specified in the [protocol](protocol.md). The backbone had trained on these games. These numbers cannot establish the 0.45-yard development target. [Fixed results](result.json) · [Per-game sums](training_games.csv)

| Timing decision | All 498,849 requested rows | 93,563 defender rows after one second |
|---|---:|---:|
| Keep original timing | 0.424489 | 0.852165 |
| Select one clock | 0.424927 | 0.853327 |
| Average clocks with shared weights learned on other games | 0.424515 | 0.852232 |
| Average clocks with release-dependent weights | 0.424949 | 0.853386 |
| Shuffle release-dependent weights among tracks of similar duration | 0.426982 | 0.858778 |
| Choose weights with knowledge of the future (diagnostic) | 0.365853 | 0.692170 |

Each timing decision applies one set of weights across a defender's entire late trajectory. Among the 240 weeks 1–16 games, each fold fit the release predictor and unconditional control on 192 games and held out 48. The original and hard-clock results reproduced the [preceding experiment](../route_timing/README.md). The conditional rule improved over shuffled weights, but that did not translate into improvement over simply leaving the clock alone. The hindsight result quantifies the capacity of the timing family when the correct residual is available. It is not a deployable score.

The independent [verifier](verify.py) re-read the original training targets, rebuilt the 25 warped polylines by interpolation, and applied the [saved weights](training_weights.npz). It checked all 15,229 eligible tracks, 405,286 unchanged rows, 24 pooled scores and 20 paired intervals (2,000 whole-game draws, seed 0). Maximum scoring discrepancy was 2.3e−16 yards. The [solver test](test_solve.py) compares the constrained quadratic optimizer with an independent SciPy solver, including duplicate paths and a path with zero spread. [Verification receipt](verification.json)

From the repository root, with the parent data and artifacts identified in the protocol:

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 72-75 .venv-neural/bin/python research/conditional_clock_mean/run.py runtime/conditional_clock_mean/new_screen
taskset -c 72-75 .venv-neural/bin/python research/conditional_clock_mean/verify.py runtime/conditional_clock_mean/new_screen
```

The fitter requires a fresh output directory. The verifier can also read this versioned result directory, using the original parent inputs from the workspace.
