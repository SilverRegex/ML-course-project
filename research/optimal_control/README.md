# Differentiable trajectory control on a frozen champion proposal

The trained linear-quadratic solver scored **0.480278 yards** on the 62,758 raw development player-frames. A direct trajectory head with the same inputs and 38,290 learned parameters scored **0.480291**. Their paired gain was **+0.000012 yards** with a 95% whole-game interval of **[−0.003317, +0.003245]**. The frozen champion scored **0.479033**. This pilot gives no accuracy basis to promote the solver over either control. It finished 0.030278 yards above the 0.45 target. [Frozen protocol](protocol.md) · [Full scores and fitted-state receipts](result.json)

| Forecast | Pooled RMSE | Week 17 | Week 18 | Receivers | Defenders | Frames 11+ |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Huber champion | 0.479033 | 0.477092 | 0.481187 | 0.335007 | 0.525832 | 0.893927 |
| Solver before fitting | 0.479024 | 0.477137 | 0.481118 | 0.335072 | 0.525803 | 0.893496 |
| Trained direct control | 0.480291 | 0.478187 | 0.482624 | 0.332776 | 0.528002 | 0.895038 |
| Trained optimal control | 0.480278 | 0.476698 | 0.484236 | 0.332000 | 0.528182 | 0.894445 |
| Player-frames | 62,758 | 33,076 | 29,682 | 17,966 | 44,792 | 16,598 |

Each value is pooled coordinate RMSE in original field yards. Each week has 16 games. Each bootstrap draw samples whole games with replacement, shares draws across each pair and recomputes the coordinate denominator. Using 2,000 draws at seed 0, the solver gained +0.001489 yards against direct in week 17 and lost 0.001612 in week 18. It won 17/32 games overall against direct and 14/32 against the champion. Its pooled gain over the champion was −0.001245 [−0.008221, +0.005958]. Both fitted heads improved receiver point scores while losing ground on defenders, who supplied 44,792 scored frames. Compared with the initial solver, fitting worsened pooled RMSE by 0.001254. [Per-game error sums](games.csv)

## What the solver learns

Each track gets its own actual request horizon, running goals and terminal goal. The shared neural head starts from a frozen champion scene encoding that already pools all observed players. Both arms see the known duration, champion forecasts, the requested receiver's predicted displacement relative to the focal player at release, halfway and arrival, the focal velocity and observed change in velocity. For receiver tracks, the relative receiver offsets are zero. Velocity uses the last recorded speed and direction. Initial acceleration uses the velocity change over up to three preceding 10 Hz intervals. We work in canonical physical yards and recover original field coordinates before scoring.

The solver predicts five two-dimensional offsets to a moving champion goal, one two-dimensional terminal offset, and six positive weights. The weights balance early and late position tracking, inertial velocity, decaying acceleration, jerk and terminal attraction. Position at release is fixed. The known velocity and acceleration set the virtual preceding positions of the discrete initial state. Future derivatives may depart from that state according to their learned penalties. The terminal goal is a soft quadratic preference. The supplied ball landing point is part of the champion observation context and never forces a player's terminal position.

The difference stencils span at most four consecutive positions. The resulting positive-definite normal matrix therefore has three off-diagonals per side. The CPU kernel stores its lower four bands, factors only the requested H frames in float64 and solves both axes. Backward uses the saved band factor for the adjoint and differentiates goals and weights. Frame positions are free decision variables. This differs from the earlier spline decoder, whose coefficients directly span the player trajectory, and the switching dynamics model, which rolls a learned state forward one transition at a time. Here interpolation defines the *goals*, while the boundary state and whole-horizon optimization determine the trajectory. A late goal can influence interior positions through the solve. [Solver and neural heads](solver.py) · [Band factorization and backward](band.c)

The matched direct head spends all 18 outputs on nine two-dimensional offsets interpolated over request phase. It receives exactly the same 280 input channels and 128-unit SiLU layer. The solver spends six outputs on costs, so equal trainable capacity does not imply equal trajectory degrees of freedom. Its initial physical smoothing scored 0.479024 versus 0.479033 for the unmodified champion. That initial comparison distinguishes default smoothing from learning the costs and goals.

On the 5,038 development tracks, the learned goal offsets averaged 0.297 yards in absolute value per coefficient and coordinate. The median jerk penalty reached 44.326 against its permitted upper limit of 44.334, while the median late running-position penalty fell from 1 to 0.145. This fit strongly favored smooth changes in acceleration. The separately learned goals and relative weights jointly determine the solution, so the accuracy comparison cannot attribute the outcome to jerk alone.

## Fit, validation and reproduction

Both arms trained on every retained track from weeks 1–16: 40,981 tracks, 12,544 plays, 240 games and 498,849 scored frames per pass. They had identical initial parameter bytes and 12 shuffled passes at seed 731, batches of 256 tracks, AdamW at 0.001, decay 0.0001, global clip 1, and 1,932 updates. The outer supervised loss was the mean physical squared error over valid coordinates in each batch. Both used the final EMA with decay 0.99. The inputs came from the seed-0 fixed pass-120 Huber champion, whose training included these same games. Development inference used release-only data and recomputed the scene context. Both reloaded heads reproduced their forecasts exactly and wrote the full forecast table before raw development labels were read. The training was one head seed on an already inspected temporal split. [Data path](data.py) · [Pilot](pilot.py)

Five CPU checks passed before fitting. An independent dense least-squares reference built derivative residuals directly with `numpy.diff` and ground-truth boundary stencils, then solved using `lstsq`. Banded forecasts agreed to float64 tolerance for H of 1, 2, 7, 11 and 48 with different positive costs, observed initial conditions and poisoned unused suffixes. Additional checks exercised numerical gradients of goals, terminal targets, costs and both initial-state vectors, inertial reproduction, terminal competition and gradients to all 18 learned output rows in each arm. `verify.py` independently rejoins both weekly raw CSVs, recomputes all 24 scores and 30 paired intervals, and reports cost variation across development tracks. [Tests](test_solver.py) · [Verification receipt](verification.json)

The local pilot took 46.6 seconds wall time, reusing the immutable upstream caches. Fitting took 12.0 seconds for the solver and 8.9 for direct in concurrent one-thread processes. With observations and champion predictions already in memory, one development-wide reload, forward and coordinate decode took 0.041 seconds for the solver and 0.021 seconds for direct. These are single-run head timings. The checkpoints and keyed forecasts are retained under `runtime/optimal_control/`. No full champion retraining was performed.

From the project root in a fresh workspace copy with the archived upstream inputs and empty owned runtime output:

```bash
mkdir -p runtime/optimal_control/tmp
gcc -Wall -Wextra -Werror -O3 -std=c11 -fPIC -shared research/optimal_control/band.c -lm -o runtime/optimal_control/band.so
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$PWD/runtime/optimal_control/tmp"
.venv-neural/bin/python -u research/optimal_control/pilot.py > runtime/optimal_control/run.log 2>&1
.venv-neural/bin/python research/optimal_control/verify.py
```

On the published run, execute only the last command to verify saved predictions and examine the cost distribution. The solver has a first-order CPU autograd implementation for this pilot.
