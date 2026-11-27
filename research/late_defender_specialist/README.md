# Late-defender specialist on the frozen energy estimator

The original role–corridor–energy estimator had the lowest development RMSE of all tested configurations. Training the correction specifically on defender frames after one second raised overall RMSE by 0.002585 yards (paired 95% game interval −0.001184 to +0.006485). Within that subset, RMSE rose by 0.006435 yards (−0.003019 to +0.015907). The registered pilot gives no evidence of an advantage from concentrating this head on those rows. [Protocol](protocol.md) · [Full results](result.json)

| Predictor | All 62,758 rows, RMSE yards | 12,532 late-defender rows, RMSE yards |
|---|---:|---:|
| Frozen role–corridor–energy parent | **0.472960** | **0.950905** |
| Shared head trained and applied to every row | 0.474664 | 0.954278 |
| Head trained and applied only to late defenders | 0.475545 | 0.957340 |
| Exposure-matched control applied only to late defenders | 0.474817 | 0.955527 |
| Shared head applied only to late defenders, diagnostic | 0.473228 | 0.951571 |

The specialist was 0.000729 yards worse overall than the exposure-matched control (paired 95% interval −0.000959 to +0.002622), and 0.000881 yards worse than the shared head (−0.000783 to +0.002597). It beat the parent in 14 of 32 games. Each interval uses 2,000 draws of whole games with replacement, seed 0, re-pooling all sampled squared errors and coordinates. These intervals describe a single fit seed on the repeatedly inspected weeks 17–18 development split. [Per-game scores](games.csv)

**Error budget.** The late defenders accounted for 22,663.35 of 28,076.84 yards² of parent summed squared error (80.72%). With every other row fixed, reaching 0.450000 yards overall would require reducing late-defender SSE by 2,659.85 yards² (11.74%), equivalent to lowering the subset RMSE to 0.893363 yards. The specialist added 307.77 yards² (1.36%) on these rows, increasing the gap to the target by 11.57% of the required reduction. All 50,226 other rows matched the parent bitwise, as did the fallback rows of the exposure-matched control and the shared-head diagnostic.

**Parent and training.** Before fitting, the three frozen model components reproduced every archived energy forecast bitwise from raw development observations. The role checkpoint supplies shared history features, the moving corridor supplies a corrected trajectory, and the frozen per-player energy head supplies four trajectories whose probability-weighted mean is the parent point forecast. The same extractor rebuilt training features from all 12,544 training plays (498,849 frames). The 292 release features for the correction include the parent representation, its physical trajectory and scenario spread, role, and release geometry. Inputs retain the original request duration. The existing component fits used these training games, so the correction learns on in-sample parent predictions. [Parity receipt](native_parity.json) · [Extraction evidence](inputs.json)

Each correction had 14,456 parameters, identical initial weights and shuffled play batches, physical coordinate MSE, 1,960 optimizer updates, and a fixed final EMA. The shared fit received all 498,849 training frames per pass. The other two fits each received 93,563 unique frames from 15,229 tracks per pass. The matched control preserved the specialist's row and track counts within each play while randomizing track and window selection. Across ten passes, 343,346 of its 935,630 exposures were true late-defender frames. Both heads used the same one-second onset when evaluated. The correction and its time derivative equal zero at onset. [Fit records and onset check](fit.json)

The frozen training extraction took 144.0 seconds and the native development replay took 20.7 seconds on four CPU cores. The three head fits took 4.8, 3.5 and 4.5 seconds respectively. Both owned directories together use about 60 MB. The independent verifier joined all raw keys, reproduced 35 scores and 49 paired intervals, checked the exact fallback, and recomputed the late error budget. [Verification](verification.json)

For a fresh reproduction, run the following scripts in order from the repository root using `.venv-neural/bin/python`, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`, and `taskset -c 12-15`. The first three scripts expect fresh artifacts. The verifier can run directly on the existing results.

1. `research/late_defender_specialist/extract.py`
2. `research/late_defender_specialist/fit.py`
3. `research/late_defender_specialist/score.py`
4. `research/late_defender_specialist/verify.py`
