# Arrival-phase residuals on the fixed Huber champion

The arrival-phase decoder scored **0.477415 yards** on all 62,758 requested frames from weeks 17–18. This is 0.003100 yards better than the equal-capacity physical-time decoder. The paired 95% whole-game interval for that gain was **0.000345 to 0.006009**. The gain over the unmodified champion was 0.001619 yards, with an interval of −0.002272 to 0.005796. The predeclared clock comparison passed. The 0.45-yard target and the 0.005-yard practical improvement over the champion were missed. [Protocol](protocol.md) · [Scores and intervals](result.json)

| Final predictor | Pooled coordinate RMSE, yards | Gain over champion, yards | Games won over champion |
|---|---:|---:|---:|
| Frozen pass-120 Huber champion | 0.479033 | — | — |
| Champion plus physical-time spline | 0.480515 | −0.001482 | 14/32 |
| Champion plus arrival-phase spline | 0.477415 | 0.001619 | 16/32 |

Both heads started at the same seed-0 champion prediction. The seed-531 correction networks had identical weights, 36,882 trainable parameters each, and zero output at initialization. They saw the same 498,849 player-frame rows from 240 games and 12,544 designated plays in weeks 1–16 on each of 12 passes. Each arm took 2,352 AdamW updates with identical play orders, full-path physical-coordinate MSE and the same control penalty. The encoder and existing decoder stayed frozen. We evaluated the predeclared final exponential moving average after reloading both heads and the parent checkpoint. [Extraction receipt](extraction.json) · [Physical fit](physical_fit.json) · [Arrival fit](arrival_fit.json)

The physical clock places knots over a fixed 4.8 seconds. The arrival clock places knots over each play's known request duration and shares one network across all horizons. Each head sees the request length, the champion's scene context and the same sampled points on its original forecast. The arrival arm therefore changes both alignment by flight fraction and how many knots an individual short path uses. These effects travel together in this experiment. The estimated gain applies to this matched pair, this training seed, and the 32 previously inspected development games. We computed the intervals by resampling whole games together 2,000 times with seed 0 and recomputing the pooled score. Arrival beat physical in 21 games. [Game sums](games.csv)

| Known flight length | Development rows | Champion | Physical | Arrival |
|---|---:|---:|---:|---:|
| 1–8 frames | 9,956 | 0.103114 | 0.101748 | 0.107199 |
| 9–16 frames | 30,322 | 0.267063 | 0.267210 | 0.269608 |
| 17–48 frames | 22,480 | 0.734652 | 0.737361 | 0.730184 |

These are pooled coordinate RMSEs in yards over every requested frame of a flight in the given length band. The improvement came from long flights. Both shorter bands favored the physical-clock head. Week 17 favored arrival over the champion (0.473689 versus 0.477092), while week 18 slightly favored the champion (0.481187 versus 0.481533).

The earlier fixed-pass `endpoint_shape` (0.505336 yards) learned a complete path around a predicted endpoint, with a turn residual and increment supervision. `multiscale_path` (0.508875 yards) conditioned a fine decoder on its own coarse forecast and used separate coarse/fine supervision. Both ran for 120 passes with seed 0 on the chronological split and used a Champion observation encoder. The present pair learns a smooth additive correction on top of a pretrained trajectory. The earlier whole-model scores supply context. The equal-budget physical arm supplies the clock control. [Earlier architectures](../../src/nfl_discovery_paths.py) · [Earlier standalone replay scores](../blend_capacity/result.json)

The raw weekly input files independently confirmed every requested horizon and target player within the fixed split. The training CSVs include 26 additional target paths outside the designated cached plays. The initial audit flagged these paths. Restricting its comparison to the parent's recorded play split reconciled every training request. All development requests were present. Original weekly output keys, labels and weeks matched exactly for 5,038 player trajectories across 1,559 plays. The reconstructed parent differed from its archived forecast by at most 0.000000883 yards per coordinate. A separate verification read the saved predictions back from disk and reproduced all three RMSEs within 1e-12 yards. [Verification](verification.json) · [Predictions](../../runtime/phase_decoder/predictions.parquet)

Shared CPU feature extraction took 63.55 seconds at eight Torch threads plus four loader workers. The two fits ran concurrently at two threads each and took 6.65 and 6.67 seconds. Reloaded scoring and the raw audit took 31.40 seconds. Maximum resident memory of the extraction process was 1.53 GiB. Each training process used about 0.61 GiB. The experiment retains about 65 MB of new files, including 60.49 MB of reusable training tensors and approximately 150 kB per fitted head. On one preloaded 64-play batch with 199 requested trajectories, median CPU forecast times were 339.9 ms for the champion, 334.1 ms for physical and 336.9 ms for arrival (eight threads, 25 interleaved calls each after warm-up). The timing spread exceeds the observed differences. [Physical weights](../../runtime/phase_decoder/physical.pt) · [Arrival weights](../../runtime/phase_decoder/arrival.pt)

To reproduce from the project root, use the checkpoint and original verified cache named in `data.py`. The following stages write their outputs to the experiment's `runtime/phase_decoder` and `research/phase_decoder` directories. Preserve the existing outputs before rerunning if both copies are needed.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=8
mkdir -p runtime/phase_decoder
.venv-neural/bin/python -Bu research/phase_decoder/data.py
.venv-neural/bin/python -Bu research/phase_decoder/fit.py physical &
physical_pid=$!
.venv-neural/bin/python -Bu research/phase_decoder/fit.py arrival &
arrival_pid=$!
wait "$physical_pid" && wait "$arrival_pid" && .venv-neural/bin/python -Bu research/phase_decoder/score.py
.venv-neural/bin/python -Bu research/phase_decoder/verify.py
.venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runtime/phase_decoder/test_tmp tests/test_phase_decoder.py
```

Both analytic CPU tests passed in 1.31 seconds using one Torch thread. They exercise exact initial forecast parity, clock alignment across different horizons, parameter counts and the geometry of a nonzero spline. [Tests](../../tests/test_phase_decoder.py)
