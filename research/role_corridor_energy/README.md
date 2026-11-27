# Per-player energy on the role-specialized moving-corridor model

**The energy-trained head scored 0.472960 yards RMSE**, compared with **0.474622** for the untouched integrated model and **0.475372** for the identical head trained on MSE of its expectation. Its gain over the untouched model was **0.001661 yards** (paired 95% interval **−0.001408 to +0.004806**, 20 of 32 games improved). Its gain over the MSE head was **0.002412 yards** (**−0.000453 to +0.005151**, 26 of 32). Both overall intervals include zero. The energy head finished **0.022960 yards above the 0.450000 target**. [Frozen protocol](protocol.md) · [Full results](result.json)

| Development subset | Player-frames | Untouched RMSE | Mean-MSE head RMSE | Per-player energy head RMSE |
|---|---:|---:|---:|---:|
| All | 62,758 | 0.474622 | 0.475372 | **0.472960** |
| Week 17 | 33,076 | 0.464845 | 0.464828 | **0.461131** |
| Week 18 | 29,682 | **0.485284** | 0.486853 | 0.485803 |
| Defenders | 44,792 | 0.523276 | 0.524577 | **0.522627** |
| Targeted receivers | 17,966 | 0.322829 | 0.321418 | **0.316877** |
| Defenders after one second | 12,532 | 0.952146 | 0.953833 | **0.950905** |
| Defenders on requests of 15+ frames | 20,893 | 0.728500 | 0.729481 | **0.727135** |

All scores are pooled per-coordinate RMSE in original field yards. Each paired interval uses 2,000 whole-game bootstrap draws with replacement, seed 0, recomputing pooled RMSE using the sampled games’ coordinate counts. There are 16 games in each week and 32 in the full and defender comparisons. [Per-game point errors](point_games.csv)

| Subset | Energy head gain over untouched, yards [95% interval] | Energy head gain over MSE, yards [95% interval] |
|---|---:|---:|
| Week 17 | +0.003714 [−0.000389, +0.007608] | +0.003697 [−0.000332, +0.007404] |
| Week 18 | −0.000519 [−0.005016, +0.003482] | +0.001050 [−0.003000, +0.004563] |
| Targeted receivers | +0.005951 [+0.001905, +0.010624] | +0.004540 [+0.001068, +0.008363] |
| Defenders after one second | +0.001241 [−0.006305, +0.008482] | +0.002928 [−0.004135, +0.009419] |
| Defenders on requests of 15+ frames | +0.001365 [−0.004713, +0.007262] | +0.002346 [−0.003216, +0.007472] |

The MSE head worsened pooled RMSE by 0.000750 yards compared with the untouched model. The energy head’s pooled point improvement was concentrated in week 17. The receiver gain was larger than the defender gain. These are one-seed estimates on a development split that informed the earlier choice of objective and backbone.

The small [fitted energy head](player_energy.pt) and [sealed original-field point forecasts](means.parquet) are versioned with this study. Their SHA-256 values match the training receipt and release seal. The separate [comparison with the untouched champion and target error budget](../energy_error_budget/README.md) uses the same complete raw request keys.

## Distribution and transfer

The per-player energy scores were **0.240064 yards** for the energy-trained head, **0.257329** for the MSE head and **0.313601** for the untouched model evaluated as a point mass. The energy-head gain over MSE was **0.017265 yards** (paired 95% interval **+0.015375 to +0.019215**), positive in all 32 games. The energy head’s mean effective number of components was 3.987 out of four. Its largest single probability on any development play was 0.3153. The reported point forecast is always the probability-weighted mean. The distribution score measures each player's whole-trajectory marginal. [Per-game energy-score totals](energy_games.csv)

This transfer kept the original 19,620-parameter four-atom head, seed 37, state initialization, play permutations, optimizer settings, batch size 64 and eight passes (1,568 updates per arm). Initialization and cumulative shuffle SHA-256 values matched the earlier experiment. Both new heads used **only** the role model’s post-interaction representation and the moving-corridor-corrected proposal. When a sampled forecast time exceeded the request horizon, both heads used the integrated terminal position. Both trained only on the original 498,849 requested player-frames across 12,544 retained plays from weeks 1–16. Shared parameters of the frozen role model and corridor received no updates. [Training implementation](fit.py) · [Preceding four-path comparison](../joint_energy_decoder/README.md)

Per-player energy also achieved lower pooled point RMSE than mean MSE on the earlier plain champion. On this integrated model, the pooled point difference is smaller and its interval crosses zero. The present comparison supports transfer of the **marginal energy-score gain** under this recipe. Cross-player dependence, independently trained backbone seeds and new-season accuracy remain unmeasured in this pilot.

## Baseline parity, sealing and cost

The exact role checkpoint and moving-corridor weights matched their source SHA-256 values. The scorer verified the archived integrated forecast parquet SHA-256 `bd82a23d764fbefe7cc958518309128a4af44d2d381fea4412ba27f37c0ac1d0`. All 62,758 game/play/player/frame keys, horizons and roles matched the archived requests, and the same keys matched the raw weekly outputs. **95,641 of 125,516 coordinates were bitwise equal.** Maximum coordinate discrepancy was **9.63e−7 yards** (tolerance 2e−4). The archived RMSE was **0.47462162481402564** and the replay gave **0.4746216247939523**, a difference of **−2.01e−11 yards** (tolerance 2e−6). The receipt also records the distinct ordered FP64 coordinate hashes. All matched comparisons use the replayed integrated forecast. [Parity and source identities](result.json)

A separate Linux Landlock process regenerated the release representations and current proposals directly from the two weekly input CSVs and fixed weights. It wrote and hashed the three point forecasts, both sets of atom offsets and the probabilities before scoring. The operating system denied access to the development output CSVs, upstream forecast/feature parquets and future-containing cache. Independent raw-key verification reproduced all 24 subgroup point intervals and all three marginal energy-score intervals, including a separate trajectory-distance calculation on 5,038 requested tracks. [Sealed predictor](forecast.py) · [Verification](verification.json)

Rebuilding the 16 training weeks took 135.1 seconds. The two fits took 8.44 seconds (MSE) and 13.33 seconds (energy), and the complete sealed replay took 18.73 seconds. Execution used four local CPU cores. The two assigned directories contain about 8.3 MB of new artifacts. The energy-head checkpoint SHA-256 is `6a7ec161ab2b55374875ebe44707b0c444b5bcd50324da29b3f5e4c9be79527d`. The sealed forecast SHA-256 is `30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b`. [Energy head](../../runtime/role_corridor_energy/fit/player_energy.pt) · [Matched MSE head](../../runtime/role_corridor_energy/fit/mean_mse.pt)

Reproduce from the project root using the pinned local role checkpoint, moving readout and raw weekly files. The recorded local CPU affinity was cores 0–3. Use a fresh output root.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=1
d=runtime/role_corridor_energy/repeat
taskset -c 0-3 .venv-neural/bin/python research/role_corridor_energy/fit.py --output "$d/fit"
taskset -c 0-3 .venv-neural/bin/python research/role_corridor_energy/forecast.py --fit "$d/fit" --output "$d/release"
taskset -c 0-3 .venv-neural/bin/python research/role_corridor_energy/score_transfer.py --fit "$d/fit" --release "$d/release" --output "$d/evaluation"
taskset -c 0-3 .venv-neural/bin/python research/role_corridor_energy/verify.py --run "$d"
```
