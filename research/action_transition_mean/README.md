# Previous acceleration actions improved sequence likelihood and worsened position forecasts

The state-dependent head missed the promotion gate on every comparison required for advancement. Across 62,758 original requested player-frames in weeks 17–18, its coordinate RMSE was **0.478208 yards**. The matched rank-one head scored **0.475538**, and their untouched seed-0 role/corridor/player-energy parent scored **0.472960**. Both fitted heads used the same release observations, frozen parent, six acceleration classes per role, trainable tensors, initialization and 784 updates. Only the state-dependent head could give different next-action probabilities to different predecessor actions. [Frozen protocol](protocol.md) · [Training record](run/fit.json)

| Development metric | Untouched parent | Rank-one transitions | State-dependent transitions |
|---|---:|---:|---:|
| Pooled coordinate RMSE, yards | 0.472960 | 0.475538 | 0.478208 |
| Week 17, 33,076 rows | 0.461131 | 0.461914 | 0.462790 |
| Week 18, 29,682 rows | 0.485803 | 0.490274 | 0.494824 |
| Defenders after frame 10, 12,532 rows | 0.950905 | 0.955383 | 0.960538 |
| Equal mean with the same Gaussian champion, all rows | 0.470690 | 0.471594 | 0.472487 |
| Observed action sequence negative log likelihood, nats per block | — | 0.909669 | 0.864885 |

The state-dependent model increased RMSE by **0.005248 yards** versus the parent (paired 95% interval **0.000949–0.009996**) and **0.002671 yards** versus rank-one (**0.000227–0.005057**). Each interval uses 2,000 paired whole-game resamples, seed 0, across 32 development games and 1,559 plays. It beat each comparator in 11 of the 32 games. The observed action sequence was more probable under the state-dependent head on 22,637 blocks. Release-only marginalization over those sequences moved the point forecast farther from measured positions. This single-seed pilot used previously examined development games. The absolute target was 0.450000 yards. [Raw-key result](evaluation/result.json) · [Game totals and slices](evaluation/games.csv)

## Verification

The train-only prototype fit included all 180,340 action blocks from 12,544 retained plays in 240 games in weeks 1–16. Of those blocks, 14,308 had one frame and 13,555 had two. Independent raw-label reconstruction gave the same class on every block. The raw weekly files contain five complete plays outside the retained split, accounting for 1,329 rows. The scorer uses the hashed retained roster for this training audit. All 62,758 raw development keys matched, and all 125,516 archived parent coordinates agreed bit for bit. Standard matrix propagation and a second physical integrator replayed both sealed heads within 0.00000049 yards per coordinate. Nine CPU tests covered exhaustive enumeration and gradients, state-dependent and rank-one counterexamples, initialization, heading fallback, partial blocks and poisoned padding. [Scorer](score.py) · [Tests](test_model.py) · [Test output](../../logs/handoff/action_transition_tests.log)

The fit used four pinned CPU cores and took 15.2 seconds including prototype learning and initialization checks. This time excludes the upstream frozen forecasts. Each trainable head had 26,218 parameters. Each produced exactly zero initial correction across all 997,698 retained training coordinates. [Fit record](run/fit.json) · [Forecast seal](run/seal.json)

## Reproduce from the repository root

Git retains the implementation, frozen protocol, prototype and fit receipts,
forecast hashes, and per-game evaluation. The fitted `.pt` heads, forecast
Parquet and repetitive logs remain local and are ignored. The commands below
also require the upstream frozen features and parent predictions referenced by
`study.py`; a source-only clone does not contain these runtime artifacts.
The current CPU test rerun is in `../../logs/handoff/action_transition_tests.log`.

The following commands use a fresh output directory within this study. The existing sealed run is in `run`, and its scores are in `evaluation`.

```bash
study=research/action_transition_mean
cpu_python=(taskset -c 36-39 env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=1 .venv-neural/bin/python -B)
"${cpu_python[@]}" -m pytest -q -p no:cacheprovider "$study/test_model.py"
"${cpu_python[@]}" "$study/study.py" fit "$study/reproduction/run"
"${cpu_python[@]}" "$study/study.py" predict "$study/reproduction/run"
"${cpu_python[@]}" "$study/score.py" "$study/reproduction/run" "$study/reproduction/evaluation"
```

The protocol SHA-256 is `3d0bdf987ddc50afb1d882d161a13491980b152982df85ff53dd0d3dbc46cb00`. The sealed forecast SHA-256 is `6e6c42f58ac640df9862b57562ccc95e41439ed3a22ad89df9637cf07234e3f7`. The raw-key result SHA-256 is `e9d9f77a38da77cd70691c7fcc93918412900cd2b1a8e8688fb6eb6c66a8d050`.
