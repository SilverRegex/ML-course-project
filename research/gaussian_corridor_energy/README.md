# Does a four-path forecast help both members of the ensemble?

No. Keeping the role-specialized four-path forecast and the 50/50 weights fixed, adapting the Gaussian member increased pooled RMSE from **0.470690 to 0.471817 yards**. The candidate won 14/32 games; its paired gain was −0.001126 yards (95% whole-game interval −0.003309 to +0.001028). It missed both the practical promotion rule and the 0.450000-yard target. Neither validation week improved. Keep the original Gaussian member in this pair.

| Gaussian member | Member alone | Equal mean with fixed role model |
|---|---:|---:|
| Original | 0.479873 | **0.470690** |
| Moving ball corridor | **0.479606** | 0.471029 |
| Corridor and four paths, mean squared error | 0.483629 | 0.472194 |
| Corridor and four paths, per-player energy | 0.481762 | 0.471817 |

The moving corridor slightly improved the individual Gaussian forecast while making its ensemble worse. The energy loss beat the matched squared-error blend by 0.000378 yards (17/32 games; interval −0.000551 to +0.001310). Late-defender ensemble RMSE rose from 0.947056 to 0.948201. The earlier successful transfer on the role backbone does not establish transfer on this backbone.

The seed-0 backbones used the fixed pass-120 EMA. The added Gaussian corridor had 1,932 updates and each of two identically initialized trajectory heads had 1,568 updates. All fits used 12,544 retained training plays (weeks 1–16). The score covers every original request in weeks 17–18: 62,758 player-frames, 1,559 plays and 32 games. Intervals use 2,000 paired whole-game draws, seed 0. These are repeatedly inspected development games, not an official test. [Registered design](protocol.md) · [Scores, source and weight hashes](fixed_final/result.json) · [Game error totals](fixed_final/games.csv)

Reproduce from the project root using the pinned release weights, original CSVs and training proposal shards identified by `fit.py`. Run the three steps on a fresh directory with four or fewer CPU cores:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=runtime/gaussian_corridor_energy/reproduction
taskset -c 64-67 .venv-neural/bin/python research/gaussian_corridor_energy/fit.py fit "$run"
taskset -c 64-67 .venv-neural/bin/python research/gaussian_corridor_energy/fit.py predict "$run"
taskset -c 64-65 .venv-neural/bin/python research/gaussian_corridor_energy/score.py "$run" "${run}_score"
```
