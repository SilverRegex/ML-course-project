# Predicting per-player weights for four frozen paths

**Keep the original weights for the seed-0 Gaussian/role pair.** Learning from the best training-track mixture gave a lower development error than directly fitting coordinates at all three seeds. But on the primary seed-0 comparison it scored **0.471612 yd**, worse than the untouched **0.470690 yd**. It won 18/32 games versus untouched: gain −0.000922 yd (paired 95% interval −0.003234 to +0.000998). Against the matched direct fit it won 22/32: gain +0.000857 (−0.002376 to +0.003679). A better training signal than the direct fit was not sufficient reason to replace the original probabilities.

| Role backbone | Untouched weights | Direct coordinate fit | Distilled training-track weights |
|---|---:|---:|---:|
| Seed 0 (primary) | 0.470690 | 0.472470 | 0.471612 |
| Seed 1 | 0.476762 | 0.480237 | 0.476696 |
| Seed 2 | 0.477804 | 0.480551 | 0.477586 |
| Equal mean over three role seeds | 0.473851 | 0.476051 | 0.474289 |

Entries are pooled coordinate RMSE in yards on all 62,758 original player-frame requests (weeks 17–18, 1,559 plays, 32 games). The seed-0 Gaussian is always **half** of the deployment mean, including the final row. The small distilled gains over untouched at seeds 1 and 2 have intervals spanning zero. The three-seed mean also failed to improve on its untouched counterpart (−0.000438 yd, interval −0.001917 to +0.000849). All intervals use 2,000 paired whole-game resamples, seed 0. These development games have been inspected repeatedly.

All six heads used identical initialization, 9,124 learned parameters, and 1,288 updates over eight passes of 40,981 tracks (498,849 requested frames; weeks 1–16). For each role seed, both heads started at the native shared-per-play probabilities and used only release information to predict player-specific probabilities. Neither head changed the four path geometries. The direct fit minimized the actual half-Gaussian pair's coordinate squared error. The second head learned the best constant mixture for each **training** track, weighted by track length. No development hindsight weights were computed or supplied to either head. At seed 0 the distilled head moved about 10% of per-track probability mass on average, versus 14% for the direct head. [Protocol](protocol.md) · [All individual/pair scores, slices and intervals](run/score/result.json) · [Game sums](run/score/games.csv)

The [source audit](run/seal.json) reconstructs every frozen path against the corresponding seed's archived offsets. An independent [CPU replay](run/verification.json) regenerated all 25 point forecasts directly from original one-play observations, reversed request order and serialized weights, without reading the weekly feature packs. Maximum discrepancy was 0.00000110 yd per coordinate. All 144 interval endpoints agreed within 0.000000012 yd and all win counts matched. Original raw inputs, source weights and Gaussian release shards are checksum-pinned; the six fitted checkpoints and inference probabilities are under `run/{direct,distilled}/seed_{0,1,2}/`. Temporary training packs can be regenerated from their [manifest](run/packed/manifest.json). [Launch and training logs](run/logs/)

Reproduce from the repository root with a fresh output directory. Weekly CPU preparation and both GPU processes run under the launcher; the scorer opens development labels only after all six forecasts are sealed.

```bash
study=research/path_responsibility; out=$study/repeat
bash "$study/launch.sh" "$out"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
.venv-neural/bin/python -Bu "$study/score.py" seal "$out"
.venv-neural/bin/python -Bu "$study/score.py" score "$out"
taskset -c 32-47 .venv-neural/bin/python -Bu "$study/verify.py" "$out"
```
