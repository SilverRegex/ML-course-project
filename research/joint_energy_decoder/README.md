# Four conditional scene paths with shared probabilities

**Per-player energy gave the lowest expected-trajectory RMSE at 0.476847 yards.** Joint-energy training scored 0.477535, and training the same head by MSE of its expectation scored 0.479960. The starting champion scored 0.479033. Per-player energy improved over mean MSE by 0.003113 yards (paired 95% interval 0.001069 to 0.005180), with 25 wins across 32 games. Its gain over the frozen champion was 0.002187 yards (−0.001332 to +0.006233). It finished 0.026847 yards above the 0.450000 target. [Frozen protocol](protocol.md) · [Full results](result.json)

| Training objective | Expected-path RMSE | Late-defender RMSE | Joint energy score | Per-player energy score |
|---|---:|---:|---:|---:|
| Frozen champion, point mass | 0.479033 | 0.957043 | 0.360805 | 0.315058 |
| MSE of four-path expectation | 0.479960 | 0.957823 | 0.296003 | 0.258507 |
| Per-player energy | **0.476847** | **0.953533** | 0.284056 | **0.240863** |
| Joint scene energy | 0.477535 | 0.955118 | **0.283936** | 0.244992 |

All four metrics are in field yards, lower is better. Development included all 62,758 original requested player-frames in 1,559 plays from weeks 17–18. Late defenders contributed 12,532 rows after the first second. Every point prediction was the probability-weighted expectation of all four trajectories. The joint fit’s point error exceeded the per-player fit by 0.000689 yards (0.000015 to 0.001391); the joint fit won 11 of 32 games. Bootstrap intervals use 2,000 paired whole-game draws with replacement, seed 0, each pooling the sampled rows and their errors. All six point comparisons and both roles are in the result. [Per-game counts and errors](games.csv)

## What changed in the forecast distribution

Joint training reduced the joint energy score relative to per-player training by **0.000120 yards** (paired 95% interval **−0.000386 to +0.000600**). It increased the per-player energy score by **0.004129 yards** (**0.003648 to 0.004668**) and had higher per-player energy in all 32 games. The former comparison measures both player marginals and how their paths are linked; the latter scores each player's entire trajectory separately.

The fixed coupling diagnostic isolated the link across players. It kept each player's four paths and their probabilities exactly and changed which paths occurred together. On the 1,423 multi-player plays (61,732 rows), the joint-trained model’s score improved from **0.287650 to 0.278930** after recoupling, a gain of **0.008719 yards** (**0.007905 to 0.009554**) in all 32 games. The expected coordinates and the per-player energy score stayed identical. The diagnostic can use more than four joint combinations, so this comparison also reflects the limited support of a four-atom joint law. The per-player-trained and mean-MSE fits showed the same direction under this diagnostic. [Scoring and exact recoupling](evaluate_pilot.py)

The four atoms describe possible joint futures conditional on release observations. A conditional draw would choose one scene index and apply its corresponding paths to every requested player. Forecast probabilities stayed distributed over the four paths. Mean effective component counts were 3.986 for mean MSE, 3.989 for per-player energy and 3.989 for joint energy. No development play had a largest probability above 0.95. The lowest observed distance between any two joint-trained scene paths was 0.00808 yards per coordinate. These diagnostics establish distinct predicted paths; the evidence for their realism comes from the distribution scores, and the fixed-marginal comparison favored a different coupling. [Independent checks](verification.json)

## Matched pilot and verification

The only preceding registered implementation was the scoring primitive and its tests. The earlier scene-intents model used mixture likelihood and point-mean MSE. This pilot fitted the three registered objectives separately. The head adds four smooth physical-yard residual paths to the same frozen champion proposal and computes one softmax over four scene probabilities. It uses 19,620 trainable parameters, with distinct initial offsets and a zero initial probability-weighted correction. The three fits had identical initialization, seed 37, optimizer, batch order, final checkpoint rule and inference computation. Each trained for eight complete passes, 1,568 AdamW updates, on all 498,849 training player-frames from 12,544 true-release plays in weeks 1–16. Frozen context and mean came from the seed-0 pass-120 Huber EMA and pinned phase-decoder extraction. This is a one-seed decoder screen on a previously inspected development split. [Registration](../primary_path_scores/README.md) · [Head and objectives](scene.py) · [Training](fit.py)

Checks covered physical scale, zero initial mean correction, mask and padding gradients, and joint permutations of the four paths and their logits. A synthetic law with matched player marginals and different joint dependence exercised the registered primitive. Six registered tests passed. The evaluator independently reconstructed all expected coordinates exactly from the stored atoms and shared probabilities. A second implementation explicitly constructed the recoupled support points and used condensed Euclidean pair distances to rescore 4,677 scene-and-arm combinations. The largest discrepancy across joint, per-player, and recoupled energy scores was `6.67e−16` yards. All six paired RMSE intervals were independently reproduced against the raw weekly CSVs. [Tests](tests.log) · [Independent verification](verify.py)

The prediction process reloaded each fitted head and rebuilt the champion features from the raw release inputs, with the origin encoder supplying dummy futures. It sealed the expected forecasts, four offsets and scene probabilities before scoring. Linux Landlock denied reads of weekly outputs, the label-containing cache and archived development forecasts/labels. Evaluation uses one frozen champion pass and one head per arm. The mean-MSE, per-player-energy and joint-energy fits took 7.98, 13.12 and 12.64 seconds respectively on four local CPU cores. The complete three-head development replay took 32.13 seconds including raw input preparation. Added artifacts occupied about 12 MB. [Sealed forecast code](forecast.py) · [Fit and replay hashes](result.json)

Reproduce from the project root with the existing frozen training extraction and verified raw inputs, selecting a fresh output root. The recorded run used cores 0–3.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
d=runtime/joint_energy_decoder/repeat
taskset -c 0-3 .venv-neural/bin/python research/joint_energy_decoder/fit.py --output "$d/fit"
taskset -c 0-3 .venv-neural/bin/python research/joint_energy_decoder/forecast.py --fit "$d/fit" --output "$d/release"
taskset -c 0-3 .venv-neural/bin/python research/joint_energy_decoder/evaluate_pilot.py --fit "$d/fit" --release "$d/release" --output "$d/evaluation"
taskset -c 0-3 .venv-neural/bin/python research/joint_energy_decoder/verify.py --run "$d"
taskset -c 0-3 .venv-neural/bin/python -m pytest -p no:cacheprovider --basetemp="$d/test_tmp" -q tests/test_primary_path_scores.py
```
