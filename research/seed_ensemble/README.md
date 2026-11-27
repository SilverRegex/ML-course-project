# Compare three independent training seeds at the same inference budget

**Three equally weighted role models with the moving corridor scored 0.477088 yards, versus 0.478700 for three plain Huber champions.** The 0.001612-yard gain won 22/32 games (paired 95% interval −0.001333 to +0.004648). The same correction on the plain champions gave 0.476687. These fixed pass-120 EMAs used seeds 0, 1 and 2, weeks 1–16 training and every one of the 62,758 original weeks 17–18 targets. No four-path heads are used in this comparison. [Final scores](fixed_final/result.json) · [Per-game sums](fixed_final/games.csv)

The consumer is a local CPU job. It waits for both [per-seed confirmations](../role_corridor_confirmation/README.md), validates the source identities, and then applies the [frozen equal-weight rule](protocol.md) to each family. No GPU, network request, fit or checkpoint selection is involved. The cursor is the upstream `confirmation.json`; a partial ensemble is never scored. The primary comparison has three backbone evaluations per model family. The integrated system also pays for three small corridor corrections.

`runtime/seed_ensemble/status.json` records the last check and whether the upstream heartbeat is stale. The detached process writes exceptions to `runtime/seed_ensemble/watch.log` and publishes a failure state. The final forecasts, their seal, raw-label scores, per-game sums and paired intervals appear atomically in `runtime/seed_ensemble/final/`. Per-game sums are squared errors averaged across x/y and summed over rows. The local launch receipt is `runtime/seed_ensemble/launch.json`. [Scorer](score.py) · [Numerical fixture](test_score.py)

The seed-zero check reads the six forecast variants on all 62,758 original requests and verifies their source receipts; it does not produce an ensemble result. A separate numerical fixture checks exact error cancellation and game weighting. Run from the project root:

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python research/seed_ensemble/score.py --check
.venv-neural/bin/python -m pytest -q -p no:cacheprovider research/seed_ensemble/test_score.py
.venv-neural/bin/python -u research/seed_ensemble/score.py --watch
```

The watcher takes its own lock and only reads the producer directory. When the output directory already exists, inspect the final receipt instead of starting another watcher.
