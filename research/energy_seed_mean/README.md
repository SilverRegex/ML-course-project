# Equal-cost averaging of the strongest four-path model

**The three-seed mean scored 0.475771 yards** against 0.476609 for the identical heads fitted on mean squared error. Its 0.000838-yard gain won 19/32 games (paired 95% interval −0.001835 to +0.003424). Against three plain Huber champions at 0.478700 the estimated gain was 0.002929 (−0.000682 to +0.006727). Each comparison covers 62,758 weeks 17–18 requests with seed-0/1/2 fixed pass-120 backbones trained on weeks 1–16. Individually these energy models scored 0.472960, 0.483588 and 0.485489. Across-seed averaging did not beat the seed-0 score on this development set. [Final results](fixed_final/result.json) · [Game error totals](fixed_final/games.csv)

The existing three-seed scorer ends at the moving-corridor correction. This [registered comparison](protocol.md) uses the per-player energy head as well. It compares the average of three complete forecasts with three mean-MSE heads, three moving-corridor parents and the three matched plain Huber champions. The consumer does no retraining or extra backbone inference. All families cost three backbone evaluations per play at deployment; comparing the energy average with the single-seed model separately quantifies the effect of additional computation. Both registered new seeds and the matched Huber ensemble passed their full raw replays.

The [single-owner CPU consumer](evaluate.py) ran locally. It checks the upstream source identities, immutable coordinate tables, actual distinct role backbones, and complete fixed-seed roster before writing the averages. It seals the forecasts before reading raw weekly labels. At attachment the seed-0 fixture verified 62,758 forecast rows; it reproduces the energy (0.472960), MSE (0.475372) and native moving-corridor (0.474622) member identities. These are the existing seed-0 scores, not ensemble scores. A synthetic callback test exercises the final arithmetic, data-access order and exact error cancellation across independent members.

[Launch receipt](launch.json) · [Live status](../../runtime/energy_seed_mean/status.json) · [Log](../../runtime/energy_seed_mean/watch.log). The one-shot watcher polls the two upstream completion receipts every 60 seconds. It writes `runtime/energy_seed_mean/final/{forecasts.parquet,sealed.json,games.csv,result.json}` as one directory. Errors remain visible in the heartbeat and log. Run the first two commands anytime to check the fixture and the arithmetic. Run the third only if reattaching after a stopped process; an active lock or completed output prevents a duplicate.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 66-67 .venv-neural/bin/python research/energy_seed_mean/evaluate.py fixture
taskset -c 66-67 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/energy_seed_mean/test_evaluate.py
taskset -c 66-67 .venv-neural/bin/python -u research/energy_seed_mean/evaluate.py watch
```
