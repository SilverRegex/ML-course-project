# Ground-truth prefix supervision for players without airborne labels

Using observed positions from previously unrequested players instead of requested players did **not** materially improve the model. On all 62,758 weeks 17–18 player-frames (1,559 plays, 32 games), the two-backbone treatment scored **0.471922 yards**, the matched continuation **0.471924**, and the original two-backbone forecast **0.470690**. The incremental gain was 0.00000267 yards (paired 95% interval −0.00000035 to +0.00000560). Both continuations worsened the pooled score in each week. Keep the original Gaussian member. [Protocol](protocol.md) · [Raw-key scores and fit receipts](fixed_final/result.json) · [Game error totals](fixed_final/games.csv)

The shifted view ended four frames before release. Only the observed suffix of an unrequested player could supply labels; after release its target was absent, not zero. Each pass used all 498,849 ordinary target frames, 662,669 real shifted requested frames, and a comparison term from the same 12,540 eligible plays. The latter contained 163,892 requested or **452,188 previously unrequested** historical player-frames. Both arms started from the same Gaussian pass-120 EMA, updated the same 1,460,290 parameters of the last interaction layer and position decoder for 392 updates, and used the same order and final EMA. No backbone inputs, probabilities or blend weights changed at inference. The four tests include poisoned missing labels and shortened history at the shifted origin. The difference is a continuation result at this horizon and loss weight, not a general claim against learning from all players.

In isolation the original Gaussian member scored 0.479873, the requested prefix continuation 0.481910 and the other-player continuation 0.481909. The two-model evaluation held the integrated member fixed and kept the equal physical-coordinate average. For late defenders the blend changed from 0.947056 to 0.949338. The absolute 0.45 target and the practical promotion screen both failed.

From the repo root, use the pinned Gaussian weights and retained weekly CSVs. Run the commands sequentially with CPU affinity limited to eight cores. [Training and inference log](../../runtime/context_suffix/training.log)

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
taskset -c 72-79 .venv-neural/bin/python -m pytest -q -p no:cacheprovider research/context_suffix/test_suffix.py
taskset -c 72-79 .venv-neural/bin/python -u research/context_suffix/run.py fit runtime/context_suffix/reproduction
taskset -c 72-79 .venv-neural/bin/python -u research/context_suffix/run.py predict runtime/context_suffix/reproduction
taskset -c 72-73 .venv-neural/bin/python research/context_suffix/score.py runtime/context_suffix/reproduction runtime/context_suffix/reproduced_score
```
