# Supervised residual-path retrieval in the champion representation

Adding retrieval increased pooled coordinate RMSE from **0.477415 to 0.483069 yards** on all 62,758 development player-frames. The learned memory lost to the same frozen parametric head in 19 of 32 games. It also raised error in each of the five training-game folds. The largest development loss was for defenders after one second. This implementation misses the 0.450000-yard goal by 0.033069 yards. [Exact results](result.json) · [Frozen protocol](protocol.md)

| Development scope | Rows | Original champion RMSE | Parametric head RMSE | Head with memory RMSE | Gain from memory and 95% interval, yards |
|---|---:|---:|---:|---:|---:|
| All requested frames | 62,758 | 0.479033 | 0.477415 | 0.483069 | −0.005654 [−0.014962, +0.002844] |
| Defenders after 1 second | 12,532 | 0.957043 | 0.953976 | 0.973066 | −0.019090 [−0.038968, −0.002493] |
| All final requested frames | 5,038 | 0.746436 | 0.743284 | 0.748308 | −0.005025 [−0.017531, +0.007161] |
| Defender final requested frames | 3,479 | 0.827066 | 0.824582 | 0.835301 | −0.010719 [−0.024574, +0.000942] |

All RMSEs are in yards. Gain is the memory-disabled score minus the memory-enabled score. Intervals use 2,000 paired whole-game bootstrap draws with replacement (seed 0), recomputing the pooled coordinate score for each draw. The two arms use identical fitted parametric weights. On the development data the control reproduced the existing arrival-phase forecast within 0.000001 yards per coordinate. These 32 games from weeks 17–18 have been inspected previously. [Per-game sums](games.csv) · [Aligned forecasts](../../runtime/supervised_analogs/predictions.parquet)

**Model and donor separation.** The seed-0, pass-120 Huber champion supplies a 256-dimensional context for each requested player at release. Its arrival-phase residual head supplies the parametric correction. The bank stores 40,981 complete physical residual paths from 240 training games in weeks 1–16. A cosine-distance and known-horizon search shortlists 24 same-role tracks. A learned 16-dimensional projection reranks these neighbors, and one set of probabilities weights their complete real residual paths. Each path is aligned along the observed pass direction and linearly interpolated in time using the query's known requested duration. The gate shrinks the resulting analog path toward the frozen parametric prediction. Release features alone select and weight the neighbors. The average development shortlist spanned 22.58 games and 23.91 plays. [Donor audit](bank.json) · [Implementation](learn.py)

On development, the gate assigned the analog path a mean weight of **10.9%**, with a median of 6.9%. The role means were 12.1% for defenders and 8.4% for receivers. The average effective donor count was 5.91 (inverse sum of squared probabilities). Those weights were sufficient for the retrieved paths to worsen late defender forecasts. The overall game interval includes zero. The interval for the late-defender slice favors the memory-disabled head.

**Training-game checks.** Each outer evaluation held out 48 games from fitting the head, reranker and gate, and from every donor bank used by that fit. Training queries also excluded their own fold's donors. For development, the final head and memory used the complete training split and zero development donors. Across all 498,849 training player-frames, the outer-fold scores were 0.438158 yards with memory disabled and 0.446755 with memory enabled. Memory gains by fold were −0.007402, −0.005460, −0.008507, −0.015140 and −0.006880 yards. The frozen champion **had trained on those games**. Its training forecasts and donor residuals are in-sample at the backbone level. A test using residuals from a backbone trained outside each donor game remains a distinct future experiment. [Fit receipts](fits.json) · [Input provenance](preparation.json)

**Cost and replay.** The memory adds 4,355 learned parameters to the existing 36,882-parameter correction head. Storing float32 context keys and padded paths takes 57.70 MB before metadata. The six fits took 21.97 seconds of wall time with six local CPU workers and two Torch threads per worker, using the existing feature archive. The full fit took 966 updates. On already-prepared inputs, the independent two-thread exact search of the unified bank took 0.75 seconds over all 5,038 development queries. Batched prediction using saved shortlists took 0.32 seconds in the original run, excluding full-bank search and champion feature extraction. The independent replay searched all same-role training tracks directly and rebuilt the predictions with separate NumPy rotation and interpolation; it matched within 0.00000080 yards per coordinate. All raw keys, the four reported slices and their paired intervals were checked. [Verification](verification.json) · [Weights](../../runtime/supervised_analogs/full/weights.pt)

Reproduce from the project root using the pinned local source, feature and head files identified in the protocol and preparation receipt. The preparation and scoring stages read checksum-verified original raw coordinates. Progress logs are in `runtime/supervised_analogs/`.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$PWD/runtime/supervised_analogs/tmp"
mkdir -p "$TMPDIR"
for stage in prepare bank learn score verify; do
  .venv-neural/bin/python -u "research/supervised_analogs/$stage.py" || exit 1
done
```
