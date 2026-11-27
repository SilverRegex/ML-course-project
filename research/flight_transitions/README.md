# Training a release-time rollout on real in-flight states

Adding real-prefix one-step supervision scored **0.479184 yards** of pooled per-coordinate RMSE. The matched free-rollout-only control scored **0.478718** and the frozen Huber champion scored **0.479033**. The added supervision increased error by **0.000465 yards** against the control (paired 95% interval **−0.000232 to +0.001124**). The interval includes zero. The observed-state model finished 0.029184 yards above the 0.450000 target. [Prespecified protocol](protocol.md) · [Full results](result.json)

The backbone was the seed-0 pass-120 Huber EMA trained on weeks 1–16. Both transition fits used seed 31. Development included all 62,758 original player-frame keys from 1,559 plays and 32 games in weeks 17–18. Each forecast started at the real release and used the model’s own predicted residual states thereafter. [Game counts and squared errors](games.csv)

| Development slice | Rows | Frozen champion | Free rollout only | Free rollout + observed-state supervision |
|---|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.478718 | 0.479184 |
| Defenders | 44,792 | 0.525832 | 0.525425 | 0.525735 |
| Receivers | 17,966 | 0.335007 | 0.335026 | 0.336136 |
| Frames 1–10 | 46,160 | 0.156993 | 0.157159 | 0.157287 |
| Frames 11–32 | 16,598 | 0.893927 | 0.893208 | 0.894089 |
| Defenders, frames 11–32 | 12,532 | 0.957043 | 0.956243 | 0.956798 |
| Receivers, frames 11–32 | 4,066 | 0.662596 | 0.662196 | 0.664574 |

| Candidate | Comparator | Comparator RMSE minus candidate RMSE, yards | Paired 95% interval, yards | Games won / 32 |
|---|---|---:|---:|---:|
| Free rollout only | Champion | +0.000315 | [−0.000170, +0.000863] | 18 |
| Free rollout + observed-state supervision | Champion | −0.000151 | [−0.001028, +0.000823] | 16 |
| Free rollout + observed-state supervision | Free rollout only | −0.000465 | [−0.001124, +0.000232] | 14 |

Intervals use 2,000 paired resamples of 32 whole games with replacement, seed 0. Each draw recomputes pooled RMSE using sampled row counts. Both the late-defender and late-receiver point estimates favored the free-rollout control. The comparisons condition on one backbone, one training seed and a repeatedly inspected development split.

## Training and evaluation boundaries

The fixed transition learns a two-coordinate correction to the frozen champion proposal. Its context includes the release motion, known flight length, role, ball landing point, focal champion trajectory and targeted receiver’s champion trajectory. A shared 678-parameter network predicts the gains on the last residual position and residual step, plus a bounded increment. The residual starts at zero. Only the position and step states evolve during rollout. In the observed-state training term, each real training prefix supplies the previous two residuals for predicting the actual next position. A separate full rollout from release receives gradients in both arms. [Transition and objective](model.py)

The revision addresses a different training question from Yannan Chen’s publicly described “virtual pre&post pass cut.” That approach changes the forecast cut. Here the champion always makes its proposal at true release, and the real in-flight prefix is used to supervise a transition within that fixed forecast. This is a conceptual comparison. The local origin-innovation experiment used observed pre-release tracking to correct a forecast made four frames earlier. This pilot reads the direct release proposal from that extraction and omits all earlier-origin predictions and innovations. [Yannan Chen’s writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/public-23rd-solution-data-augmentation) · [Origin-innovation experiment](../origin_innovation/README.md)

All 498,849 training rows were used, including the 72 rows ineligible for the older earlier-origin method. Across 40,981 requested training tracks there were **457,868 distinct player-frame transitions with a real post-release predecessor**. Each of eight passes used every such transition in the observed-state arm. Both arms had the same parameter initialization, track shuffle, 83 updates per pass and 664 total updates. Both received full-rollout position supervision on every valid training row. [Training record](result.json)

Only an explicit allowlist of release-time proposal columns and three observation fields from the verified cache could enter the model. Both final models were saved before development inference. Development forecasts were written as coordinates and keys before opening the development label files. An independent rerun denied all label-parquet reads while reconstructing both forecast tables, reproduced both bit for bit, checked the observed-state recurrence against a manual per-prefix calculation, and reproduced the three paired intervals from raw weekly CSVs. [Data boundary](data.py) · [Verification](verify.py) · [Verification receipt](verification.json)

## Cost and reproduction

With two PyTorch CPU threads and one BLAS thread, the incremental fits took **3.78 seconds** for free rollout and **3.58 seconds** with both losses. Each pass used batches of at most 512 tracks grouped by horizon. Full development rollout from prepared input tensors took **0.018 seconds** and **0.017 seconds**, respectively. The entire run, including input preparation, both fits, both replays and raw-key scoring, took **22.48 seconds**. The cached release-time backbone inference is excluded from these incremental times. Each saved transition checkpoint is about 5 KB. The experiment wrote less than 4 MB across the research and runtime directories. [Execution log](../../runtime/flight_transitions/run.log)

Reproduction uses Python 3.13.11, PyTorch 2.6.0+cu124 on CPU, NumPy 2.5.5, pandas 2.3.3 and PyArrow 22.0.0. Use the project environment with the existing origin-innovation extraction, the original leading-reference cache and the weekly raw CSVs. The result pins the source files, feature and label parquets, champion checkpoint, normalization, shuffle, initial states, final checkpoints and keyed forecasts. The joint checkpoint SHA-256 is `82496b39d88846ca98945599c9e3b7b5743797bef4af2d680a79918597ac6e7a`. The free-only checkpoint SHA-256 is `ae69de718d114990f7906a876e2a7333d0dc2938ab8e72b0af8996f2370891a7`. [Input manifest](../origin_innovation/extraction_manifest.json) · [Run artifact hashes](result.json)

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python -u research/flight_transitions/pilot.py --output runtime/flight_transitions/replay
.venv-neural/bin/python research/flight_transitions/verify.py --output runtime/flight_transitions/replay
```
