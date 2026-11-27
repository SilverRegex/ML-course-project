# Do gradients from different forecast origins deserve different weights?

**Keep constant weights for this decoder continuation.** True-release feedback on separate training games learned to emphasize late defender targets at actual release. That change improved development RMSE by **0.000049 yards** over the matched constant-weight decoder, with a paired 95% game interval of **−0.000024 to +0.000121** and 19 wins in 32 games. The gain fell below the prespecified 0.005-yard threshold. Both decoders improved on their common starting checkpoint. The constant arm achieved almost all of that improvement. [Frozen protocol](protocol.md) · [Full result and fit receipts](result.json)

| Fixed checkpoint | Pooled RMSE, yards | Week 17 | Week 18 | Gain vs source and paired 95% interval, yards |
|---|---:|---:|---:|---:|
| Pass-120 Huber champion EMA | 0.479033 | 0.477092 | 0.481187 | — |
| Constant training weights | 0.477599 | 0.474785 | 0.480716 | +0.001434 [+0.000508, +0.002437] |
| Learned training weights | 0.477550 | 0.474707 | 0.480699 | +0.001483 [+0.000575, +0.002461] |

Both final decoder EMAs were scored on **62,758 original player/frame requests, 1,559 plays and 32 games** in weeks 17–18. Intervals use 2,000 paired whole-game resamples, seed 0. On defender frames 11 onward, RMSE was 0.954708 learned and 0.954784 constant. For receivers it was 0.333005 learned and 0.333086 constant. These development games have been examined in previous studies. [Per-game error sums](games.csv) · [Original-coordinate predictions](forecasts.parquet)

## What the algorithm learned

Each weight multiplies a target row’s contribution to the decoder gradient. The mean column weights each batch’s multiplier by the number of rows from that group. The final column evaluates the final logits at the full inner-training exposure proportions. The row-weighted mean multiplier is exactly one in each batch, up to floating-point rounding. All constant-arm multipliers equal one.

| Training origin | Requested player | Post-release frame | Mean weight | Final weight |
|---|---|---|---:|---:|
| Actual release | Defender | 1–10 | 1.069 | 1.160 |
| Actual release | Defender | 11+ | 1.207 | 1.253 |
| Actual release | Receiver | 1–10 | 1.055 | 1.107 |
| Actual release | Receiver | 11+ | 0.945 | 0.913 |
| Four frames earlier | Defender | 1–10 | 0.939 | 0.925 |
| Four frames earlier | Defender | 11+ | 0.986 | 0.792 |
| Four frames earlier | Receiver | 1–10 | 0.791 | 0.740 |
| Four frames earlier | Receiver | 11+ | 0.949 | 0.778 |

The model starts from a fixed seed-0 champion already trained on all 240 games from weeks 1–16. Decoder adaptation used **192 games and 10,009 plays** for parameter updates. The 48 games and 2,535 plays in pre-existing training fold 0 supplied actual-release feedback. They were disjoint from the parameter-update games throughout adaptation. Per pass, the inner groups contributed 398,791 release and 398,719 earlier-origin post-release coordinate pairs. Both arms received identical examples in identical order for three passes. For each feedback batch both performed the same model forward and computed the same number of gradient products; the learned arm used the resulting derivative to update its eight weighting parameters for the next step. The feedback game labels were never directly used for a decoder update. After the third pass, the feedback-set batch MSE averaged 0.174344 yd² learned and 0.174409 yd² constant. This feedback score reuses games that determined the weights.

## Gradient update and checks

The paired inputs follow the four-frame inference study. The earlier observation sequence is cut before windowing and its source horizon is extended by four. Losses use only the original post-release targets at their aligned times. Earlier-origin targets are real observations with a different forecast origin. The prior decoder continuation varied which origins trained the network, and the paired-origin distillation study changed the early view’s target. Here both arms use the same views and the same observed targets. The only intervention is how each group’s gradient contributes to the decoder step. [Origin encoder](../origin_innovation/extract.py) · [Paired training states](../origin_distillation/paired.py) · [Prior decoder continuation](../decoder_adaptation/README.md)

For group exposure fractions \(p_i\), logits \(l_i\), and \(a_i=\tanh(l_i)\), the multiplier is \(w_i=1+0.45(a_i-\sum_j p_j a_j)\). Its attainable range lies within [0.1, 1.9]. The inner step uses group gradients of physical coordinate MSE and a diagonal scale derived from their exposure-weighted second moments. Define \(A_i\) as the dot product of group \(i\)'s gradient with the diagonally scaled feedback gradient **at the updated decoder**. The negative derivative of feedback loss with respect to logit \(i\) is proportional to \(p_i(1-a_i^2)(A_i-\sum_j p_j A_j)\). The implementation includes the learning-rate and momentum factors explicitly. Adam updates eight logits with this one-step derivative. A central-difference test on a smooth objective gave a maximum absolute error of 4.39 × 10⁻¹¹. The method differentiates one update holding the incoming optimizer state fixed. [Training implementation](fit.py)

Each arm updated 407,362 parameters in the trajectory projection, convolutional decoder and final xy layer over **471 optimizer updates**. The final EMA uses decay 0.99. Replaying the saved decoder tensors requires one standard release-time champion forward. During verification, every per-pass row count matched the keyed training parquets, the first constant and learned update diagnostics matched exactly, and the normalized weights reproduced at every step. Independent raw-target rescoring reproduced the pooled scores and intervals within 4.36 × 10⁻¹⁶ yards. [Verification receipt](verification.json)

Shared preparation took 243.4 wall seconds and 752.2 CPU seconds. Fitting took 72.3 wall seconds for constant weights and 72.6 for learned weights, running concurrently with four CPU threads per arm. Those fits consumed 286.4 and 287.6 CPU seconds. Final two-model replay took 33.1 wall seconds. The matched constant arm computes feedback diagnostics to equalize work in this experiment; ordinary constant-weight training can omit them. Runtime files include the cached training states, both decoder-only checkpoints and each step’s weights, exposures, logits and hypergradients.

## Reproduction

From the repository root, use a fresh `runtime/transfer_weighting` directory and the existing pinned champion, origin extraction, training cache and raw weekly CSVs. The commands save the two final checkpoints before accessing development labels.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runtime/transfer_weighting
.venv-neural/bin/python -u research/transfer_weighting/prepare.py > runtime/transfer_weighting/prepare.log
.venv-neural/bin/python -u research/transfer_weighting/fit.py constant > runtime/transfer_weighting/constant.log &
constant_pid=$!
.venv-neural/bin/python -u research/transfer_weighting/fit.py learned > runtime/transfer_weighting/learned.log &
learned_pid=$!
wait "$constant_pid" && wait "$learned_pid" && \
  .venv-neural/bin/python -u research/transfer_weighting/evaluate.py > runtime/transfer_weighting/evaluate.log && \
  .venv-neural/bin/python research/transfer_weighting/verify.py > runtime/transfer_weighting/verification.json
```
