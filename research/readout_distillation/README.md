# Distillation into the Huber champion’s existing point head

The folded student scored **0.478360 yards** of pooled per-coordinate RMSE. It captured **17.5%** of the equal-prediction teacher’s observed gain over Huber. The student improved on Huber by **0.000673 yards** (paired 95% interval **−0.000058 to +0.001504**) and on the previous true-label shared readout by **0.000101 yards** (**−0.000568 to +0.000767**). Both intervals include zero. [Full results](result.json)

Both source champions trained on 2023 weeks 1–16 with seed 0, FP32 and batch size 64. We used their pass-120 exponential moving averages. The coordinator froze the distillation protocol at `83a94a22f7935b70eeca2fe0a257b5f610f40975` before student scoring. Development covered all 62,758 original player-frame keys from 1,559 plays in 32 games in weeks 17–18. [Protocol](protocol.md)

| Development subset | Rows | Native Huber | True-label shared readout | Distilled student | Equal Huber/Gaussian teacher |
|---|---:|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.478461 | 0.478360 | 0.475183 |
| Defenders | 44,792 | 0.525832 | 0.525378 | 0.525220 | 0.522679 |
| Targeted receivers | 17,966 | 0.335007 | 0.333925 | 0.334036 | 0.328081 |
| Frames 1–10 | 46,160 | 0.156993 | 0.156857 | 0.157328 | 0.153639 |
| Frames 11–32 | 16,598 | 0.893927 | 0.892835 | 0.892399 | 0.887756 |
| Defenders, frames 1–10 | 32,260 | 0.167629 | 0.167470 | 0.167837 | 0.164532 |
| Defenders, frames 11–32 | 12,532 | 0.957043 | 0.956224 | 0.955749 | 0.952241 |
| Receivers, frames 1–10 | 13,900 | 0.128972 | 0.128904 | 0.129697 | 0.124747 |
| Receivers, frames 11–32 | 4,066 | 0.662596 | 0.660223 | 0.659941 | 0.649927 |

Scores are RMSE in yards against the original weekly output coordinates. Relative to Huber, the student’s error increased by 0.000334 yards in the first second and decreased by 0.001528 yards afterward. The late improvement was present in both roles. The student also moved closer to its teacher on development, reducing their coordinate disagreement from 0.063851 yards for native Huber to 0.060949 for the student. The teacher’s own gain over Huber was 0.003851 yards. The transfer percentage divides the student gain by this teacher gain and describes one previously inspected split. [Role and horizon results](result.json)

| Candidate | Comparator | Comparator RMSE minus candidate RMSE, yards | Paired 95% interval, yards | Games won / 32 |
|---|---|---:|---:|---:|
| Student | Huber | +0.000673 | [−0.000058, +0.001504] | 18 |
| Student | True-label shared readout | +0.000101 | [−0.000568, +0.000767] | 14 |
| Student | Equal-prediction teacher | −0.003177 | [−0.006996, +0.000709] | 9 |
| Equal-prediction teacher | Huber | +0.003851 | [−0.000035, +0.007817] | 23 |

Each of 2,000 paired bootstrap draws sampled 32 whole games with replacement using seed 0 and recomputed pooled RMSE using the sampled games’ row counts. All four paired intervals were independently reproduced from the saved coordinates and raw CSVs. [Per-game squared-error sums](games.csv)

## Fit and inference cost

On one true-release pass through all 12,544 training plays, the two frozen champions supplied 498,849 requested two-coordinate teacher targets. For each player-frame the physical target correction was half the difference between Gaussian and Huber predicted displacements. One call to the existing centered ridge solver used the 32 input channels to the final Huber point convolution with a shared, unpenalized intercept for each coordinate. The fixed multiplier of 0.01 gave a ridge penalty of 0.03550914. The solve uses only predicted trajectories as response values. [Fit](fit.py) · [Fitted coefficients in canonical yards](coefficients.json)

The pass and solve took **109.78 seconds** on local CPU with eight PyTorch threads, batch size 64 and two loader workers. Each source performed 196 frozen batch forwards, for 392 in total. The linear solve took 0.39 ms. The experiment ran zero backward passes. These incremental costs start with the two existing pass-120 checkpoints. The Huber architecture has 5,005,452 parameters, of which the fit changed 64 existing point weights and two biases. Every other model tensor matched the original Huber state exactly. The saved student occupies 20,123,646 bytes. On the first training batch the strictly reloaded student agreed with the explicit FP64 correction within 0.00000367 yards. An independent NumPy calculation recovered the serialized weights and biases exactly.

| Inference method | Champion forwards per batch | Median milliseconds per prepared 64-play batch |
|---|---:|---:|
| Huber | 1 | 308.65 |
| Distilled student | 1 | 312.45 |
| Equal-prediction teacher | 2 | 610.91 |

Timing used the same prepared development batch, eight PyTorch CPU threads, two warmups per method and nine measurements per method in rotating order. The reloaded student’s full development replay took 9.22 seconds including loading batches, decoding, and matching keys. The previous true-label model took 9.98 seconds under the same conditions. Shared-host timings depend on load. [Scoring and timing](score.py)

## Artifacts and reproduction

| Artifact | SHA-256 |
|---|---|
| `runtime/readout_distillation/fit/model.pt` | `caedc114803074ecddd802caa8846f2b087256d12b63da24d105b6d113ddfe49` |
| `runtime/readout_distillation/evaluation/predictions.parquet` | `b85882cd0e8b3cdcf3027bad8f38304abd84803e60652c9238565ce17ef35f39` |
| `research/readout_distillation/result.json` | `3af704a1cb17cf003e9eeba74a7cd136d5915510e6afbd5026237e8e283452df` |

Run from the project root with the pinned local checkpoints and original cache. Use fresh output directories.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python research/readout_distillation/fit.py --output runtime/readout_distillation/replay_fit
.venv-neural/bin/python research/readout_distillation/score.py --fit runtime/readout_distillation/replay_fit --output runtime/readout_distillation/replay_evaluation
```
