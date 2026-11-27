# Earlier-origin supervision from a frozen release-time teacher

The student trained with the release-time teacher scored **0.477337 yards** of pooled per-coordinate RMSE. The matched student trained on observed coordinates alone scored **0.477130**. Adding the teacher increased error by **0.000207 yards** (paired 95% interval **−0.000077 to +0.000492**). It improved 14 of the 32 development games. The teacher-trained student finished **0.027337 yards above the 0.450000 target**. [Pre-fit protocol](protocol.md) · [Full results](result.json)

The two students started from the seed-0, pass-120 Huber EMA. Each trained on weeks 1–16 for three additional decoder-only passes, with the same 588 AdamW updates and EMA decay of 0.99. Both used the four-frame cut in training and a single true-release forward in evaluation. The frozen starting champion is a separate reference. Development covered all 62,758 requested player-frames from 1,559 plays in weeks 17–18.

| Development slice | Player-frames | Starting champion | Observed labels only | Release-time teacher + labels |
|---|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.477130 | 0.477337 |
| Defenders | 44,792 | 0.525832 | 0.524283 | 0.524464 |
| Targeted receivers | 17,966 | 0.335007 | 0.331552 | 0.331878 |
| Frames 1–10 | 46,160 | 0.156993 | 0.156268 | 0.156242 |
| Frames 11–32 | 16,598 | 0.893927 | 0.890425 | 0.890856 |
| Defenders, frames 11–32 | 12,532 | 0.957043 | 0.954363 | 0.954726 |
| Receivers, frames 11–32 | 4,066 | 0.662596 | 0.655219 | 0.655982 |

| Candidate | Comparator | Comparator RMSE minus candidate RMSE, yards | Paired 95% interval, yards | Games won / 32 |
|---|---|---:|---:|---:|
| Release-time teacher + labels | Observed labels only | −0.000207 | [−0.000492, +0.000077] | 14 |
| Observed labels only | Starting champion | +0.001903 | [−0.000013, +0.003973] | 19 |
| Release-time teacher + labels | Starting champion | +0.001697 | [−0.000090, +0.003610] | 18 |

Intervals use 2,000 paired bootstrap draws, each resampling 32 whole games with replacement and recomputing pooled RMSE with the sampled row counts, seed 0. These comparisons describe one teacher, one cut, one loss weighting and the repeatedly inspected development split. Both trained arms used earlier views, so their gains over the starting champion also include the effect of continued true-label decoder optimization. [Per-game counts and squared errors](games.csv)

## What information reaches each view

For both arms, half the loss supervises the release-time student against the true post-release coordinates. In the control the other half supervises the earlier view against the same true coordinates. In the treatment that half is divided equally between the observed coordinates and the detached frozen release forecast. The direct gradient on the release prediction is identical in both objectives. The two views share decoder weights, so updates to the early view can still affect release forecasts. [Training code](fit.py)

For an original post-release frame numbered `f`, we paired release output `f−1` with earlier output `4+f−1`, using zero-based model indices. We decoded each prediction to physical x/y using its own observed raw origin, the field-direction sign, and the frozen output normalization. Both arms used the identity geometric transform. All 12,544 retained training plays supplied release supervision, covering 498,849 player-frames per pass. The extra early view was eligible on 12,540 plays and 498,777 player-frames. [Input construction](paired.py)

This is a retrospective cut. Both views received the actual requested players, target receiver, eventual landing point and the actual cutoff timing. The early view cannot be interpreted as an online forecast made before those facts are available. The conditional-mean argument would be exact with nested information sets and a conditional-mean teacher. A 20-frame release window can drop the four oldest frames in the earlier window, and the in-sample teacher was trained with temporal Huber loss. The pilot tests whether this particular teacher improves the shared student under those assumptions.

The earlier innovation experiment ran the champion at both origins at inference and corrected its release forecast using realized pre-release errors. The virtual-pass experiment reassigned the receiver and supplied a hypothetical landing point. Here the original receiver, requested players and landing point are preserved. At development, only release observations enter the adapted model. [Earlier innovation correction](../origin_innovation/README.md) · [Hindsight virtual passes](../hindsight_routes/README.md)

## Verification and cost

All **13 CPU checks** passed, including left/right yard decoding, cut-frame alignment, padding, window truncation and the direction of the distillation gradient. Altering the four withheld pre-release observations left the earlier model inputs bitwise identical. The maximum difference when rechecking the archived training teacher on its original keyed release predictions was `2.21e−6` yards. Both final student checkpoints were independently reloaded twice and reproduced every development forecast bit for bit. The predictions were saved before loading development labels. An independent raw-CSV rescoring reproduced all game totals and the three paired intervals. [Test log](tests.log) · [Replay](replay.py) · [Independent verification](verification.json)

On eight local PyTorch CPU threads, preparing both origins and checking the frozen teacher took **173.6 seconds**. The cached features stayed in memory. Training took **12.0 seconds** for labels alone and **11.1 seconds** with the teacher. Each student updated 407,362 existing parameters in the 5,005,452-parameter champion. Each two-model development replay took 15.5–16.5 seconds after 7.8 seconds of observation preparation. The experiment used about **42.9 MB** of additional disk space. The keyed forecast SHA-256 is `df9d53295f911b0b3dc72a92089f2ffd7655b855d725798d9e7eb0c8e3d277e4`. [Teacher-trained checkpoint](../../runtime/origin_distillation/fit/release_teacher.pt) · [Matched control checkpoint](../../runtime/origin_distillation/fit/labels_only.pt)

Reproduce from the repository root with the pinned local checkpoint, normalization, cache, raw weekly CSVs and `origin_innovation` extraction. The result records the exact software, source and data hashes. Choose fresh output directories.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python -u research/origin_distillation/fit.py --output runtime/origin_distillation/repeat_fit
.venv-neural/bin/python -u research/origin_distillation/replay.py --fit runtime/origin_distillation/repeat_fit --output runtime/origin_distillation/repeat_evaluation
.venv-neural/bin/python research/origin_distillation/verify.py --evaluation runtime/origin_distillation/repeat_evaluation
.venv-neural/bin/python -m pytest -p no:cacheprovider --basetemp=runtime/origin_distillation/tests -q research/origin_distillation/test_pairing.py tests/test_origin_innovation.py
```
