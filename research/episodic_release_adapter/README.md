# Inferring a release-time state from each play’s observed forecast errors

The adapter using each play’s measured errors scored **0.478675 yards RMSE** on all 62,758 development player-frames. Its matched control, which substituted training-set mean errors by role and support frame, scored **0.478367**. Using the actual errors **increased RMSE by 0.000308 yards** (paired 95% interval **−0.000710 to +0.001144**) and improved 13 of 32 games. The frozen champion scored 0.479033. The adapted forecast finished 0.028675 yards above the 0.450000 target. [Pre-fit protocol](protocol.md) · [Full results](result.json)

| Development slice | Player-frames | Frozen champion | Matched mean-error control | Observed play errors |
|---|---:|---:|---:|---:|
| All | 62,758 | 0.479033 | 0.478367 | 0.478675 |
| Defenders | 44,792 | 0.525832 | 0.525247 | 0.525646 |
| Targeted receivers | 17,966 | 0.335007 | 0.333968 | 0.333942 |
| After one second | 16,598 | 0.893927 | 0.892636 | 0.893215 |
| Defenders after one second | 12,532 | 0.957043 | 0.955979 | 0.956724 |
| Receivers after one second | 4,066 | 0.662596 | 0.660222 | 0.660089 |

The late-defender increase of 0.000745 yards outweighed the late-receiver improvement of 0.000134 yards. A second diagnostic kept the observed-error model’s weights fixed and replaced the measured errors with the training means at inference. That scored **0.478179**; the corresponding difference also had an interval spanning zero. These results concern one learned state and one seed on a repeatedly inspected development split. [Game-level squared-error sums](games.csv)

| Candidate | Comparator | Comparator RMSE minus candidate RMSE, yards | Paired 95% interval, yards | Games won / 32 |
|---|---|---:|---:|---:|
| Observed play errors | Matched mean-error control | −0.000308 | [−0.001144, +0.000710] | 13 |
| Observed play errors | Frozen champion | +0.000359 | [−0.000874, +0.001686] | 17 |
| Matched mean-error control | Frozen champion | +0.000666 | [−0.000414, +0.001886] | 18 |
| Observed play errors | Same weights with mean errors | −0.000496 | [−0.001345, +0.000449] | 11 |

Each of 2,000 paired bootstrap draws sampled 32 whole games with replacement and recomputed pooled per-coordinate RMSE using the sampled games’ row counts. The bootstrap seed was 0. Independent rescoring reproduced all four intervals. [Verification receipt](verification.json)

## How a play gets its own state

At release, a frozen Huber champion makes two forecasts, one from release and one from a history ending four frames earlier. The first four steps of the earlier forecast have now been observed. The support set contains those measured x/y errors for each requested player. A small neural network builds a context-dependent design matrix for those observations. A regularized least-squares solve then estimates four numbers jointly across the players in **this play**. The query head uses that state and the frozen proposals to correct the future trajectory. Its parameters and the design network were learned through the solve using post-release squared error on weeks 1–16. Each play starts with a fresh solve. [Model](episodes.py) · [Training](fit.py)

The 19th-place implementation buffered examples and updated selected networks with an optimizer. This experiment estimates four state coordinates for one episode with fixed learned weights. The earlier local innovation method used global scalar coefficients applied to each player’s residuals. The earlier origin-distillation method used a release teacher during training and performed a single forward from release at evaluation. Here a residual measured on one requested player can affect another player through their shared state. The earlier cutoff is retrospective and receives the known landing point, receiver identity, and flight horizon at actual release. [19th-place implementation](../../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py#L7768) · [Global innovation correction](../origin_innovation/README.md) · [Offline origin distillation](../origin_distillation/README.md)

Both arms had 874 parameters, identical initialization, the same support design, four-by-four solve, query head, two frozen champion forwards, and batch order. Only the values supplied as support errors differed. The matched control can still infer a context-dependent state from role- and frame-specific training means. Both fits used 12 complete passes over 12,544 plays from 240 training games, 1,572 AdamW updates, seed 713. Those plays supplied 498,849 query rows and 163,892 two-coordinate support observations. Four training plays lacked support and retained their champion forecast. All 1,559 development plays had eligible support. [Training and input hashes](result.json)

## Development input and isolation checks

A separate CPU process rebuilt the support errors and both proposal paths from the original weeks 17–18 **input CSVs**, the retained play roster, and frozen weights. Linux Landlock restricted file reads during inference. The process tested that Python and native readers received permission errors on both weekly output CSVs, both development extraction parquets, the archive of development predictions and the label-containing training cache. After forecast publication, the scorer compared the rebuilt release positions, direct proposals, earlier proposals and all four suffix errors against the independent extraction. Their maximum coordinate differences were all zero. [Guarded predictor](predict.py) · [Scoring code](score.py)

The adapter ran in inference mode and checked that its weights and buffers remained bitwise identical. Reordering episodes changed observed-support corrections by at most `1.12e−8` yards. Running all 1,559 episodes separately changed them by at most `2.98e−8` yards. Both arms recovered the champion exactly with empty support. An independent NumPy augmented least-squares calculation reproduced 64 tested state vectors within `1.44e−8`; poisoning other plays’ responses left the current play bitwise unchanged. [Independent checks](verify.py)

## Cost and reproduction

With two PyTorch CPU threads, fitting took 8.27 seconds for observed errors and 9.32 seconds for the matched control using the pinned training extraction. The guarded development process took 65.2 seconds, including both backbone forecasts, raw reconstruction, and the isolation checks. Applying the observed-support adapter to prepared inputs for all 1,559 plays took 0.029 seconds. A deployment needs both backbone forwards. The two work directories contain about **8.4 MB** of added artifacts. The sealed forecast SHA-256 is `63d226ec2d973a864e54024179b61c079ef3a943a17c5f936876153bdd2e4a96`.

Reproduce from the project root on x86-64 Linux with Landlock ABI 1 or later. The local project environment uses Python 3.13.11, PyTorch 2.6.0, NumPy 2.5.5, pandas 2.3.3 and PyArrow 22.0.0. Use fresh output directories. The scorer and independent verifier run after the isolated prediction process exits.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
d=runtime/episodic_release_adapter/repeat
.venv-neural/bin/python research/episodic_release_adapter/fit.py --output "$d/fit"
.venv-neural/bin/python research/episodic_release_adapter/predict.py --fit "$d/fit" --output "$d/release"
.venv-neural/bin/python research/episodic_release_adapter/score.py --fit "$d/fit" --release "$d/release" --output "$d/evaluation"
.venv-neural/bin/python research/episodic_release_adapter/verify.py --fit "$d/fit" --release "$d/release" --evaluation "$d/evaluation"
```
