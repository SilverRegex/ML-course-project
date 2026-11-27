# Does all-player suffix pretraining improve the champion's pass forecast?

**The full-model history pilot scored 0.478345 yards. The matched ordinary native-pass control scored 0.478317.** The training histories supplied 269,530 observed future player-frames at causal cuts in the first stage, including outcomes for players who would never receive an official post-release label. The extra supervision produced a development result within 0.000028 yards of simply spending the same update budget on ordinary passes. All scores below are pooled original-coordinate RMSEs on the same 62,758 raw rows from 32 games. [Frozen protocol](protocol.md) · [Results](result.json)

| Training before identical native fine-tuning | Week 17 | Week 18 | Pooled yards |
|---|---:|---:|---:|
| All-player historical suffixes, goal and role masked | 0.475609 | 0.481375 | **0.478345** |
| Native passes, same goal and role mask | 0.475935 | 0.483571 | 0.479562 |
| Native passes with supplied goal and roles | **0.474570** | 0.482458 | **0.478317** |
| Original fixed pass-120 Huber champion | 0.477092 | **0.481187** | 0.479033 |

Positive differences below favor history. Percentile intervals use 2,000 paired whole-game draws with seed 0, pooling both coordinates and all requested frames in each draw. Week 17 contributed 33,076 rows and week 18 contributed 29,682.

| History compared with | Gain in yards | 95% game interval | Games won |
|---|---:|---:|---:|
| Masked native | +0.001217 | −0.001736 to +0.003511 | 20/32 |
| Ordinary native | −0.000028 | −0.002025 to +0.001856 | 16/32 |
| Original champion | +0.000688 | −0.001336 to +0.002641 | 16/32 |

The predeclared larger-run decision was negative. The interval against masked native crosses zero, ordinary native had a slightly lower pooled score, and the gain over the champion fell below the 0.005-yard practical threshold. The target was 0.450000 yards. These results cover one warm start, the stated budgets and the repeatedly used development games. [Game-level error sums](games.csv)

**Data and budget.** Source was the seed-0 pass-120 Huber champion and its training-only normalization. Weeks 1–16 supplied 128 first-stage plays per week, 2,048 total. All three arms used the same play order, selected horizons, 64 updates in batches of 32 and a 0.00002 learning rate. History supervised 25,200 trajectories and 269,530 player-frames. Both native controls supervised 6,645 trajectories and 76,322 player-frames. The history-versus-masked contrast bundles an earlier forecasting origin with supervision on a broader set of players and more labels. The primary comparison matches plays and optimizer updates. [Schedule and exposure](schedule_receipt.json)

Fine-tuning used 256 ordinary plays per week, 4,096 total, with 665 also seen in stage one. Each model received 128 updates, 13,393 requested trajectories and 162,015 supervised player-frames at a learning rate of 0.00001. One digest over all input values, labels, masks and order matched across arms. Both stages minimized physical-coordinate MSE with a fresh AdamW optimizer, weight decay 0.0001 and gradient cap 10. The final fine-tuning EMA used decay 0.95. Heads for variance and auxiliary channels kept their parent weights. All 5,005,122 parameters in the point forecast path were trainable. The temporal and static stems, merge, all three Transformer layers, trajectory projection, convolutional decoder and xy head each received nonzero first-batch gradients and changed in both stages in every arm. [History fit](history_fit.json) · [Masked native fit](masked_native_fit.json) · [Ordinary native fit](ordinary_native_fit.json)

**Causal construction.** Weekly input checksums, player identities, contiguous frame clocks, coordinates and public horizons were verified across all 12,544 designated training plays. Of these, 11,697 admitted a cut with at least five prefix frames and at least one unused frame after the H-step suffix. Features were built using the prefix only. The chosen H remained visible. Missing goal offsets and coordinates, receiver offsets, role indicators and passer position were set to standardized zero. Targets were the measured suffix displacements for every real player, including the passer, anchored at the last prefix frame. Sorting by observed player ID removed the original target-first slot ordering. The masked native control received the same standardized channel mask and ordering on genuine pass inputs. Serving uses the ordinary champion interface with its supplied native context.

The earlier historical auxiliary route trained a separate GRU and history head from multiple origins alongside the main task. The hypothetical receiver study relabeled one runner and nearby defenders, constructing a goal partly from the withheld runner endpoint. This pilot applied measured suffix loss directly through the champion's own temporal CNN, player Transformer and existing point decoder, followed by a distinct native-pass stage. [Earlier history model](../../src/nfl_discovery_history.py) · [Earlier hypothetical receiver protocol](../hindsight_routes/protocol.md)

**Replay and expense.** Strictly reloaded all three final model states after all fits ended. Every forecast matched the two raw output CSVs in game, play, player, frame, week and target xy across 1,559 plays. Replay of the parent was within 0.000000883 yards of the pinned forecast on every coordinate. The three local FP32 CPU fits ran concurrently at eight Torch threads and two data workers each. Individual wall times were 66.42, 66.15 and 66.56 seconds for history, masked native and ordinary native. The shared four-model verification took 38.75 seconds. Peak fit-process memory was approximately 2.3 GiB. The experiment's two directories total approximately 66.6 MB, dominated by three single-model checkpoints, below the 300 MB cap. [Checkpoints and keyed forecasts](../../runtime/all_player_pretraining) · [Verification](verification.json)

Run the following commands from the repository root to reproduce into an original-layout checkout with an empty runtime directory. Preserve existing results first if retaining a second copy. The launcher records a heartbeat and the three arm logs. `score.py` requires all three fit receipts. Dependency files, parent weights and raw weekly files are explicitly bound by SHA-256.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p runtime/all_player_pretraining
.venv-neural/bin/python -Bu research/all_player_pretraining/prepare.py
.venv-neural/bin/python -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runtime/all_player_pretraining/test_tmp research/all_player_pretraining/test_contract.py
.venv-neural/bin/python -Bu research/all_player_pretraining/launch.py
.venv-neural/bin/python -Bu research/all_player_pretraining/score.py
.venv-neural/bin/python -Bu research/all_player_pretraining/verify.py
```
