# Local interpolation of different-game training trajectories

**The matched native control achieved essentially the same development accuracy as interpolation.** The interpolated decoder scored **0.477046 yards** versus **0.477069** for native continuation, a gain of **0.000023 yards**. Its paired 95% whole-game interval was **−0.000081 to +0.000127**. It improved 20 of 32 games, but the magnitude fell well below the frozen 0.005-yard practical screen. This experiment gives little reason to add the pairing stage to this decoder recipe. [Frozen protocol](protocol.md) · [Full results](result.json)

| Fixed final model | All 62,758 rows | Week 17 | Week 18 | Late defenders | Receivers |
|---|---:|---:|---:|---:|---:|
| Seed-0, pass-120 Huber champion EMA | 0.479033 | 0.477092 | 0.481187 | 0.957043 | 0.335007 |
| Native-only decoder continuation | 0.477069 | 0.473484 | 0.481033 | 0.953925 | **0.332106** |
| Interpolated decoder continuation | **0.477046** | 0.473502 | **0.480964** | **0.953870** | 0.332134 |

Scores are pooled x/y coordinate RMSE in original yards on all 1,559 development plays and 32 games in 2023 weeks 17–18. Late defenders have requested frame >10. Gain over the starting champion was +0.001988 yards [−0.000086, +0.004159] for interpolation and +0.001964 [−0.000131, +0.004182] for native continuation. All intervals resample 32 whole games 2,000 times with seed 0. Neither arm reached the absolute 0.45-yard target. The split was used in earlier studies. This single-seed comparison cannot establish cross-season generalization or rule out different pairing rules. [Per-game squared errors](games.csv) · [Sealed release-only coordinates](forecasts.parquet)

## What changed during training

The model starts from the same champion with a frozen observed-history encoder and player-interaction layers. For each requested training track, the input to the decoder is the 256-component state after player interaction. For each matched pair, the second training view combines the two states in 75%/25% proportions. Its target is the same 75%/25% combination of the two canonical displacement paths, each measured from its own release position. Swap the two roles in the combination to obtain the reciprocal view. Both views stay within a single minibatch, have identical horizons, and collectively preserve each original target's coefficient mass. Every track also supplies a native view. Control training repeats that native view for the same number of decoder rows. Inference is one ordinary champion forward on release observations.

Pairing used only training games, observed velocity from the last release chord, pass and landing geometry, and frozen context similarity. Both players have the same requested role, exact horizon and lateral pass side. Median context cosine similarity was 0.912; median velocity, release-to-landing pass-vector and focal-player-to-landing-vector differences were 0.850 yards/s, 2.472 yards and 1.649 yards, respectively. The fixed thresholds and deterministic disjoint matching gave 16,631 pairs from different games. Of 40,981 training tracks, 33,262 were paired and 7,719 received native fallback. This covered 22,284 of 28,437 defender tracks and 10,978 of 12,544 receiver tracks. The paired tracks contributed 382,396 of the 498,849 original requested training frames. [Training pair manifest](pairs.parquet) · [Pairing and fit implementation](study.py)

Both fits used the same initialization, 407,362 trainable decoder parameters, 483 AdamW updates across three complete passes, identical target masks and batch permutations, physical-coordinate MSE and fixed final EMA. In each pass the two views each covered all 498,849 original requested rows. Both trained exclusively on weeks 1–16. The full encoder was already fitted on those training games. The pairing assumes a smooth local relation between context and displacement. Matching several observed features cannot establish equal assignments, intentions or future interactions, or guarantee that an interpolated hidden state corresponds to a physically feasible play. A search of the existing study protocols and implementations found related parameter interpolation, time interpolation and test-time retrieval of supervised analogs. The intervention here acts only on decoder-training features and targets. [Supervised analogs comparison](../supervised_analogs/protocol.md) · [Native architecture](../decoder_adaptation/protocol.md)

## Verification and reproduction

An independent check reread training input CSVs for all 16 weeks and confirmed the donor game's identity, role, horizon, pass side and all three physical distance thresholds for every pair. It verified no donor belonged to a development game and that no requested track appeared in two pairs. The evaluator wrote all forecast rows before reading the development output CSVs. A separate raw-key rescore reproduced all 62,758 requests, game-win counts and all three paired comparisons; the maximum error in RMSE, gain or interval was 1.10 × 10⁻¹⁶ yards. The unadapted source decoder's packed training replay was within 2.21 × 10⁻⁶ yards of the pinned training forecasts. [Verification receipt](verification.json) · [Independent checks](verify.py)

The run used at most four local CPU cores. Training data preparation, donor matching and source replay took 16.4 seconds, native fitting took 15.8 seconds, and interpolated fitting took 15.1 seconds. Final release inference and scoring took 46.1 seconds. Existing training contexts were read in place. The saved decoder EMA tensors are in `runtime/vicinal_trajectories/fit/{native,interpolated}.pt`; donor information is unnecessary to use the weights at inference. [Fit log](fit.log)

To reproduce from the repository root, use a fresh `runtime/vicinal_trajectories/fit` and `evaluation` namespace and the existing training feature cache, champion, and original raw weekly CSVs. To verify the completed run, use only the final command.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
mkdir -p runtime/vicinal_trajectories
.venv-neural/bin/python -Bu research/vicinal_trajectories/study.py > runtime/vicinal_trajectories/fit.log && \
  .venv-neural/bin/python -Bu research/vicinal_trajectories/evaluate.py > runtime/vicinal_trajectories/evaluate.log && \
  .venv-neural/bin/python -Bu research/vicinal_trajectories/verify.py > runtime/vicinal_trajectories/verification.json
```
