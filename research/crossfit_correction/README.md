# Held-out-game teachers for a release-time trajectory correction

The native comparator is fitted and the consumer is ready for the three-fold production merge. The native fit used 498,849 requested player-frames, 40,981 tracks, 12,544 plays and 240 games in weeks 1–16. Its 808-parameter head took 2,352 CPU updates in 12 passes. Applying the reloaded head to its own training rows gave 0.438020 yards pooled coordinate RMSE. The same full champion base gave 0.439700 yards on those rows. The question of teacher benefit remains open until the production handoff. [Native receipt](native/receipt.json) · [Training-only scores](native/training_only.json) · [Frozen experiment](protocol.md)

From the repository root, the supervisor's **one-shot post-merge command** is:

```bash
research/crossfit_correction/after_merge.sh
```

Invoke it after `runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5/merged/` has been atomically published. The callback knows the absolute repository and artifact paths, sets CPU-only execution, checks the three pinned fold identities, and uses the producer's frozen source checkout. It rechecks final pass 120 EMA checkpoints, their update counts and complement-only normalization, raw keys, membership, fold predictions and embedded receipts. Each merged prediction must equal the source fold prediction for that key. The training universe must match the pinned 498,849-key fingerprint. A caller-provided checksum adds a comparison to these checks. The CLI always verifies the original production artifacts. Before the merge `after_merge.sh --check-readiness` reports the producer stage and verifies the frozen identities/source dependencies. No service or watcher is installed.

Equivalent explicit consumer invocation:

```bash
run_root=runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5
research/crossfit_correction/run.sh final \
  --teacher "$run_root/merged/teacher.parquet" --receipt "$run_root/merged/receipt.json" \
  --train-observations runtime/origin_innovation/extraction/train_features.parquet \
  --dev-observations runtime/origin_innovation/extraction/dev_features.parquet \
  --native-train runtime/origin_innovation/extraction/train_features.parquet \
  --native-dev runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet
```

`run.sh native` verifies the published native head and its pinned inputs. The common observation projection uses only release xy, direction, role and supplied horizon with the official four-column player/frame key and week. Native and fold predictions enter only by exact keys. For the held-out arm both the path features and target residuals are recomputed from its own base. Initialization, training rows, labels, order, capacity, budget and matched decision are frozen. Each arm saves its own scaler fitted on the training tracks. At deployment the same archived full Huber means serve as both arms' base. Fold teacher models were fitted on fewer games than the full Huber base. This comparison measures the net result of that training-to-deployment difference.

One locked invocation reloads both heads and writes label-free predictions before opening the raw weeks 17–18 output CSVs. It verifies all 62,758 keys, 1,559 plays, 32 games and the baseline replay. It publishes `final/result.json`, `final/predictions.parquet`, `final/games.csv`, the held-out-teacher state, receipts and checksums as a directory. A repeat invocation on the same completed identity verifies and returns the published finding. The primary gain is native-head RMSE minus held-out-teacher-head RMSE. Positive lower and negative upper paired 95% whole-game bounds respectively support the held-out or native head, otherwise `teacher_conclusion` reports an inconclusive development comparison. All metrics and the practical 0.005-yard screen are specified in the protocol.

The CPU fixtures cover coordinates, interpolation, missing frames, duplicates, nonfinite inputs, padding gradients, standardization, raw-label isolation, pair matching, game intervals, the actual two-pass smoke receipt, changed hashes and a fabricated full-size teacher. Tests use a synthetic small-sample scorer to verify the pooled statistic and confidence interval. The native state reproduced byte-for-byte after hardening the merge verifier, and repeated native command invocation verified the published fit. The successful production path through final scoring remains pending until the supervised merge. [Test output](tests.log) · [Readiness receipt](readiness.json)
