# PassFrame training and fixed-pass replay

The common trainer and launcher recognize `discovery_pass_frame` and construct `nfl_pass_frame.PassFrameModel` from the recorded width and `controls.frame`. Both arms use the same 5,006,220-parameter network, observations, field boundaries and ball-centered origin. `frame="pass"` aligns the x-axis with the observed passer-to-landing direction, with the observed offensive field axis as the fallback at coincidence. `frame="field"` preserves the supplied coordinate axes after translation, including during geometric augmentation. [Trainer factory](../../scripts/train_leading.py) · [Model](../../src/nfl_pass_frame.py)

The full comparison trains each arm **from scratch for 120 passes** on all 12,544 retained training plays in weeks 1–16. Both use seed 0, width 256, FP32, batches of 64, RAdam with learning rate 0.0005 and decoupled weight decay 0.0001, constant learning rate, gradient norm cap 200 and identical source augmentation. The EMA starts on pass 31 with decay 0.9995. The prespecified comparison uses the exported **pass-120 EMA** on all 62,758 original player-frame keys from 1,559 plays and 32 games in weeks 17–18. The frozen discovery Huber champion scored 0.4790333423 yards on that population and provides a separate historical reference. The field arm is the matched basis control. [Two-job training plan](training_plan.json) · [Discovery reference scores](../discovery_remote_20261127/fixed_pass_20261127T140856Z.json)

`loss="discovery"` dispatches the model’s objective to the existing physical temporal Huber loss. It uses a 0.5-yard threshold, time weight `exp(-0.03 * t)` starting at frame index zero, and the count of valid coordinates as denominator. The model restores its local displacement to the field basis and applies the same output means and standard deviations used to encode the targets. Both plans pin the normalization fitted on the original **12,544 training plays**, including for subset preflight. The contract SHA-256 is `cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf`. Both launcher and trainer require an explicit normalization contract for this family. [Normalization sidecar](../discovery_20261127_normalization.json) · [Independent physical-loss and factory tests](../../tests/test_pass_frame_registry.py)

## CPU preflight

Both production-width configurations completed two passes on the first 128 training plays and 32 validation plays with batch size 64, zero loader workers and two PyTorch CPU threads per job. Each made four unskipped RAdam updates with EMA enabled from the first pass. The exporter checked the final committed state. A fresh evaluator imported each run’s source snapshot, reloaded the exported model, and scored all 1,205 requested keys against the original weekly output CSV. Both arms reproduced the trainer’s fixed-pass RMSE exactly. These bounded scores verify execution and replay; the full-budget comparison is pending. [Preflight plan](preflight_plan.json) · [Receipt with source closure, raw-data, state, and prediction hashes](cpu_preflight_receipt.json)

| Frame basis | Pass-2 CPU RMSE, yards | Absolute replay difference, yards |
|---|---:|---:|
| Pass-aligned | 3.785271139917103 | 0 |
| Translating-only field control | 3.7654776696414545 | 0 |

The receipt binds model source SHA-256 `f1378b68105fc58c375f6c69baf0ac0b74a6d4a5bf978569a2c8a65412880720` and the identical transitive dependency closure in both runs. This includes the champion backbone, geometry/request helpers, physical Huber implementation, normalization, archived feature source, common launcher, trainer and checkpoint/EMA code. The working checkout includes the integration changes, so the per-file digests identify the exact tested bytes. The registry, existing launcher, role registry, exporter and replay suites passed 176 CPU tests. Two existing warnings involve the multiprocessing `fork` test. [Test log](cpu_tests.log)

To reproduce the CPU admission from the project root, choose a fresh output directory. The driver derives the command for each job from the common launcher, selects the CPU device, exports the final state and independently replays it. Local checkpoints and per-job logs are in `local_runs/admission/` on the originating workspace.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 .venv-neural/bin/python \
  research/pass_frame_registry/cpu_preflight.py --output research/pass_frame_registry/local_runs/replay
```

## Full comparison handoff

The coordinator can use `training_plan.json` with the common launcher and its normal GPU resource policy, using `--batch-size 64 --workers 2 --threads 2` and `--expected-cache-sha256 755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd`. The two job names are `pass_frame_pass` and `pass_frame_field`. For each completed `RUN`, the common CPU final-pass tools export and replay as follows. `CACHE` is the verified leading-reference cache; `RAW` is the original weekly output CSV directory.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python scripts/export_discovery_final.py \
  --run "$RUN" --expected-passes 120 --output "$RUN/final.pt"
.venv-neural/bin/python scripts/evaluate_discovery_final.py \
  --run "$RUN" --checkpoint "$RUN/final.pt" --release "$RUN/source" \
  --cache "$CACHE" --raw-dir "$RAW" --output-dir "$RUN/final_evaluation" --threads 2
```
