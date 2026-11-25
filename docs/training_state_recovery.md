# Complete pass-boundary training recovery

The stopped first-five round originally saved best prediction checkpoints only.
After the user requested GPU memory release, live optimizer/RNG/current-model
states were lost. Six interrupted runs cannot be exactly resumed from best.pt.
Their prediction artifacts and logs remain preserved; two completed runs remain
complete. No GPU training was restarted during this CPU phase.

`src/nfl_training_state.py` and the new `train_leading.py --resume` path now save
complete end-of-pass state: live model, optimizer, EMA state/update count,
scheduler, GradScaler, Python/NumPy/Torch and DataLoader generator RNGs,
selected-prediction artifacts, best pass/score and training elapsed time.
State identities bind the recipe, runtime dependencies, execution backend,
data checksum and selected source/dependency closure. Device index/visibility
may change within the same backend, but exact CUDA behavior across hardware
has not been tested. The visible-device count/RNG policy must agree.

Each numbered state is written atomically, then a checksummed latest pointer
is published. The prior committed state survives a crash during a new write.
Selected best-checkpoint/prediction copies are immutable and tied to the full
state, so a later uncommitted best cannot silently replace the committed
selection. The latest prior numbered state is removed only after publication.
Recovery validates identity/hash before mutating live state and preserves any
uncommitted pass-log suffix separately. New runs preserve the original source
and conditions. Old best.pt-only runs fail instead of pretending to resume.

`--stop-after-pass N` commits a state and exits with a paused status after pass
N, without completing the experiment. It supports controlled recovery checks.
The trainer still resets GradScaler at the next pass, retaining the earlier
reference policy; the committed scaler is saved for completeness. Persistent
DataLoader workers are not enabled. Source augmentation is already indexed by
seed/pass/sample, making restart independent of worker scheduling.

CPU acceptance used real cached inputs with 32 training/8 validation plays,
seed0, recurrent hidden16, physical Huber, batch8, four passes, workers0,
two CPU threads and EMA afterpass1. An uninterrupted run and a run stopped
afterpass2/restored for passes3–4 produced bitwise-identical model, optimizer,
EMA, RNG state, predictions and per-pass loss/RMSE. This verifies CPU recovery
mechanics, not generalization or CUDA recovery. Evidence:
`research/cpu_phase/training_resume_acceptance.json` and
`logs/reproduction/cpu_resume_*.log`.

```bash
CUDA_VISIBLE_DEVICES='' .venv-neural/bin/python scripts/train_leading.py \
  --output out/neural/NEW_RUN --model recurrent_delta --device cpu \
  --epochs 4 --stop-after-pass 2 --workers 0
# Repeat every recipe/data argument, using the same output:
CUDA_VISIBLE_DEVICES='' .venv-neural/bin/python scripts/train_leading.py \
  --output out/neural/NEW_RUN --model recurrent_delta --device cpu \
  --epochs 4 --resume --workers 0
```

The example illustrates flags; acceptance uses explicit small-data limits.
Changing recipe/source/data during continuation is rejected. Future GPU work
remains restricted to cards0/1, and currently no GPU is authorized for use.
