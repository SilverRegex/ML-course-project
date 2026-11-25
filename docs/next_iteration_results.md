# Next-iteration evidence and decisions

The objective is a valuable, stronger single forecasting architecture. All
36 original remote experiments remain in scope, including dynamic frozen/no-player
controls and pending geometry, generation, path and engineering families.
See `research_iteration_protocol.md` for the research and confirmation protocol.

## Completed evidence available for design

Six completed remote runs were copied without changing their conditions or
checkpoints and rescored on CPU against independently read raw labels. All used
seed 0, 120 full passes, batch 64, training weeks 1–16 (12,544 retained plays)
and validation weeks 17–18 (1,559 plays, 32 games, 62,758 target rows). The
metric is pooled coordinate RMSE in original yards. Source statistics retain
unknown fitting provenance; this validation set has been repeatedly inspected.

| Method | RMSE | Selected pass | Parameters |
|---|---:|---:|---:|
| Champion, physical temporal Huber | 0.477875124 | 113 | 5,005,452 |
| Third-inspired dual auxiliary reconstruction | 0.497623293 | 114 | 7,350,140 |
| Fourth-inspired 34-frame target interaction, Huber | 0.500825205 | 120 | 1,400,109 |
| Fifth-inspired rotary recurrent increments, Huber | 0.504030610 | 120 | 2,292,060 |
| Second-inspired recurrent increments, Gaussian | 0.542613949 | 120 | 534,924 |
| Selective late target interaction, Gaussian | 0.554468871 | 120 | 1,779,630 |

These are complete-system results; the second–fifth models are mechanism
reconstructions, not recovered complete author pipelines. No new completed model
beats the champion. The champion score exactly reproduces the earlier host's
score under this configuration; this is not a claim of universal bitwise CUDA
reproducibility.

All 15 fixed equal two-model blends among these six models were computed without
fitting weights. The smallest blend error, champion plus third-inspired model,
is 0.479325775 yards, worse than the champion by 0.001450652 yards. Its paired
whole-game 95% improvement interval is [-0.011328644, 0.006833907] yards, based
on 2,000 game resamples with seed 0. Every champion blend worsens its full
validation point estimate. This does not exclude better future combinations;
the earlier champion/target-Gaussian blend involved a different checkpoint/loss
and cannot be substituted for this result.

Champion defensive-coverage RMSE is 0.526752 yards on 44,792 rows; targeted-receiver
RMSE is 0.325488 on 17,966 rows. Defensive coverage contributes 86.7193% of its
total squared error. This prioritizes defensive interactions and difficult
trajectory shape, but does not identify a causal mechanism. Aggregate role
shares also reflect different numbers of rows and prediction horizons.

Detailed source/split/raw/artifact hashes, conditions, whole-game intervals,
role/horizon/game/play breakdowns and fixed blends are stored in
`research/next_iteration/completed_20261125T1458Z/`. That directory is a snapshot
of six complete runs from a 36-job plan: overall analysis is correctly labelled
interim, and the other 30 jobs are explicitly omitted from artifact analysis.
The queue's live state is a separate record.

## Code prepared for the next full round

At 2026-11-25 15:30 UTC, selective seed1 also completed:0.516466725476yards,
selected pass120 of120, same data/batch/architecture/objective as selective
seed0. Exact full raw-key/label/artifact analysis verified its62,758rows.
Its0.038002145322yard difference from seed0 illustrates material seed variation;
two seeds do not establish its distribution. Neither seed beats champion.
The queue had7complete/8running/21pending/0failed. Compact verified evidence and
the deployed background controller receipt are in
`research/next_iteration/deployment_and_progress_20261125T1530Z.json`.

The new controller is live on `t_a800`, waiting for the pinned original36jobs.
New source release is `iteration-191729a`, commit191729a757d56b8615669f64086cb9e66b66351b;
controller PID119873. No new-round GPU job has launched. Logs are
`/AIRvePFS/dair/zcy-data/nfl-trajectory/logs/next_iteration_191729a_controller.log`.

Six visible independent threads completed bounded CPU handoffs. The coordinator
reviewed/integrated:

- A source CNN/player-attention observation encoder without forecast heads,
  for shared-encoder probability and path comparisons.
- One/two synchronous future relation refinements on full champion proposals.
  Four controls retain the same modules; zero correction exactly preserves the
  proposal. There is no autoregressive time rollout or future-label input.
- Optional champion encoders for diagonal/low-rank/Student-t/mixture heads,
  plus a separately declared physical mean-only training control.
- Endpoint/shape bridge and matched arrival-conditioned direct/spline controls.
  Basic bridge and arrival spline span the same function space, so any gain
  concerns parameterization/learning, not additional representational power.
- Detached beta-NLL and physical mean MSE with explicitly separate auxiliary
  Gaussian coefficients. Zero beta reproduces the existing Gaussian reduction
  when time decay is explicitly zero.
- A precomputed-sample audit for fixed prefixes 1/8/32/128, with complete keys,
  physical units and Monte Carlo mean uncertainty separated from forecast error.
- Two design-only geometry extensions: co-transformed field descriptors, and a
  champion proposal with geometric residual. The whole hybrid is not equivariant.

`research/next_iteration/training_plan.json` prepares 22 from-scratch jobs.
This is a plan, not a result. New CUDA preflight and measured memory admission
must precede them in a new immutable remote release. Existing first-round
source/commands stay frozen. Later geometry implementation, generative mean
distillation, paired fine-tuning and multi-seed/fold confirmation depend on the
first round's evidence and are not silently bundled into these 22 jobs.

## Verification

Full CPU regression on Python 3.13.11/PyTorch 2.6.0+cu124, empty CUDA visibility
and one CPU math thread: 1,808 passed, 45 opt-in skipped, four existing fork
warnings, 33.33 seconds. Skips do not certify GPU execution.

Sixteen two-play/two-pass CLI configurations completed, including saved-source,
optimizer/EMA/RNG state and exact selected-prediction restoration. The parallel
dynamic model's pass-one interruption and continuation equals uninterrupted
CPU training bitwise in model, optimizer, scheduler, scaler, EMA, RNG and selected
predictions. Total acceptance duration was 75.96 seconds, with two simultaneous
CPU jobs and one math thread each. These are execution checks, not accuracy
measurements. Full CUDA continuation remains a distinct unverified property.

Commands, source hashes and summaries live in `research/next_iteration/`;
detailed logs are `logs/reproduction/next_iteration_full_regression.log` and
`next_iteration_cpu_acceptance.log`. Local commits retain the implementation and
evidence. GitHub synchronization still awaits the user's credential notification.
