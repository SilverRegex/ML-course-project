# NFL trajectory project handoff

As of December 2, 2026, the final submission is complete. The nine-model
ensemble scored **0.47005 yards private RMSE** in Kaggle submission **59065910**
on November 29. The 0.45-yard research target remains unmet. Begin with the
[final campaign](../research/final_ensemble/README.md), its
[official receipt](../research/final_ensemble/acceptance/official/official_result.json)
and the [research evidence index](trajectory_research_status.md).

## Final model and evaluation

The final fit uses all retained weeks 1–18: 272 games, 14,103 plays and 561,607
requested player-frames. Each of three families uses seeds 0, 1 and 2 and a
fixed pass-120 exponential moving average (EMA). Family weights are 0.25 for
native-history Gaussian, 0.25 for longer-history Gaussian, and 0.50 for the
role-specialized model with newly fitted moving-corridor and player-energy
readouts. Each family averages seeds equally; serving averages original and
sideline-reflected predictions equally. Game-excluded coefficient selection
and all acceptance records are in `research/final_ensemble/acceptance/`.

The earlier **0.468095** development result used weeks 1–16 fitting and all
62,758 requests in 1,559 plays and 32 games from weeks 17–18. It is a different
three-backbone system and scored **0.47452** privately (submission **59051877**).
The development games were inspected repeatedly. Do not interpret their best
score or game bootstrap intervals as an untouched test or retraining variance.
The five excluded raw-data plays account for 1,329 labels: the raw total is
562,936, while the retained neural cohort has 561,607.

## Exploration decisions retained for the next owner

Unless specified otherwise, the studies below train on weeks 1–16 and score
the complete 62,758-request weeks-17–18 cohort. All RMSE values are in yards.
Each linked study records its frozen protocol, exact cohorts, paired intervals
and limitations. The established final serving model is unchanged by these
late diagnostics.

| Study | Conditions and outcome | Decision |
| --- | --- | --- |
| [Observed-player normalization](../research/active_roster_encoder/README.md) | Seeds 0/1, 120 passes each; packed two-seed Gaussian mean 0.475026 vs padded 0.476219; gain interval spans zero | Retain as an uncertain diagnostic; not a replacement for the final system |
| [Delayed opponent motion](../research/lagged_player_history/README.md) | Seed 0, 120 passes; equal role/Gaussian pair 0.472609 delayed, 0.471104 synchronous, 0.470690 untouched | Do not adopt the delay intervention |
| [Recent landmark detail](../research/landmark_history_filterbank/README.md) | Seed 0, 120 passes; fixed role blends 0.471996 measured detail vs 0.469955 equal-capacity coarse control | Do not adopt measured detail |
| [Longer history in the role backbone](../research/role_long_clock/README.md) | Seeds 0/1, 120 passes plus train-only readouts; fixed four-backbone mixture 0.473483 vs native 0.471576 | Failed all three practical gates |
| [Gaussian history on complementary games](../research/held_game_landmarks/README.md) | Seed 0, three paired 120-pass folds; fit 160 games and predict the other 80; pooled 498,849 requests in 240 games, 0.484830 long vs 0.484176 native | Failed promotion; no weeks-17–18 scoring in this study |
| [Action transition head](../research/action_transition_mean/README.md) | Parent seed 0, head seed 37, 784 updates per head; state-dependent 0.478208 vs rank-one 0.475538 and parent 0.472960 | Better sequence likelihood did not improve coordinate forecasts |
| [Earlier route-clock submission](../research/kaggle_submission/20261128_route_clock/README.md) | Weeks-1–16 weights, three backbones, no reflection averaging; verified private 0.47452 | Preserve provenance; superseded by the all-week final |

The broader search and earlier negative controls remain indexed in
`docs/trajectory_research_status.md`; the original tree baseline and report
are historical milestones documented later in the root README.

## Source and artifact transfer

The handoff branch is `codex/project-handoff`, based on
`codex/leading-methods-study` at `90f788f`. Commits are grouped by experiment
with English imperative subjects and bodies describing implementation,
conditions, outcome and validation. No push, colleague message, account change
or new Kaggle submission was performed for this handoff. GitHub credentials
were an earlier synchronization dependency and have not been rechecked.

Git contains code, dependency locks, protocols, small result JSON, per-game
error CSV, source hashes and acceptance receipts. Added ignore rules leave
new weights, generated Parquet forecasts, duplicate gate logs, live monitoring
and superseded notebook attempts in this workspace. Existing tracked artifacts
and history were preserved because earlier experiments refer to their hashes.
No existing raw data, models, runtime directories or remote archives were
deleted. A source clone alone cannot reproduce every historical forecast
without the separately stored parent artifacts.

| Artifact | Local path from repository root | Transfer requirement |
| --- | --- | --- |
| Final inference archive | `runtime/final_ensemble/delivery/final-ensemble.zip` | Required for immediate serving; 167,950,249 bytes; transfer outside Git |
| Official outer manifest | `runtime/final_ensemble/official/dataset/final_ensemble_manifest.json` | Transfer beside the ZIP for the official inference entry |
| Generated official entry | `runtime/final_ensemble/official/notebook/inference.py` | Transfer with the preceding files; rendered from `research/final_ensemble/inference.py` |
| Competition observations and gateway | `data/raw/` | Required for local official mock; see the root README download instructions |
| Frozen neural cache | `data/cache/leading_reference/` | Required for research replay and training; preserve split and manifest hashes |
| Final fits, readouts and selection artifacts | `runtime/final_ensemble/` | Needed for training audits or rebuilding the archive |
| Historical study inputs | Per-study README and source manifests | Needed only to rerun those studies; many depend on frozen parent forecasts |
| Archived optimizer states | Remote locations in `storage_archive.json` receipts | Require access to `t_a800`; copies are outside this Git repository |

The final inference ZIP SHA-256 is
`35c0cc36d0396093f937a35a49d3fbccfe8178cfce4c3a15b5ec313ea6f289bc`.
The official outer manifest SHA-256 is
`05b46890e80ac4f1ef190b77935a985ce9e0c4e1fe296dd19322396026bf5c7b`.
These identify the accepted submission; the payload's inner manifest is a
different file and has a different hash. Private hosted dataset version 1 is
`gladiabotz/nfl-final-all18-ensemble-20261129/1`; its owner must grant a colleague
access separately. Credentials are not included in the handoff.

## Verify and reproduce

Run commands from the repository root. The baseline environment uses
`requirements.txt`; neural training uses `requirements-neural.lock` and
serving uses `requirements-serving.lock`. Create a local environment rather
than copying the server's environment, which contains absolute interpreter
links. Original experiments pin additional source and data hashes: preserve
their frozen releases when rerunning an accepted artifact.

Verify the tracked handoff manifest without data, GPUs or third-party packages:

```bash
python3 scripts/verify_project_handoff.py
# Also verify the local inference ZIP when available:
python3 scripts/verify_project_handoff.py --check-model-archive
```

The manifest covers the included late-study implementation and evidence,
dependency locks, final serving source and official receipts. The verifier
also reconstructs selected pooled RMSE values from tracked game sums. It
does not rerun training or query Kaggle.

CPU regression commands in the existing neural environment are:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider
# Run study suites separately: several historical studies use generic module names.
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider research/action_transition_mean/test_model.py
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider research/held_game_landmarks/test_study.py
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider research/active_roster_encoder/test_model.py
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider research/landmark_history_filterbank/test_filterbank.py
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider research/final_ensemble
```

On December 2 these commands used the existing Python 3.13 neural environment
with CUDA disabled and math libraries limited to one thread. Main regression:
2,430 passed / 45 skipped; the separate suites above passed 9, 5, 6, 3 and 45
tests respectively, with one additional opt-in skip in the final ensemble
suite. Main regression emitted six existing multiprocessing fork warnings.
Logs are in `logs/handoff/`; skipped opt-in checks were not rerun as new GPU
training or full historical experiments.

For serving, transfer the accepted ZIP, outer manifest and generated official
entry together; use `requirements-serving.lock`, set `NFL_MODEL_BUNDLE` to the
directory containing the ZIP and outer manifest, and set `NFL_COMPETITION_DATA`
to the competition directory containing its gateway and mock data. Run the
generated `inference.py` from a fresh output directory inside the workspace.
It validates hashes and writes the local gateway submission there. Read
`research/final_ensemble/README.md` before any retraining or publishing command;
the previous campaign is complete and its controllers refuse existing outputs.

## Next owner actions

Share the handoff branch through the normal repository process, then arrange
private dataset access or transfer the accepted inference files separately.
Verify the source manifest and ZIP digest at the destination before running
the mock gateway. Treat dated GPU assignments and process IDs in `WORKSPACE.md`
as historical evidence; check current resources before launching new work.
Further accuracy work needs a new evaluation plan that accounts for repeated
development selection and the completed negative controls above.
