# Corrected final all-week Kaggle campaign

Objective: produce the strongest defensible final ensemble, using all retained
labeled data, evaluate averaging choices on game-excluded forecasts, and submit
the locked result once. The earlier 0.47452 private-score submission used the
old weeks-1–16 models and is not this campaign's final submission.

## Verified official result

Completed on 2026-11-29 at 03:28 Shanghai time. Submission **59065910**,
notebook version 1 of
[`gladiabotz/nfl-final-all18-ensemble-inference`](https://www.kaggle.com/code/gladiabotz/nfl-final-all18-ensemble-inference),
returned **0.47005 private RMSE (yards)**. A fresh authenticated read of the same
reference independently confirmed the score and exact submission description.
The earlier development-weight entry scored 0.47452; this campaign improves
official RMSE by 0.00447 yards (0.942%, or 1.875% in squared error). It remains
0.00665 yards above the reported historical champion score of 0.46340.
The aggregate comparison does not isolate the effect of full-data fitting,
seeds, normalization, reflection or family weighting.

Final serving uses ordinary-history Gaussian / longer-history Gaussian / role
predictor weights **0.25 / 0.25 / 0.50**. Each family averages all three new
all-data seeds equally, then original and sideline-reflected forecasts average
50/50. All nine models use all 18 weeks, 14,103 plays and 561,607 target rows;
the three role models each have newly fitted moving and energy heads.

Across the 272 game-excluded seed-0 OOF predictions, the original fallback
scored 0.480987 and reflected fallback 0.479202 yards. Reflection gained
0.001786 yards, paired 95% whole-game interval [0.000934, 0.002628]. Equal-three
and learned weights gained 0.000989 and 0.000713 over the reflected fallback;
neither met the prespecified 0.001-yard promotion threshold, so the frozen
fallback remained. Do not describe this conditional, historically explored OOF
comparison as an untouched final test, or compare it directly with the older
32-game development score.

Independent acceptance covered all 18 fixed-final training histories and
normalizers, 84 constrained coefficient fits, and single-play serving on one
raw play per game (272 plays / 9,551 requests), with zero coordinate difference
against original model classes and future labels inaccessible. The official
hosted mock covered 5,837 requests; maximum local/hosted difference was
1.18e-6 yards. Kaggle automatically extracted the 161 MiB payload as expected.

The first dataset-status read returned HTTP 403 after successful creation.
The same dataset subsequently reported ready; `resume_official.py` reused it
and published the first notebook version and exactly one competition submission.
No model, statistical recipe or accepted forecast was changed for this recovery.
Receipts are in `acceptance/official/`; bulky forecasts and the immutable final
ZIP remain in `runtime/final_ensemble/`. `complete.json` binds the official
result and selected weights. These execution controllers have now exited.

The scientific recipe is fixed in `protocol.md` and `selection_protocol.md`.
Three families (native Gaussian champion, longer-history Gaussian champion,
native role-specialized model with refitted corridor/energy heads) each receive
three complete-data seeds and three separate game-excluded fits. Every final
member uses weeks 1–18: 14,103 plays, 272 games, 561,607 requested rows. Every
fold's normalization and role heads use only its fitting games. Previously
explored games are not described as an untouched test.

## Execution and reproducibility

* Backbone scheduler: `runtime/final_ensemble/controller_start.json`,
  `status.json`, `monitor.jsonl`, and `logs/`. Eighteen fixed-pass jobs; no
  best-epoch selection, automatic retries or silent recipe changes.
  The original local scheduler was explicitly handed off to `dispatch.py` before
  first completion. `dispatch_handoff.json` proves all eight live trainers were
  adopted unchanged. Six unstarted game-fold models run on measured-free GPUs
  on `t_a800`; the frozen CUDA gate produced exactly the same learned tensors
  as the accepted local CUDA gate. Remote finals are checksum-verified on
  transfer; their complete resumable states stay on remote storage.
* Source snapshot: `runtime/final_ensemble/source_seal.json` and `source/`.
  Full training uses only these frozen bytes and verified parent data links.
  The source hashes were fixed before fitting; a later Git commit does not
  retroactively change the `source_commit` field in existing identities.
* Actual placement: `progress.py` combines the dispatcher with migration
  receipts. Four slower remote jobs continue from their complete committed
  states on newly free local A800s. Original remote parents remain suspended
  until final model/state hashes are reconciled back to their original paths.
  Their old remote epoch is not the current progress. `migrate.py` and
  `continue_fit.py` preserve optimizer, EMA, loader and random-generator states;
  separate receipts disclose both physical devices and continuation source.
  This does not establish universal bitwise replay across devices.
  A transport-only discrepancy in the original bridge serializes an equivalent
  fitting receipt without its final newline. `reconcile_transport.py` temporarily
  holds the dispatcher, waits for the existing migrations and verifies all five
  final file hashes. It then restores the exact already-sealed local receipt
  bytes remotely and resumes that same dispatcher. Semantic changes or changed
  model weights fail rather than overwrite. Trainers and forecast consumers run
  throughout; `receipt_transport_*` records this intervention.
* Head/replay consumers: `after.py watch`, `post_start.json`, `post_status.json`,
  `logs/post_*.log`. Each new role backbone gets new head fits; held-game
  prediction runs through `isolation.py` with outcome/cache reads denied.
* Selection: `selection.py` validates all nine sealed artifacts before labels
  can be read, evaluates reflection/weights with whole-game outer/inner folds,
  then refits the accepted coefficient rule once. Final seeds average equally.
* Delivery: `package.py` builds standalone tensor-only CPU serving files;
  `adapter.py` implements native, longer-history and role/energy members with
  request-order preservation. Delivery and submission acceptance remain required.
* End-to-end controller: `finish.py`, `finish_status.json`, and
  `finish_controller.log` wait for every upstream acceptance, then execute
  selection, packaging, label-denied single-play verification, official local
  ZIP/extracted gateway fixtures, and one new hosted submission. Exceptions
  stop the stage with evidence; a mere background process is not completion.

## Preflight acceptance

Three real 128-play CPU backbone gates and three CUDA gates each completed four
optimizer/EMA updates. Four raw held plays/101 requests matched cached inputs
and physical forecasts exactly. Independent checks covered all 561,607 raw
keys, all 272 game memberships, fitting-only normalization, and 36 observation
fixtures spanning all 18 weeks and both directions. The real role readout gate
completed the full 12/8-pass recipes and reproduced all 101 held requests within
1.24e-6 yards between batched and single-play inference. Unit suite: 33 passed,
one real-data opt-in skipped; that real head test passed separately.

An admission bug (string cache game IDs compared to numeric assignments) was
caught before any production launch; failed smoke artifacts were preserved,
verified and archived under `admission_failures/string_game_ids` receipts.
The first smoke weights predate later inference guards; full production sources
are independently pinned. Never imply the early smoke source hash is identical
to the final source generation.

## Storage

Only this campaign's completed resumable states are mirrored to the already
authorized `t_a800` storage. `archive.py` verifies source/final/normalization,
optimizer/EMA counts and every remote file digest before pruning local
`state/pass_*.pt`. Finals, latest-pointer metadata and receipts stay local;
`storage_archive.json` records the remote reconstruction location. The active
state is replaced atomically and remains bounded to one checkpoint per job.

Compact acceptance evidence and frozen source hashes are tracked under
`acceptance/`. Mutable progress, bulk models, predictions and per-stage logs
remain under `runtime/final_ensemble/`. The original controller log names are
retained; `controller_start.json` identifies the current dispatcher.

No old best-score artifact counts as a full-data refit. All required final
members/heads, sealed selection, independent serving and official gateway
acceptance, and the new Kaggle private score have now been verified.
