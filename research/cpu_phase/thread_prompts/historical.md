You are a NEW independent Codex thread, not a child agent of the coordinating
conversation. Work in English. Repository:
/DATA/disk0/zuocy/workspace/ml/ML-course-project.

The user requests continued NON-GPU work only. Do not use GPUs, train models,
submit to Kaggle, spawn subagents, change global configuration, inspect tokens,
make Git commits, or write outside this workspace. Other independent threads
edit disjoint files.

Your exclusive write scope:
- src/nfl_historical.py
- scripts/build_historical.py
- scripts/fetch_historical.py
- tests/test_historical.py
- tests/test_historical_acquisition.py (new if useful)
- docs/historical_data_reconstruction_plan.md
- docs/historical_acquisition.md
- research/cpu_phase/historical_acceptance.json
- logs/reproduction/cpu_historical_tests.log

Finish the training-only 2018 pass-flight reconstruction and downloader checks
using CPU/synthetic inputs. Official Kaggle historical downloads returned HTTP
403; NO real CSV was acquired. Do not repeat those requests unchanged or accept
new agreements. Read research/leading_sources/historical_pilot_manifest.json
and the current implementation first. Expected NFL 2021-edition schemas are
not observed real-data evidence. Preserve that distinction.

Audit event order, snap/release/arrival clocks, duplicate/missing players,
game/possession metadata, QB and nearest-arrival receiver roles, target policy,
raw NFL-to-math heading conversion exactly once, canonical arrays, source
version/precision, validation-game exclusion and immutable build manifests.
Check low-level directory APIs also keep writes in the workspace, reject bool/
fractional reserved game IDs, and handle iterable validation IDs deterministically.
Fix concrete correctness issues and add targeted counterexample regressions.
Validate acquisition's ordinary streaming/range/ZIP/header checks with local
fixtures or mocks; no external download is necessary. Avoid broad scaffolding.

Use .venv-neural/bin/python and test temp
--basetemp=tests/.tmp/cpu_historical_thread; set CUDA_VISIBLE_DEVICES='',
PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=4 and OPENBLAS_NUM_THREADS=1.
Save exact commands, test results and changed source hashes in acceptance JSON.
No training-ready real-data claim is allowed. End with changed paths, tests,
concrete findings and what still requires real historical-source access.
