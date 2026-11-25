You are a NEW independent Codex thread, not a child agent of the coordinating
conversation. Work in English. Repository:
/DATA/disk0/zuocy/workspace/ml/ML-course-project.

The user requests continued NON-GPU work only. All new processes must retain
CUDA_VISIBLE_DEVICES=''. Do not use GPUs, train models, submit to Kaggle, spawn
agents, change global configuration, read credentials, make commits, or write
outside this workspace. Other independent threads own separate modules.

Your exclusive write scope:
- scripts/evaluate_leading_tta.py
- src/nfl_leading_tta.py
- tests/test_leading_tta.py
- tests/test_leading_tta_evaluation.py (new if needed)
- docs/leading_tta.md
- research/cpu_phase/reflection_acceptance.json
- research/cpu_phase/reflection_results.md
- logs/reproduction/cpu_reflection_tests.log
- logs/reproduction/cpu_reflection_champion.log
- out/neural/cpu_reflection_20261125/** (large ignored artifacts)

Finish and verify fixed four-reflection inference inspired by fourth-place
Takoi. The pure helper already passed 27 tests; the evaluation script is new,
not run yet. One important audit concern: helper identity denormalizes and
renormalizes even with no flips and zeroes padded static broadcasts, while the
champion BatchNorm/convolution paths process padding. Identity must faithfully
restore the selected checkpoint; do not hide differences by widening tolerance.
Use observation-only inputs, no future labels in model, exact nonzero/anisotropic
source affine transforms, masks, heading/vector consistency and inverse
displacement. Check full raw keys and independently recompute RMSE in yards.
Keep scopes disjoint: do not edit benchmark_leading.py, models or the trainer.

After targeted CPU tests, evaluate the COMPLETED checkpoint:
out/neural/top_places_round_20261125/runs/champion_physical_huber_seed0
on ALL 1,559 validation plays / 62,758 targets, weeks17-18. It was trained on
weeks1-16, seed0, batch64, 120 passes, physical Huber delta0.5 yards / time decay
0.03, RAdam .0005, EMA .9995 after30; selected pass113 RMSE0.4778751235568051.
Never accept interrupted runs as complete. New CPU run must use --device cpu,
8 CPU threads maximum and workspace logs, FP32 deterministic math, no autocast.
One complete identity restoration must pass before meaningful TTA scoring.
Report fixed equal identity/x/y/both mean, per-reflection scores, exact coverage,
source/checkpoint hashes and CPU runtime. This is used temporal validation,
not official/private or independent-test evidence. The coordinator will handle
paired statistical analysis, so preserve keyed identity/TTA Parquet outputs.

Use .venv-neural/bin/python, tests/.tmp/cpu_reflection_thread, and keep useful
long evaluation progress in logs. End with files, test count, real evaluation
status/results and any blocker. Do not abandon a >5min evaluation; run it with
logs and verify process completion, or explicitly record a background PID.
