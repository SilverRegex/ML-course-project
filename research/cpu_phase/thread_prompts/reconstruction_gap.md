You are a NEW independent Codex thread, not a child agent. Work in English.
Repository: /DATA/disk0/zuocy/workspace/ml/ML-course-project.

User concern: our second-place-inspired model appears much worse than the
author's method. Investigate with evidence using NON-GPU work only. Never use
GPU, train models, download more data, submit to Kaggle, spawn agents, change
shared model/runner files, make commits, inspect credentials, or write outside
this workspace. Other independent threads own optimizer, historical and TTA.

Exclusive write scope:
- docs/reconstruction_gap_audit.md
- research/cpu_phase/reconstruction_gap/**
- logs/reproduction/cpu_reconstruction_gap.log

Read src/nfl_recurrent_delta.py, source/diagram reconstruction notes and
research/cpu_phase/completed_comparison/comparison.json plus CSVs. Completed
second_recurrent_huber_seed0: 120 passes, selected pass120, RMSE .56102691118.
Completed champion_physical_huber_seed0: selected pass113, RMSE .47787512356.
Both train weeks1-16 / validation17-18, seed0 batch64, physical Huber .5 yards,
time decay .03, RAdam .0005 and EMA .9995 afterpass30. Champion width256/5M,
second width128/.535M with simple raw fixed scales and mean-neighbor GRUCell.
Original second author full source is unavailable; disclosed recurrence,
spatiotemporal encoding, previous-frame delta cumsum, raw simple inputs,
historical data, robust loss/Muon and ensemble are not reproduced as a whole.
No verified author score on our exact split exists. Do not equate historical
leaderboard ranks/scores with local temporal validation.

Analyze saved predictions ONLY, no model evaluation needed: full-key raw labels,
per-game paired score uncertainty, role and horizon breakdowns, worst-row tail,
per-play wins, final vs selected curves (last20passes slopes to assess whether
still learning; this alone is not proof of undertraining). Inspect mean-pool
spatial fusion's information bottleneck, feature/static normalization differences,
increment decoder and objective semantics. Distinguish a demonstrated defect,
architectural simplification, unmatched data/training conditions and speculation.
Do not force an explanation from missing original code or blame optimizer/data
without a controlled experiment. Call our version a mechanism reconstruction,
not author reproduction. Document the absence of learned target-specific
neighbor selection, source-spatiotemporal blocks and external-data stages.

Deliver a concrete prioritized 3-5 control plan that makes fidelity reviewable:
same-split source anchor; a closer recurrent temporal + per-frame spatial
attention reconstruction; direct vs cumulative decoding; capacity/normalization
matched controls; historical-data stage separate. Where possible use the existing
fourth/fifth model modules, avoid proposing another broad bespoke architecture.
No implementation or training in your scope. Use CPU4threads at most and log
commands/source/artifact hashes. Save concise numeric evidence with exact
conditions. End with files, key findings, and limits.
