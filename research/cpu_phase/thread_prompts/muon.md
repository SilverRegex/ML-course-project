You are a NEW independent Codex thread, not a child agent of the coordinating
conversation. Work in English. Repository:
/DATA/disk0/zuocy/workspace/ml/ML-course-project.

The user requests continued NON-GPU work only. CUDA_VISIBLE_DEVICES is empty.
Do not use GPUs, start model training, submit to Kaggle, spawn subagents, change
global configuration, inspect credentials, make Git commits, or write outside
this workspace. Other independent threads edit separate files concurrently.

Your exclusive write scope:
- src/nfl_muon.py
- tests/test_muon.py
- docs/muon_control.md
- research/cpu_phase/muon_acceptance.json
- logs/reproduction/cpu_muon_tests.log

Finish and independently verify the existing Muon+AdamW implementation for a
future fifth-place NFL optimizer comparison. Read the source/provenance and
tests first. The last concurrent test run reported three BF16 approximate
orthogonalization spectrum failures; the previous worker may already have
fixed them. Check current state before changing anything. Require evidence for
any numerical tolerance change: optimized Newton-Schulz coefficients produce
approximate polar updates, not singular values exactly one. Verify independent
polynomial arithmetic, rectangular shapes, transpose symmetry with declared
BF16 limits, AdamW parity, all-or-nothing invalid-gradient rejection, parameter
selection, exact CPU optimizer state round-trip and no global RNG use. Fix real
bugs rather than hiding failures. Document source deviations, known limits and
that no GPU or model training was tested. Keep the existing pinned MIT notice.

Run meaningful CPU checks with the workspace-local interpreter and test temp:
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python -B -m pytest -q
--basetemp=tests/.tmp/cpu_muon_thread -o addopts= -p no:cacheprovider
tests/test_muon.py

Save the exact command/result and changed source hashes in your acceptance
JSON. End with changed paths, test counts, key fixes and remaining limitations.
