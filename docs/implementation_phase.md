# Independent implementation phase

Latest execution state: the user authorized GPU work on SSH host `t_a800`, on
all cards with sufficient remaining VRAM. This supersedes the CPU-only phase
and earlier cards0/1 limit for remote execution. CPU implementation acceptance
below remains historical evidence. CUDA support was subsequently added;
22 remote preflights completed, plus six generative CUDA checks. The 36-job
full queue is active, with up to eight simultaneous jobs and per-family measured
VRAM admission. See `research/remote_a800/deployment.json`, `admission/` and
`launch_protocol.md`. Local GPUs remain unused.

The user requested NEW independent threads to implement the primary exploration
directions, with no GPU work until explicit approval. Six `codex exec` threads
were launched without a model override, each with empty CUDA_VISIBLE_DEVICES.
They were independent ephemeral CLI sessions, not child agents, but they were
NOT tasks created in the connected Codex interface. The user clarified that
visible interface tasks were intended. The create_thread tool was subsequently
discovered, but its local MCP endpoint was initially unreachable. The six
ephemeral worker trees were stopped, with code/test progress
preserved under `research/implementation_phase/ui_handoff/`. A subsequent retry
successfully created all six visible Codex tasks; their returned IDs, scopes
and CPU-only instructions are recorded in `visible_threads.json`. The old
`127.0.0.1:38945` socket still refused connections, so that stale probe does not
describe the restored tool connection. The original failure is retained in
`visible_thread_creation.json` for traceability. Their
prompts, bounded file scopes, final messages and acceptance evidence are under
`research/implementation_phase/`. Long detailed events remain local under
`logs/reproduction/implementation_thread_*.jsonl`.

The coordinator owns shared observation/request contracts, integration,
independent CPU checks and Git history. Model workers own disjoint files.
All workers preserve existing source/checkpoint evidence and do no full
training, package installation, external-data acquisition or Kaggle submission.

| Independent thread | Implementation |
|---|---|
| Dynamic correspondence | Historical/future target-specific relation states, player/ball/null context, frozen/no-player controls |
| Geometric interaction | Invariant scalar coefficients acting on physical vectors, explicit rotation/reflection/translation tests |
| Probability assumptions | Common encoder/decoder with diagonal Gaussian, low-rank covariance, Student-t and trajectory mixtures |
| Generative distribution | Conditional flow matching and diffusion, requested-coordinate marginal masks and isolated sample RNG |
| Path representation/dynamics | Direct/spline/switching heads, event-phase controls and oracle representation-error audit |
| Engineering combination | Champion stems/attention/head plus controlled late target pooling; unchanged feature access and source parity |

Original dynamic/geometry/uncertainty ideas, alternative algorithms and practical
engineering integration remain equally prioritized. `research_priorities.md`
is the governing portfolio. New base algorithms are optional; effective
integration and clear controls are valid outcomes.

All means decode source-normalized displacement using the fixed nonzero,
anisotropic coordinate statistics once. Future labels and target masks remain
outside model.forward. Explicit forecast_horizon/requested_player_mask expose
the actual inference request, so a conditional generative layout does not
depend on hidden target coordinates. Known layout must agree with supervised
mask during a training-objective check. Context players without future labels
are never treated as zero clean targets.

Acceptance requirements: meaningful analytic CPU tests, masks/units/RNG/source
provenance, bounded cached-data optimizer checks, and immutable result logs.
`predeclared_checks.json` records questions/control families before any full
training. No CPU smoke score is a generalization measurement. The path audit
may fit each known path to estimate a representation floor; it cannot estimate
forecasting accuracy or select the validation-optimal number of coefficients.

The coordinator will integrate scalar physical/likelihood/generative objective
dispatch and compatible model factories, then rerun regression checks and
record parameter counts. New loss families must be labelled, and compatibility
variance/auxiliary placeholders cannot be misreported as trained uncertainty.

Shared integration now has one observation-only model-forward route and a
separate supervised objective dispatch. Every exploration family verifies exact
request/supervision masks; probabilistic training explicitly uses physical-yard
conditional-mean MSE when its optional weight is nonzero. Placeholder heads
cannot accidentally use the Gaussian auxiliary objective, and incompatible
recipes fail before the run directory is allocated. Conditional flow/diffusion
remains explicitly CPU-only; CUDA support is not certified by this phase.

EMA supports root/nested module extra state, preserving sampler configuration
without treating it as a tensor or averaging metadata. Invalid structural
metadata is checked before averaged tensor mutation. End-of-pass states include
live model, optimizer, EMA, scheduler, scaler and all data/transport RNG state.
Source snapshots now include the selected execution dependency closure,
reference notebook, EMA/checkpoint helpers and the existing source-wide review
snapshot. Earlier snapshots and selected results remain unchanged.

`research/implementation_phase/cpu_integration_plan.json` fixes a bounded
end-to-end protocol: seed541, two training/two validation plays, two passes,
batch2, hidden16, one CPU thread, no loader workers, EMA0.9 from the first pass.
It covers seven configurations (flow and diffusion are separate), and repeats
flow with a pass-one interruption to verify exact continuation. The reduced
champion combination uses feature multiplier4 and one Transformer layer only
for this execution check; it is not the source-capacity comparison.

Run from the repository root, with a fresh output directory:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-neural/bin/python scripts/check_exploration_training.py \
  --output out/neural/exploration_cpu_acceptance --parallel 2
```

Per-run command/environment JSON, logs, selected/live states and source bytes
remain under that output. The small tracked acceptance records omit smoke RMSE
values: neither two-play inference nor per-path oracle reconstruction measures
generalization. Worker acceptance JSONs retain each actual test's conditions,
source hashes, bounded steps and scientific limitations. The initial combined
acceptance was superseded when independent review corrected known pass timing.
An earlier-boundary shift S locates the original pass S frames after the new
prediction origin; displacement time is frame*0.1, pass-relative time is
(frame-S)*0.1. The common adapter preserves this known metadata without changing
source augmentation or RNG. Neither decoder adds S to displacement time.

Final CPU acceptance completed all seven reduced configurations, each with
two successful optimizer/EMA updates and 33 requested validation rows across
two plays. Every selected checkpoint reproduces its stored coordinates exactly.
Flow interruption after pass1 and resume to pass2 is bitwise equal in live
model, optimizer, scheduler, scaler, EMA, RNG, and selected predictions. The
acceptance process never initialized CUDA. Final full regression: 1,513 passed,
39 opt-in checks skipped, four existing adapter fork warnings, 30.27 seconds,
with empty CUDA visibility and one CPU math thread. Individual real-cache
checks ran separately under their recorded opt-in settings; the skip count
does not substitute for those results. Their conditions are not identical to
the reduced CLI protocol and must not be combined into an accuracy claim.

The durable record is `research/implementation_phase/cpu_integration_acceptance.json`;
logs are `logs/reproduction/implementation_cpu_integration_final.log` and
`implementation_final_full_regression.log`. Initial combined evidence is
retained separately and explicitly superseded by the corrected pass timing.
All six independent visible tasks completed their bounded handoffs. Further
CPU implementation is possible, but full neural accuracy comparisons and GPU
execution remain outside this completed implementation phase.

The user reaffirmed the original code implementation plan and CPU-only work.
The six visible independent tasks now take over their saved disjoint modules;
the coordinator owns common contracts, EMA/checkpoint integration and uniform
cached-data acceptance. No global daemon/configuration restart was performed.
Do not relaunch invisible CLI workers as a substitute for visible Codex tasks.

**GPU state:** the new remote queue is active on `t_a800` under explicit user
authorization. Best-only interrupted runs restart from their declared seeds in
new directories; they are never represented as exact continuation. Completed
old results stay intact. New runs save complete states. Local GPUs remain idle
with respect to this project, and no Kaggle submission is part of this launch.
