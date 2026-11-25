# Independent implementation phase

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

The user reaffirmed the original code implementation plan and CPU-only work.
The six visible independent tasks now take over their saved disjoint modules;
the coordinator owns common contracts, EMA/checkpoint integration and uniform
cached-data acceptance. No global daemon/configuration restart was performed.
Do not relaunch invisible CLI workers as a substitute for visible Codex tasks.

**GPU state:** no GPU model job is running. GPU use is forbidden until the user
explicitly approves it; future assignments remain limited to cards0/1. The old
multi-GPU launcher and best-only interrupted runs must not be resumed. Prepared
plans and CPU-verified implementations do not constitute approval to launch.
