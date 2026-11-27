# Integrated research priorities

Current decision, 2026-11-27: follow
`innovation_plan_20261127.md` for the evidence-based next experiment order,
controls, conditional budgets and confirmation rules. Thirty-three original
runs completed; the recovery controller is dead, one control is interrupted,
one is unstarted and the original Muon run remains stopped. Historical
descriptions below retain the reasoning history and are not live queue status.

Latest user steering prioritizes risky discovery over secondary explanation:
the first wave is six substantial candidates and two champion baselines on the
current host's eight available GPUs. Detailed ablations follow promising results.
The user has updated the earlier local-GPU restriction; no training was launched
by this planning update. The remote `t_a800` host has different GPUs and occupancy.

User clarification, 2026-11-25: original architecture proposals, core modeling
alternatives and engineering integration have equal standing. Questions about
basic assumptions broaden the exploration; they do not replace the original
design agenda. The objective is a stronger, elegant, reproducible forecasting
solution. Evidence determines which changes are retained; no particular level
of algorithmic novelty is a prerequisite for a useful contribution.

Latest user objective: develop valuable methods through multiple research paths
and iterate toward outperforming the champion architecture. All 36 first-round
jobs, including frozen/no-player controls and pending geometry/generation/path
models, remain in scope. `research_iteration_protocol.md` records the next
paired experiments and confirmation criteria; it does not cancel the first
round. Six visible threads completed the next bounded CPU handoffs.

| Research area | Candidates and rationale | Current evidence / next decision |
|---|---|---|
| Dynamic player correspondence | Learn time-varying target-to-player/ball relations and interaction changes | Highest-priority original design hypothesis; model complementarity supports investigating target-specific context, but does not establish that relation transitions explain it |
| Geometrically consistent interaction dynamics | Scalar relation weights act on relative position/velocity vectors; preserve appropriate transformation laws with explicit field context | Original design hypothesis, potentially complementary to dynamic correspondence; accuracy and legitimate turning behavior require controlled tests |
| Uncertainty aligned with pooled RMSE | Separate observation noise from behavior uncertainty and return a conditional-mean trajectory | Original design hypothesis; likelihood, mixture or generative learning are alternative implementations with no guaranteed point-score benefit |
| Core representation/model alternatives | Trajectory functions, switching state-space models, correlated/heavy-tailed/mixture outputs, conditional flow/diffusion, Bayesian or planning methods | Parallel research candidates; prioritize the specific information/learning mechanism they address and preserve matched regression controls |
| Engineering integration | Temporal CNN, recurrent/spatial blocks, ball node, target pooling/gates, null context, auxiliary learning, boundary augmentation, EMA, optimizer, reflection inference, historical data, blending/distillation | Valid independent route to stronger solutions; retain source fidelity, compute costs, meaningful controls and negative results |

The existing `SelectiveTrajectoryModel` (temporal CNN plus one late target
pool, ball/null context and gate) remains an active candidate in this portfolio.
Its implementation/smoke evidence is preserved; full training is pending. The
withdrawn report-writing task is not resumed by this priority clarification.

Evaluate individual mechanisms first where practical, then test justified
combinations. A combination may be valuable even when its components are
established. Measure whether gains survive seed/game variation, whether they
address observed failures, and whether inference/training costs are reasonable.
Do not insist that every change replace a model family, and do not discard an
effective engineering combination merely because it is not a new base algorithm.
Likewise, do not adopt a new model class solely for novelty. Clear technical
explanation, integration quality and reproducibility are part of the outcome.

Historical execution authorization: use SSH host `t_a800` GPUs with enough
remaining memory, including busy-compute sharing. The newer user authorization
superseded the CPU-only pause and cards0/1 restriction for that remote phase.
The current eight-local-device allocation above is the latest resource steering;
old interrupted processes remain terminated.
Future independent threads must receive this priority ledger alongside their
bounded tasks so that new modeling proposals do not displace the original ones.
