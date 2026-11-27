# Sixteen direction implementation status

**Deployment update (2026-11-27, 18:56 Beijing):** Full training started on `t_a800` after all 18 remote CLI preflights passed artifact verification. See the [remote run record](discovery_remote_20261127/README.md) for the live inspection command and receipts. Local GPUs are unavailable for this round. The remainder of this file records the earlier implementation and local admission stage.

Sixteen candidate configurations and two champion references are implemented
in `discovery_20261127_plan.json`. Current local host10-0-2-233 has eight A80080GB
devices. No full experiment from this plan has launched. Persistent working disk
has approximately1.3–1.4GB free, so long checkpoint-producing jobs are gated on
the pending user storage decision. No files outside the workspace were written,
no caches deleted, no old experiment altered, no GitHub push attempted.

## Portfolio and existing evidence

* Three historical encoders: same-frame interaction before temporal compression,
  recent/long-history paths, and attention over compressed history tokens.
* Three relationship methods: history-informed reliability, temporal pair states,
  and explicit latent context geometry. Earlier changing relationships tied
  frozen relationships; these investigate different causes rather than claim
  that depth/time dependence alone wins.
* Two geometric methods: field-conditioned proposal correction and evolving
  inertial control. Earlier restricted geometry benefited from players but lost
  overall accuracy; these retain a strong proposal and legitimate field context.
* Two generative auxiliary methods: explicit mean with residual flow, and
  low-dimensional path flow. Earlier standalone diffusion/flow lost to champion;
  these supervise the physical mean and return it directly at inference.
* Three path methods: learned segment times, endpoint/shape with turn residuals,
  and coarse/fine path refinement. Earlier compact spline gain motivates these;
  earlier arrival/switching failures remain recorded.
* One scene-intent method: shared latent route alternatives and analytic mean.
* Two actual-history tasks: masked motion and multiple earlier forecast origins,
  covering players that lack post-pass targets without inventing those labels.

All candidates are experimental implementations, not established innovations.
Most remain built on the champion's strong observed-player representation;
the three encoder methods directly challenge that representation itself.

## Verification

`discovery_cuda_final/commands.json` retains actual eight-device admission
commands. Each of18 configurations took two FP32 RAdam updates on the first64
verified training plays and executed label-free inference. Per-family JSON pins
source hashes, cache, training-only normalization contract and peak allocation.
`discovery_20261127_acceptance.json` summarizes all18 and estimated minimum-free
admission thresholds. None of those training-batch losses is a forecasting score.
These checks do not certify complete trainer resume, EMA or full-data convergence.

The source normalization sidecar was fitted from all12,544 training plays only.
It retains known frame-shift transforms and records split/config/cache hashes.
The coordinator added split-binding enforcement. Both champion baselines must
be retrained with it; historical0.477875 is motivation, not a numerical baseline
under this changed preprocessing. Legacy TTA/latency tools fail explicitly on
these checkpoints until they support restoring the new normalization.

Review corrections: FP32 early-attention scores; exact source padding/BatchNorm
parity when its update is zero; transformed field-corner/axis metadata without
extra augmentation randomness; inertial field feedback on the corrected proposal
path and coherent reversal heading; partial-log/orphan-selection quarantine
before explicit resume; independent watchdog handles per-process failures and
binds completion to its monitored plan. The previous remote recovery script
remains frozen and stopped; this phase does not claim it was restarted/repaired.

CPU test logs: `logs/reproduction/discovery_final_all_cpu.log` (final full run),
`discovery_postreview_cpu.log` (87 targeted checks), plus retained initial failures
and earlier full/targeted runs. First full run failed four identity test fixtures
after adding normalization; fixtures were extended and the next full run passed
2177 tests,45skips,4existing fork warnings. The final full run after encoder-parity
and normalization-binding additions passed2179 tests,45skips,4existing fork
warnings in38.70seconds. CUDA was hidden and CPU math threads were limited to1.

Visible independent-thread delivery failed to return confirmation. Six available
parallel subagents implemented disjoint files, with coordinator-owned encoder,
trainer, dataset, runtime and source integration. No unconfirmed thread is
represented as running and no existing user-created thread was closed.

After storage is resolved, create an immutable release, run a complete two-pass
CLI acceptance with committed checkpoints for all families, then admit full
training. Use measured one-job/two-job throughput to choose8 versus16 live
workers; available memory alone does not prove oversubscription is faster.
An external watchdog and all launch/host/device identities must be active.
