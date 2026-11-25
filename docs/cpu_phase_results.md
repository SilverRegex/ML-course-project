# Completed non-GPU phase

Four new independent CLI threads finished disjoint tasks. Their prompts and
final messages are in `research/cpu_phase/`; each process ran with empty
CUDA_VISIBLE_DEVICES and made no GPU allocation. Existing child agents were
not resumed. Long detailed events remain in workspace logs, while compact
acceptance/evidence files are tracked. No training/evaluation remains running.

The first-five GPU round was stopped at the user's request, and memory was
released. Two of eight runs finished before termination; the other six remain
interrupted, despite their old per-pass status files reading running. Do not
restart the former launcher or interpret those statuses as current processes.
`research/cpu_phase/training_interruption.json` retains exact state and hashes.

## Complete experiment evidence

All listed models were trained on weeks1-16, validated on weeks17-18 with
1,559 plays/32 games/62,758 raw targets, seed0,120passes,batch64. Source feature
scales have unknown fitting provenance; validation has already been used for
selection. The common Gaussian recipe has0.2primary/0.8motion losses; physical
Huber has delta0.5yards and once-applied time decay0.03, primary only. Both use
constant RAdam0.0005, weight decay0.0001, clip200, EMA0.9995 afterpass30.

| Completed run | Selected pass | RMSE yards |
|---|---:|---:|
| Common champion Gaussian/motion |114|0.481964446218|
| Champion physical Huber |113|0.477875123557|
| Second-place recurrent mechanism reconstruction, physical Huber |120|0.561026911179|
| Fourth-place target interaction reconstruction, common Gaussian/motion |113|0.484613064559|

These compare explicit local implementations, not all original author pipelines.
The source-fidelity review and gap audit separate missing historical stages,
normalization/capacity/decoder changes and speculation. The recurrent model is
0.083151787623yards worse than champion, paired whole-game95% interval
[0.066508460233,0.100227651684],2,000resamples,seed0. It loses31/32games; its
deficit cannot be attributed to recurrence or any other factor without controls.

Fixed equal champion-Huber/target-Gaussian blend yields0.473360988080yards,
improvement0.004514135477 over the better constituent, paired95% interval
[0.000215551589,0.008493472785]. The weights were not fitted. This is a
conditional-on-checkpoints diagnostic, not seed uncertainty or official score.

## Full reflection result

CPU identity restoration agrees with saved champion-Huber predictions to
maximum9.51712920e-6yards and score difference2.01228648e-8. Every input and
finite padding value is bitwise identical. Exact raw keys/labels and artifact
hashes pass independent audits. Four fixed reflections, equal weights, yield:

| Inference | RMSE yards |
|---|---:|
| Identity |0.477875143680|
| x reflection |0.513680406172|
| y reflection |0.479822504443|
| Both |0.518503271805|
| Equal four-reflection mean |0.490024080899|

The average worsens RMSE0.012148937220yards (2.54%). No subset/weights were
tuned. This rejects the four-reflection recipe for this checkpoint; it does not
disprove Takoi's differently trained solution. CPU8threads,batch64,FP32,
deterministic math and float64 scoring;50.47seconds evaluation after startup.
See `reflection_results.md` and `reflection_acceptance.json` for conditions.

## Correctness and reproducibility

- Muon90CPUchecks: preserve subnormal updates, stage parameter/state changes
  before committing a numerical failure, respect shared module aliases and
  validate group options. Source deviations and pinned MIT license are explicit.
- Historical126syntheticchecks: strict IDs/generators, exact canonical array/
  row ordering, source/split manifests, workspace bounds, streaming/range/ZIP/
  header integrity. No real2018files were acquired: official downloads remain403.
- Reflection58CPUchecks plus complete raw-data inference; identity uses a direct
  copy, finite source padding is preserved, transformed channels/masks and
  inverse affine displacement are verified. No future labels enter the model.
- New full training state saves live model/optimizer/EMA/scheduler/scaler/RNG and
  selected artifacts. CPU interrupted/resumed4passsmall-data verification is
  bitwise equal to uninterrupted training. Existing best-only interrupted runs
  cannot be exactly recovered; CUDA recovery awaits later authorized testing.

Full CPU regression:1,076passed in22.95seconds, PyTorch2.6.0+cu124 with CUDA
hidden. Four warnings concern test-fixture multiprocessing fork behavior; they
are preserved in `logs/reproduction/cpu_phase_full_regression.log`.

GitHub push still awaits the user's earlier credential-configuration notification.
Code/evidence/history remain local with an updated offline bundle. GPU work is
currently unavailable; future authorized GPU work remains limited to cards0/1.
