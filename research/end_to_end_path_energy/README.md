# End-to-end energy training of a role-specialized champion

**The three-arm CPU preflight passed.** All arms started from the same seed-0, pass-120 role-specialized champion EMA and the same new head. Each completed four optimizer/EMA updates over two passes through 128 real training plays (4,743 requested player-frames per pass). The independent verifier matched every one of the 1,205 raw development rows from 32 plays, reproduced all three point RMSEs exactly, and reproduced all three player energy scores within 5.56 × 10⁻¹⁷ yards. Those 32 plays come from one game; they provide an execution check. The production comparison uses all 32 development games. [Preflight receipt](preflight.json) · [Independent acceptance](acceptance.json) · [Frozen plan](plan.json)

| Preflight arm | Native tensors changed | Distribution tensors changed | Raw point RMSE, yards | Per-player path energy, yards |
|---|---:|---:|---:|---:|
| Energy, frozen role champion | 0 | 6 | 0.320213 | 0.196570 |
| Energy, end to end | 105 | 6 | 0.320105 | 0.196468 |
| Mean MSE, full model | 105 | 0 | 0.320005 | 0.196553 |

## Architecture and precedent

The role-specialized champion's native x/y forecast supplies the center of a four-atom distribution for each requested player. A 4,324-parameter head sees the player's observed static features and last dynamic features, plus four samples of its native proposed path. It emits four logits and four cubic Bernstein velocity controls per atom and axis. The probabilities belong to the individual player and apply over the whole requested trajectory. Centering the velocity controls around their probability-weighted mean and integrating them in seconds gives offsets in yards. Each offset is zero at release. The weighted offsets sum to zero at every frame, so passing the observations through the original role model once is sufficient to serve the point forecast. The optional distribution entry point also performs one native forward. The model with the head has 5,021,264 parameters. [Model](model.py) · [Mathematical and training protocol](protocol.md)

The frozen energy arm lets the probability and dispersion parameters move while holding the deployed mean fixed. With exact centering, mean-MSE training gives the distribution parameters zero gradient. The end-to-end energy arm can change both the errors of the native center and the dispersion around it. On the four-update preflight its maximum unclipped gradient norms were 0.568 in the history stem, 0.127 in player attention, 0.909 in the native decoder, 0.160 in the role adapters, 0.00555 in the probability readout and 0.127 in the velocity readout. These module norms were computed before clipping. Its sealed paths had mean pairwise spatial separation 0.560 yards and probability-weighted center error 8.33 × 10⁻¹⁷ yards in canonical displacement space. Across all three arms and raw-field coordinates, the largest independently measured center discrepancy was 2.85 × 10⁻¹⁴ yards.

The earlier frozen-champion decoder attaches a four-path head with shared scene probabilities, and its deterministic point forecast is the learned expectation of that head. The role-plus-corridor study uses the same head on a frozen, corrected role backbone. Both share the categorical energy score with this candidate. This study instead defines per-player probabilities, centers the deviations at every step, and optimizes the role model that serves the mean. The prior endpoint-bridge teacher has fixed symmetric weights; the scene-intent models use different objectives and inference semantics. Physical interpretations of individual atoms remain unverified. The product of marginal player forecasts does not specify cross-player coupling. [Frozen-champion path study](../joint_energy_decoder/protocol.md) · [Role-plus-corridor study](../role_corridor_energy/protocol.md) · [Shared scoring primitive](../../src/nfl_primary_path_scores.py)

## Tests and artifacts

Seven CPU tests check elapsed-time velocity integration, numerical derivatives, nonuniform probabilities, an unweighted-centering counterexample, unequal horizons and coordinate weighting, poisoned masked coordinates, rejection of nonfinite valid labels, coincident atoms and finite gradients, energy differences for identical point means, gradient routing, atom permutation, translation invariance, and one-call native serving. The acceptance script independently recomputes the energy score via the full 4×4 pair-distance matrix on each original-field track. It verifies fixed EMA weights against initialization, training permutations and the native/dispersion change sets. It also checks production paired game intervals when given a full receipt. [Tests](test_path_energy.py) · [Test log](tests.log) · [Independent verifier](accept.py)

The preflight took 21.5 seconds using four local CPU cores. Its three state files and three sealed forecast files are under `runtime/end_to_end_path_energy/preflight`. Initial normalization, role weights, cache, original training roster and inference source are verified before training. The preflight uses the existing full-training role checkpoint and fitting statistics. [Pinned code and data hashes](handoff.json)

## Coordinator handoff

Production uses all 12,544 weeks 1–16 training plays, native release origins, eight passes of 196 whole-play batches (1,568 updates per arm), and the fixed last EMA. The coordinator owns concurrent CPU execution in an isolated release. This study's completed run is the preflight. For concurrency, call `resources(checkpoint)` in each worker, construct `create(checkpoint_payload)`, create the identical `LeadingPlayDataset(..., train=False)`, and call `fit_arm(arm, initial, dataset, plan, plan['production'], output)`. Each worker writes its own named `.pt` and returns its fit receipt. Post-fit aggregation reloads all three named states, calls `predict` on release-only inputs and seals all three parquets before opening development targets. `run` is a complete sequential alternative that includes training. The ordinary model API `RolePathModel.forward` skips the distribution head. `RolePathModel.distribution` returns the native center, offsets, probabilities and support for scoring.

From the repository root, replay acceptance for the completed preflight and run the counterexamples:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-neural/bin/python -B research/end_to_end_path_energy/accept.py --directory runtime/end_to_end_path_energy/preflight
.venv-neural/bin/python -B -m pytest -q -p no:cacheprovider --basetemp=runtime/end_to_end_path_energy/pytest_temp research/end_to_end_path_energy/test_path_energy.py
```

In a fresh isolated output workspace, the standalone command `experiment.py --mode preflight --output DIR` reproduces preflight. `--mode production --output DIR` selects the pinned full run, and `--checkpoint FILE` locates the same SHA-256-pinned role export. For independently managed production, verify its completed artifact directory with `accept.py --directory DIR --checkpoint FILE`. The runner keeps every training arm in evaluation mode so existing BatchNorm buffers and dropout behavior remain fixed while eligible parameters still receive gradients.
