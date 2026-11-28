# The persistent-state point gain did not replicate across role backbones

Both independent role backbones failed the [registered requirement](protocol.md): the persistent head had to beat both the untouched and independent-state variants when each was paired with the same frozen Gaussian. All scores below pool both coordinates of all 62,758 week-17/18 requests (32 previously inspected games, 1,559 plays). Seeds identify the role backbone; the Gaussian member and head-training seed remained fixed. No selection or averaging of these three rows was used.

| Role backbone seed | Uncorrected pair | Persistent states | Independent states | Point-loss head |
|---:|---:|---:|---:|---:|
| 0 (original) | 0.470690 | 0.470318 | 0.471459 | 0.471525 |
| 1 | 0.476762 | 0.477720 | 0.477320 | 0.477059 |
| 2 | 0.477804 | 0.477562 | 0.477306 | 0.477148 |

For seed 1 the gain over the untouched pair was −0.000958 yd (95% paired game interval −0.003277 to +0.001144); for seed 2 it was +0.000242 (−0.001351 to +0.001916). Both lost to their independent-state pairs. The persistent-law negative log likelihood was lower for **all three** seeds (improvements 0.04667, 0.04622, 0.04691 nats/coordinate respectively). Learning dependence makes the realized trajectory more probable in these fits; the point score evaluates only the resulting conditional mean. The reproducible seed-0 number remains a numerical best; keep the ordinary pair as the operating baseline.

Each starting backbone was its original fixed pass-120 EMA. The six readouts used seed 37, 1,176 matched updates on all 498,849 training player-frames from the 240 weeks 1–16 games per pass, with the original frozen parent/independent/point comparisons. Both upstream unadapted role forecasts matched the archived means within the registered tolerances. Per-seed verification reread raw weekly targets and reproduced 30 intervals per seed. [Completion and seed bindings](confirmation.json) · [Seed 1](seed_1/result.json) · [Seed 2](seed_2/result.json). With the parent checkpoints present, set `CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` and run `.venv-neural/bin/python -Bu research/persistent_motion_modes/replications/run.py run FRESH_DIRECTORY`. The two seed fits progress independently, and each publishes weekly extraction status and fit receipts. [Runtime status](../../../runtime/motion_mode_replications/fixed/status.json).
