# Pseudo-trajectories for unrequested defenders did not improve the forecast

The original two-model forecast scored **0.470690 yards**; the same pair after distilling into the Gaussian member scored **0.471726** on requested defenders or **0.471907** on unrequested defenders. All scores use both original coordinates on every one of the 62,758 requests from weeks 17–18 (1,559 plays and 32 games). Training used weeks 1–16 only. The unrequested treatment lost to the requested control by 0.000181 yards (paired 95% whole-game interval for the increase −0.000145 to +0.000518; 16/32 wins). Relative to no distillation, its error increased by 0.001217 (+0.000319 to +0.002196; 11/32 wins). Late defenders also worsened: 0.949113 vs 0.948711 for the requested control and 0.947056 unchanged. Neither new system met 0.450000. [Scores and uncertainty](fixed_final/result.json) · [Independent raw-key verification](fixed_final/verification.json)

Each student saw all 498,849 real labels and exactly 289,379 pseudo-target frames in each of two passes. On 11,503 eligible plays, the same seed-0 Huber teacher supplied 23,978 matched track forecasts per arm. The only intervention was which defenders' outputs the student was trained to imitate. The last player-attention layer and position decoder (1,460,290 parameters) of the seed-0 Gaussian champion received 392 matched AdamW updates. At initialization, teacher–student coordinate disagreement on the new population was larger (0.302294 vs 0.147119 yards). That measures a difference between two predictions; the true unrequested trajectories are unavailable. The test supplies no evidence that these predictions are reliable labels, nor does it reproduce the fifth-place team's external-data method. All evaluations use final EMA and the previously studied temporal development games. [Frozen design](protocol.md)

From the repository root with the original two checkpoints and split in place:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
.venv-neural/bin/python -m pytest -q -p no:cacheprovider research/defender_peer_distillation/test_study.py
for stage in fit predict score; do
  taskset -c 48-55 .venv-neural/bin/python -u research/defender_peer_distillation/study.py "$stage" runtime/defender_peer_distillation/fixed || exit 1
done
.venv-neural/bin/python research/trajectory_verification/verify.py defender_peer_distillation
```

Use a clean runtime output directory. On this server the [transcript](../../runtime/defender_peer_distillation/run.log) and both fitted state deltas are retained. Three CPU tests check matching, exclusion of padded values/gradients and equality with the full checkpoint forward pass. Independently recomputing all scores and 30 paired intervals from the weekly CSVs agreed to less than 4e−16 yards.
