# Does predicting later motion transfer to pass forecasting?

**Keep the untouched Gaussian + role-energy pair.** Predicting a frozen teacher's later motion representation gave the lowest point error of the four actual fits. It did not establish a gain over predicting later coordinates, and its 0.000259-yard improvement over the untouched pair was far below the registered 0.005-yard practical threshold. This is a one-seed result on two reused development weeks, not a new test split.

## True-release results

Every row uses the same 62,758 original player-frames from 1,559 plays in the 32 week-17/18 games. RMSE is pooled over both physical coordinates, in yards (lower is better). The pair is the fixed 50/50 coordinate mean with the identical role-energy member; nothing was selected or reweighted after fitting. Gain is the comparison pair's RMSE minus the latent-target pair's RMSE. Intervals use 2,000 paired whole-game bootstrap draws with seed 0, repooling the rows of each draw rather than averaging game RMSEs.

| Stage-one supervision | Gaussian alone | Fixed pair | Latent pair gain vs this pair [95% interval], yd |
|---|---:|---:|---:|
| Later motion representation | 0.478545 | **0.470432** | — |
| Later x/y coordinates | 0.479531 | 0.470828 | +0.000396 [−0.000185, +0.001096] |
| Native release, equal updates | 0.479933 | 0.470865 | +0.000434 [−0.000459, +0.001380] |
| Native release, matched optimizer time (supplement) | 0.480038 | 0.471050 | +0.000618 [−0.000133, +0.001541] |
| Untouched (no training) | 0.479873 | 0.470690 | +0.000259 [−0.000937, +0.001518] |

The comparison to coordinates failed the [registered requirement](protocol.md) for a positive lower bound. Against the untouched pair, the latent pair improved in 12/32 games. The gain was +0.001343 yd in week 17 (33,076 rows) but −0.000914 yd in week 18 (29,682 rows). For defensive coverage after forecast frame 10 it was +0.000605 yd [−0.001978, +0.003079] on 12,532 rows. Neither the practical gain nor the absolute 0.45-yard target was met. [Full primary scores and intervals](fixed/scored/result.json) · [Per-game totals](fixed/scored/games.csv) · [Timing comparison](fixed/time_native/result.json).

## Fits and provenance

- **Actual observed cuts.** Of the 12,544 registered training plays in weeks 1–16, 8,252 had enough consecutive history. Each pass included all 101,454 observed player tracks in those plays, not just forecast requests. The student saw 8–20 observed frames of position, orientation and velocity, with known play direction used to canonicalize coordinates. It never received player IDs, roles, requests, duration, ball goals or endpoints. Each target used the next 15 observed frames, strictly before release. Four shared schedules yielded 24,388 distinct play/cut combinations and 2,077,378 distinct suffix player-frames (6,087,240 exposures including overlaps). [Raw input checksums and fields](fixed/pack/manifest.json) · [Exposure and weight audit](fixed/transfer_audit.json).
- **Only the historical target differed.** Both historical fits started from the seed-0, pass-120 Gaussian checkpoint `runtime/weight_interpolation/champion_gaussian_final.pt`, with matching initialized temporary predictors and 30 standardized output values per player. The teacher was the frozen original Gaussian temporal encoder: a fixed projection of its later-window orientation and velocity channels. The coordinate arm predicted the same window's x/y displacements relative to the last observed location, equivalent to predicting coordinates given that location. The teacher was already trained with native supervision; this tests additional transfer, not label-free training from scratch.
- **Actual budgets.** The latent, coordinate and equal-update native fits each ran 1,032 stage-one updates (four passes, 32 plays/batch), versus 64 per arm in the [earlier all-player pilot](../all_player_pretraining/README.md). Their optimizer loops took 26.66, 24.42 and 57.05 s respectively. Ordinary native supervision used release position and auxiliary motion likelihoods on the same ordered plays, not the same label density. The [time-control rule](time_control.md), fixed from timings before primary scores, gave 482 native updates and 27.64 s. It matches optimizer-loop time approximately, not end-to-end time or FLOPs. Every fit then took the same 392 native updates on the same two augmented passes over all 12,544 plays, with final exponential-moving-average weights only. [Latent fit](fixed/latent/fit.json) · [Coordinate fit](fixed/coordinate/fit.json) · [Equal-update native fit](fixed/native/fit.json) · [Time-matched native fit](fixed/time_native/fit.json).
- **Transferred weights.** Only the Gaussian's 992,640-parameter temporal encoder transferred; no teacher or temporary predictor is used at inference. The audit checks that all seven convolution kernels changed in each stage of the primary fits, while BatchNorm buffers and downstream Gaussian weights stayed fixed. On the launch check, maximum CPU/CUDA differences were 0.00002671 for the stem output and 0.00000334 for its projected teacher target; changing forbidden teacher inputs changed that target by exactly zero. [Launch checks](fixed/latent/launch.json) · [Three causal-window tests](fixed/tests.log).

## Raw replay and reproduction

On CPU, [primary](fixed/replay/seal.json) and [supplemental](fixed/time_native/replay/seal.json) replays built predictions from the original week-17/18 release observations, origin shift zero. Linux Landlock denied access to raw outputs and archived predictions during forecasting. The primary seal binds the original Gaussian, corridor, role and energy weights. Baseline maximum coordinate differences from the archived predictions were below 0.000003 yd. Independent reaggregation against raw labels verified [40 primary paired intervals](fixed/verification.json) and [all eight supplemental scores and six intervals](fixed/time_native/verification.json). The timing check has separate [per-game error totals](fixed/time_native/games.csv).

From the repository root, use the pinned `.venv-neural`, original weekly CSVs, release roster, leading reference cache, parent checkpoints and archived baseline. Training requires free local GPUs 4 and 5 (A800, CUDA 12.4 in this run). Archived artifacts including the observation pack, checkpoints and sealed forecasts occupy about 104 MiB, under the 550 MB limit. To verify without training or GPU access:

```bash
study=research/latent_suffix_pretrain
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PYTHONPATH=src:. .venv-neural/bin/python -m pytest -p no:cacheprovider -q "$study/test_windows.py"
.venv-neural/bin/python -Bu "$study/audit.py" "$study/fixed"
.venv-neural/bin/python -Bu "$study/evaluate.py" verify "$study/fixed"
.venv-neural/bin/python -Bu "$study/verify_timing.py" "$study/fixed"
```

To reproduce all four fits, use a **fresh** directory. The time-control launcher computes its budget from the new timings, so that diagnostic's step count may differ on another run. Use the saved timing checkpoint to verify the reported 482-step result.

```bash
study=research/latent_suffix_pretrain
bash "$study/launch.sh" "$study/reproduction"
bash "$study/time_control.sh" "$study/reproduction"
```

The launchers write per-arm training logs, replay/score logs, and 10-second resource samples ([primary monitor](fixed/monitor.log), [timing monitor](fixed/timing_monitor.log)). In the recorded run, the primary trainer finished before the evaluation entry point was installed; the initial supplemental replay stopped before forecasting because its denial receipt needed an absolute path. Both replays resumed from their original final weights without a refit or change to the evaluation rule. The initial failures and successful completions remain in the [primary](fixed/replay.log) and [supplemental](fixed/timing_replay.log) replay logs.
