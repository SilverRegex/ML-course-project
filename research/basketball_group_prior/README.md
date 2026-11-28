# Does an NBA interaction encoder improve NFL pass forecasts?

**No, under this transfer protocol.** On all 498,849 requested training frames, each predicted out of game, the frozen NFL Huber teacher scored **0.499173 yards**. A geometry correction scored 0.501349, adding a randomly initialized interaction encoder scored 0.502058, and using the NBA-trained encoder scored **0.503238**. The NBA feature arm raised error by 0.004066 yards over the unaffected teacher (paired 95% whole-game interval +0.002639 to +0.005479; 72/240 games won), and by 0.001181 over the equal-architecture random control (+0.000481 to +0.001828; 96/240 won). On defenders after the first second, RMSE increased from 1.015465 to 1.024162. All gains are on 240 held games from weeks 1–16. The registered gate closed without temporal development scoring or an official submission. These numbers are not comparable to the full-data model's 0.470415 development score. [Preregistered design](protocol.md) · [Results](fixed_final/result.json) · [Independent checks](fixed_final/verification.json)

**Source and adaptation.** Xu et al., *GroupNet: Multiscale Hypergraph Neural Networks for Trajectory Prediction with Relational Reasoning*, CVPR 2022. The [official repository revision](https://github.com/MediaBrain-SJTU/GroupNet/tree/ad3f20f50ed8cf05bad19189d29bf66223f1f642) contains the [NBA weight file](https://github.com/MediaBrain-SJTU/GroupNet/blob/ad3f20f50ed8cf05bad19189d29bf66223f1f642/saved_models/nba/pretrain.p) as a February 2023 Git blob, before the NFL fitting or development games. Its 37,164,075 bytes were checked against Git and SHA-256. The authors describe SportsVU as the source; their generator draws ten players and one ball in 0.4 s steps, and their evaluator uses a best-of-20 criterion. We did not obtain any NBA tracking files or use their benchmark numbers. The pinned repository's software license is MIT. This offline pilot does not establish the source data rights for later competition use; the weight file remains in ignored storage. [Source and digests](source.json)

We loaded the epoch-30 checkpoint using PyTorch's weights-only loader, allowing only the declared argparse configuration in addition to its defaults. The state comprised 452 tensors. Only the history encoder (205 tensors, 812,320 parameters) was used. Its three interaction paths were preserved. The local CPU adapter makes adjacency tensors on CPU and evaluates soft edge categories with zero Gumbel noise. It changes neither source tensors nor the shared NFL code. Each of the two frozen encoders used the same projected width, geometry terms, six game-disjoint readout splits, and physical residual target. Basis and hyperparameters were fixed before fitting.

The 5+5 player arrangement and five historical samples were available on 11,216 of 12,544 plays; 35,964 of 40,981 requested tracks and 431,445 of 498,849 rows had features. The other 67,404 rows retained exactly the native forecast in every arm. The NFL task lacks a measured pre-release ball track. We used the observed passer as a proxy; on 10,777 eligible plays the passer was also one of the ten distinct player nodes. The role mismatch, sport, input cadence, and deterministic adaptation limit generalization of this negative result. The random control differs only in encoder weights for this supplied representation.

The independent verifier reconstructs eligibility from each weekly raw roster and timing, aligns every row to the raw labels, reconstructs all 36 readouts using per-frame weighted SVD instead of track-level normal equations, and repeats all 15 game bootstrap intervals. The largest coordinate discrepancy was 6.4e−14 yd. Two CPU tests exercise selection/timing, deterministic inference, dependence on pretrained weights and the equivalence of single vs batched inference. [Verifier](verify.py) · [Log](../../runtime/basketball_group_prior/run.log)

From the project root in the existing environment:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv-neural/bin/python research/basketball_group_prior/prepare.py --fetch
.venv-neural/bin/python -m pytest -q -p no:cacheprovider research/basketball_group_prior/test_prior.py
for stage in extract score; do
  taskset -c 48-51 .venv-neural/bin/python -Bu research/basketball_group_prior/screen.py "$stage" runtime/basketball_group_prior/fixed || exit 1
done
.venv-neural/bin/python research/basketball_group_prior/verify.py runtime/basketball_group_prior/fixed
```

`--fetch` downloads missing pinned inputs only. The screen needs a fresh destination when extracting; verification is read-only on an existing run.
