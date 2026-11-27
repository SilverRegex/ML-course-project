# Moving flight corridor on the role-specialized champion

**The integrated model scored 0.474622 yards** on all 62,758 development rows. The matched static corridor scored **0.475221**, and the uncorrected role-specialized champion scored **0.477017**. Moving improved the static control by **0.000600 yards** (paired 95% game interval **−0.000233 to +0.001968**). It improved the role base by **0.002395 yards** (**−0.000569 to +0.005824**). The result falls short of the registered 0.005-yard gain over the role base, and the moving-versus-static interval includes zero. [Frozen protocol](protocol.md) · [Results and paired comparisons](result.json)

| Fixed role model or correction | Pooled RMSE | Week 17 | Week 18 | Defender frames 11+ | Receiver, all frames |
|---|---:|---:|---:|---:|---:|
| Role base | 0.477017 | 0.468285 | 0.486562 | 0.957111 | 0.324629 |
| Role + static corridor | 0.475221 | 0.466151 | 0.485129 | 0.953380 | 0.323311 |
| Role + moving corridor | **0.474622** | **0.464845** | 0.485284 | **0.952146** | **0.322829** |
| Original Huber champion + moving corridor | 0.476896 | 0.473628 | 0.480511 | 0.952845 | 0.332924 |

Every entry is pooled x/y coordinate RMSE in original field yards. The comparison uses the same 32 games and 1,559 plays from 2023 weeks 17–18, including 44,792 defender frames and 17,966 receiver frames. The integrated model beat the role base in 20 games and the role-plus-static control in 19. Its gain against the original Huber-plus-moving corridor was **0.002274 yards** [−0.006234, +0.014289], with 15 wins. Week 17 favored the integrated model over the original corridor; week 18 favored the original. Against the untouched Huber champion, the gain was **0.004412 yards** [−0.005570, +0.019012]. These are descriptive comparisons on previously studied development games, with 2,000 paired whole-game bootstrap draws, seed 0. [Per-game errors](games.csv) · [Keyed forecasts](forecasts.parquet)

## Predefined role-only diagnostics

The following diagnostics apply the existing joint correction to only the named role. The other role receives its role-base forecast exactly. Each row of the table still scores all 62,758 development requests. Most of the observed gain came from defender corrections. Receiver-only moving reduced receiver RMSE from 0.324629 to 0.322829 and improved the all-row RMSE by 0.000350 yards.

| Correction applied to | Static RMSE | Moving RMSE | Moving gain over role base, yards [95% interval] | Moving gain over matching static, yards [95% interval] |
|---|---:|---:|---:|---:|
| Receivers only | 0.476760 | 0.476667 | +0.000350 [−0.000342, +0.001213] | +0.000094 [−0.000127, +0.000444] |
| Defenders only | 0.475479 | 0.474973 | +0.002044 [−0.000509, +0.004882] | +0.000506 [−0.000149, +0.001543] |
| Both roles | 0.475221 | 0.474622 | +0.002395 [−0.000569, +0.005824] | +0.000600 [−0.000233, +0.001968] |

## Execution and verification

The read-only remote copy of the seed-0, pass-120 EMA export matched SHA-256 `b364c74f975118bf26547029b4cd13ab23103979cff90a9b0edc5be861609287` from the verified role-pair result. The local encoder built inputs from release observations and the supplied request metadata, with the checkpoint's train-only normalization. Original-field proposals were regenerated for **498,849 training rows** (40,981 tracks, 12,544 plays, 240 games) and every development row. The largest coordinate difference against the archived role development replay was **1.42 × 10⁻¹⁴ yards**. The role backbone was trained on the training games used to fit the correction. [Proposal receipt](proposals.json) · [Role checkpoint provenance](../role_priority/final_pair.json)

Both new heads used the original corridor implementations, 29 features at each of five anchors, 1,026 parameters, seed 731, and the original 12 track permutations. Each took 1,932 AdamW updates over complete training targets. Only the ball-path and elevation assumptions differ between static and moving. Checkpoints were saved before scoring development outcomes. Independent verification reproduced all source keys, the role-only gating and the 15 paired contrasts. Maximum absolute error in a recomputed pooled RMSE, paired gain or interval bound was 2.20 × 10⁻¹⁶ yards. [Original corridor design](../flight_corridor/protocol.md) · [Verification receipt](verification.json)

CPU proposal generation took 64.4 seconds with six two-thread workers. Both fits and scoring together took 13.3 seconds with two Torch threads; optimizer time was 3.62 seconds static and 3.56 seconds moving. The role checkpoint, raw proposal tables and fitted heads are kept in `runtime/role_corridor`, with copies of the small correction states and keyed forecasts in this study directory.

From the repository root, use a fresh output directory at `runtime/role_corridor` for a new fit. The first two commands recreate the original local copy only when the file is absent. `proposals.py` checks the downloaded bytes against the role receipt before loading them.

```bash
mkdir -p runtime/role_corridor
test -f runtime/role_corridor/role_final.pt || scp -q -o BatchMode=yes \
  t_a800:/AIRvePFS/dair/zcy-data/nfl-trajectory/replay_20261128/role_final_pair/role_specialized/final.pt \
  runtime/role_corridor/role_final.pt
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv-neural/bin/python -u research/role_corridor/proposals.py > runtime/role_corridor/proposals.log && \
  .venv-neural/bin/python -u research/role_corridor/transplant.py > runtime/role_corridor/fit.log && \
  .venv-neural/bin/python research/role_corridor/verify.py > runtime/role_corridor/verification.json
```
