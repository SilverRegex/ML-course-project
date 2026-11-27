# One champion trained with primary losses assigned by role

Assigning Huber to defenders and Gaussian negative log likelihood to receivers gave a 0.000424-yard gain over Huber for everyone, with a paired 95% game interval of [0.000013, 0.000817]. Gaussian for everyone had the lowest observed overall RMSE. The proposed assignment trailed it by 0.001155 yards [−0.000293, 0.002562] and trailed the unchanged champion by 0.000132 yards [−0.001703, 0.001727]. The assignment missed the predeclared requirement of beating both common-loss arms and gaining 0.005 yards over the parent. [Frozen protocol](protocol.md) · [Full scores and pairs](result.json)

| Primary loss for defenders / receivers | All | Defenders | Targeted receivers | Defenders after 1 s |
|---|---:|---:|---:|---:|
| Unchanged Huber champion | 0.479033 | 0.525832 | 0.335007 | 0.957043 |
| Huber / Huber | 0.479590 | 0.526581 | 0.334857 | 0.958866 |
| Gaussian / Gaussian | **0.478011** | **0.524855** | **0.333721** | **0.955207** |
| Huber / Gaussian | 0.479166 | 0.526259 | 0.333993 | 0.957973 |
| Gaussian / Huber | 0.478806 | 0.525501 | 0.335163 | 0.956545 |

All values are pooled per-coordinate RMSE in original field yards for weeks 17–18. The subsets contain 62,758 total player-frames, 44,792 defender rows, 17,966 receiver rows and 12,532 late defender rows. Switching only the receiver loss away from the all-Huber assignment improved the observed point estimate for both roles. Because both roles train the same decoder, a loss change on receivers can move defender forecasts too. The proposed assignment beat all-Huber in 20 of 32 games and all-Gaussian in 10 of 32. The all-Gaussian arm's gain over the original champion was 0.001023 yards [−0.000580, 0.002561]. All intervals resample the same 32 whole games 2,000 times, seed 0, and re-pool by sampled coordinate counts. These are conditional intervals for a seed-0 continuation and previously inspected development split. [Per-game sums](games.csv)

Each arm is a single shared network at inference. Only the training objective uses the observed roles. All arms warm-started the same decoder from the pass-120 Huber EMA, froze its encoder and BatchNorm state, and saw identical true-release rows, three complete passes with 588 AdamW updates, and final EMA decay 0.99. Each pass covered 498,849 training player-frames from weeks 1–16, comprising 356,646 defender and 142,203 receiver rows. Replaying 40,981 cached training contexts agreed with separately keyed original-checkpoint predictions to 0.00000221 yards. The cached representations come from in-sample training plays. The study tests the objectives during decoder continuation; it does not estimate the outcome of training the whole champion from scratch. The previous routing diagnostic used two separately trained networks. [Training implementation](pilot.py)

Huber delta was 0.5 yards. Both losses use the same physical errors, time weights and coordinate denominator. The physical Gaussian variance started at the initial training MSE in each axis, 0.213730 and 0.172943 yards². Both roles share the same multiplier of 0.1095338855 on the entire Gaussian term, obtained by matching pooled initial physical-mean gradient RMS on training coordinates. Thus the mixed objective retains the original relative row counts. Mean and variance gradients were checked against analytic values for every assignment with masked poison. The all-Huber variance head was excluded from optimizer, decay and EMA updates. The 66 variance parameters have direct gradients only on Gaussian-assigned rows. All final decoder states have 407,428 saved elements; the Huber arm trained 407,362. The original auxiliary heads are frozen. [Gradient checks](check_gradients.py) · [Calibration record](../../runtime/role_conditioned_objective/calibration.json)

Fitting all four arms, including the input audit, took 54.5 s; observation-only forecast generation for all five states took 81.4 s. The process tree was limited to five logical CPUs with four PyTorch threads. The release forecast process verified that the raw outcomes, full cache and archived labeled evaluation files were inaccessible. A separate scoring process verified original keys, labels and role fields, with native replay differing by at most 8.83e-7 yards in any coordinate. The sealed predictions, final EMA decoder tensors, logs and research files occupy about 13 MB. [Sealing receipt](../../runtime/role_conditioned_objective/release/sealed.json) · [Raw replay verification](verification.json)

To reproduce, run these scripts in order from the project root with `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1` and `.venv-neural/bin/python`. The recorded run used `taskset -c 12-16`. Use fresh experiment outputs for fitting. `verify.py` can run directly on the preserved outputs.

1. `research/role_conditioned_objective/pilot.py`
2. `research/role_conditioned_objective/check_gradients.py`
3. `research/role_conditioned_objective/forecast.py`
4. `research/role_conditioned_objective/score.py`
5. `research/role_conditioned_objective/verify.py`
