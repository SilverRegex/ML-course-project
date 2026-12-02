# Role-specialized backbone with longer landmark history

## Completed result

The registered intervention failed all three practical gates. On the complete weeks 17–18 development cohort (62,758 requested frames, 1,559 plays, 32 games), the primary equal-four-backbone mixture increased pooled coordinate RMSE from **0.471575583967 to 0.473483341966 yards**. Native minus treatment gain was **−0.001907757999 yards**, with paired whole-game 95% interval **[−0.003661473483, −0.000240412791]** (2,000 draws, seed 0). It won 13 games and lost 19. The separate 0.450-yard target was not met. Operating models remain unchanged.

Both seeds trained from scratch on weeks 1–16 for all 120 passes and 23,520 updates, with zero skipped updates, pinned normalization and the historical source and augmentation recipe. The final EMA alone was exported. Only the four landmark channels use synchronized wall-time sampling from up to 39 observations into 20 slots. Each new backbone received its original train-only moving-corridor fit (29 inputs, 1,026 parameters, 1,932 updates), followed by the original eight-pass per-player energy fit (1,568 updates). The Gaussian members and all mixture weights were fixed.

| Full-cohort forecast | Native history RMSE | Longer history RMSE |
| --- | ---: | ---: |
| Role backbone, seed 0 | 0.477016608150 | 0.482569060943 |
| Moving corridor, seed 0 | 0.474621624814 | 0.480195204575 |
| Integrated energy, seed 0 | 0.472960202047 | 0.478876527764 |
| Role backbone, seed 1 | 0.486300005984 | 0.485248147519 |
| Moving corridor, seed 1 | 0.484017901385 | 0.483530945224 |
| Integrated energy, seed 1 | 0.483588173264 | 0.483413817815 |
| Integrated seed 0 + Gaussian seed 0, equal weights | 0.470690300989 | 0.474125124503 |
| Integrated seed 0 + Gaussian pair, half weight each group | 0.469353264521 | 0.472889726098 |
| Integrated seed 1 + Gaussian pair, half weight each group | 0.475760488847 | 0.475623583441 |
| Two integrated roles + two Gaussians, equal weights (primary) | 0.471575583967 | 0.473483341966 |

All values are yards; smaller is better. The single-seed substitutions disagree in direction: seed 0 regresses by 0.003536461577 yards (gain interval [−0.007875744572, −0.000089397459]), while seed 1 improves by only 0.000136905407 yards (interval [−0.002656542454, 0.003039609601]). Thus neither the 0.005-yard practical gain nor positive primary lower bound nor both-seed direction requirement holds.

| Primary comparison slice | Native RMSE | Longer history RMSE | Gain |
| --- | ---: | ---: | ---: |
| Week 17 | 0.468910977857 | 0.469779447930 | −0.000868470074 |
| Week 18 | 0.474527249157 | 0.477576919710 | −0.003049670553 |
| Targeted receiver | 0.323886285426 | 0.326860903484 | −0.002974618059 |
| Defensive coverage | 0.519138763895 | 0.520821218664 | −0.001682454769 |
| Defensive coverage after frame 10 | 0.945834544170 | 0.949132197085 | −0.003297652915 |

`scored/result.json` retains every predeclared contrast and interval; `scored/game_errors.csv` retains game aggregates. Predictions were sealed under denied label access before scoring. Independent interpolation implementations replayed all 62,758 raw backbone coordinates for each seed with maximum coordinate discrepancies of 1.42e−14 yards (`scored/independent_{0,1}.json`). Direct raw-game bootstrap matched the primary scores and interval to 2.22e−16 (`scored/independent_primary.json`). `audit_controls.py` additionally compared both integrated native controls with their explicit seed-specific energy releases after hash and key checks: maximum discrepancies were 1.01e−6 and 1.81e−6 yards. This resolves the native seed-1 archive's `role1` name: it contains the integrated role/corridor/energy forecast.

Final treatment weight SHA-256 values are `5fa6ff5dc8b6e764b91d443db74f5a6f1d9ed03c776fa6019230dbfa4b58f9e0` (seed 0) and `678d71bd2288609e1faee84c5d052f83681ff0a7ff675c11b2966983353aa53e` (seed 1). Local GPU 4/5 full training ran approximately 13:10–13:47 on November 28, 2026; automatic readout and scoring completed at 13:56. Sampled peak study storage was 187,164,526 bytes, below 500 MB; retained storage is about 84 MB. Logs and heartbeats remain in `logs/`.

These are two fixed seeds on a repeatedly examined development set. The result rejects this specific integration; it does not distinguish loss of recent temporal resolution from a mismatch between landmark time slots and the other six native channels. No additional experiment or weight tuning was performed after reading the results.

`protocol.md` fixes the intervention, train-only refits, equal-backbone comparison and gates. `release/seal.json` authenticates the actual read-only training release (`0a2bfdb3f62d5b05c488c750b6d6235a565e676899e2d7b7e5772e0f1ccb7861`). No shared trainer, checkpoint or operating model is modified.

## What is matched

Seed 0 uses revision `02fc567318d972e1f6fc80f32b46b12039db5e4f`, native final SHA-256 `b364c74f975118bf26547029b4cd13ab23103979cff90a9b0edc5be861609287`. Seed 1 uses `5c817def2f9c008d4110490c97f64fb4fa903bc9`, native final `c689301d0c5b6d8dce004582ca7247c8a0fe0dfc681898a712f9fcc102773f70`. Both are locally available fixed pass-120 role-specialized EMA checkpoints. `freeze.py` checks the *entire* archived source manifest separately for each seed, as well as cache and data manifest, pinned training normalization, arguments, dependency versions and GPU family. Differences in the original trainer and job planner add a different, unselected model family. Each treatment nonetheless uses its own matching historical trainer. No new native backbone is needed.

The private runner executes literal initialization and optimizer-loop blocks from that seed's verified trainer, including its deterministic seed setup and per-play/per-pass source augmentation. It changes only four input channels after augmentation. It replaces checkpoint selection with fixed-final export and advances the historical sequential validation loader's one global CPU RNG draw without scoring or selecting on intermediate development outcomes. It keeps one atomic recovery file per seed every five passes. The archive's original split and 0.9995 EMA update schedule remain unchanged.

CPU seed 0, GPU 4 seed 0 and GPU 5 seed 1 each passed a deterministic four-update fit/reload and 32-play raw-request replay. All 1,205 keys matched, maximum coordinate differences 0.00000221, 0.00000288 and 0.00000297 yards respectively. The fixtures also verified identical masks, augmented geometry, targets and the six native channels on 32 training examples (including actual frame shifts). An initial admission attempt stopped on a string/integer key join before any production launch. `failed_key_join/` keeps that evidence; the successful release normalizes the raw key types before checking. Small admission weight files were pruned after recording their hashes.

## Run and inspect

Git keeps the completed scores, game errors, readout seal and small head-fit
receipts. The accepted native numerical fixture is copied byte-for-byte to
`admission_receipts/native_parity.json`. Its original execution path,
`native_fixture/parity.json`, remains local along with immutable per-seed
releases, weights and forecasts. Restore those inputs at their sealed paths
before rerunning the readout checks; the receipts do not replace model files.
The failed admission logs remain local; the key-type failure and successful
admission receipts above preserve the relevant diagnosis.

From the repository root use `.venv-neural/bin/python` with `PYTHONDONTWRITEBYTECODE=1`. For a fresh workspace, `freeze.py` materializes verified source from immutable Git objects; `supervise.py` starts admission, one 120-pass training process per local GPU, two CPU readout stages, sealed raw replay and final scoring. It intentionally refuses to overwrite previous stages. `training_start.json` records the actual full fit PIDs and launch time. `monitor.json`, `logs/heartbeat.jsonl`, `logs/full_cuda_0.log` and `logs/full_cuda_1.log` give live status, 15-second heartbeat, batches and ETA. No remote process or commit is involved. Only `runs/full_cuda_{0,1}/final.pt` qualifies for readout fitting; no admission or intermediate weight qualifies.

`heads.py` uses the original moving-corridor fitting routine on its own train-only role proposals and the original player-energy fitting routine on corrected proposals and frozen role representations. File read allowlists deny development outcomes during fitting and deny all labels during the single-play forecast process. `heads/seed{0,1}/release/` holds sorted original-field points and seals for all three stages. `score.py` checks the seals and raw keys before opening either development output CSV. Historical native readouts and the two Gaussian seeds are input-only, independently replayed point archives; no mixture weight is learned. `check_fixture.py` tests the integration on the original seed-0 checkpoint without reading development labels.
