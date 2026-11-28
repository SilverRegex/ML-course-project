# Does supervising the motion of a whole roster improve the point forecast?

**No evidence to advance this version. Keep the untouched equal-weight forecast.** On all 62,758 requested development rows (weeks 17–18, 5,038 player tracks, 1,559 plays, 32 games), the full player-motion Gram matrix gains only 0.000137 yards against the matched individual-motion control. The 95% paired game interval crosses zero. Both fitted forecasts are worse than the unmodified pair. This is one fixed seed-0 parent and one prespecified objective weight, not a conclusion about all forms of relational supervision.

| Training target | Half Gaussian + half role-energy RMSE (yd) | Role-energy member RMSE (yd) |
|---|---:|---:|
| Untouched parents | **0.470690301** | **0.472960203** |
| Coordinates + individual motion norm | 0.471986304 | 0.483001561 |
| Coordinates + full player-motion Gram | 0.471849465 | 0.482976752 |

Gaussian alone: 0.479873128 yd. Scores pool squared x and y errors over raw keys before taking the square root.

| Comparison on the half-Gaussian forecast | Gain (reference minus candidate, yd) | 95% paired game interval (yd) | Games won |
|---|---:|---:|---:|
| Full Gram vs individual norm | +0.000137 | [−0.000902, +0.001251] | 14/32 |
| Full Gram vs untouched | −0.001159 | [−0.002646, +0.000239] | 12/32 |
| Individual norm vs untouched | −0.001296 | [−0.002561, −0.000029] | 11/32 |

On the 61,732 development rows with multiple requested players, the relational head gains 0.000138 yd vs the control but loses 0.001158 yd vs untouched. Receiver gain vs control (+0.000889 yd) does not extend to defenders (−0.000043 yd). On singleton plays the **training losses** are identical; fitted predictions need not be, because both heads learn from all plays. The 0.005 yd practical gain and 0.450000 yd absolute target are both missed. The development games have been used previously.

## Fit and verification

`protocol.md` was frozen before fitting/scoring (SHA-256 `dfcdfbf462573b466a755fc54f7b63edec0ddfe591e37fcfa25e005290823cf4`). Unlike earlier decompositions of position errors or within-player comparisons between times, this objective compares the direction and length of different players' displacements **at the same future frame in the same play**. Future coordinates are targets only. Both fits act on the point forecast actually served, with the same zero-initialized residual head. The control computes the same matrix but uses only its diagonal for supervision. An orthogonal-motion fixture with equal individual norms has zero control loss but nonzero relational loss and gradient; singleton parity, padding, play isolation and rotation/reflection invariance passed.

Both fits launched at 04:53:00 UTC on 2026-11-28, on GPUs 2 and 3 respectively. Each completed 784 updates (four passes, 64 complete plays per batch, weeks 1–16; 240 games, 12,544 plays, 498,849 frames). Each used 9,062 trainable parameters, the same initialization, shuffles, normalization and 1,998,651 valid matrix entries per pass, of which 1,499,802 were off diagonal. Only the final fixed passes were scored. The per-arm `run/*/launch.json`, `fit.json` and `head.pt` retain identities and weights. `run/packed/manifest.json` pins the raw sources, frozen parent receipt, Gaussian shards and packs; original parent weights are loaded from their checked existing paths rather than duplicated.

Forecasts were sealed from release observations before reading development outcomes. Against the earlier independently served pair the largest untouched coordinate difference was 0.000000487 yd. A second CPU implementation replayed every play independently from raw observed CSVs, reversed the request row order, loaded all source weights (including Gaussian), and verified all seven forecasts. It reproduced 48 intervals from 2,000 paired game bootstrap samples (seed 0); maximum forecast difference was <0.00000071 yd and maximum interval endpoint difference <0.000000003 yd. `run/score/result.json` has scores, uncertainty and group sizes for all eight prespecified groups; `run/score/games.csv` retains individual game error sums and `run/verification.json` records replay tolerances.

## Reproduction

From the project root, `bash research/paired_roster_training/launch.sh research/paired_roster_training/rerun` packs weekly release-only predictions and training outcomes, fits on GPUs 2/3, seals both heads' predictions, scores, and replays them on CPU. Use a new output directory. `run/logs/` retains the original commands' outputs, including a shell-monitor display error (corrected in the launcher) and a pre-seal module-resolution error (corrected before any prediction or score was written). Neither required restarting a fit. No deployment or shared repository file changed.
