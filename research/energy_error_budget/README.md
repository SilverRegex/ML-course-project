# What must improve for the 0.472960-yard candidate to reach 0.450000?

The four-path energy model improves on the fixed-pass Huber champion by **0.006073 yards** on the same 62,758 requests in 32 development games. The 95% paired whole-game interval is **−0.005393 to +0.022326** (2,000 draws, seed 0), with 17 of 32 games won. Week 17 favors the candidate (0.461131 vs 0.477092), while week 18 favors the champion (0.485803 vs 0.481187). These are descriptive numbers on the repeatedly inspected development games; the matched loss comparison is in the [transfer study](../role_corridor_energy/README.md). Neither comparison establishes private leaderboard performance.

The target requires eliminating **9.47% of the candidate's summed squared coordinate error** on this roster. The table asks what would happen if *all other predictions were kept exactly fixed*. Defenders after one second (frames 11+) account for 80.72% of the remaining error on just 19.97% of the rows. Concentrating on receiver accuracy alone would require almost halving receiver RMSE. Even perfect predictions for the first second of every defender would leave overall RMSE at 0.457500 yards.

| Only the following rows change | Rows | Current slice RMSE | Share of total squared error | Slice RMSE needed to reach 0.45 overall |
|---|---:|---:|---:|---:|
| Receivers | 17,966 | 0.316877 | 12.85% | 0.162440 |
| All defenders | 44,792 | 0.522627 | 87.15% | 0.493404 |
| Defenders, frames 1–10 | 32,260 | 0.167283 | 6.43% | Not possible |
| Defenders, frames 11+ | 12,532 | 0.950905 | 80.72% | 0.893363 |

These thresholds are arithmetic, not claims that the corresponding model improvements are attainable. The 19,620-parameter energy head was fitted for eight passes (1,568 updates, seed 37) on a frozen seed-0/pass-120 role-specialized model plus a moving-corridor correction: weeks 1–16, 12,544 plays and 498,849 rows. The 0.479033 champion used the same temporal split, seed-0 fixed-pass comparison and original-yard scoring convention. Bootstrap draws preserve each game's original number of coordinate errors. `games.csv` stores summed squared errors over both axes, not averages of play RMSEs.

To reproduce, run `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv-neural/bin/python research/energy_error_budget/compare.py <fresh-workspace-directory>` after populating the scored inputs named in the [result](result.json). The [comparison code](compare.py) verifies the original weekly labels and both prediction digests before joining any coordinates. [Game totals](games.csv)
