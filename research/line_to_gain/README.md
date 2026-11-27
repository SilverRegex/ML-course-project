# Does knowing the first-down line improve trajectory forecasts?

**The estimated situation did not improve the forecast.** Across 498,849 requested player-frames from 240 held training games, a release-only situation estimate scored 0.500887 yards, compared with 0.500625 for the same trained response averaged over its fitting prior and 0.499173 for the frozen teacher. The release-vs-prior gain was −0.000262 yards (95% paired whole-game interval −0.000600 to +0.000045, 108/240 games won). Supplying the recorded situation gave 0.502094 and increased error versus prior by 0.001469 yards (95% interval +0.000660 to +0.002456). The deployable arm lost to the prior in five of the six game halves. We stopped without accessing weeks 17–18.

| Fitted forecast | All frames | Defenders after one second |
|---|---:|---:|
| Unmodified game-excluded teacher | **0.499173** | **1.015465** |
| Geometry-only correction | 0.500376 | 1.019331 |
| Situation response averaged over training prior | 0.500625 | 1.019893 |
| Situation response averaged over release estimate | 0.500887 | 1.020490 |
| Recorded down/distance band (privileged) | 0.502094 | 1.022723 |

The verified [nflverse 2023 play-by-play asset](../pass_outcome_information/source.json) covered every retained training play (12,544/12,544). Only `down` and `ydstogo` were used as tactical variables. A public historical record is not a guaranteed live input. Negative log likelihood of the 12 situation classes was 2.051348 nats/play vs 2.030562 for fitting frequencies. This classifier did not recover useful tactical state. The negative known-state result is evidence against this specific response model, not proof that players ignore the line to gain. These scores concern the game-excluded training teachers rather than the 0.45 development objective.

For each of three teacher folds, the teacher had seen none of the 80 games being tested; its correction fit on 40 and was evaluated on the other 40 in both directions. The final joint table preserves every original row. A second implementation reread the original tracking files, checked the six split memberships and every key, and reproduced the 40 paired intervals to 3.82e−16 yards. [Registration](protocol.md) · [Scores and coverage](fixed_final/result.json) · [Game totals](fixed_final/games.csv) · [Independent verification](fixed_final/verification.json)

Attribution: nflverse contributors, nflfastR 2023 play-by-play, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived 12 down/distance bands and first-down-line features; the source Parquet is unmodified. From the repo root, use `.venv-neural/bin/python` with `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1` to run `research/line_to_gain/study.py NEW_DIRECTORY` then `research/line_to_gain/verify.py NEW_DIRECTORY`. The large keyed table lives in ignored runtime storage and is bound by its hash. [Execution log](../../runtime/line_to_gain/study.log)
