# Do pass outcomes explain late defender errors?

**Pass outcomes were predictable at release, and late defender errors were larger on incompletions and interceptions. Giving the correction the recorded outcome still increased its held-out error.** On 93,563 defender player-frames after the first second, the pooled correction scored 0.88763 yards RMSE. The correction using the recorded outcome scored 0.89615 and the release-probability correction scored 0.89298. Both increased mean squared error relative to pooled in each of the five held-out folds. The estimated outcome therefore supplied no positive point-forecast gain under this recipe. [Frozen protocol](protocol.md) · [Results](result.json)

## Outcome association and predictability

All 12,544 retained plays in 240 training games matched exactly one nflverse pass attempt by legacy game ID and play ID. Season, week and the one-to-one mapping to the modern game identifier agreed. Each play had exactly one active outcome flag. All 498,849 requested player-frames remained in the audit, including 356,646 defender rows and 142,203 receiver rows. Late means future frame 11 or later. Receiver forecasts were common across the correction arms. [Source and license](source.json) · [Independent verification](verification.json)

| Recorded pass outcome | Plays | Plays with late defender rows | Late defender player-frames | Native champion late-defender RMSE, yards |
|---|---:|---:|---:|---:|
| Completion | 8,654 | 2,947 | 40,170 | 0.76212 |
| Incompletion | 3,592 | 2,100 | 47,583 | 0.96670 |
| Interception | 298 | 190 | 5,810 | 0.97168 |

These retrospective averages measure error magnitude. Flight length, field geometry and other case-mix differences can contribute to the separation. Applying a coordinate correction also requires predicting the **direction** of the remaining error. [Per-outcome replay](verification.json)

The release classifier scored **0.52545 log loss**, versus **0.70310** for the other games’ class frequencies. The gain was 0.17765 (paired whole-game 95% interval 0.16834–0.18736). Multiclass Brier score fell from 0.44151 to 0.31132, a reduction of 0.13019 [0.12324, 0.13739]. Accuracy rose from 68.99% to 78.13%, a gain of 9.14 percentage points [8.34, 10.01]. One-vs-rest AUC was 0.832 for completion, 0.813 for incompletion and 0.857 for interception. Interceptions accounted for only 2.38% of plays. AUC measures ranking and does not establish high precision for rare interceptions. [Classifier and features](audit.py) · [All probability metrics](result.json)

## Known outcomes versus release estimates

The pooled control fits a common coordinate residual from release geometry and the proposal. The oracle adds the learned class-specific correction for the actual pass outcome. The release arm averages the **same** three fitted corrections using the held-out release probabilities. The negative control refits those corrections after shuffling outcomes at play level within each game fold and flight-duration band. All error comparisons below use exactly the same late-defender rows and both physical coordinates.

| Forecast on late defenders | RMSE, yards | RMSE increase over pooled, yards [paired 95% interval] | MSE increase, yd²/coordinate [paired 95% interval] | Games improving / 240 |
|---|---:|---:|---:|---:|
| Original champion proposal | 0.88502 | | | |
| Pooled correction | 0.88763 | | | |
| Recorded-outcome oracle | 0.89615 | +0.00853 [+0.00443, +0.01253] | +0.01521 [+0.00781, +0.02257] | 94 |
| Release-estimated outcome | 0.89298 | +0.00535 [+0.00235, +0.00891] | +0.00953 [+0.00414, +0.01594] | 105 |
| Shuffled-outcome correction | 0.89197 | +0.00434 [+0.00235, +0.00641] | +0.00773 [+0.00418, +0.01145] | 93 |

The recorded-outcome oracle increased pooled MSE by 1.93% and the release estimate increased it by 1.21%. The prespecified fraction of oracle improvement recovered at release is undefined because the oracle gain was negative. The oracle also had 0.00418 yards higher RMSE than the shuffled control, with an interval spanning zero [−0.00016, +0.00838]. The signed corrections had difficulty transferring even when supplied with the recorded class. The oracle in this experiment is an oracle for the **input label**. Its regularized response model is estimated from finite data, so its performance does not bound what a different response model could do. [Game-level counts and squared-error sums](game_sums.csv)

As a separate check, all fitted components of a second pipeline used only other games. It started from observed chord-velocity extrapolation, with no learned champion proposals. The pooled late-defender RMSE was 2.40809 yards. It rose to 2.42699 with the recorded outcome, 2.41609 with release probabilities and 2.41389 with shuffled outcomes. The oracle increase was 0.01889 yards [0.00736, 0.02979]; the release increase was 0.00799 [−0.00078, +0.01813]. [Both pipelines and all time bands](result.json)

## Design, provenance and limits

Each of five fixed, disjoint outer folds held out 48 games in 2023 weeks 1–16. The classifier generated one probability vector per play from 53 pre-release features, including observed player motion, receiver/defender spacing, the supplied landing point and requested horizon. The release correction uses only this probability vector and release-known covariates. The actual and shuffled held-out outcomes are privileged diagnostic inputs. The source seed-0, pass-120 Huber champion had already trained on these 240 games, so its residual screen measures transfer of the **new** fitted corrections conditional on that backbone. The separate constant-velocity check removes this backbone reuse. No weeks 17–18 tracking labels, predictions, or outcome records were used. The exercise measures transfer between games in one season and does not establish the effect of conditioning on outcomes in a jointly trained champion. [Input boundary and outcome join](inputs.py) · [Fold-specific fitting and scoring](audit.py)

Intervals resample 240 whole games with replacement, 3,000 draws, seed 427, and recompute RMSE or MSE from sampled error sums and coordinate counts. Frames within plays and games therefore stay together. The prescribed class corrections were fixed before the first fit. Different class shrinkage, representations and outcome definitions remain untested. Outcome groups are observational; the measured differences in difficulty are not causal effects of catches or interceptions.

**Attribution.** Outcome data are from nflverse contributors’ 2023 nflfastR play-by-play dataset, distributed by nflverse under Creative Commons Attribution 4.0 International. The verified annual asset is 22,398,245 bytes with SHA-256 `ab6f14df1fc22df403a57a9dabe6a58b464d0bb5969152e3a3758782f9f56a8d`. This study selected regular-season training-game records, aligned keys to the retained tracking cohort, encoded three play outcomes and computed aggregate statistics. The classification probabilities used in the release arm are learned from tracking, with outcome annotations used as supervision on other games. [Official nflverse release](https://github.com/nflverse/nflverse-data/releases/tag/pbp) · [nflreadr loader](https://nflreadr.nflverse.com/reference/load_pbp.html) · [Field dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html) · [Publisher license](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The complete fit took 24.3 seconds on four local CPU cores. A second fit reproduced every estimate and the full saved coordinate table exactly. The independent verifier reread raw weeks 1–16, checked the game folds, play-level priors and shuffled class counts, and reproduced both error intervals for 60 comparisons across two proposals and five populations. The verified runtime table uses lossless compression. Fitted probabilities, outcome labels and all forecast coordinates are under `runtime/pass_outcome_information/screen/`. [Verification code](verify.py) · [Verification result](verification.json)

From the project root, reproduce in a clean workspace with the pinned existing training extraction and original weekly tracking files. The default output directory must be fresh. The asset URL and byte identity for restoring the local copy are in `source.json`.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
taskset -c 0-3 .venv-neural/bin/python research/pass_outcome_information/audit.py
taskset -c 0-3 .venv-neural/bin/python research/pass_outcome_information/verify.py
```
