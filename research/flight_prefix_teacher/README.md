# Can the first four training-only flight frames teach a release-only forecaster?

Seeing the first 0.4 s of a player's flight made late training labels more predictable. The release-only student gained little from distilling those labels. Its two-backbone forecast scored **0.471803 yards** on weeks 17–18, compared with **0.472109** for its matched raw-label student, **0.473490** for the matched release-only teacher, and **0.470690** for the unmodified pair. The 0.000306 gain over the raw-label student had a paired 95% interval of −0.001004 to +0.001547 yards (18/32 games). The gain over the unmodified pair was −0.001113 (−0.003529 to +0.001221; 13/32 games). The variant does not meet 0.45. [Protocol](protocol.md) · [Scores, game folds, source and weight digests](fixed_final/result.json) · [Independent check](fixed_final/verification.json)

**What the teacher knew.** All 498,849 training rows from 12,544 plays in weeks 1–16 had predictions from one of three backbones fitted on 160 games and held out on the other 80. We split those 80 unseen games into two disjoint 40-game sets to fit and apply conditional regressions. The 334,925 supervised rows after frame 4 have held-game teacher RMSE of 0.608502 with the untouched backbone, 0.610585 with a release-only regression, and 0.469210 after observing the requested player's frame-2 and frame-4 positions. This score evaluates a privileged forecaster on training games, not progress on temporal development. The 163,924 rows in frames 1–4 keep their original labels in every student. The rest use raw labels or an equal average with the relevant teacher prediction. Only the teacher receives post-release inputs; true suffix points are used solely as training targets or for scoring.

**What transferred.** Three identical 19,142-parameter heads used the existing 292 release-time features of the role/corridor/energy predictor, six passes over all 40,981 fitting tracks, 966 AdamW steps, identical initialization and order, and fixed final weights. The student's parent was fit on these training games; only the teacher and its regression are game-excluded. The late-defender paired forecast scored 0.948723 vs 0.948998 for the raw-label student and 0.947056 untouched. The complete raw cohort comprised 62,758 frames in 1,559 plays / 32 previously inspected games. Neither the release-only student nor its Gaussian ensemble calls the privileged teacher at inference. Do not promote this specific correction; teacher accuracy is not a substitute for a gain on the original task.

[Independent verification](verify.py) rereads all 36 raw weekly input and output CSVs, checks SHA-256 and game membership, joins frame-2/4 measurements by player keys, and refits all 72 teacher regressions using an SVD implementation. The teacher errors agreed within 1e−12 yards. Independent scoring reproduced five development slices and 30 whole-game bootstrap intervals to within 2e−16 yards. Two targeted CPU tests check that the release-only arm ignores the prefix, physical frame offsets, and fitting-only feature standardization. The [transcript](../../runtime/flight_prefix_teacher/run.log) and three final heads are retained separately in runtime storage.

From the repository root, with the existing game-excluded teacher, frozen release features and raw data in place:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv-neural/bin/python -m pytest -q -p no:cacheprovider research/flight_prefix_teacher/test_teacher.py
for stage in fit predict score; do
  taskset -c 48-51 .venv-neural/bin/python -Bu research/flight_prefix_teacher/study.py "$stage" runtime/flight_prefix_teacher/fixed || exit 1
done
.venv-neural/bin/python -Bu research/flight_prefix_teacher/verify.py runtime/flight_prefix_teacher/fixed
```

Use a fresh run directory for fitting; the final verification can run directly on existing artifacts.
