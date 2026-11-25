# Neural experiments and submission preparation

The public-source study reproduces the champion's temporal convolutions and
player attention and compares them with a recurrent encoder. The original
correctness fixes and full XGBoost result remain in
`docs/correctness_fixes.md`. The final single-model submission has an official
private RMSE of 0.47854 yards; its conditions and receipt are recorded below.

## Completed temporal validation

Every neural model trains on weeks 1–16, after the five named champion
exclusions. This leaves 12,544 training plays and 498,849 original future
targets. Every validation run covers all 1,559 plays, 32 games and 62,758
targets in weeks 17–18. Exclusions do not remove validation examples.
The metric pools both coordinates in yards, rather than averaging play-level
RMSE. Seed is zero for every run.

| Model or control | Best validation RMSE, yards | Training passes | Selected pass |
|---|---:|---:|---:|
| Corrected XGBoost | 0.739715 | 1,200 tree-round cap | 861 x / 1,193 y trees |
| Champion architecture, fixed-scale full control | 0.517795 | 60 | 60 |
| Same architecture, Huber loss | 0.506862 | 60 | 60 |
| Same architecture, no auxiliary supervision | 0.570834 | 60 | 50 |
| Same architecture, no earlier prediction boundary | 0.516687 | 60 | 60 |
| Same architecture, no random rotation | 0.515783 | 60 | 60 |
| GRU with player attention | 0.560285 | 60 | 60 |
| GRU without player attention | 0.583165 | 60 | 60 |
| Champion original numerical pipeline | **0.480041** | 210 | **97** |

The seven 60-pass experiments use common fixed physical feature/target scales,
float32 training, primary loss plus 0.8 auxiliary loss, and EMA starting at pass
6. The original numerical pipeline retains the author's precomputed scaling,
0.2 primary plus 0.8 auxiliary loss, mixed precision, and EMA after pass 30.
These differences make it a separate experiment; its improvement cannot be
assigned to one individual change. Original source statistics may reflect
the full provided season, so this source reproduction is not a strict
training-partition-only preprocessing control.

The original numerical pipeline ends at RMSE 0.496720 after 210 passes; its
best EMA checkpoint is at pass 97. Longer training therefore does not imply a
better submission. Relative to corrected XGBoost, the best reference reduces
RMSE by 0.259674 yards, or 35.10%, on this same validation set. It also uses
five fewer training plays and a different model family.

## What the controls support

For each comparison, bootstrap samples whole validation games, with 2,000
paired resamples and seed zero. Counts remain pooled across coordinates.
Positive improvements below mean lower RMSE than the full fixed-scale control.

| Control | RMSE improvement, yards | Paired 95% interval |
|---|---:|---:|
| Huber loss | +0.010932 | [-0.001523, +0.021406] |
| No auxiliary supervision | -0.053040 | [-0.061354, -0.044547] |
| No earlier prediction boundary | +0.001108 | [-0.005070, +0.007141] |
| No random rotation | +0.002012 | [-0.003917, +0.007933] |

Auxiliary supervision has the clearest supported benefit in this controlled
setting. The small Huber, rotation and frame-shift differences are inconclusive
under game resampling. They do not overturn the authors' differently configured
experiments. Both GRU controls retain passer/receiver/ball information; the
individual control only removes learned communication through player attention.

Raw float64 CSV labels are also used to rescore all models in
`research/neural_results/reference_comparison.json`. The largest difference
between raw and consolidated labels is 0.000003663 yards. Rescoring with the
identical raw labels confirms the comparison. The reference's improvement over
XGBoost has a paired interval [0.213804, 0.306202] yards.

These intervals describe variation across the observed validation games.
The validation set selected checkpoints and was already inspected during the
earlier project. They are not independent-test or training-seed uncertainty
estimates. Official public/private leaderboard scores must be reported
separately if a submission is later scored.

## Reproduction and serving evidence

The environment uses Python 3.13.11, PyTorch 2.6.0 with CUDA 12.4, and A800 GPUs.
Data, source, model, split and dependency hashes are recorded per run.
321 regression checks pass after adding final training, reference serving and
the checksum-verified upload bundle.
The champion network matches the archived reference's output after weights
are copied. A repeated seed-zero GPU smoke run saves identical predictions.

Restored checkpoints are independently checked on CPU. The completed Huber
run reproduces all 62,758 validation predictions. With original raw historical
CSV inputs, the reference checkpoint reproduces RMSE 0.480041274 yards on CPU,
within 0.000000009 of its training-time score; its maximum coordinate difference
is 0.000008566 yards. Feeding consolidated float32 historical coordinates gives
RMSE 0.480041331 and a maximum difference of 0.000088322 yards. The latter
comparison includes input storage precision as well as CPU/CUDA arithmetic.
The acceptance tolerance is explicitly 0.0001 yards.

Raw-history serving uses exactly the validated preprocessing and preserves
request keys/order. The full mock input has 143 plays and 5,837 requests.
Whole-input versus per-play predictions agree within 0.00001 yards. The
official local gateway runs successfully and emits a Parquet with `id,x,y`.
The callback itself returns only `x,y`, as required by the gateway. This is
format and coverage verification on public mock inputs, not hidden-test scoring.

## Final fit and official scoring

The final fit uses all labeled weeks 1–18, with the same five named exclusions,
and trains from scratch for the preselected 97 passes. This uses 14,103 plays
and 561,607 future targets. It performs no validation checkpoint selection
during final training and saves the last EMA as `final.pt`. Its split records
zero validation examples. The completed temporal model and results stay intact.
The completed seed-zero final fit takes 948.6 seconds including raw-data
preparation. Its checkpoint SHA-256 is
`aa5c48bbba9507ca56192c709e356dfe770db1c91b3306f59cfe540a376d34a7`.
The final checkpoint's official local gateway run produces all 5,837 mock
requests successfully. The model package is staged in
`runtime/kaggle/final_seed0/{dataset,notebook}`.

`scripts/prepare_kaggle_bundle.py` stages the checksum-verified inference code
and model dataset. `submissions/kaggle_inference.py` implements the official
server and saves the inference environment. Final bundles require a completed
all-week model; validation-model staging requires an explicit verification flag.

Kaggle authentication and accepted competition rules are required before upload
and official scoring. This is a code competition: an executed notebook version
is submitted with `-k`, `-v`, and its output filename. The hidden gateway then
reruns the code. Public and private scores refer to different hidden scoring
partitions; availability of late private scoring must be checked in the actual
submission receipt. Local `submission.parquet` alone gives no official score.

Commands and original-code deviations are in
`docs/neural_reproduction_protocol.md` and
`docs/champion_reference_reproduction.md`. Machine-readable results and figures
are under `research/neural_results/`; large checkpoints and per-run prediction
files are under ignored `out/neural/` directories.

On November 25, 2026 the completed final model was submitted through the private
Kaggle CPU inference Notebook, version 2. Official late submission **58873688**
completed successfully with **private RMSE 0.47854 yards**. This was one
seed-zero model trained for 97 fixed passes on 14,103 retained plays from weeks
1–18, with no external training data, ensemble or test-time augmentation. The
weights are exactly the final checkpoint identified above. This is a separate
official hidden-data result from the 0.480041265 temporal validation score used
to select the training budget. The API public-score field is `0.00000`; it is
not interpreted as zero trajectory error. No competition ranking is claimed.

Before hidden scoring, the remote CPU Notebook passed every one of the 5,837
public mock requests and agreed with verified local coordinates within
0.000007614 yards. Remote serving used PyTorch 2.11.0+cpu rather than the pinned
CUDA training build; library versions, source digest, Notebook/dataset versions
and the complete official receipt are archived under
`research/kaggle_submission/20261125_final_seed0/`.

## Comparison with the final leaderboard

The authenticated Kaggle leaderboard endpoint was queried on November 25,
2026 using its default final-private leaderboard. The first 50 returned rows
are archived in `research/kaggle_submission/20261125_final_seed0/leaderboard_top50.json`.
The final top-five scores were 0.46340 (ohkawa3), 0.46475, 0.46575
(NoFreeLunch), 0.47627 (Takoi), and 0.47687 (T0m). The sixth score was
0.47858. Our late-submission score of 0.47854 is numerically between the
historical fifth and sixth entries, but does not confer a competition placing.
The gap to the winner is 0.01514 yards, or 3.27% higher RMSE. Historical public
scores such as the third-place writeup's 0.456 must not be compared as if they
were these final private results.

The submitted model reproduces one published configuration, not the winner's
final pipeline. The training source explicitly describes itself as a subset.
The writeup reports over 100 ensemble members. The archived inference source
loads three feature configurations and averages original and vertically
reflected predictions. Our submission uses one seed, one feature configuration,
and no inference augmentation. These are verified implementation differences;
their individual effects on our private score have not been measured. The
winner uses only current competition data, so missing external data cannot
explain our gap to that particular solution. Other winners use historical data.

Our budget was selected on weeks 17–18 and then fixed for an all-label fit;
the original pipeline selects models across game-grouped folds and multiple
split seeds. This changes selection and model diversity. More training is not
an established remedy: the reference temporal run achieved its best 0.480041
at pass 97 and worsened to 0.496720 at pass 210. The remote CPU mock predictions
agree with local GPU serving within 0.000007614 yards, so the observed serving
precision difference is far smaller than the 0.01514 leaderboard gap. This
mock check does not prove agreement on every hidden example.

The next justified comparison is a small ensemble of separately seeded
models, evaluated using their complete out-of-fold predictions, followed by
an independently measured reflection control and feature-diversity control.
Ensemble benefit depends on complementary errors; adding models is not a
guarantee of reaching the winner's score. The seven existing controlled
experiments have worse validation results than the reference pipeline and
should not be averaged into it without measuring their contribution.
