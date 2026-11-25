# Public NFL solution findings

Research snapshot: 2026-11-25. This document separates inspected source, author writeups, and unverified scores. It records recommendations, not new training results or a reproduction of the winning submission. Research was read-only; only this document was written.

## Evidence and available implementations

The [archive manifest](../research/public_solutions/manifest.json) identifies 20 Kaggle sources by owner, version and hash. The [existing audit](../research/public_solutions/code_checks.json:2) records 20 verified Kaggle sources and 25 GitHub files. A read-only integrity check during this investigation matched those sources and notebook-to-Python extracts to the recorded provenance. The parent subsequently compressed notebook archives and updated manifest paths; use the current manifest for `.ipynb.gz` locations. The line references below address the unchanged `source.py` extracts. Integrity and small preprocessing fixtures establish provenance and selected behavior; they do not verify leaderboard scores or end-to-end training.

| Final placing / author | Useful writeup evidence | What is actually available locally |
|---|---|---|
| [1st, ohkawa3](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/public-3rd-solution) | Small feature set; temporal convolutions followed by player attention; Gaussian negative log likelihood; motion auxiliary heads; rotation and earlier prediction boundaries. Current-competition data only. | Original `chack3` training v13 and inference v21. Training explicitly calls itself a **subset** of the final pipeline [champion train:2]. The writeup describes over 100 ensemble members; the public training configuration uses one split seed. |
| [2nd, Yuanzhe Zhou](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/2nd-place-solution) | The supplied account motivates recurrent temporal encoding, robust temporal loss, and optimizer/regularization choices. Additional historical competition data must be distinguished from current-data-only training. | No author-attributed complete second-place training pipeline appears in the manifest. Treat architecture, external-data recipe and winning score as writeup evidence. The TemporalHuber defect below is inspectable in the archived public baseline lineage, not proof of the winner's exact executable. |
| [3rd, NoFreeLunch](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/3rd-place-solution) | Spatio-temporal attention, interaction path, three auxiliary objectives, player masking/reordering, and pretraining/fine-tuning with **2018 tracking from the 2021 competition**. | No complete original team pipeline in this archive. `yunsuxiaozi/nfl2026-public-3rd-train-6` is a community reproduction of **ohkawa3's former public-third solution**, not this final-third team's implementation. |
| [4th, Takoi](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814) | Single target with all-player context; repeated temporal GRU/player-Transformer blocks; sparse Entmax pooling; ball landing point as a separate node. Current competition data; mixed robust/Gaussian-loss ensemble. | Writeup only in this archive. Supports a controlled GRU-with-interaction comparison, not an exact implementation claim. Its reported 34-frame output plus last-position repetition is a separate horizon policy. |
| [5th, T0m](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/5th-place-solution) | Spatio-temporal encoder/decoder, recurrent decoding, rotary position encoding, Huber and Muon; two-stage training with older **2023 competition data**, then pseudo-labels for additional players. | Writeup and supplied architecture figure; no complete author pipeline in the manifest. Older competition edition is not the same thing as the current competition's 2023 tracking season. The author confirms imputing older-data ball landing coordinates without establishing the imputation method. |
| [19th, epsilon](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/th-place-solution) | Target-specific spatio-temporal attention, trajectory convolution decoder, Gaussian confidence head, interaction biases. | Substantial original `epsilonnnnnnn/nfl-final` **v5 inference source** is present, including model classes, feature engineering, losses and ensemble/adaptation logic. Checkpoints and scalers are referenced under Kaggle model mounts; this is not a self-contained training reproduction [epsilon:7951, 8374]. |
| [23rd, WOOSUNG YOON](https://www.kaggle.com/c/114239/discussion/651652) | GRU history encoder, gated neighbor cross-attention, coarse-to-fine decoder, Cauchy position loss and smoothed velocity regularization; ensemble subset selection. | Writeup and supplied diagrams only; no matching complete author source in the manifest. Useful motivation for testing interaction value with a simpler GRU. |
| [24th, Yannan Chen](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/public-23rd-solution-data-augmentation) | Play-level attention; virtual pre-/post-pass cuts; phase/count features; augmented examples receive lower loss weight. Uses current competition data. | Writeup only. Its former **public 23rd** title does not identify the final-23rd GRU solution above. Its boundary augmentation is broader than the champion's backward-only shift. |

The archived [champion source introduction](../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:2) reports expected grouped cross-validation around 0.47 for its published subset. That is an author expectation, not a local result. Likewise, private scores in feature-set comments [champion train:1291] and notebook titles such as “LB .586” are not independently reproduced measurements. Compare results only with split, data, ensemble size, augmentation and selection procedure stated.

## Corrections that matter for implementation

**Passer indexing: current original source is correct; the community copy is faulty.** With feature order `[x, y, s, a, dir, o]`, original training selects the complete two-coordinate history at line 588, then `passer_xy[-1]` at line 669. Original inference does the same at lines 732 and 816. The community copy instead sets `passer_xy = i_data[passer_idx, -1]`, a six-feature vector, then indexes its last element: orientation `o`. That scalar broadcasts into two static coordinate features [community:516, 578, 594]. Under the audit fixture `[25, 10, 2, 0, 30, 40]`, the original selects `[25, 10]` and the community selects scalar `40` [audit:4, 35]. This confirms the archived current versions; it does not establish when older notebook versions changed or quantify score impact.

**Raw NFL headings and mathematical angles require different transforms.** For raw heading `h`, velocity is `(s*sin(h), s*cos(h))`. The champion first converts to mathematical angle `theta = (90-h) mod 360` [champion train:221]. Its subsequent y reflection `theta -> -theta` and counterclockwise rotation `theta -> theta+alpha` are therefore consistent [champion train:448, 461]. In raw NFL headings those operations are `h -> 180-h` and `h -> h-alpha`. Rotate positions, velocity/orientation vectors, ball coordinates and targets together. The audit's speed-2-yd/s, raw-60-degree, 90-degree-rotation fixture confirms consistency after conversion [audit:61]. Do not “fix” the original by applying raw-angle formulas after conversion.

**TemporalHuber double weighting is a real public-code defect.** The issue highlighted in the supplied second-place discussion is visible in Pankaj's archived `nfl-2026-3-models`: it multiplies both `huber` and `mask` by `w=exp(-0.03*t)`, then multiplies them together [Pankaj:867]. The numerator therefore contains `w²`, while the denominator contains `w`; it also sums both coordinates without a corresponding coordinate-count factor. The same pattern appears in the open community ensemble [ensemble:1809]. This is stronger late-frame suppression and a different loss scale than a once-weighted mean.

Use an explicit formula: `sum(mask*w*huber)/(2*sum(mask*w))` for a weighted mean over two coordinates. An unweighted denominator is another legitimate objective, but changes the scale and must be named. The current parent loss deliberately uses a once-weighted numerator with an **unweighted valid-coordinate denominator** [local loss:83]; do not describe it as identical to the weighted-mean correction. The separate `kaggler3000` implementation demonstrates single application of weights plus coordinate normalization [silver model:229, 274]. None of this identifies the unavailable second-place winner's exact training executable.

**Frame shifting deserves a first-priority control, without overstating a score delta.** The champion removes a tail of observed history, prepends its known coordinates to future targets, increases the horizon, and supplies the shift amount as a static feature; validation/inference use zero shift [champion train:515, 573, 676]. It is training supervision from an earlier boundary, not an inference feature from the future. The code respects remaining history and output capacity; “maximum 20” is a configuration limit, not a promise that every sample shifts 20 frames.

The supplied author revision **0.475 -> 0.473** is a reported change under the author's validation settings, not a locally verified frame-shift-only effect. Keep it separate from the **0.036** claim; do not present the two as one causal ablation. The supplied ablation figure supports reduced late-training overfitting without supplying the full numerical protocol needed for transfer. Hold optimization steps, target coverage and checkpoint selection fixed when testing the effect locally.

**Targets and auxiliary heads are not interchangeable across solutions.** The champion predicts displacement from the **last input position** [champion train:629]; its four motion targets are per-frame first and second coordinate differences [champion train:637]. The available source predicts those auxiliary quantities through separate heads [champion train:925], rather than deriving every auxiliary prediction by differentiating the primary trajectory. Takoi, T0m and epsilon use cumulative frame increments in their described/available decoders; epsilon's cumulative output and target-slot-zero selection are explicit [epsilon:3480]. Do not silently switch target parameterization during a loss or augmentation ablation.

## Epsilon and other useful code

The 19th-place source is materially more useful than an architecture diagram: attention-bias classes start at lines 1990–2489; the spatio-temporal model starts at 2984; the decoder selects target player zero at 3488/3497. Its `GaussianNLL` consumes a **log-variance**-like confidence value via `error²*exp(-confidence)+confidence` [epsilon:7452]. The champion instead supplies positive variance through `softplus+0.001` [champion train:1071]. Copying confidence heads between these losses requires converting parameter meaning and preserving the loss factor.

Epsilon's final notebook also includes selected-fold test-time training [epsilon:7768], multiple model families/folds with coordinate-specific weights [epsilon:7951], linear blending [epsilon:9033], and smoothing/clipping [epsilon:9066]. Model/scaler loading occurs at 8374/8617. These features make the archive valuable for inspection, but reproducing its score requires unavailable artifacts and original training details. Empty model-dependency strings in metadata are not evidence that no dependencies exist. Nor does an inference notebook establish whether historical external data were used to train its checkpoints.

Other reusable references, with limits:

- `kaggler3000/nfl` has modular preprocessing, temporal-then-player attention, cumulative output and corrected temporal weighting [silver model:139, 229]. Its author reports a post-competition private 0.53083 for a 25-model, five-fold/five-seed ensemble [silver README:105]; this is not a local temporal-split result. Its grouped-fold preprocessing fits the scaler before returning fold indices, so fit preprocessing within our training partition [silver preprocessing:1166, 1182].
- The open `yunsuxiaozi` ensemble contains recurrent/attention baselines, game-grouped folds and a fold-training-only scaler [ensemble:2087]. It is a useful code catalog, separate from both final-third and final-23rd solutions, and carries the TemporalHuber defect above.
- Dae Hyun Lee's sequence-to-sequence notebook is a readable scaffold, but applies mathematical velocity decomposition directly to raw headings and rotates left-play coordinates without the matching heading adjustment [seq2seq:83]. Its random play split can share games across partitions [seq2seq:442]. Do not import its preprocessing or validation unchanged.
- A notebook title is weak evidence: the archived “Winning Solution” by `amalsp220` joins input/output on their incompatible `frame_id` clocks [generic notebook:91], then fits random forests [generic notebook:106]. It is not the champion implementation.

## Controlled experiments and interpretation

The governing local specification is [neural_reproduction_protocol.md](neural_reproduction_protocol.md:17). Preserve its weeks-1–16 training / weeks-17–18 validation split, training-only exclusions, unchanged validation requests, 20-frame history, 48-frame forecast capacity, masks, seed, optimizer/update budget and pooled coordinate RMSE in original yards. This validation set is already used for selection, so it is not an untouched test set. Historical grouped cross-validation and leaderboard scores are context only.

Recommend six comparison groups below. The Huber/no-auxiliary group contains **two separate runs**, matching the parent's seven-run protocol; changing both at once would not identify either effect.

| Comparison | Controlled intervention and purpose |
|---|---|
| Champion full | Establish the adapted CNN + player-attention reference with Gaussian loss, auxiliary heads and the protocol's enabled augmentations. |
| No frame shift | Change only the earlier-boundary augmentation; retain the shift feature at its zero-shift encoding. Tests extra temporal supervision. |
| Huber / no auxiliary | Separately replace both active Gaussian losses with Huber while retaining auxiliary weight; and retain Gaussian primary loss while setting auxiliary weight to zero. Tests robustness and auxiliary supervision independently. |
| GRU with interactions | Independent temporal GRU plus masked player attention and cumulative decoder on the same inputs/loss/protocol. Tests a practical alternative architecture. |
| GRU individual | Disable player attention in that same GRU; also remove other-player feature routes if claiming a strictly individual model. With shared ball/passer/receiver geometry retained, call it “no learned player interaction.” |
| No rotation | Disable only random uniform rotation; retain play-direction canonicalization, reflection and frame shift. Do not conflate rotation augmentation with optional pass-aligned features. |

The parent protocol intentionally differs from the original numerical pipeline [protocol:37]: fixed physical input scales; independent target scales of 4 yards for displacement and 0.4/0.04 yards for first/second differences; independently averaged `primary + 0.8*auxiliary`; and **60 actual traversals**. Original source uses precomputed feature/target means and standard deviations [champion train:377], `0.2*primary + 0.8*auxiliary` [champion train:1012], and 35 epochs with repetition factor 6, totaling **210 traversals** [champion train:1215]. The parent also omits global translation, external seasons, pretrained weights, test-time augmentation and ensembling [protocol:66]. “Champion full” means full within these local controls, not full winning reproduction.

If these controls work, add a later, explicitly source-faithful numerical pipeline covering the original normalization, auxiliary reduction/weighting, augmentation and traversal/EMA schedule. Keep that study distinct from the present architecture comparison. For every local result record seed, traversals/updates, loss/scales, data coverage and selected checkpoint; inspect role and horizon errors alongside pooled RMSE. Repeated seeds and game-level paired uncertainty can follow the initial controls. Increased GPU parallelism authorized by the user belongs to the parent runner; this research task launched no training.

The main transferable hypothesis is that consistent geometry, useful temporal supervision and selective player interactions matter together. External historical tracking, pseudo-labels, ensembles and test-time updates must remain separate factors. The current archive supports inspecting mechanisms and designing controls; it does not establish local winning-level performance.

<!-- Source aliases keep the prose concise while retaining exact, inspectable line references. -->
[champion train:2]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:2
[champion train:221]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:221
[champion train:377]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:377
[champion train:448]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:448
[champion train:461]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:461
[champion train:515]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:515
[champion train:573]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:573
[champion train:629]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:629
[champion train:637]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:637
[champion train:676]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:676
[champion train:925]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:925
[champion train:1012]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:1012
[champion train:1071]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:1071
[champion train:1215]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:1215
[champion train:1291]: ../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:1291
[community:516, 578, 594]: ../research/public_solutions/code/yunsuxiaozi/nfl2026-public-3rd-train-6/source.py:516
[audit:4, 35]: ../research/public_solutions/code_checks.json:4
[audit:61]: ../research/public_solutions/code_checks.json:61
[Pankaj:867]: ../research/public_solutions/code/pankajiitr/nfl-2026-3-models/source.py:867
[ensemble:1809]: ../research/public_solutions/code/yunsuxiaozi/nfl2026-nn-inference-final-ensemble-open/source.py:1809
[ensemble:2087]: ../research/public_solutions/code/yunsuxiaozi/nfl2026-nn-inference-final-ensemble-open/source.py:2087
[local loss:83]: ../src/nfl_losses.py:83
[silver model:139, 229]: ../research/public_solutions/github/kaggler3000/nfl/src/model.py:139
[silver model:229, 274]: ../research/public_solutions/github/kaggler3000/nfl/src/model.py:229
[silver README:105]: ../research/public_solutions/github/kaggler3000/nfl/README.md:105
[silver preprocessing:1166, 1182]: ../research/public_solutions/github/kaggler3000/nfl/src/preprocess.py:1166
[epsilon:3480]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:3480
[epsilon:7452]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:7452
[epsilon:7768]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:7768
[epsilon:7951]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:7951
[epsilon:7951, 8374]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:7951
[epsilon:9033]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:9033
[epsilon:9066]: ../research/public_solutions/code/epsilonnnnnnn/nfl-final/source.py:9066
[seq2seq:83]: ../research/public_solutions/code/daehyunlee123123/nfl-prediction-seq2seq/source.py:83
[seq2seq:442]: ../research/public_solutions/code/daehyunlee123123/nfl-prediction-seq2seq/source.py:442
[generic notebook:91]: ../research/public_solutions/code/amalsp220/nfl-big-data-bowl-2026-winning-solution/source.py:91
[generic notebook:106]: ../research/public_solutions/code/amalsp220/nfl-big-data-bowl-2026-winning-solution/source.py:106
[protocol:37]: neural_reproduction_protocol.md:37
[protocol:66]: neural_reproduction_protocol.md:66
