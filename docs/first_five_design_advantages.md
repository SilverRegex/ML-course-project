# First-five mechanisms and what the current jobs can establish

Research note, 2026-11-25, for the frozen eight-job round at commit `5765a5d`.
This note interprets supplied solution descriptions, inspected diagrams
[image4](../../image4.png) and [image6](../../image6.png), the
[source findings](public_solution_findings.md), and the saved
[job plan](../out/neural/top_places_round_20261125/plan.json). It makes no
positive performance claim about these newly trained models. Design advantages
below are hypotheses about information flow and computation, not measured
improvements or explanations of leaderboard placing.

## Source fidelity and complementary mechanisms

| Final solution | Mechanisms worth testing | Source fidelity / current adaptation |
|---|---|---|
| First, ohkawa3 / chack3 | Compact temporal CNN followed by player attention; source motion auxiliary heads, Gaussian variance, frame shifting and geometric augmentation. History compression makes interaction comparatively inexpensive. | Original training v13 and inference v21 are archived. The public training code explicitly describes a subset of the final ensemble; the current common-runner adaptation does not reproduce the full winning schedule or ensemble. See [reference note](champion_reference_reproduction.md). |
| Second, Yuanzhe Zhou | Simple physical motion inputs; recurrent history and future-delta decoding; spatial fusion; robust temporal objective. Recurrence can express ordered motion without deep temporal attention. | No verified complete author source. [Local recurrent reconstruction](second_place_reconstruction.md) chooses GRU/mean-neighbor fusion and raw motion features explicitly. Common Gaussian auxiliary heads are an adaptation, not established author tasks. |
| Third, NoFreeLunch | Separate interaction/main paths; wide, shallow temporal/player attention; residual projections; input-pair, endpoint and dense correspondence supervision. Historical observations offer extra supervision beyond the final forecast. | No verified team executable. [Local dual-path reconstruction](third_place_reconstruction.md) follows image4's 13→64 interaction projection, two player Transformers, sum/mean aggregation, 13/26→384 main projections, separate time/player encoding and two spatiotemporal pairs. Four-task meanings/weights are supplied; exact feature names and pair heads are local choices. This is final third, not chack3's former public-third title. |
| Fourth, Takoi | Four temporal-GRU/player-attention pairs, target-specific sparse pooling, a separate ball node and cumulative decoding. Different targets can select different context; explicit ball access does not require every player to end at the ball. Four-reflection inference and a 34-frame prediction cap are distinct factors. | No verified complete author source. [Target reconstruction](target_interaction_reconstruction.md) uses shared parallel targets and a declared Entmax implementation. Current cap repeats the last predicted position after frame 34. Original preprocessing, exact sparse settings and robust/Gaussian ensemble remain unavailable. |
| Fifth, T0m | Image6: four historical temporal/player blocks, two final-frame spatial blocks with distance bias, future rotary encoding, parallel two-layer BiLSTM/BiGRU, then two future temporal/player blocks. Explicit future phase can organize a recurrent delta decoder. | No verified author executable. [Local rotary reconstruction](fifth_place_reconstruction.md) preserves diagram block counts but reconstructs squeezeFormer internals, widths and scales. The current pair uses shared RAdam, not disclosed Muon; old-data/pseudo-label stages are absent. |

The [extended authenticated source search](leading_source_round2.md) verified
the champion as a positive control but obtained no complete original pipeline
for final second through fifth. Community sources and public checkpoints do not
resolve missing author preprocessing/training recipes. Image4 has 36 input and
64 output frames; local third uses 20/48. Image6's described 36-frame history is
also locally adapted to 20. A supplied diagram establishes stage structure,
not every hyperparameter, mask convention or code license.

## Architecture, old data and ensembling are separate contributions

First/fourth descriptions use current-competition data; their ensemble members,
folds/seeds, reflection averaging and model selection are separate from a
single encoder's behavior. First-place geometric frame shifting supplies extra
training boundaries from observed history; it is not an external-data stage.
The second-place supplied account motivates historical-data use, but its exact
data construction and complete author recipe remain unresolved locally.

NoFreeLunch describes **2018 tracking from the 2021 competition** pretraining
and later fine-tuning. T0m describes older **2023 competition data**, ball-landing
imputation and pseudo-labels for additional players. An older competition
edition is not the current competition's 2023 tracking season. These stages can
change data volume, task alignment, label availability and optimization; their
benefit cannot be attributed to dual paths, RoPE or recurrence without controls.
Neither stage is present in the current eight jobs. No architecture-only run
reproduces the old-data or pseudo-label contribution.

Winning ensemble/private metrics, author grouped cross-validation expectations
and this project's weeks-17–18 temporal selection metrics are different
evaluations. They are never interchangeable. The new jobs fit single local
reconstructions; they do not reconstruct an author's full winning submission.
The earlier [completed common round](leading_methods_results.md) is background,
not a score claim for the new recipes or a reason to rank unfinished runs.

## Exact current comparisons and causal limits

All eight planned jobs use seed 0, 120 passes, batch 64 and the same raw-key
universe: 12,544 training plays / 498,849 original target rows in weeks 1–16;
all 1,559 validation plays / 32 games / 62,758 raw target rows in weeks 17–18.
Shared source scaling, augmentation and normalization provenance remain as
specified in [top_places_reproduction.md](top_places_reproduction.md).
Physical TemporalHuber uses delta 0.5 yards, a once-applied
`exp(-0.03*t)` numerator weight, zero-based future t, and unweighted valid
coordinate denominator. The Gaussian alternative uses standardized primary
and motion targets with weights 0.2/0.8 and `softplus+0.001` variance.

| Actual jobs / reference | What the contrast can isolate | What it cannot establish |
|---|---|---|
| `third_dual_auxiliary_seed0` vs `third_primary_only_seed0` | Added input-pair + endpoint + dense input/future supervision as a group, with the same width-384 dual-path model, no dropout, AdamW/cosine, clip 1 and EMA 0.999. Auxiliary total weights are 1/0.1/0.1; primary weight is 1. | Contribution of each auxiliary separately; dual-path architecture versus another encoder; original 2018 pretraining. Main-only still computes extra heads, so this is supervision rather than a head-removal runtime control. Gaussian compatibility outputs are placeholders, and neither run is GNLL-trained. |
| `fifth_rope_huber_seed0` vs `fifth_no_rope_huber_seed0` | Future-context rotary encoding within the same width-128 diagram reconstruction, physical Huber and EMA 0.995. Other future phase features, recurrent branches and refinements remain. | Muon versus RAdam; RoPE in an arbitrary Transformer; recurrent decoder necessity; historical-data/pseudo-label benefit. Both use shared constant-rate RAdam, clip 200 and the same settings. |
| `second_recurrent_gaussian_seed0` vs `second_recurrent_huber_seed0` | Entire Gaussian primary/motion recipe versus physical position-only TemporalHuber, on the same width-128 recurrent architecture and shared RAdam/EMA 0.9995 recipe. | A pure Gaussian-versus-Huber effect: auxiliary supervision, physical/standardized units, weighting and variance fitting change together. |
| `champion_physical_huber_seed0` vs `second_recurrent_huber_seed0` | Two local architectures/feature routes under the same physical objective and shared RAdam schedule. | A recurrence-only effect: feature construction, decoder, interaction and capacity differ; champion retains width 256 and 5,005,452 parameters despite the generic plan width field. |
| `champion_physical_huber_seed0` vs earlier `champion_common_seed0` | Physical main-only robust recipe versus standardized 0.2/0.8 Gaussian recipe in the champion architecture, with checked shared split/source/protocol records. | A pure loss change, for the same auxiliary/scale reasons as the second pair; old/new checkpoints must be compared against identical raw keys. |
| `fourth_horizon34_huber_seed0` vs earlier 48-frame `target_interaction_seed0` | A bundled fourth-place-inspired robust main-only objective and capped future decoder versus the earlier full-horizon Gaussian/motion recipe. | Separate loss, auxiliary or horizon causality; four-reflection TTA, which the current training plan does not evaluate. |

The third pair uses learning rates 0.0003 for remaining parameters and 0.00005
for designated attention groups, cosine minimum 0.00001 and weight decay
0.0001. Other jobs use constant-rate RAdam at 0.0005/weight decay 0.0001, clip
200; fifth changes EMA decay to 0.995 while champion/second/fourth retain
0.9995. EMA begins after pass 30. These are explicit recipe differences;
cross-architecture rankings do not isolate optimizer, EMA, width or clipping.

The [existing data horizon audit](../research/public_solutions/code_checks.json)
reports weeks-17–18 maximum horizon **32 frames**, and retained training maximum
40. Thus validation cannot observe fourth's hold-last-position tail **after
frame 34**. Its shorter latent forecast path can still affect predictions
before frame 34 and changes training requests above the cap; this set does not
establish correctness or accuracy of tail extrapolation. Future horizon-only
controls need the same objective and sufficient requested horizons.

## Strongest testable hypotheses and next one-factor controls

**Third: supervision from multiple temporal anchors.** If complete paired
results favor dual supervision, inspect input-pair, endpoint and correspondence
losses plus role/horizon/tail errors. Next remove one auxiliary at a time with
all other weights and width-384 recipe fixed. Dense target multiplicity is
coordinate-counted, not an automatic increase in weight. Added objectives may
regularize motion representation or compete with primary forecast learning;
the current pair cannot choose between those explanations alone.

**Fifth: future phase structure.** The rotary/no-rotary pair directly tests the
provided future encoding in this reconstruction. Follow with one bidirectional
branch removed at a time, reporting capacity changes. Only after matching the
optimizer interface should Muon versus RAdam be tested as a separate factor.
No loss or old-data change should be bundled into the rotary control.

**Second and first: robust objective versus auxiliary benefit.** Complete the
current bundled comparison, then add primary-only Gaussian versus primary-only
physical Huber with matched architecture, recipe and declared units; separately
hold primary fixed and enable/disable motion auxiliaries. A zero-decay versus
0.03-decay pair isolates temporal weighting. Loss scales and valid-coordinate
denominators must be explicit; the pasted double-weighted baseline defect is
not silently restored in a source-faithful label.

**Fourth: target selection, horizon and reflection.** Add 34 versus 48 decoder
capacity under the same loss, then sparse versus softmax pooling with equal
eligible keys and fixed encoder. Separately evaluate the frozen checkpoint with
identity only versus the fixed four x/y reflections, restoring physical
displacements before averaging. A ball-node versus feature-route comparison
must preserve access to the officially provided landing coordinates. These are
independent controls; this note neither launches nor claims results for them.

**Old data:** only after these architecture/objective questions, compare a
current-only model with the same architecture fine-tuned from a documented
historical pretrain. Match current-data updates, and add a current-only
extra-update control so more optimization is not mistaken for historical
transfer. Record event alignment, ball imputation and pseudo-label filtering;
ensure game separation and no validation pseudo-label exposure. Historical
data sources from third/fifth are different and require separate controls.

## Uncertainty, task safety and interpretation

Completed full-key raw-coordinate scores, role/horizon errors, difficult-play
concentration, paired whole-game uncertainty and forward cost should precede
design selection. Whole-game bootstrap conditions on trained checkpoints and
does not measure training-seed uncertainty or remove validation selection bias.
One seed and eight recipes are insufficient for a stable novelty/generalization
claim. Additional seeds and independent grouped validation remain necessary;
do not infer superiority from intermediate passes or convergence speed.

All feature transformations must use observations only. Landing point and
requested horizon are officially supplied; future labels/masks belong only in
loss/evaluation. Raw NFL headings use `(sin(theta),cos(theta))` x/y from +y;
the common adapter already converts to mathematical angles/vectors. Reflection
and rotation must transform positions, motion/orientation, ball, and decoded
displacements consistently. Nonzero target centers require normalization once
after physical cumulative displacement, never once per increment. Padding must
be excluded before arithmetic and have finite masked gradients.

Source fidelity, accurate masks, appropriate symmetry, small pair geometry
and interpretable context routes support a stronger/easier-to-audit method;
stacking all top-five stages is not assumed elegant. The parent owns final
comparative interpretation and future implementation. This sidecar changes no
model, trainer, adapter, active source or run configuration.
