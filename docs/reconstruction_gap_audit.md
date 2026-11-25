# Recurrent mechanism reconstruction: fidelity and local score gap

Audit date: 2026-11-25. The saved **second-place mechanism reconstruction** is
worse than the local champion architecture under the shared physical Huber
recipe. This establishes a local implementation gap. It does not measure a gap
to Yuanzhe Zhou's original method: no complete original second-author pipeline
or verified author score on this exact split is available. Historical
leaderboard ranks, private scores and grouped cross-validation expectations
cannot be substituted for this temporal validation result.

Only saved predictions, raw labels/input metadata, training records and static
source were read. The CPU analysis used a four-thread limit, disabled GPU
visibility and never imported PyTorch, constructed a model, ran inference or
trained. No network requests, data downloads, agents, credentials, shared-file
edits or commits were used. This thread writes only this note, its authorized
research directory and audit log.

The reproducible numeric record is [evidence.json](../research/cpu_phase/reconstruction_gap/evidence.json).
Input/source/artifact SHA-256 records are in [hashes.json](../research/cpu_phase/reconstruction_gap/hashes.json),
and commands/progress are in [cpu_reconstruction_gap.log](../logs/reproduction/cpu_reconstruction_gap.log).
The control specifications are [control_plan.json](../research/cpu_phase/reconstruction_gap/control_plan.json).

Both completed runs use **training weeks 1–16, validation weeks 17–18, seed 0,
120 actual passes, batch 64**; 12,544 retained training plays and 498,849
original training target rows. With `drop_last=True`, each pass has 196 batches,
for 23,520 optimizer-step opportunities; neither run records a skipped step.
Both use source frame-shift/rotation/reflection/translation augmentation,
physical position-only Huber with threshold 0.5 yards, zero-based future time
decay 0.03, constant-rate RAdam at 0.0005, decoupled weight decay 0.0001,
gradient norm cap 200, and exponential moving average (EMA) decay 0.9995 after
pass 30, updated each batch. Training used CUDA FP16 autocast and validation
used FP32 in the already completed runs; this audit did neither. Archived
champion normalization statistics have unknown fitting provenance.

Validation contains **62,758 rows, 125,516 coordinates, 1,559 plays and 32 games**.
Every `(game_id, play_id, nfl_id, frame_id)` was matched to independently read
raw weekly output CSVs. Missing/extra/duplicate keys and maximum stored-label
difference are all **zero** for both predictions. Roles and play direction were
joined from raw weekly input metadata. These independent results reproduce the
published comparison JSON/CSVs; inputs and completed artifacts match recorded
hashes. Checkpoints were hashed as bytes and never deserialized.

| Completed run | Actual width / parameters | Selected EMA pass | Selected pooled coordinate RMSE, yards | Final pass-120 RMSE, yards |
|---|---:|---:|---:|---:|
| `second_recurrent_huber_seed0` | 128 / 534,924 | 120 | 0.561026911179 | 0.561026911179 |
| `champion_physical_huber_seed0` | 256 / 5,005,452 | 113 | 0.477875123557 | 0.480187546622 |

All scores use `sqrt(sum(error_x² + error_y²)/(2*rows))` in original yards.
The selected-score gap, recurrent minus champion, is **0.083151787623 yards**,
or **17.40% of champion RMSE**. Its paired percentile 95% interval is
**[0.066508460233, 0.100227651684] yards**, using 2,000 whole-game resamples,
bootstrap seed 0 and 32 paired games. This interval is conditional on these
selected seed-0 checkpoints; it does not estimate training-seed uncertainty or
checkpoint-selection uncertainty. Removing any one game leaves a gap between
0.077961 and 0.085983 yards. The final-to-final gap is still 0.080839364557
yards; selected versus final checkpoint choice changes the gap by only
0.002312423066 yards.

The recurrent model wins **342/1,559 plays (21.94%)**, **19,573/62,758 rows
(31.19%)**, and **1/32 games**; the champion wins the remaining units, with no
ties. The median paired play RMSE gap is +0.033444 yards. Its sole game win is
`2023123106`, by 0.001489 yards. Both weeks favor the champion: recurrent /
champion RMSE is 0.566442 / 0.475327 in week 17 and 0.554931 / 0.480699 in
week 18. The deficit appears in both coordinates: x RMSE 0.578198 / 0.498254;
y RMSE 0.543313 / 0.456587. Full paired records are in
[games_paired.csv](../research/cpu_phase/reconstruction_gap/games_paired.csv)
and [plays_paired.csv](../research/cpu_phase/reconstruction_gap/plays_paired.csv).

| Raw target role, selected predictions / same conditions above | Rows | Recurrent RMSE | Champion RMSE | Gap, yards | Share of excess squared error |
|---|---:|---:|---:|---:|---:|
| Defensive Coverage | 44,792 | 0.617995 | 0.526752 | +0.091242 | 86.30% |
| Targeted Receiver | 17,966 | 0.383790 | 0.325488 | +0.058303 | 13.70% |

These are the only supervised roles in this validation set. The defender
pattern motivates a target-specific context control, but cannot prove that
the pooling bottleneck causes the errors.

| Forecast frames at 10 Hz, selected predictions / same conditions | Rows | Recurrent RMSE | Champion RMSE | Gap, yards |
|---|---:|---:|---:|---:|
| 1–5 | 25,190 | 0.069047 | 0.050260 | +0.018787 |
| 6–10 | 20,970 | 0.275168 | 0.226574 | +0.048594 |
| 11–15 | 9,617 | 0.670853 | 0.561767 | +0.109086 |
| 16–20 | 4,483 | 1.164826 | 0.999791 | +0.165036 |
| 21–25 | 1,909 | 1.582969 | 1.363629 | +0.219340 |
| 26–32 | 589 | 2.200095 | 1.899749 | +0.300346 |

Every individual forecast frame favors the champion in pooled RMSE. Frames
16–32 account for **65.68% of excess squared error**. Later bands contain fewer
and different trajectories, so this is not a fixed-cohort estimate of temporal
error growth. Maximum validation horizon is 32; frame 32 contains only nine
rows. This set cannot test the existing fourth model's hold-last-position
policy after frame 34. Per-frame and band tables retain denominators:
[horizon_frames_paired.csv](../research/cpu_phase/reconstruction_gap/horizon_frames_paired.csv),
[horizon_bands_paired.csv](../research/cpu_phase/reconstruction_gap/horizon_bands_paired.csv).

Ranking rows by each model's own x/y squared error, the worst 1% (628 rows)
account for **39.95% of recurrent error** and **41.92% of champion error**;
worst 5% account for 71.10% and 72.02%. The recurrent's worst 1% contain
43.60% of the total excess squared error; on those same rows RMSE is 3.544707
versus 2.966681 yards. Removing that recurrent-selected tail leaves a
+0.060507-yard gap. Thus the deficit is concentrated but extends beyond the
worst rows. The two 628-row tails overlap in 453 rows. Tail removal is a
post-hoc diagnostic, not an alternative benchmark or justified filtering rule.

The worst recurrent row is `(2024010700,2516,40017,27)`, a coverage defender:
raw truth `(68.78,12.40)`, recurrent prediction `(75.716650,25.241460)`,
champion prediction `(75.288638,25.241442)`; per-row coordinate RMSE is
10.320373 versus 10.180005 yards. Both fail substantially there. Concrete
full-key cases and same-row comparisons are in
[worst_rows_by_second.csv](../research/cpu_phase/reconstruction_gap/worst_rows_by_second.csv)
and [worst_row_tail.csv](../research/cpu_phase/reconstruction_gap/worst_row_tail.csv).

| Last 20 passes, **101–120 inclusive**, EMA evaluation / same conditions | Validation ordinary least squares slope, yards/pass | Pass120 minus pass101 RMSE, yards | Training physical Huber slope, yards²/pass |
|---|---:|---:|---:|
| Recurrent mechanism reconstruction | −0.000209312 | −0.003607401 | −0.000125983 |
| Champion architecture | +0.000037640 | +0.001429744 | −0.000107353 |

The recurrent validation trend is still improving modestly and sets nine new
best scores within these passes; the champion sets four, selects pass 113,
then finishes 0.002312 yards worse. A running minimum always hides later
regression, so [curves.csv](../research/cpu_phase/reconstruction_gap/curves.csv)
preserves both actual validation scores and best-so-far scores. The recurrent
slope and selection at the budget boundary justify a predeclared continuation
control, **not proof of undertraining**, guaranteed improvement, or a forecast
that more passes would close the gap. EMA smoothing, stochastic augmentation
and reused validation selection further limit interpretation.

Static inspection separates findings by evidential strength:

| Classification | Demonstrated observation | Permitted interpretation |
|---|---|---|
| Score/provenance finding | Full raw keys and labels agree; both scores and grouped CSVs reproduce. | A scoring-subset or stored-label mismatch does not explain this measured gap. No local predictive-code defect was established by this audit. |
| Demonstrated public-lineage defect | Archived Pankaj/community `TemporalHuber` multiplies both loss and mask by the time weight, producing squared numerator weights and a different reduction. | A real defect in that public code. The local Huber path weights once; this is not evidence of a defect in the unavailable second-author executable. |
| Architectural simplification | Two per-player temporal GRUs interleave mean-of-other-player GRUCell fusion; latest state plus temporal mean condition a unidirectional future GRU. | An inspectable information bottleneck and a local design choice, with no measured causal contribution yet. |
| Unmatched architecture/features | Width 128 versus 256; 0.535M versus 5.005M parameters; raw fixed-scale versus archived engineered dynamics; LayerNorm versus source convolution/BatchNorm stems; cumulative versus direct position decoding. | The shared-loss comparison changes several mechanisms together. It cannot isolate recurrence, spatial fusion, capacity or normalization. |
| Unmatched author data/training | Historical stages, exact original blocks/scalers, loss details, optimizer/stage settings and final ensemble are not recovered as a whole. | Fidelity remains incomplete. Their absence does not establish that historical data or optimizer choice causes the local deficit. |
| Speculation needing controls | Selective neighbor interaction, stronger normalization/capacity or more passes may help. | Research hypotheses only; no causal attribution or author score reproduction. |

The spatial operator in [nfl_recurrent_delta.py](../src/nfl_recurrent_delta.py:41)
is `context_i = (sum_j z_j - z_i)/(number_of_other_valid_players)` at each
observed frame. Each target excludes itself, so contexts are not literally
identical across targets. However, **neighbor contributions have equal weights
before the target-dependent GRUCell gate**. A relevant receiver's encoded
signal can be diluted among many other players; neighbor identity, geometry
and distribution are available only insofar as their aggregate retains them.
For a fixed target state, neighbor states `{(2,0),(-2,0)}` and
`{(0,2),(0,-2)}` give the same mean and hence the same fusion input. This proves
non-injectivity at the pooling interface, not that those encoded collisions
occur in actual plays or explain 0.083152 yards. Multiple nonlinear blocks can
carry rich information in the aggregate; they cannot make this operator a
learned target-to-neighbor selection rule. There is no query/key spatial
attention, pairwise geometry score or target-specific sparse neighbor pool.

The feature route is also a hybrid. The recurrent default builds ten dynamic
channels: field-centered x/y divided by 25 yards; speed and actual scalar
acceleration divided by 10; mathematical direction/orientation cosine/sine;
ball-minus-player x/y divided by 25. The champion uses archived per-channel
centers/scales for x/y, orientation sine/cosine, ball offsets, **receiver
offsets**, and velocity sine/cosine components. Examples of archived standard
deviations are x/y 23.479941/10.007496 yards, receiver offsets
7.586013/14.293949 yards and velocity components 2.296241/2.399019 yards/s.
The raw route omits explicit receiver-relative dynamics while adding speed,
direction and scalar acceleration. Changing `feature_source='common'` changes
feature content and scale together; it is not a pure normalization control.

Both routes retain the same **twelve archived static features**: role one-hot,
normalized requested horizon, frame shift, normalized passer coordinates,
ball landing coordinates and last player coordinates. Static normalization
differs from the new raw dynamic scales; it is not an all-raw author feature
pipeline. LayerNorm after projections does not imply equivalence to archived
input normalization or the champion's BatchNorm stems. Archived scaler fitting
provenance is unknown; no leakage defect is demonstrated here.

The incremental decoder is internally consistent on static inspection:
`mean_t = (cumsum(increment_yards)_t - target_mean)/target_std`; accumulation
uses FP32 under FP16 autocast, and the caller applies
`last_position + mean_t*target_std + target_mean`, then restores left-play
coordinates. The center appears **once**, not once per increment. Archived
displacement mean is `(2.486389003368,-0.000333803487)` yards and standard
deviation is `(3.991773304846,3.728388769750)` yards. Future frame 1 includes
the first increment. Future recurrence processes latent forecast states, not
ground-truth previous coordinates or a coordinate-feedback loop.

The Huber objective scores the **cumulative position**, not the increments:
`sum(mask*exp(-0.03*(frame_id-1))*Huber_0.5(error_yards))/(2*sum(mask))`.
Time weight is 1 at frame 1 and 0.394554 at frame 32; the unweighted denominator
is intentional and differs from a weighted-mean denominator. Evaluation uses
unweighted squared error. Both models share this objective mismatch, so it
does not independently explain their difference. An increment affects all
later cumulative predictions and their gradients; correlated increment errors
can accumulate, but a cumulative head can also represent any displacement
sequence via differences. Horizon growth alone cannot establish decoder
failure. Under position-only Huber the variance and auxiliary heads are not
supervised; their presence is interface compatibility, not reproduced author
auxiliary supervision or usable uncertainty calibration.

The [second reconstruction note](second_place_reconstruction.md),
[source-availability review](leading_source_round2.md), and
[fourth](target_interaction_reconstruction.md)/[fifth diagram note](fifth_place_reconstruction.md)
make fidelity reviewable: the second model preserves selected recurrence/raw
input/delta ideas but **does not recover the original source-spatiotemporal
block sequence**, learned target-specific neighbor selection, historical
pretraining/fine-tuning stages, disclosed robust-loss/Muon/ensemble recipe as
a whole. The fifth note preserves a supplied diagram's temporal/player block
counts while explicitly reconstructing unknown squeezeFormer internals. Those
blocks cannot be attributed to the second author. The fourth module already
provides per-player GRUs followed by per-frame spatial attention and learned
target pooling; the fifth provides historical/future player attention and
recurrent cumulative decoding. These are useful existing control components,
not recovered second-author source.

The prioritized **five-control plan** below is specification only; this thread
implements or trains none of it. Every prospective contrast retains the exact
split/full raw keys, one shared primary objective, augmentation, selection rule
and optimizer-update budget, and records module/scaler/source hashes, actual
parameter counts, passes, EMA/live curves and role/horizon/tail/game uncertainty.
Use paired seeds 0/1/2 for claims beyond this single-seed diagnostic.

1. **Freeze a same-split source anchor and fidelity ledger.** Retain the
   completed champion physical-Huber checkpoint as the local matched-objective
   anchor. Separately use archived chack3 v13 plus the existing
   `train_champion_reference.py` runner for a source-defined numerical anchor
   on weeks 1–16/17–18, with explicitly counted actual passes. Its source
   Gaussian/auxiliary recipe must stay labeled separately from physical Huber.
   Record each disclosed mechanism as source-backed, reconstructed or absent;
   record original-second code/score as unavailable. If a continuation is
   needed, predeclare an equal total budget for both models and save live plus
   EMA curves; do not choose extension length by chasing validation minima.

2. **Replace the mean-neighbor bottleneck using existing recurrent/spatial
   attention components.** The closest existing full scaffold is fourth's
   `TargetInteractionModel` with `ball_node=False`, `sparse_pool=False`, full
   horizon 48 and depth 2. It retains GRU temporal history and per-frame
   learned player attention; it remains a bundled scaffold comparison because
   its motion inputs, final pool and convolutional decoder differ. For causal
   attribution, specify a narrow reuse of fourth's `_TemporalSpatialBlock`
   inside the same two-block recurrent encoder, keeping raw/static inputs and
   future GRU decoder fixed, with matched-capacity mean-fusion control. Add
   final target-specific pooling only as a separately paired switch. Do not
   bundle ball nodes, sparse pooling, depth increases, rotary encoding or new
   data into the first spatial-attention contrast.

3. **Pair direct and cumulative displacement decoding.** Within one fixed
   recurrent/spatial backbone, head size and initialization, compare physical
   `displacement_t=u_t` with `displacement_t=sum_{k<=t}u_k`. Normalize after
   displacement construction in both, with the target center subtracted once;
   keep physical position Huber, every forecast key and all recurrent layers
   unchanged. The current `decoder='linear'` switch still accumulates and
   therefore does not implement this contrast. Reuse fourth/fifth incremental
   conversion logic as reference instead of adding a new broad decoder.

4. **Match capacity and separately match feature normalization.** First use
   the recurrent model's existing `hidden_dim` and `feature_source` controls
   for width128/256 × raw/common diagnostic runs; label feature-source changes
   as content-plus-scaling changes. Width256 alone will not match champion's
   5,005,452 parameters. Predeclare an actual-parameter tolerance (5%) using
   existing widths/depths and report step cost. For a pure normalization pair,
   keep the exact ten raw channels and twelve static channels, then compare
   current fixed scales against means/standard deviations fitted only on
   training weeks and frozen for validation. Keep model LayerNorm/BatchNorm
   policy fixed within each pair; compare that policy separately if necessary.

5. **Add historical data as a separate stage after selecting a current-data
   backbone.** Let the historical-data owner establish source, release/landing
   alignment, missing-field handling and split decontamination. Compare
   current-data-only against historical pretraining followed by identical
   current-data fine-tuning; add a current-data-only control with the same
   total update count. Pseudo-labels, optimizer substitutions and ensembling
   remain separate factors. The exact second-author historical source/stages
   remain unknown, so an experiment must name its actual dataset rather than
   claim author reproduction. No acquisition or historical processing belongs
   to this audit.

The strongest conclusion is that the measured local deficit is real and
broad, while fidelity is incomplete and causal attribution remains open.
The saved evidence prioritizes spatial interaction, decoder parameterization
and capacity/normalization controls. It does not establish an optimizer/data
explanation, prove undertraining, recover missing author code or compare either
model with an official leaderboard score. Reused temporal validation and one
training seed limit generalization claims.
