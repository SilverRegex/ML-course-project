# Completed leading-method comparison and next design

Completed evidence, 2026-11-25. The common champion has the lowest single-model
validation RMSE. Target-specific interaction is close overall, improves the
slice beyond two seconds, and complements the champion in a fixed equal blend,
but its measured batch-one forward latency is 2.64 times higher. These results
motivate retaining the efficient temporal CNN and testing **one late sparse
target-context pool**. They do not establish that this new design will improve
accuracy or speed: no new-method score or benchmark is available.

## Conditions and reconstruction scope

The [common protocol](leading_methods_protocol.md) governs all four runs: seed
0, 120 complete training passes, batch 64, constant-rate RAdam at 0.0005 with
decoupled weight decay 0.0001, gradient norm cap 200, CUDA FP16 autocast and EMA
decay 0.9995 after pass 30. Training uses weeks 1–16, 12,544 retained plays and
498,849 original target rows, after the five documented champion exclusions.
Validation retains all 1,559 plays, 32 games and **62,758 raw target rows** from
weeks 17–18. Checkpoints were selected on this validation set. All four runs
completed 120 passes; selected EMA passes are listed below.

Inputs use the checksum-pinned champion version-13 feature/target scales,
20-frame history, 48-frame forecast capacity, and common frame-shift, rotation,
reflection and translation augmentations. The archived statistics have unknown
fitting provenance and are not claimed to be training-only estimates. Every
architecture uses `0.2*primary GNLL + 0.8*auxiliary GNLL`, independently averaged
over valid coordinates, with `softplus(raw_variance)+0.001`. Auxiliary heads
predict standardized first/second x/y frame differences. The metric is
`sqrt(sum((pred_x-x)^2+(pred_y-y)^2)/(2*N))` in original yards, independently
rescored against keyed raw float64 labels; all models cover the same full keys.

| Architecture and source correspondence | What this experiment tests |
|---|---|
| [Champion](../src/nfl_champion.py), adapted from [chack3 v13](https://www.kaggle.com/code/chack3/nfl2026-1st-place-train) | Original temporal CNN/player Transformer architecture under the common runner; not the winning ensemble or its complete numerical training schedule. |
| [Target interaction](target_interaction_reconstruction.md), inspired by [Takoi's fourth-place writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814) | Four GRU/player-attention pairs, ball node, final target-dependent Entmax pooling and cumulative increments. Complete author code is unavailable. |
| [Coarse-to-fine](coarse_to_fine_reconstruction.md), inspired by [WOOSUNG YOON's final-23rd writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/gru-solution) | Gated relative-neighbor context and anchored trajectory refinements. The common GNLL replaces the described Cauchy/velocity objectives; no source sampling is reproduced. |
| [Spatiotemporal](spatiotemporal_reconstruction.md), informed by [epsilon's nineteenth-place inference code](https://www.kaggle.com/code/epsilonnnnnnn/nfl-final) | Alternating time/player attention, physical biases and time-as-channel trajectory convolution; parallel player decoding replaces source slot-zero selection. No source test-time training or ensemble. |

These are reconstructed recipes, not reproductions of the authors' winning
scores. The [source findings](public_solution_findings.md) and
[availability review](leading_source_availability.md) delimit the evidence.

## Accuracy, capacity and measured forward cost

Accuracy below uses the full common validation set and conditions above.
Latency is a separate completed-checkpoint benchmark on **NVIDIA A800-SXM4-80GB,
PyTorch 2.6.0+cu124**, FP32 evaluation with autocast/TF32 disabled, deterministic
math attention and batch one. It uses the first 143 numerically sorted
validation plays, two warmups per play and five repeats, or 715 timed calls per
model. All four heads are computed in the common 22-player/20-history/48-forecast
padded layout. Medians pool the timed calls; CUDA is synchronized around each
forward. Transfers, loading, preprocessing, output copies and coordinate
reconstruction are excluded. See the [benchmark definitions](leading_benchmark.md).

| Model | RMSE, yards | Difference from champion | Parameters | Selected EMA pass | Median forward, ms | Latency / champion |
|---|---:|---:|---:|---:|---:|---:|
| Champion | **0.481964** | 0 | 5,005,452 | 114 | **5.730** | 1.00 |
| Target interaction | 0.484613 | +0.002649 | 1,400,109 | 113 | 15.137 | 2.64 |
| Coarse-to-fine | 0.519209 | +0.037245 | 481,854 | 114 | 8.990 | 1.57 |
| Spatiotemporal | 0.524248 | +0.042283 | 818,916 | 113 | 10.619 | 1.85 |

The champion is larger yet faster in this benchmark. Parameter count alone
does not predict latency: recurrent stages, repeated attention, masking,
tensor layout and execution overhead matter. The benchmark measures forward
latency, not training throughput or end-to-end serving. Its deterministic
first-play sample, five repeats and shared-server conditions do not provide a
hardware-variability confidence interval or a population-wide latency estimate.

Capacity is a confound: the champion retains width 256; alternatives use width
128 with different depths and decoders. Lower errors here cannot be attributed
solely to convolution, sparsity or any individual mechanism. Coarse-to-fine and
spatiotemporal underperform under these recipes; this does not disprove their
source methods or demonstrate that their underlying ideas are ineffective.

## Target-specific advantages and their limits

For forecast frames **21 onward**, more than two seconds after the observation
boundary, pooled RMSE over the same **2,498 rows** is **1.542857** for target
interaction versus **1.566171** for champion: a 0.023314-yard improvement in
this slice. There is no slice-specific confidence interval here. Overall role
errors still favor champion: Defensive Coverage, 44,792 rows, is 0.530119 versus
target's 0.533041; Targeted Receiver, 17,966 rows, is 0.332839 versus 0.334635.
The long-horizon advantage is therefore a focused diagnostic, not universal
role superiority or proof that sparse pooling caused it.

The fixed original-coordinate blend `0.5*champion + 0.5*target` yields
**0.476486 yards**, improving on the better constituent by **0.005479 yards
(1.14%)**. No blend weights were fitted. The paired whole-game 95% percentile
interval for that improvement is **[+0.000225, +0.011964] yards**, from 2,000
resamples of 32 games with bootstrap seed 0. The champion-versus-target
single-model advantage of 0.002649 yards has interval
**[-0.009912, +0.012359]** and is not resolved by this game bootstrap.

Champion/target flattened coordinate residual correlation is **0.944089**:
errors are highly correlated, although differences still benefit this blend.
The champion blends with coarse-to-fine or spatiotemporal instead worsen its
score to 0.491506 and 0.491793. Thus adding any different architecture is not
automatically useful. Blend improvement motivates studying complementary
target-conditioned behavior; it does not show that one combined network will
inherit the improvement, and the blend's inference cost was not benchmarked.

Error is concentrated. Each model's own worst **5% of rows**, 3,138 rows ranked
by x/y squared-error sum, contribute **73.21%** of champion's total squared
error and **71.00%** of target's. These are model-specific selections and
fractions of different totals, not the same five rows or proof that absolute
tail error is reduced. Whole-game and role/horizon diagnostics should guide
interventions rather than relying on the overall mean alone.

The game intervals condition on these selected checkpoints. They capture
validation-game resampling, **not training-seed uncertainty**, and do not correct
checkpoint selection, repeated validation inspection or multiple pair
comparisons. Weeks 17–18 are an already-used selection set. Additional seeds
and independent grouped validation are needed before a stable generalization
claim. Official private scores and these temporal-validation scores are
different evaluations and must not be compared as interchangeable results.

## Rationale for the next simple architecture

The authorized worker is implementing an efficient champion temporal CNN with
**one late sparse target-context pool**, ball context and a zero-valued null
option, followed by a direct trajectory decoder by default. Each target uses
its own compressed temporal state as query; histories are encoded once per
play. The null option permits no useful neighbor contribution, while the
officially supplied ball landing point remains context rather than an imposed
player endpoint. This is a design hypothesis, with **no measured new-method
RMSE, latency or parameter count in these records**.

The intent is to preserve the CNN's favorable observed accuracy/forward cost
and test target-dependent selection without four repeated GRU/spatial passes.
Elegance here means a **single late pool**, compact pair geometry rather than
hidden-width target-by-neighbor tensors, explicit padding masks, permutation
equivariance, and no unnecessary hierarchy or repeated context stages. The
current target model's final Entmax pool is preceded by dense spatial passes;
this comparison does not isolate which stage supplies complementarity. A
single late pool must demonstrate that it retains enough interaction history.

Required one-factor controls are no late context versus late context, sparse
versus softmax pooling with the same scores/eligible nodes, null option enabled
versus disabled, ball-node access versus the declared existing ball-feature
route, and direct versus cumulative decoding. Keep the temporal encoder,
feature availability, loss, augmentation, training/EMA budget and capacity
explicit. A ball-route comparison must not silently become a no-ball
experiment. A cumulative control must sum uncentered physical increments and
normalize displacement once. Do not bundle new Cauchy loss, velocity penalties,
sampling or adaptive uncertainty into the first architecture comparison.

Forward may use only observed history, allowed metadata and the given landing
point; future labels and supervision masks remain outside the model. Raw NFL
headings are clockwise from +y, giving `(sin(theta),cos(theta))` x/y vectors;
the common adapter already supplies canonical mathematical x/y vectors. Mask
padding before geometry arithmetic and transform physical geometry with all
augmentations. Player permutation must permute outputs, but rotation
equivariance is not guaranteed by ordinary latent projections or sparse pooling.

## Records and plots

The [complete comparison JSON](../research/leading_methods/comparison/comparison.json)
retains provenance, raw-label checks, conditions and tails. The
[model table](../research/leading_methods/comparison/models.csv),
[horizon table](../research/leading_methods/comparison/horizon.csv),
[role table](../research/leading_methods/comparison/roles.csv),
[pairs](../research/leading_methods/comparison/pairs.csv) and
[bootstrap intervals](../research/leading_methods/comparison/bootstrap.csv)
support the numbers above; definitions are in
[leading_analysis_metrics.md](leading_analysis_metrics.md).

Completed GPU evidence is in
[benchmark metrics](../research/leading_methods/benchmark_complete_20261125/metrics.json),
[comparison](../research/leading_methods/benchmark_complete_20261125/comparison.csv)
and [per-play timings](../research/leading_methods/benchmark_complete_20261125/timings.csv).
The analysis JSON predates this separate benchmark; use these completed
benchmark records for latency rather than its earlier `not_measured` field.

Plots: [accuracy and capacity](../research/leading_methods/comparison/figures/accuracy_and_capacity.png)
([PDF](../research/leading_methods/comparison/figures/accuracy_and_capacity.pdf));
[complete learning curves](../research/leading_methods/comparison/figures/learning_curves.png)
([PDF](../research/leading_methods/comparison/figures/learning_curves.pdf)).
The broader [architecture hypotheses](original_method_hypotheses.md) remain
untested alternatives; this result note adds no experiment or implementation.
