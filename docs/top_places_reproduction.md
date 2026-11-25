# First-five reconstruction priority

The next phase prioritizes publicly available author code and the user's
solution writeups/architecture diagrams before designing a new combined model.
The first four common-recipe experiments are complete; see
[results](leading_methods_results.md). The selective late-context model is
implemented and smoke-checked, but its full training is deferred.

## Responsibilities and evidence

| Owner | Bounded task | Main files |
|---|---|---|
| Recurrent-model worker | Second-place raw/simple input, recurrent history/spatial fusion, physical cumulative frame deltas | `src/nfl_recurrent_delta.py`, dedicated tests and reconstruction note |
| Dual-path worker | Final-third diagram, separate interaction/main encoders, input pairs/endpoints/dense input-to-future supervision | `src/nfl_dual_auxiliary.py`, dedicated tests and reconstruction note |
| Rotary-decoder worker | Fifth-place diagram: four historical temporal/player blocks, two final spatial blocks, future RoPE, parallel two-layer BiLSTM/BiGRU, two future temporal/player blocks | `src/nfl_rope_recurrent.py`, dedicated tests and reconstruction note |
| Source-search worker | Authenticated author listing without an `nfl` filter, competition/method queries and candidate notebook pulls | `research/leading_sources/round2/`, source evidence note |
| Launcher worker | Per-job immutable source records, sustained-idle GPU sharing and resource logs | Launcher and its tests |
| Analysis worker | Dynamic run/reference-root analysis and independent numerical audit | Analyzer and its tests |
| Coordinator | Shared data/objectives, source-inspired training recipes, integration, launch, interpretation and Git history | Adapter, trainer, objective dispatcher, run plans |

The earlier `author + search="nfl"` queries returned no source for final second
through fifth place. That is limited evidence. Round two removes the filter,
uses the known champion as a positive control and searches notebook lineage.
Credentials are consumed by the installed authenticated SDK and never inspected
or printed. Exact versions, hashes and availability/license limits are retained.
The user's images are evidence of structure, not complete hyperparameters or
source licenses. No source is silently substituted between final-third and the
champion's earlier public-third result.

An independent CLI session was also requested for a static champion audit. The
local configured model service returned HTTP 404 and the session failed. Its
prompt and failure log are retained; there is no completed independent finding.
Existing agents continue. The coordinator did not override the model or change
global provider settings.

## Data and measurement

Reuse the verified common cache: training weeks 1–16, 12,544 plays and 498,849
original targets after five known exclusions; validation all weeks 17–18,
1,559 plays, 32 games and 62,758 raw float64 targets. The existing 20-frame
history/48-frame output layout is retained for the initial comparisons, with
diagram 36/64-frame capacities explicitly marked as adaptations. Older
2018/2021/2023 competition datasets, their event alignment, imputed ball landing
coordinates and pseudo-label stages are not part of this initial current-data
round. The current competition's 2023 tracking season is not itself the older
2023 competition edition.

`raw_motion[B,22,20,6]` adds exact canonical x/y, speed, acceleration and
mathematical-degree direction/orientation captured after existing augmentation.
It does not rebuild the cache or change reference dynamic/static normalization.
New models document any fixed physical scales. Source displacement statistics
retain unknown fitting provenance; do not call them training-only estimates.
All models receive only observations and allowed metadata. Future labels and
supervision masks enter loss functions after forward, never the encoder.

Every run uses a new directory, saved command/environment, dependency versions,
Git revision, exact source/data hashes and full keyed predictions. Failed smoke
or launch attempts remain in their own directories. Two-pass small-data smoke
runs establish execution/masks/finite gradients only, with no performance claim.
Full runs use 120 passes, seed 0 and batch 64 unless their plan states otherwise.
Scores are pooled coordinate RMSE in original yards, selected on the already-used
temporal validation set. Do not equate them with grouped out-of-fold or official
private scores. Different feature widths and training recipes are reported.

## Explicit objective comparisons

The completed common baseline used RAdam at 0.0005, weight decay 0.0001,
gradient cap 200, constant rate, EMA 0.9995 after pass 30 and
`0.2*primary GNLL + 0.8*source-normalized motion GNLL`. Preserve this recipe for
an architecture comparison. Add source-inspired counterparts separately:

- **Second/fifth/fourth robust-position counterparts:** Huber threshold 0.5
  yards, `exp(-0.03*t)` applied once, unweighted valid-coordinate denominator,
  no source-motion auxiliary objective. These are declared local settings,
  not verified author numerical constants. The second-place pasted snippet
  multiplies time weights into both loss and mask, creating squared weights;
  the corrected counterpart deliberately avoids that implementation.
- **Final-third multi-task counterpart:** physical position Huber plus
  input-to-later-input, input-to-final-output and dense input-to-future losses,
  task weights 1, 1, 0.1, 0.1. All task masks/counts and dense-head factorizations
  are explicit. AdamW, cosine schedule, clip norm 1 and EMA 0.999 match disclosed
  mechanisms; exact unknown task details remain reconstruction choices. The
  runner can set attention learning rate 0.00005 and other parameters 0.0003;
  identifying full source parameter groups is impossible without original code.
- **Fifth-place EMA counterpart:** decay 0.995 is disclosed. Its Muon optimizer
  and historical-data/pseudo-label stages require a separately documented
  implementation; a run still using RAdam is labelled an adaptation.

FP16 head outputs are cast to FP32 for physical loss and cumulative sums. Target
means are subtracted once after summing uncentered deltas. Auxiliary fields use
their own target units, not the coordinate-displacement scale. Smaller networks,
shared augmentation and optimizer substitutions cannot be hidden inside an
"exact reproduction" label.

## Resources and next evidence

All GPUs are authorized. The shared server currently has externally allocated
memory, with intermittent idle compute. The launcher requires a logged sustained
idle window and minimum free memory before assigning one job per GPU, refreshes
inventory on every assignment and records 15-second snapshots. It does not kill
other users' jobs or assume that an allocation with zero sampled utilization is
permanently idle. Long jobs run with workspace logs; resource changes and stalled
progress produce recorded alerts.

After the complete round, independently rescore every key, compare role/horizon
and difficult-play errors, measure paired whole-game uncertainty and inference
cost, and isolate the components that justify further experiments. Extra seeds
and grouped game validation remain necessary before claiming a stable original
improvement. Do not submit each exploratory checkpoint to Kaggle. A final fit on
all labels and another official submission follow local method selection.
