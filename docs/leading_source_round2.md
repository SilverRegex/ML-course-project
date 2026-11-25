# Leading NFL source search, round two

Snapshot: 2026-11-25. This bounded search used configured authenticated Kaggle
access without reading tokens or printing configuration. No notebook was
executed, no training was launched, and only this note and
`research/leading_sources/round2/` were written. The earlier
[availability note](leading_source_availability.md) remains the first-round
record; the additional coverage below materially extends its filtered queries.

## Checkpoint status for the first five solutions

**No complete original executable for final 2nd, 3rd, 4th, or 5th was verified.**
The current implementations of those ideas remain reconstructions from
writeups. Public accessibility of an unrelated author notebook, or a community
decoder with similar vocabulary, does not change that classification.

| Final solution | New unfiltered author coverage | Result / source status |
|---|---|---|
| 1st, ohkawa3 / `chack3` | Positive control: 8 public notebooks, including both NFL sources | Existing original training v13 and inference v21 are already archived; not downloaded again. Training source is a published subset, not the full winning ensemble. |
| 2nd, `yuanzhezhou` | 16 notebooks | No NFL pipeline identified. Generic names such as `pretr` and `simple-post-process` have 2022 run dates and occur with earlier competition notebooks; neither establishes NFL provenance. |
| 3rd, NoFreeLunch | `hengzheng`: 69; `quincyqiang`: 25; `wisley1024`: 0; `sayoulala`: 8 | Two ambiguous recent `hengzheng/ntl-*` notebooks were pulled and statically rejected: metadata and source identify **Name That LLM**. No NoFreeLunch NFL executable found. |
| 4th, Takoi / `takoihiraokazu` | 66 notebooks | No NFL source identified. Generic `ex001-lstm`, `ex002-transformer`, and `final-sub1` entries have 2021 run dates; do not attribute them to this solution. |
| 5th, T0m / `tomyanabe` | 7 notebooks | Listed notebooks concern earlier text/classification/Foursquare work. No author NFL decoder, RoPE or Muon executable found. |

All author calls used `kernels_list(user=handle, page=1, page_size=100)` with
**no search filter**. Every returned count was below 100. This enumerated the
first public result page exposed by each query; it does not establish access
to private notebooks, alternate accounts, or an exhaustive historical archive.
The champion control confirms that known public NFL sources are returned.

## Competition queries and candidate pulls

Authenticated searches constrained to
`nfl-big-data-bowl-2026-prediction` returned these counts:

| Query | Results | Interpretation |
|---|---:|---|
| `2nd` | 11 | Includes the already archived Pankaj baseline lineage; no final-second author source identified. |
| `3rd` | 4 | Includes `yunsuxiaozi`'s archived champion-lineage copies, not NoFreeLunch's final-third source. |
| `4th` | 0 | No matches. |
| `5th` | 1 | `aaronfalloon/nfl-lstm-seq2seq`; its “5th” text is a callback comment about **every fifth epoch**, not a placing. |
| `NoFreeLunch` | 0 | No matches. |
| `T0m` | 0 | No matches. |
| `Muon` | 0 | No matches. |
| `RoPE` | 1 | Already archived `epsilonnnnnnn/nfl-final`; final-19th inference source, not T0m. |
| `decoder` | 19 | Includes community implementations and existing archives; no requested-author pipeline identified. |
| No text filter, sorted by votes | 100 | Bounded first page, not exhaustive competition enumeration. No requested-author executable established. |

Four source candidates were pulled through the authenticated SDK `get_kernel`
operation used internally by `kernels_pull`. Only source and metadata were
saved. Original notebook bytes are preserved as deterministic `.ipynb.gz`,
with a separate code-cell extract for static reading. Full versions, source
and archive hashes, metadata hashes, dependencies and snippets are stored in
each candidate's `provenance.json` under the
[round-two archive](../research/leading_sources/round2/).

| Candidate | Version | Static result | License |
|---|---:|---|---|
| [hengzheng/ntl-684-fork-native-0-45](https://www.kaggle.com/code/hengzheng/ntl-684-fork-native-0-45) | 1 | Source line 48 and competition metadata identify `name-that-llm`; rejected for NFL. | Unknown; absent from obtained SDK metadata. |
| [hengzheng/ntl-684-fork-native-cent-0](https://www.kaggle.com/code/hengzheng/ntl-684-fork-native-cent-0) | 1 | Same non-NFL competition; rejected. | Unknown. |
| [aaronfalloon/nfl-lstm-seq2seq](https://www.kaggle.com/code/aaronfalloon/nfl-lstm-seq2seq) | 45 | Genuine NFL TensorFlow LSTM source, but not a top-five author pipeline. No T0m attribution, RoPE, or Muon found in static extract. | Unknown. |
| [atl132/nfl26-sttransformer-pipeline](https://www.kaggle.com/code/atl132/nfl26-sttransformer-pipeline) | 1 | Genuine community NFL Transformer pipeline with model/training definitions; no NoFreeLunch or T0m author attribution found. | Unknown. |

The candidate originals are vendored research material. Do not run their
installation commands or training cells as part of this source search. Unknown
license is retained explicitly; no license is inferred from Kaggle hosting.

## GitHub identity follow-up

An author-posted [Kaggle discussion](https://www.kaggle.com/c/wsdm-cup-multilingual-chatbot-arena/discussion/554766)
links `sayoulala` to
[shyoulala/LMSYS_BlackPearl](https://github.com/shyoulala/LMSYS_BlackPearl).
That establishes an identity lead from a different competition, not an NFL
pipeline. The anonymous official GitHub request
`https://api.github.com/users/shyoulala/repos?per_page=100&type=owner`
succeeded and returned 24 public repositories; no NFL repository was identified
by name or description. Direct Kaggle profile HTML for `quincyqiang`,
`hengzheng`, and `wisley1024` returned HTTP 200 shells without visible GitHub
links, so no alternate identities were guessed. Exact requests and response
hashes are in
[github_identity_checks.json](../research/leading_sources/round2/github_identity_checks.json).
Repository-name inspection is bounded discovery, not a source audit of all
24 unrelated repositories.

## Useful static references for implementation workers

These are community references, **not newly discovered original top-five
implementations**:

- TensorFlow LSTM decoder construction: [Aaron source](../research/leading_sources/round2/vendored/aaronfalloon/nfl-lstm-seq2seq/source.py:334).
  The `TimeDistributed(Dense(2))` output is not evidence for T0m's recurrent
  delta/RoPE decoder. The false “5th” match is at line 365.
- Transformer model and decoder: [community source](../research/leading_sources/round2/vendored/atl132/nfl26-sttransformer-pipeline/source.py:816),
  with decoder layer construction at line 879 and `train_model` at line 1071.
  Static presence of these definitions does not verify training reproducibility
  or the team's final recipe; its `TemporalHuber` requires a separate audit
  before reuse.

For first-five priority, retain the published champion subset as the original
source anchor, compare the existing second/third/fourth reconstructions under
the common protocol, and treat the fifth decoder as a writeup-inspired design
unless author source appears. Prefer controlled recurrent encoding and
target-specific ball/player context tests before external-data pretraining and
pseudo-labels. Exact historical-data construction, normalization, loss
reduction, optimization, checkpoint selection and blending remain missing
for the unavailable author pipelines.

## Static audit: v13 passer indexing

The pasted orientation-index bug claim does **not** apply to the archived
original `chack3` training v13. No source execution was needed to establish the
indexing chain:

```python
# Original source lines 59–60 define the feature indexes.
src_feat_names = ["x", "y", "s", "a", "dir", "o"]
src_feat_idx = {name: i for i, name in enumerate(src_feat_names)}

# Line 588: keep every historical frame, and select only x/y columns.
passer_xy = i_data[passer_idx][:, [src_feat_idx["x"], src_feat_idx["y"]]]

# Line 669: select the last frame of that two-column history.
passer_last_xy = passer_xy[-1]
# Line 677 writes its normalized two coordinates to static columns 6:8.
```

Thus `passer_xy` has shape `[history_frames, 2]`; `[-1]` selects a **frame**,
returning `[x, y]`. Orientation column `o`, index 5, was already excluded.
The selected position follows the enabled history shift and geometry
augmentations. The relevant extraction is line **588**, not line 575.
See [original extraction](../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:588)
and [last-frame selection](../research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py:669).

The archived community copy differs: [line 516](../research/public_solutions/code/yunsuxiaozi/nfl2026-public-3rd-train-6/source.py:516)
sets `passer_xy = i_data[passer_idx, -1]`, a six-feature final-frame vector;
its line 578 then takes `passer_xy[-1]`, selecting orientation. That is a bug
in the community copy and is not evidence against original v13. This confirms
the prior findings without changing or executing either source.
