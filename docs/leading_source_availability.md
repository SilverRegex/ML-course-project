# Leading NFL source availability

Investigation snapshot: 2026-11-25; bounded search complete. This document owns only this
research note and `research/leading_sources/`. No training or shared source edits
were performed. Rankings identify the requested final solutions and author
writeups; no leaderboard score is asserted here.

## Status for the common comparison round

**No complete original author pipeline was obtained or verified for
the final 2nd, 3rd, 4th, or 5th solutions. Label implementations derived from
their writeups as reconstructions, not exact reproductions.** A diagram,
architecture description, community implementation, inference-only notebook,
or publicly accessible checkpoint is insufficient to establish the original
training pipeline.

| Requested solution | Author evidence / entry point | Current source status |
|---|---|---|
| 2nd, Yuanzhe Zhou | [Author writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/2nd-place-solution); [profile](https://www.kaggle.com/yuanzhezhou) | No matching original complete source in the existing archive; authenticated author search returned zero matches. |
| 3rd, NoFreeLunch | [Team writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/3rd-place-solution); requested handles `hengzheng`, `quincyqiang`, `wisley1024`, `sayoulala` | No complete team pipeline in the archive. The `yunsuxiaozi` “public 3rd” notebooks reproduce the champion's earlier public-third solution, not this team's final-third solution. |
| 4th, Takoi | [Author discussion](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/651814); [author profile](https://www.kaggle.com/takoihiraokazu) | Correct author handle is `takoihiraokazu`. Existing archive contains writeup evidence only; authenticated author search returned zero matches. |
| 5th, T0m | [Author writeup](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/writeups/5th-place-solution); [profile](https://www.kaggle.com/tomyanabe) | Writeup describes recurrent delta decoding, rotary position encoding, Huber/Muon, and two-stage older-data/pseudo-label training. No complete author executable in the archive. |

The prior [findings](public_solution_findings.md) and
[archive manifest](../research/public_solutions/manifest.json) are the starting
evidence. Existing notebooks are referenced rather than downloaded again.
Machine-readable investigation status is in
[availability.json](../research/leading_sources/availability.json).

## Access evidence and interpretation

Anonymous direct requests to the four writeup/discussion URLs returned HTTP 200
but only the React HTML shell. A search index exposes some writeup content and
confirms Takoi's profile handle. The legacy endpoint
`https://www.kaggle.com/api/v1/kernels/list?user=yuanzhezhou&pageSize=100`
returned HTTP 401. That was the initial anonymous attempt, not the final access
status. After explicit user authorization, configured authentication through
`kaggle.api` succeeded. The SDK handled authentication; the token file and
configuration values were never inspected or printed.

The exact authenticated operation was:

```python
# Executed with .venv-neural/bin/python and Kaggle package 2.2.5.
import kaggle
kaggle.api.kernels_list(user=handle, search="nfl", page=1, page_size=100)
```

All seven calls succeeded: `yuanzhezhou`, `hengzheng`, `quincyqiang`,
`wisley1024`, `sayoulala`, `takoihiraokazu`, and `tomyanabe`. Each returned
zero notebooks. No candidate reference was obtained, so no authenticated pull
was performed. These are successful queries with no matching results, not
authentication failures. Search scope was one author-specific `nfl` query per
handle, not exhaustive enumeration of every notebook under every possible
account. Evidence is saved in
[authenticated_kernel_searches.json](../research/leading_sources/authenticated_kernel_searches.json).

Anonymous GitHub author-filter repository searches for `hengzheng` and
`tomyanabe` succeeded with zero matches. Searches using the other five Kaggle
handles as GitHub usernames returned HTTP 422; those handles cannot be treated
as verified GitHub identities. An initial `nfl 2026 yuanzhe` query also returned
zero repositories. Exact URLs, response hashes where available, and statuses
are in [author_searches.json](../research/leading_sources/github/author_searches.json).
Generic competition-title results and solution catalogs provided no verified
author executable and were not downloaded as source. Brave search returned
HTTP 429 once; this did not prevent the authenticated Kaggle checks.

No new foreign source was downloaded or executed. Therefore executable URL,
source version, source hash and source license remain explicitly null for all
four requested solutions in the availability record. A public writeup does
not establish a code license. The saved evidence files have recorded byte
hashes; these are evidence-artifact hashes, not hashes of an author pipeline.
The existing champion archive remains referenced by its manifest without
duplication. Source availability elsewhere is not disproved by this search.

## First-round recommendation and implementation gaps

1. Keep the source-faithful published champion subset as the anchor. Separate
   its source and numerical protocol from the controlled local adaptation and
   from the champion's full winning ensemble.
2. Compare the already implemented recurrent/attention reconstructions under
   the parent's common split, forecast keys, optimizer-update budget and metric.
   Useful contrasts are recurrent history encoding and target-specific player
   interaction versus the champion's temporal convolutions and player attention.
3. Next isolate Takoi's ball node and sparse target-specific pooling. These
   offer an explicit way for defenders to select relevant context; the writeup
   does not fully specify the executable or sparse-pooling configuration.
4. Treat older-data pretraining and pseudo-labeling as later, separate factors.
   The final-third description uses 2018 tracking from the 2021 competition;
   the fifth-place description uses the older 2023 competition. These are
   different data sources, and neither is established by the current source
   archive. Dataset alignment, ball-coordinate imputation, pseudo-label
   generation, checkpoint selection and ensemble recipes remain unresolved.

| Reconstruction | Useful contrast with the champion | Missing details for an exact source reproduction |
|---|---|---|
| Second-place recurrent solution | Recurrent history encoding and temporal robust loss provide a different temporal inductive bias from convolutions. | Exact layers, loss weighting, optimizer and regularization settings, historical-data construction, and final ensemble source were not obtained. A defect in a public baseline lineage is not proof of the author's final loss implementation. |
| Third-place NoFreeLunch | Spatio-temporal attention, an interaction path and multiple auxiliary objectives can test richer temporal/player coupling. | Exact network, masks/reordering, three auxiliary objective definitions and reductions, 2018 pretraining construction, fine-tuning schedule, checkpoints and blending code were not obtained. |
| Fourth-place Takoi | Four temporal-GRU/player-Transformer blocks, a ball node and target-specific Entmax pooling can select context relevant to each defender. | Entmax parameters, target sampling, feature normalization, loss mixtures and training schedule remain underspecified. The author's 34-frame output with last-position repetition and four-way reflection inference differ from a 48-frame common-round model. |
| Fifth-place T0m | Recurrent frame-delta decoding with rotary future-frame encoding and Huber/Muon offers a useful decoder/optimization comparison. | Full architecture dimensions, Muon configuration, older-data ball-coordinate imputation, pseudo-label generation/filtering, stage schedules and ensemble source were not obtained. |

For the already launched common round, keep the current implementations and
their recorded conditions, and call them writeup-based reconstructions. For
the first follow-up research round, prioritize recurrent temporal encoding and
target-specific context selection on current data before adding external-data
pretraining. Then design an original model by isolating a ball-context gate or
ball node and comparing it with the champion under the same forecast keys and
update budget. Treat that as a new design experiment rather than another
author-source reproduction. No change to the parent's active jobs is proposed.

These are research priorities, not claims that one architecture outperforms
another. Until original code is obtained and its data and training schedule are
matched, the first round measures the parent's implementations of published
ideas rather than reproducing the authors' final submissions.
