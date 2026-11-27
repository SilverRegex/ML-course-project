# Does Big Data Bowl 2026 Analytics add post-pass player tracks?

**The verified public Analytics-track project copy adds zero post-pass tracks on retained 2023 weeks 1–16.** Its 16 input files and 16 output files have exactly the same Git blob hashes and byte lengths as our checksum-pinned Prediction CSVs. A player/frame join across all 12,544 retained plays found 498,849 future rows for requested players and zero for the 113,083 unrequested player/play tracks. The evidence establishes identity for these complete weekly files. Direct verification of the full organizer archive remains open. [File hashes, schemas and role counts](result.json) · [Public Git inventory at the audited commit](https://github.com/colettak16/AWSxNFL-Big-Data-Bowl/tree/a08c29fdceeae973eee0c151f4014cc2e3cd066a/data)

| Role and request status | Player/play tracks | Post-pass player/frame rows |
|---|---:|---:|
| Targeted receiver, requested | 12,544 | 142,203 |
| Defensive coverage, requested | 28,437 | 356,646 |
| Defensive coverage, unrequested | 55,474 | 0 |
| Other route runner, unrequested | 45,065 | 0 |
| Passer, unrequested | 12,544 | 0 |

Across 240 training games, every output `(game_id, play_id, nfl_id, frame_id)` is unique and joins to a requested input player. Every requested track has every frame from 1 through its supplied horizon. Week one alone has 817 retained plays and 31,258 future rows for 2,665 requested tracks. Its 7,400 unrequested tracks have zero future rows. Week one's `output_2023_w01.csv` has SHA-256 `b900eaf750f3189ea78b7785f317529fdb8e020ded614b8fc35d3b1d85de2136` and Git blob ID `2ee9f703d3d38da53a3d0f144dbb2b7f6e9f0f06`. Both coordinate values and row order are part of the hashed bytes. [Per-week evidence](result.json)

## Provenance and access

NFL Football Operations links to the official Analytics winners. The public project identifies itself as an entrant in the University Track, describes its files as supplied through the competition, and names `train/input_2023_wNN.csv`, `train/output_2023_wNN.csv` and `supplementary_data.csv`. Independently, a second participant explicitly names the official **Analytics** competition and documents the same layout. Only the first project supplied the public Git inventory used to verify contents. Participant attribution cannot certify that the organizer archive has no other files. [NFL organizer page](https://operations.nfl.com/platforms-initiatives/innovation/big-data-bowl/) · [Entrant and track](https://github.com/colettak16/AWSxNFL-Big-Data-Bowl/blob/a08c29fdceeae973eee0c151f4014cc2e3cd066a/index.qmd) · [Participant data description](https://github.com/colettak16/AWSxNFL-Big-Data-Bowl/blob/a08c29fdceeae973eee0c151f4014cc2e3cd066a/data.qmd) · [Independent Analytics attribution](https://github.com/SIAMSADMAN01/nfl_big_data_bowl_2026/blob/aa030b8b90d276767aed3b89ffffdbe7a6906112/README.md)

The verified input schema has 23 columns, including role, `player_to_predict`, tracking motion, release-time request length and landing location. The output schema contains `game_id`, `play_id`, `nfl_id`, `frame_id`, `x`, `y`. The separate `supplementary_data.csv` appears in the public file inventory at 7,763,752 bytes. The participant describes it as one row per play with fields including formation, score and play outcome. Its contents and license were not inspected. That description gives no evidence for player/frame trajectories. [Public data description](https://colettak16.github.io/AWSxNFL-Big-Data-Bowl/data.html) · [Git inventory](public_tree.json)

Anonymous requests to the official Kaggle listing, data page, single week-one output URL and rules page returned HTTP 404 with empty bodies in this environment. The public NFL Football Operations Big Data Bowl repository's complete tree has one tracking CSV, for game `2017090700`, and no published 2023 tracking file. This bounded review found no organizer-published source of additional 2023 post-pass tracks. [Official Analytics data page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-analytics/data) · [Organizer repository](https://github.com/nfl-football-ops/Big-Data-Bowl/tree/9ad0b4b2ea36697e29e44e2399512cc1ce70358c) · [HTTP and source receipts](sources.json)

**License.** The Analytics competition’s grant for using any distinct data in Prediction training remains unverified. The rules request returned no text. The organizer repository reports no repository license, and the participant inventory does not establish authority to relicense NFL data. This audit matched public file identifiers against existing local Prediction bytes and retrieved zero remote tracking bytes. Saved remote metadata, documentation and HTTP response bodies together totaled 412,041 bytes. [Official rules URL](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-analytics/rules) · [Access receipt](sources.json)

## Reproduce

The replay reads the saved public Git inventory, the local Prediction cache manifest, the training split and weekly CSVs for weeks 1–16. For each file it computes SHA-256 and Git's SHA-1 of `blob <length>\0` followed by the file bytes. It then joins role and request status to each outcome and compares the requested frame grid. Run from the repository root.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runtime/analytics_context_audit
.venv-neural/bin/python research/analytics_context_audit/audit.py \
  --tree research/analytics_context_audit/public_tree.json > runtime/analytics_context_audit/replay.json
cmp runtime/analytics_context_audit/replay.json research/analytics_context_audit/result.json
```
