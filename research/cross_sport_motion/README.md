# Cross-sport motion pretraining feasibility

**A credible source exists for an optional motion-pretraining pilot.** Bassek, Rein, Weber and Memmert published seven complete Bundesliga and 2. Bundesliga matches from 2022–23 with DFL authorization and an explicit **CC BY 4.0 dataset license**. Optical tracking supplies metric player and ball positions at 25 Hz, plus ball height. Events identify the passer, recipient on completed passes, and pass height category. The paper's seven match-frame counts sum to 1,002,644. Five matches feature Fortuna Düsseldorf, so player, team and tactical diversity is limited. No forecasting benefit was measured. [Versioned dataset](https://doi.org/10.6084/m9.figshare.28196177.v1) · [Authors’ methods and match table](https://doi.org/10.1038/s41597-025-04505-y) · [Authors’ authorization statement](https://github.com/spoho-datascience/idsse-data#license)

## Measured pass and coverage

The source manifest lists 21 XML files totaling 2,627,505,889 bytes. I verified the published MD5 of all seven event files and counted **5,833 pass elements, 4,660 completed passes with a recipient, and 997 completed high passes with a recipient**. Crosses are a separate XML event type and were excluded. These counts establish the candidate inventory for a later reconstruction. The raw author-provided event time can be offset from the physical touch. [Match-level event counts](event_inventory.json) · [Versioned file manifest](https://api.figshare.com/v2/articles/28196177/versions/1)

The tracking audit covers only the first 120 seconds of Fortuna Düsseldorf–SSV Jahn Regensburg on 26 August 2022, October or later games excluded from tracking recovery. It contains 3,000 consecutive synchronized samples per entity for all 22 starting players and one ball, on a 105 × 68 m pitch. The tracking file was read in parallel public byte ranges. The metadata and full event XML matched Figshare's MD5. For the partial 348,945,715-byte tracking object, the receipt records server-confirmed total length, exact offsets and SHA-256 of every extracted track. The whole-object MD5 was not recomputed. [Range receipt](sample_receipt.json)

Three `Pass` events had manual timestamps inside the two-minute window, all completed with named recipients. Two were classified high. One met the tracking checks, and the other had no qualifying release near its event time. This window was selected by the match clock and contains a long stoppage. Its one-in-two recovery rate is too small to project onto the 997 candidates. No other match's track completeness or contact timing was verified. [Numerical audit with both candidates](result.json)

| Measured quantity | Selected open-play pass, event 18232100000007 |
|---|---:|
| Release and arrival tracking frames | 10,060 and 10,140 |
| Flight duration and sample count | 3.20 s, 81 inclusive samples |
| Horizontal ball displacement | 47.92 m |
| Ball height at release, apex and arrival | 0.17 m, 9.55 m, 1.81 m |
| Horizontal ball–passer distance at release | 0.69 m |
| Horizontal ball–named-recipient distance at arrival | 0.22 m |
| Receiver–nearest opposing player, release and arrival | 7.16 m and 0.94 m |
| Inferred release relative to the recorded event time | 1.692 s earlier |

The release search uses a ±3 s window around the manual event time, close passer contact, rapid separation and a rising flight. Arrival is the first close approach to the named receiver after release, refined within four frames. The trajectory must stay live, cover at least 8 m horizontally and rise above 1.5 m. The audit screens for intervening low-ball contacts. Distances to bodies are ground-plane distances. These are tracking-based contact estimates, without independent video or exact foot-contact labels. The opposing player was selected from all 11 opponents by proximity to the receiver **at release** and followed under the same ID through arrival. Tactical marking responsibility was unobserved. The derivative CSV retains all 81 frames. [Measured pass](pass_clip.csv) · [Reconstruction logic](audit.py)

## First-party sources and reuse

| Source | Public scale and cadence | Decision |
|---|---|---|
| DFL-authorized Bundesliga release | 7 matches, 25 Hz, 2.628 GB of XML | CC BY 4.0 explicitly covers the dataset. Attribution, the license link and identification of modifications accompany the derivative. The author repository supplies separate visualization code. [Dataset](https://doi.org/10.6084/m9.figshare.28196177.v1) |
| SoccerTrack v2, Scott et al. | 10 university matches, 932 min, 25 fps, 30.7 million player-frame records. The current first-party file listing sums to about 144.85 GB including video, game-state JSON and other assets. | Dataset CC BY 4.0, software MIT. Suitable for coarse player-motion representations. The authors describe the auxiliary ball track as a constant-speed straight-line reconstruction between mostly event-derived anchors. Player coordinates are quantized to about 1.05 × 0.68 m. Independent measured ball-flight supervision is unsupported. [Data license](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA) · [Methods, §4.9](https://arxiv.org/html/2508.01802v2) · [Dataset files](https://huggingface.co/datasets/atomscott/soccertrack-v2/tree/main) |
| SkillCorner Open Data | Inspected first-party revision lists 10 A-League 2024/25 tracking files at 10 Hz. A separate body-pose product has a different cadence. One public Git LFS pointer reports 90,729,279 bytes for match 1874553. | README invites data use with credit. Its MIT file grants rights to software and associated documentation. I could not verify an explicit data-specific permissive grant on those coordinates and stopped at documentation, listings and pointer metadata. [Revision](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) · [License](https://github.com/SkillCorner/opendata/blob/4340d274572876239c154c90bc507a9b3250a656/LICENSE) |

Two larger releases also have material use restrictions. FOOTPASS lists 54 complete matches and gives its annotations a CC BY-NC 4.0 license. PFF FC advertises 64 World Cup games with event and broadcast tracking and requires an access request. I found no first-party permissive dataset license for that competition use. I obtained no match payload from either. [FOOTPASS terms](https://github.com/JeremieOchin/FOOTPASS#license) · [PFF release](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data)

The NFL Big Data Bowl 2026 **Prediction** competition's published Code Requirements allow freely and publicly available external data, including pretrained models, and require submission notebooks to run with internet disabled. The official competition ended January 6, 2026. The separate legal-rules page yielded no readable text in this audit. The competition statement and the source's data license are distinct evidence. Retain source attribution in any distributed derivative or attached public dataset. The DFL release was published February 2, 2025. [Official competition requirements and dates](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/overview/timeline) · [Official rules page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/rules) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## What the data can teach

The continuous tracks support masked-player motion prediction, relative movement and short-horizon continuation with real opponents. Verified airborne intervals can provide a small soccer-specific conditional task. Soccer kicks, headers, space-closing and pass selection follow different mechanics and rules from NFL throws and routes. A receiver identity recorded after completion would also leak future information if used as an inference-time label in a setting where the target is unknown. Keep downstream NFL improvement an empirical question on an actual NFL split. This audit trained no model and accessed no hidden competition seasons.

## Attribution and reproduction

The source is *An integrated dataset of spatiotemporal and event data in elite soccer*, Manuel Bassek, Robert Rein, Hendrik Weber and Daniel Memmert (2025), Figshare version 1. `pass_clip.csv`, `result.json` and the compressed tracking sample are attributed CC BY 4.0 derivatives. Changes include subsetting time and entities, retaining original metric coordinates, inferring release and arrival, selecting the nearest opponent and computing distances. [Dataset DOI](https://doi.org/10.6084/m9.figshare.28196177.v1) · [License](https://creativecommons.org/licenses/by/4.0/)

From the repository root, `python research/cross_sport_motion/sample.py` downloads the bounded tracking sample from public Figshare endpoints. `python research/cross_sport_motion/inventory.py` checks or obtains the seven small event files. `.venv-neural/bin/python research/cross_sport_motion/audit.py` regenerates the derived CSV and numerical results locally. Original-file metadata and the compressed two-minute XML sample are in `runtime/cross_sport_motion/`. The local footprint including source notes is about 6.2 MB.
